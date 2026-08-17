from __future__ import annotations

import json
import threading
import time
from unittest.mock import patch

from ResearchAgent.agent import ResearchAgent


class Document:
    def __init__(self, text, chunk_id):
        self.page_content = text
        self.metadata = {"chunk_id": chunk_id, "document_id": f"doc-{chunk_id}"}


class _Model:
    def __init__(self, node, owner):
        self.node = node
        self.owner = owner

    def complete(self, messages, response_format=None, **kwargs):
        if self.node == "question_generator":
            index = self.owner.question_calls
            self.owner.question_calls += 1
            return json.dumps(
                {"subquestions": self.owner.question_rounds[min(index, len(self.owner.question_rounds) - 1)]}
            )
        if self.node == "sufficiency_evaluator":
            index = self.owner.sufficiency_calls
            self.owner.sufficiency_calls += 1
            sufficient = self.owner.sufficiency[min(index, len(self.owner.sufficiency) - 1)]
            return json.dumps(
                {
                    "sufficient": sufficient,
                    "gaps": [] if sufficient else ["missing governing exception", "missing scope"],
                }
            )
        if self.node == "report_generator":
            return "Report [1] [2] [3]"
        if self.node == "answer_refiner":
            return "Refined report [1] [2] [3]"
        if self.node == "final_question":
            return "Final summary"
        if self.node == "write_conclusion":
            return "Conclusion [1]"
        return "Model output"


class _Models:
    def __init__(self, question_rounds, sufficiency):
        self.question_rounds = question_rounds
        self.sufficiency = sufficiency
        self.question_calls = 0
        self.sufficiency_calls = 0

    def __call__(self, node):
        return _Model(node, self)


def _evidence(response, document, *, calls=1):
    return {
        "status": "success",
        "response": response,
        "responseContext": [document],
        "tool_calling_enabled": True,
        "tool_calling_used": True,
        "tool_call_count": calls,
        "evidence_telemetry": {"tool_call_count": calls},
    }


def test_round_runs_three_evidence_branches_concurrently_and_remaps_citations():
    models = _Models([["question a", "question b", "question c"]], [True])
    barrier = threading.Barrier(3)

    def callback(query, **kwargs):
        barrier.wait(timeout=1)
        time.sleep(0.05)
        suffix = query[-1]
        return _evidence(f"answer {suffix} [1]", Document(suffix, suffix))

    started = time.perf_counter()
    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        result = ResearchAgent({"max_num_turns": 3}).research(
            "original", evidence_callback=callback
        )
    elapsed = time.perf_counter() - started

    assert result["status"] == "success"
    assert result["stop_reason"] == "sufficient"
    assert result["round_count"] == 1
    assert result["turn_count"] == 3
    assert result["answers"] == ["answer a [1]", "answer b [2]", "answer c [3]"]
    assert [row.metadata["chunk_id"] for row in result["responseContext"]] == ["a", "b", "c"]
    assert elapsed < 0.14


def test_single_branch_failure_is_isolated_and_parallel_event_is_emitted():
    models = _Models([["good one", "bad", "good two"]], [True])
    events = []

    def callback(query, **kwargs):
        if query == "bad":
            raise RuntimeError("branch failed")
        return _evidence("supported [1]", Document(query, query.replace(" ", "-")))

    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        result = ResearchAgent().research(
            "original", evidence_callback=callback, event_sink=events.append
        )

    assert result["status"] == "success"
    assert len(result["responseContext"]) == 2
    assert result["rounds"][0]["branches"][1]["status"] == "error"
    event = next(item for item in events if item["phase"] == "parallel_evidence_done")
    assert event["payload"]["round"] == 1
    assert event["payload"]["branches"][1]["error"].endswith("branch failed")


def test_gap_list_drives_second_round_and_global_evidence_is_only_appended():
    models = _Models(
        [["first question"], ["exception evidence", "scope evidence"]],
        [False, True],
    )

    def callback(query, **kwargs):
        # Return the first chunk again in round two to verify stable numbering.
        chunk = "shared" if query != "scope evidence" else "scope"
        return _evidence("answer [1]", Document(query, chunk))

    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        result = ResearchAgent({"max_num_turns": 3}).research(
            "original", evidence_callback=callback
        )

    assert result["round_count"] == 2
    assert result["stop_reason"] == "sufficient"
    assert result["rounds"][0]["gaps"] == [
        "missing governing exception",
        "missing scope",
    ]
    assert result["rounds"][1]["subquestions"] == ["exception evidence", "scope evidence"]
    assert [row.metadata["chunk_id"] for row in result["responseContext"]] == [
        "shared",
        "scope",
    ]
    assert result["answers"] == ["answer [1]", "answer [1]", "answer [2]"]


def test_max_round_budget_stops_even_when_all_branches_fail():
    models = _Models([["q1"], ["q2"], ["q3"]], [False, False, False])

    def callback(query, **kwargs):
        raise RuntimeError(query)

    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        result = ResearchAgent({"max_num_turns": 2}).research(
            "original", evidence_callback=callback
        )

    assert result["status"] == "success"
    assert result["stop_reason"] == "max_turns"
    assert result["round_count"] == 2
    assert all(branch["status"] == "error" for row in result["rounds"] for branch in row["branches"])


def test_context_shape_is_forwarded_but_does_not_replace_frozen_scope_argument():
    models = _Models([["question"]], [True])
    captured = {}

    def callback(query, scope_document_ids=None, context=None, **kwargs):
        captured["scope"] = scope_document_ids
        captured["context"] = context
        return _evidence("answer [1]", Document("text", "a"))

    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        ResearchAgent().research(
            "original",
            userContext="background",
            evidence_callback=callback,
            scope_document_ids=["frozen-doc"],
        )

    assert captured["scope"] == ["frozen-doc"]
    assert captured["context"]["scope_document_ids"] == ["frozen-doc"]
    assert captured["context"]["research_context"] == {}


def test_direct_facade_remains_compatible_without_callback():
    models = _Models([["unused"]], [True])
    with patch("ResearchAgent.agent.get_default_llm", side_effect=models):
        result = ResearchAgent().research("Question", "Context", "Instructions")
    assert result["status"] == "success"
    assert result["stop_reason"] == "direct"
