import asyncio
from types import SimpleNamespace

from pakton_eval.benchmarks.contractnli import _metrics, parse_label
from pakton_eval.benchmarks import legalbenchrag
from pakton_eval.benchmarks.legalbenchrag import DEFAULT_CUTOFFS
from pakton_eval.client import PaktonClient
from pakton_eval.judge import OFFICIAL_GEVAL_CRITERIA, _aggregate, _judge_input
from run_eval import _limit_contractnli_rows, _select_variants
from legalbenchrag.methods.pakton import (
    FORCE_DOCUMENT_SEARCH_INSTRUCTION,
    PAKTON,
    _split_legalbench_query,
)


def test_parse_label_uses_explicit_result_and_rejects_reasoning_labels():
    assert parse_label("Reasoning mentions neutral.\nFinal classification: entailment") == "entailment"
    assert parse_label("The facts suggest neutral, but no result field.") is None
    assert parse_label("Conclusion: CONTRADICTION.") == "contradiction"
    assert parse_label("**Neutral**") == "neutral"
    assert parse_label("Conclusion: unsupported") is None


def test_variant_selection_is_explicit_and_unambiguous():
    assert _select_variants(None, None, "contractnli") == ["hybrid"]
    assert _select_variants("vector", None, "contractnli") == ["vector"]
    assert _select_variants(None, "vector,bm25", "contractnli") == ["vector", "bm25"]
    try:
        _select_variants("vector", "hybrid", "contractnli")
    except ValueError as exc:
        assert "either --mode or --variants" in str(exc)
    else:
        raise AssertionError("mixed --mode/--variants must fail")
    try:
        _select_variants(None, "direct", "legalbenchrag")
    except ValueError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("LegalBench-RAG direct must be rejected")


def test_contractnli_limit_is_deterministic_and_balanced():
    rows = [
        {"index": index, "label": label}
        for index, label in enumerate(
            ["entailment"] * 9 + ["neutral"] * 9 + ["contradiction"] * 9,
            1,
        )
    ]
    selected = _limit_contractnli_rows(rows, 15)
    from collections import Counter
    assert len(selected) == 15
    assert Counter(row["label"] for row in selected) == {
        "entailment": 5,
        "contradiction": 5,
        "neutral": 5,
    }
    assert [row["index"] for row in selected] == sorted(row["index"] for row in selected)


def test_client_normalizes_tool_calling_status_and_clears_disabled_reason():
    client = PaktonClient(poll_interval=0, poll_timeout=1)
    client._request = lambda *args, **kwargs: {"data": {"task_id": "task-1"}}
    client.wait_for_task = lambda task_id: {
        "task_status": "SUCCESS",
        "task_response": {
            "data": {
                "response": "answer",
                "chunks": [],
                "tool_calling": {
                    "enabled": False,
                    "used": True,
                    "fallback_reason": "stale",
                },
            }
        },
    }

    result = client.research("session-1", "question", variant="hybrid")

    assert result.tool_calling == {
        "enabled": False,
        "used": False,
        "fallback_reason": None,
        "call_count": 0,
    }
    assert result.workflow == "one_shot"
    assert result.loop_supported is False


def test_client_sends_and_preserves_response_mode():
    client = PaktonClient(poll_interval=0, poll_timeout=1)
    requests_seen = []

    def request(method, path, **kwargs):
        requests_seen.append((method, path, kwargs))
        return {"data": {"task_id": "task-1", "job_id": "job-1"}}

    client._request = request
    client.wait_for_task = lambda task_id: {
        "task_status": "SUCCESS",
        "task_response": {"data": {
            "response": "Final classification: entailment",
            "chunks": [],
            "response_mode": "contractnli_classification",
        }},
    }
    result = client.research(
        "session-1", "question", variant="hybrid",
        response_mode="contractnli_classification",
    )
    assert requests_seen[0][2]["json"]["agent_config"] == {
        "response_mode": "contractnli_classification"
    }
    assert result.response_mode == "contractnli_classification"


def test_metrics_keep_task_success_separate_from_valid_prediction_rate():
    result = _metrics([
        {"task_status": "SUCCESS", "expected": "entailment", "prediction": None},
        {"task_status": "SUCCESS", "expected": "neutral", "prediction": None},
    ])
    assert result["task_success_rate"] == 1.0
    assert result["valid_prediction_rate"] == 0.0


def test_research_agent_parses_optional_loop_trace_without_merging_turn_chunks():
    client = PaktonClient(poll_interval=0, poll_timeout=1)
    requests_seen = []

    def request(method, path, **kwargs):
        requests_seen.append((method, path, kwargs))
        return {"data": {"task_id": "loop-task", "job_id": "loop-job"}}

    client._request = request
    client.wait_for_task = lambda task_id: {
        "task_status": "SUCCESS",
        "task_response": {
            "data": {
                "response": "final response",
                "report": "report",
                "conclusion": "final response",
                "chunks": [{"id": "final-chunk"}],
                "thread_id": "thread-1",
                "loop": {
                    "workflow": "research_loop",
                    "turn_count": 2,
                    "max_num_turns": 3,
                    "stop_reason": "max_turns",
                },
                "turns": [
                    {"turn_index": 1, "chunks": [{"id": "turn-1"}]},
                    {"turn_index": 2, "chunks": [{"id": "turn-2"}]},
                ],
                "tool_calling": {"enabled": True, "used": True},
            }
        },
    }

    result = client.research_agent(
        "question",
        user_context="context",
        user_instructions="instructions",
        session_id="session-1",
        thread_id="thread-1",
        max_num_turns=3,
        search_config={"mode": "hybrid", "top_k": 5},
    )

    assert requests_seen[0][0:2] == ("POST", "/research/")
    assert requests_seen[0][2]["json"] == {
        "userQuery": "question",
        "userContext": "context",
        "userInstructions": "instructions",
        "session_id": "session-1",
        "thread_id": "thread-1",
        "max_num_turns": 3,
        "search_config": {"mode": "hybrid", "top_k": 5},
    }
    assert result.workflow == "research_loop"
    assert result.loop_supported is True
    assert result.loop["turn_count"] == 2
    assert [turn["turn_index"] for turn in result.turns] == [1, 2]
    # A loop trace is diagnostic; the canonical response/chunks fields are
    # the final API result and are not a union of per-turn chunks.
    assert result.response == "final response"
    assert result.chunks == [{"id": "final-chunk"}]
    assert result.thread_id == "thread-1"


def test_research_agent_keeps_legacy_result_backward_compatible():
    client = PaktonClient(poll_interval=0, poll_timeout=1)
    client._request = lambda *args, **kwargs: {"data": {"task_id": "legacy-task"}}
    client.wait_for_task = lambda task_id: {
        "task_status": "SUCCESS",
        "task_response": {
            "data": {
                "status": "success",
                "report": "legacy report",
                "conclusion": "legacy conclusion",
                "thread_id": "legacy-thread",
            }
        },
    }

    result = client.research_agent("question")

    assert result.workflow == "research_agent"
    assert result.loop_supported is False
    assert result.response == "legacy conclusion"
    assert result.report == "legacy report"
    assert result.turns == []
    assert result.loop == {}


def test_research_agent_rejects_non_positive_turn_limit():
    client = PaktonClient()
    try:
        client.research_agent("question", max_num_turns=0)
    except ValueError as exc:
        assert "max_num_turns" in str(exc)
    else:
        raise AssertionError("non-positive max_num_turns must fail")


def test_legalbench_cutoffs_are_exactly_requested():
    assert DEFAULT_CUTOFFS == (1, 4, 16, 32, 64)


def test_legalbench_query_split_and_search_instruction_are_officially_scoped():
    query, instructions = _split_legalbench_query(
        "Consider tpi's Non-Disclosure Agreement; Does the document allow disclosure?"
    )
    assert query == "Does the document allow disclosure?"
    assert instructions == (
        "Consider tpi's Non-Disclosure Agreement; "
        + FORCE_DOCUMENT_SEARCH_INSTRUCTION
    )

    query, instructions = _split_legalbench_query("What is Confidential Information?")
    assert query == "What is Confidential Information?"
    assert instructions == FORCE_DOCUMENT_SEARCH_INSTRUCTION

    query, instructions = _split_legalbench_query(
        f"Contract instructions {FORCE_DOCUMENT_SEARCH_INSTRUCTION}; Is notice required?"
    )
    assert query == "Is notice required?"
    assert instructions.count(FORCE_DOCUMENT_SEARCH_INSTRUCTION) == 1


def test_legalbench_adapter_passes_only_the_split_query_and_dedicated_profile():
    class Client:
        def __init__(self):
            self.calls = []

        def research(self, session_id, query, **kwargs):
            self.calls.append((session_id, query, kwargs))
            return SimpleNamespace(
                status="SUCCESS",
                chunks=[],
                tool_calling={"enabled": True, "used": True},
                tool_call_count=1,
                queries=["termination rights"],
                candidate_k=64,
                vector_candidate_k=100,
                bm25_candidate_k=100,
                hybrid_rrf_top_k=64,
                rerank_top_k=64,
                context_top_k=64,
                evidence_telemetry={},
            )

    client = Client()
    method = PAKTON(client=client, session_id="session-a", top_k=64)
    responses = asyncio.run(
        method.query("Consider the agreement; Does the document allow termination?")
    )

    _, query, options = client.calls[0]
    assert query == "Does the document allow termination?"
    assert options["instructions"].startswith("Consider the agreement;")
    assert options["instructions"].count(FORCE_DOCUMENT_SEARCH_INSTRUCTION) == 1
    assert options["query_prompt_profile"] == "legalbenchragr_official"
    assert options["top_k"] == 64
    assert [item["description"] for item in responses] == [
        "top_1", "top_4", "top_16", "top_32", "top_64"
    ]
    assert all(item["original_query"].startswith("Consider the agreement;") for item in responses)


def test_legalbench_explicit_at_k_aliases_match_legacy_top_fields(monkeypatch):
    def fake_summary(results, weights, tag=None):
        cutoff = results[0]
        value = cutoff / 100
        return {"precision": value, "recall": value + 0.01, "f1": value + 0.02, "queries": 1}

    monkeypatch.setattr(legalbenchrag, "_metric_summary", fake_summary)
    summary = legalbenchrag._cutoff_summary({cutoff: [cutoff] for cutoff in DEFAULT_CUTOFFS}, [])
    assert summary["precision_at_k"] == {str(cutoff): cutoff / 100 for cutoff in DEFAULT_CUTOFFS}
    assert summary["recall_at_k"]["64"] == 0.65
    assert summary["f1_at_k"]["1"] == 0.03


def test_official_geval_criteria_and_input_shape_are_preserved():
    names = [name for name, _ in OFFICIAL_GEVAL_CRITERIA]
    assert names == [
        "Explainability and Reasoning",
        "Justification with Evidence",
        "Contextual and Legal Understanding",
        "Handling Ambiguity",
        "Acknowledgment of Knowledge Gaps",
        "Conciseness and Precision",
        "Coherence and Organization",
        "Relevance and Focus",
        "Completeness",
    ]
    assert "direct quotations, clause references" in dict(OFFICIAL_GEVAL_CRITERIA)["Justification with Evidence"]
    assert _judge_input({"hypothesis": "H", "chunks": [{"page_content": "C"}]}) == "H\nC"


def test_judge_aggregation_is_per_criterion_mean():
    records = [
        {"judge": {"status": "success", "criteria": {"Completeness": {"score": 0.4}}}},
        {"judge": {"status": "success", "criteria": {"Completeness": {"score": 0.8}}}},
        {"judge": {"status": "failed", "criteria": {"Completeness": {"score": 1.0}}}},
    ]
    aggregate = _aggregate(records)["Completeness"]
    assert abs(aggregate["score"] - 0.6) < 1e-12
    assert aggregate["evaluated"] == 2
