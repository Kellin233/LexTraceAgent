"""Tests for semantic grounding verification (mandatory, fail-closed)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

import EvidenceAgent.agent as agent_mod
from EvidenceAgent.capabilities import Capability, CapabilityRegistry
from EvidenceAgent.graph.nodes.grounding import (
    GroundingVerificationError,
    parse_grounding_verdict,
    run_grounding_phase,
    verify_tool_definition,
)
from EvidenceAgent.types import Document

PASS = '{"verdict": "pass", "unsupported_claims": [], "citation_errors": []}'
REPAIR = (
    '{"verdict": "repair", "unsupported_claims": [{"claim": "X", "reason": "unsupported", '
    '"evidence_ids": ["a"]}], "citation_errors": [], "repair_instructions": "fix X"}'
)

_DOCS = [Document("contract text", {"chunk_id": "a"})]


class _FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if not self.responses:
            raise AssertionError("unexpected extra model call")
        return self.responses.pop(0)


# --------------------------------------------------------------------------- #
# parse_grounding_verdict
# --------------------------------------------------------------------------- #

def test_parse_pass():
    result = parse_grounding_verdict(PASS, known_ids={"a"})
    assert result["verdict"] == "pass"
    assert result["parse_error"] is None


def test_parse_repair():
    result = parse_grounding_verdict(REPAIR, known_ids={"a"})
    assert result["verdict"] == "repair"
    assert result["unsupported_claims"][0]["claim"] == "X"


def test_parse_pass_with_findings_becomes_repair():
    raw = '{"verdict": "pass", "unsupported_claims": [{"claim": "X", "reason": "r", "evidence_ids": ["a"]}]}'
    result = parse_grounding_verdict(raw, known_ids={"a"})
    assert result["verdict"] == "repair"
    assert result["parse_error"] == "pass_with_findings"


def test_parse_invalid_json_is_repair_never_pass():
    result = parse_grounding_verdict("not json", known_ids={"a"})
    assert result["verdict"] == "repair"
    assert result["parse_error"] == "invalid_json"


def test_parse_unknown_verdict_is_repair():
    result = parse_grounding_verdict('{"verdict": "maybe"}', known_ids={"a"})
    assert result["verdict"] == "repair"


def test_parse_filters_unknown_evidence_ids():
    raw = (
        '{"verdict": "repair", "unsupported_claims": [{"claim": "X", "reason": "r", '
        '"evidence_ids": ["ghost"]}], "citation_errors": []}'
    )
    result = parse_grounding_verdict(raw, known_ids={"a"})
    # claim referencing an unknown id is dropped entirely
    assert result["unsupported_claims"] == []


def test_verify_tool_definition_is_single_argument():
    definition = verify_tool_definition()
    params = definition["function"]["parameters"]
    assert set(params["properties"]) == {"candidate_answer"}
    assert params["additionalProperties"] is False


# --------------------------------------------------------------------------- #
# run_grounding_phase
# --------------------------------------------------------------------------- #

def test_disabled_returns_draft_unchanged():
    answer, telemetry = run_grounding_phase(
        draft="draft", query="q", response_mode="legal_rag", documents=_DOCS,
        model=_FakeModel([]), enabled=False,
    )
    assert answer == "draft"
    assert telemetry["enabled"] is False


def test_empty_draft_is_skipped():
    answer, telemetry = run_grounding_phase(
        draft="", query="q", response_mode="legal_rag", documents=_DOCS,
        model=_FakeModel([]), enabled=True,
    )
    assert answer == ""
    assert telemetry["stop_reason"] == "skipped"


def test_pass_on_first_check():
    model = _FakeModel([PASS])
    answer, telemetry = run_grounding_phase(
        draft="grounded", query="q", response_mode="legal_rag", documents=_DOCS, model=model
    )
    assert answer == "grounded"
    assert telemetry["check_count"] == 1
    assert telemetry["stop_reason"] == "pass"
    assert telemetry["verified"] is True


def test_repair_then_pass():
    model = _FakeModel([REPAIR, "repaired answer", PASS])
    answer, telemetry = run_grounding_phase(
        draft="draft", query="q", response_mode="legal_rag", documents=_DOCS, model=model
    )
    assert answer == "repaired answer"
    assert telemetry["check_count"] == 2
    assert telemetry["repair_count"] == 1
    assert telemetry["stop_reason"] == "pass"


def test_budget_exhaustion_raises():
    model = _FakeModel([REPAIR, "r1", REPAIR, "r2"])  # no pass
    with pytest.raises(GroundingVerificationError):
        run_grounding_phase(
            draft="draft", query="q", response_mode="legal_rag", documents=_DOCS,
            model=model, max_checks=2, max_repairs=2,
        )


def test_malformed_output_never_passes_and_fails_closed():
    model = _FakeModel(["not json", "repair text", "still not json", "more repair text"])
    with pytest.raises(GroundingVerificationError):
        run_grounding_phase(
            draft="draft", query="q", response_mode="legal_rag", documents=_DOCS,
            model=model, max_checks=2, max_repairs=2,
        )


def test_check_and_repair_budgets_are_independent_and_clamped():
    # max_checks clamped to hard cap, max_repairs clamped to hard cap
    model = _FakeModel([REPAIR, "r1", REPAIR, "r2", REPAIR, "r3", PASS])
    # max_repairs=1 -> cannot reach PASS after 2 repairs; budget raises
    with pytest.raises(GroundingVerificationError):
        run_grounding_phase(
            draft="draft", query="q", response_mode="legal_rag", documents=_DOCS,
            model=model, max_checks=2, max_repairs=1,
        )


# --------------------------------------------------------------------------- #
# Agent wiring
# --------------------------------------------------------------------------- #

def _call(name, query, call_id="call-1"):
    return {
        "content": "", "finish_reason": "tool_calls",
        "tool_calls": [{"id": call_id, "name": name, "arguments": {"query": query}}],
    }


class _AgentModel:
    def __init__(self, final="answer [[chunk:a]]"):
        self.final = final
        self.requests = []

    def complete_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
        self.requests.append({"messages": messages})
        return _call("retrieve_hybrid", "sub")

    def complete(self, messages, **kwargs):
        self.requests.append({"messages": messages})
        return self.final


def _registry(results):
    registry = CapabilityRegistry()
    for mode in ("vector", "bm25", "hybrid"):
        name = f"retrieve_{mode}"

        def invoke(query, *, tool=name):
            return list(results.get(tool, [])), {"result_count": 0}

        registry.register(Capability(name, name, invoke))
    return registry


def test_search_calls_grounding_phase_when_enabled(monkeypatch):
    captured = {}

    def spy(*, draft, **kwargs):
        captured["draft"] = draft
        return draft, {"enabled": True, "check_count": 1, "stop_reason": "pass"}

    monkeypatch.setattr(agent_mod, "run_grounding_phase", spy)
    agent = agent_mod.EvidenceAgent()
    model = _AgentModel()
    with patch("EvidenceAgent.agent.get_default_llm", return_value=model), patch.object(
        agent, "_capability_registry", return_value=_registry({"retrieve_hybrid": []})
    ), patch(
        "EvidenceAgent.agent.rerank",
        side_effect=lambda state: {
            "responseContext": list(state.get("retrievedDocuments") or [])[:10],
            "reranker_telemetry": {"backend": "cross_encoder"},
        },
    ):
        state = agent.search(
            "question",
            config={"mode": "hybrid", "defer_citations": True},
            session_id="session-a",
        )
    assert captured.get("draft")
    assert state["grounding_telemetry"]["stop_reason"] == "pass"
