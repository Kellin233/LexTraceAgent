"""Tests for the EvidenceContext consumption pipeline (context.py + agent wiring)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from EvidenceAgent.agent import EvidenceAgent
from EvidenceAgent.capabilities import Capability, CapabilityRegistry
from EvidenceAgent.context import (
    DEFAULT_CONTEXT_BUDGETS,
    TRUNCATION_MARKER,
    conversation_text,
    normalise_turns,
    prepare_context,
    research_context_text,
    truncate_text,
    user_context_parts,
)
from EvidenceAgent.types import EvidenceContext


# --------------------------------------------------------------------------- #
# normalise_turns
# --------------------------------------------------------------------------- #

def test_normalise_turns_filters_roles_and_empty_content():
    raw = [
        {"role": "user", "content": "keep me"},
        {"role": "system", "content": "drop me"},
        {"role": "tool", "name": "retrieve_vector", "content": "drop me too"},
        {"role": "assistant", "content": "also keep"},
        {"role": "user", "content": "   "},
        {"role": "user", "content": 42},
        "not-a-mapping",
        {"role": "unknown", "content": "dropped"},
    ]
    turns = normalise_turns(raw)
    assert turns == [
        {"role": "user", "content": "keep me"},
        {"role": "assistant", "content": "also keep"},
        {"role": "user", "content": "42"},
    ]


def test_normalise_turns_non_list_input_is_empty():
    assert normalise_turns(None) == []
    assert normalise_turns("nope") == []
    assert normalise_turns({}) == []


def test_normalise_turns_caps_turn_length_and_keeps_recent():
    long_content = "x" * 100
    raw = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": long_content},
        {"role": "assistant", "content": "newest"},
    ]
    turns = normalise_turns(raw, max_turns=2, turn_chars=50)
    assert [turn["content"] for turn in turns] == [
        long_content[:50] + TRUNCATION_MARKER,
        "newest",
    ]


# --------------------------------------------------------------------------- #
# truncate_text / conversation_text / user_context_parts / research_context_text
# --------------------------------------------------------------------------- #

def test_truncate_text_marks_and_flags():
    text = "a" * 20
    assert truncate_text(text, 20) == (text, False)
    result, truncated = truncate_text(text, 5)
    assert truncated is True
    assert result.startswith("a" * 5)
    assert TRUNCATION_MARKER in result
    assert truncate_text("", 5) == ("", False)


def test_conversation_text_labels_roles():
    turns = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    rendered = conversation_text(turns)
    assert "User: q" in rendered
    assert "Assistant: a" in rendered


def test_user_context_parts_structured_and_legacy():
    structured = {"instructions": "be brief", "text": "background", "unknown": "ignored"}
    assert user_context_parts(structured) == {
        "instructions": "be brief",
        "text": "background",
    }
    assert user_context_parts({"text": "legacy"}) == {"text": "legacy"}
    assert user_context_parts(None) == {}
    assert user_context_parts("not-a-dict") == {}


def test_research_context_text_keys_and_fallback():
    structured = {"gaps": ["gap one", "gap two"], "report": "report text"}
    rendered = research_context_text(structured)
    assert "gap one" in rendered
    assert "report text" in rendered
    assert research_context_text({"gaps": []}) == ""
    assert research_context_text("plain text") == "plain text"
    assert research_context_text(None) == ""


# --------------------------------------------------------------------------- #
# prepare_context
# --------------------------------------------------------------------------- #

def test_prepare_context_empty_is_zero_drift():
    prepared = prepare_context(None)
    assert prepared.planning_fragment == ""
    assert prepared.answer_fragment == ""
    assert prepared.telemetry["enabled"] is True

    empty = prepare_context(EvidenceContext())
    assert empty.planning_fragment == ""
    assert empty.answer_fragment == ""
    assert empty.telemetry["input"] == {
        "conversation_turns": 0,
        "research_context_chars": 0,
        "user_context_chars": 0,
    }


def test_prepare_context_purpose_routing_and_telemetry():
    ctx = EvidenceContext(
        conversation_turns=[
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
        ],
        user_context={"instructions": "answer in Chinese", "text": "some background"},
        research_context={"gaps": ["missing termination clause"], "report": "draft report"},
    )
    prepared = prepare_context(ctx, enabled=True, budgets=DEFAULT_CONTEXT_BUDGETS)
    # planning: conversation tail + research gaps
    assert "Conversation:" in prepared.planning_fragment
    assert "missing termination clause" in prepared.planning_fragment
    assert "earlier question" in prepared.planning_fragment
    # answer: user context + research summary, no conversation
    assert "User context:" in prepared.answer_fragment
    assert "Instructions: answer in Chinese" in prepared.answer_fragment
    assert "Research summary:" in prepared.answer_fragment
    assert "earlier question" not in prepared.answer_fragment
    assert prepared.telemetry["input"]["conversation_turns"] == 2
    assert prepared.telemetry["fragments"]["planning_chars"] == len(
        prepared.planning_fragment
    )
    assert prepared.telemetry["fragments"]["answer_chars"] == len(
        prepared.answer_fragment
    )


def test_prepare_context_truncation_priority_and_markers():
    ctx = EvidenceContext(
        conversation_turns=[
            {"role": "user", "content": "q" * 500},
        ],
        user_context={"text": "u" * 500},
        research_context={"gaps": ["g" * 500]},
    )
    prepared = prepare_context(
        ctx,
        budgets={
            "research_context_chars": 50,
            "user_context_chars": 50,
            "conversation_max_turns": 1,
            "conversation_turn_chars": 50,
            "conversation_total_chars": 100,
        },
    )
    assert prepared.telemetry["truncated"]["research_context"] is True
    assert prepared.telemetry["truncated"]["user_context"] is True
    assert prepared.telemetry["truncated"]["conversation"] is True
    assert TRUNCATION_MARKER in prepared.planning_fragment
    assert TRUNCATION_MARKER in prepared.answer_fragment


def test_prepare_context_conversation_budget_trims_from_front():
    ctx = EvidenceContext(
        conversation_turns=[
            {"role": "user", "content": "oldest turn " + "x" * 60},
            {"role": "assistant", "content": "middle turn " + "y" * 60},
            {"role": "user", "content": "newest"},
        ]
    )
    prepared = prepare_context(
        ctx,
        budgets={
            "research_context_chars": 100,
            "user_context_chars": 100,
            "conversation_max_turns": 3,
            "conversation_turn_chars": 100,
            "conversation_total_chars": 60,
        },
    )
    assert "oldest" not in prepared.planning_fragment
    assert "newest" in prepared.planning_fragment
    assert prepared.telemetry["truncated"]["conversation"] is True


def test_prepare_context_clamps_invalid_budgets():
    ctx = EvidenceContext(conversation_turns=[{"role": "user", "content": "hi"}])
    prepared = prepare_context(
        ctx, budgets={key: "not-an-int" for key in DEFAULT_CONTEXT_BUDGETS}
    )
    assert prepared.telemetry["input"]["conversation_turns"] == 1


# --------------------------------------------------------------------------- #
# Agent wiring
# --------------------------------------------------------------------------- #

def _call(name, query, call_id="call-1"):
    return {
        "content": "",
        "finish_reason": "tool_calls",
        "tool_calls": [
            {"id": call_id, "name": name, "arguments": {"query": query}}
        ],
    }


class _SequenceModel:
    def __init__(self, tool_turns, final="grounded answer [[chunk:a]]"):
        self.tool_turns = list(tool_turns)
        self.final = final
        self.requests = []

    def complete_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
        self.requests.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        if self.tool_turns:
            return self.tool_turns.pop(0)
        return {"content": self.final, "finish_reason": "stop", "tool_calls": []}

    def complete(self, messages, **kwargs):
        self.requests.append({"messages": messages, "forced": True})
        return self.final


def _registry(results):
    registry = CapabilityRegistry()
    for mode in ("vector", "bm25", "hybrid"):
        name = f"retrieve_{mode}"

        def invoke(query, *, tool=name):
            documents = results.get(tool, [])
            return list(documents), {
                "result_count": len(documents),
                f"{tool.removeprefix('retrieve_')}_count": len(documents),
            }

        registry.register(Capability(name, name, invoke))
    return registry


def _search_with_context(model, context, results=None, **config):
    agent = EvidenceAgent()
    registry = _registry(results or {"retrieve_hybrid": []})
    with patch("EvidenceAgent.agent.get_default_llm", return_value=model), patch.object(
        agent, "_capability_registry", return_value=registry
    ), patch(
        "EvidenceAgent.agent.rerank",
        side_effect=lambda state: {
            "responseContext": list(state.get("retrievedDocuments") or [])[:10],
            "reranker_telemetry": {
                "backend": "cross_encoder",
                "candidate_count": len(state.get("retrievedDocuments") or []),
                "selected_count": min(10, len(state.get("retrievedDocuments") or [])),
            },
        },
    ):
        return agent.search(
            "original legal question",
            config={"mode": "hybrid", "defer_citations": True, **config},
            session_id="session-a",
            context=context,
        )


def test_search_injects_context_into_planning_prompt():
    model = _SequenceModel([_call("retrieve_hybrid", "sub query")])
    ctx = EvidenceContext(
        conversation_turns=[{"role": "user", "content": "prior turn"}],
        user_context={"instructions": "answer in Chinese"},
        research_context={"gaps": ["termination clause"]},
    )
    state = _search_with_context(model, ctx)
    first_user = next(
        message["content"]
        for message in model.requests[0]["messages"]
        if message["role"] == "user"
    )
    assert "### Conversation and research context" in first_user
    assert "### User and research summary" in first_user
    assert "prior turn" in first_user
    assert "termination clause" in first_user
    assert "answer in Chinese" in first_user
    assert "termination clause" in state["context_fragments"]["planning"]
    assert state["context_preparation"]["enabled"] is True


def test_search_without_context_has_no_context_sections():
    model = _SequenceModel([_call("retrieve_hybrid", "sub query")])
    state = _search_with_context(model, None)
    first_user = next(
        message["content"]
        for message in model.requests[0]["messages"]
        if message["role"] == "user"
    )
    assert "### Conversation and research context" not in first_user
    assert "### User and research summary" not in first_user
    assert state["context_fragments"] == {"planning": "", "answer": ""}
    assert state["context_preparation"]["enabled"] is True


def test_answer_documents_injects_answer_fragment():
    from EvidenceAgent.graph.nodes.response_generator import generate_response

    class _CaptureModel:
        def __init__(self):
            self.messages = None

        def complete(self, messages, **kwargs):
            self.messages = messages
            return "direct answer"

    model = _CaptureModel()
    agent = EvidenceAgent()
    ctx = EvidenceContext(
        user_context={"instructions": "be concise"},
        research_context={"report": "draft"},
    )
    with patch(
        "EvidenceAgent.graph.nodes.response_generator.get_default_llm",
        return_value=model,
    ), patch("EvidenceAgent.agent.get_default_llm", return_value=model):
        agent.answer_documents(
            "question", [], instructions="", config={}, context=ctx
        )
    user_message = next(
        message["content"]
        for message in model.messages
        if message["role"] == "user"
    )
    assert "### User and research context" in user_message
    assert "be concise" in user_message
