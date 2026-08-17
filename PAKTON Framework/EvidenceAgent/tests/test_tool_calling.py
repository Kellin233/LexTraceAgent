from __future__ import annotations

from unittest.mock import patch

import pytest

from EvidenceAgent.agent import EvidenceAgent, _retain_referenced_documents
from EvidenceAgent.capabilities import Capability, CapabilityRegistry
from EvidenceAgent.retrieval_tools import (
    MAX_TOOL_CALLS,
    fuse_retrieval_results,
    retrieval_tool_definitions,
    validate_retrieval_tool_call,
)
from EvidenceAgent.types import Document, EvidenceContext


def _call(name, query, call_id="call-1"):
    return {
        "content": "",
        "finish_reason": "tool_calls",
        "tool_calls": [
            {"id": call_id, "name": name, "arguments": {"query": query}}
        ],
    }


class _SequenceModel:
    def __init__(self, tool_turns, final="forced answer [[chunk:a]]"):
        self.tool_turns = list(tool_turns)
        self.final = final
        self.requests = []

    def complete_with_tools(self, messages, tools, tool_choice="auto", **kwargs):
        self.requests.append(
            {"messages": messages, "tools": tools, "tool_choice": tool_choice, **kwargs}
        )
        return self.tool_turns.pop(0)

    def complete(self, messages, **kwargs):
        self.requests.append({"messages": messages, "forced": True, **kwargs})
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


def _run(agent, model, registry, **config):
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
        )


def test_server_exposes_only_locked_tool_and_materializes_stable_reference():
    model = _SequenceModel(
        [
            _call("retrieve_hybrid", "termination"),
            {"content": "Supported [[chunk:a]]", "tool_calls": [], "finish_reason": "stop"},
        ]
    )
    result = _run(
        EvidenceAgent(),
        model,
        _registry({"retrieve_hybrid": [Document("text", {"chunk_id": "a"})]}),
    )

    assert [tool["function"]["name"] for tool in model.requests[0]["tools"]] == [
        "retrieve_hybrid"
    ]
    assert model.requests[0]["tool_choice"] == "required"
    assert model.requests[1]["tool_choice"] == "auto"
    assert result["response"] == "Supported [1]"
    assert result["tool_call_count"] == 1
    assert result["evidence_stop_reason"] == "model_answer"


def test_model_selection_can_switch_tools_and_fuses_duplicate_chunks():
    model = _SequenceModel(
        [
            _call("retrieve_vector", "semantic termination", "call-v"),
            _call("retrieve_bm25", "termination clause", "call-b"),
            {"content": "Answer [[chunk:a]] [[chunk:b]]", "tool_calls": []},
        ]
    )
    registry = _registry(
        {
            "retrieve_vector": [
                Document("A", {"chunk_id": "a", "vectordb_similarity_score": 0.9})
            ],
            "retrieve_bm25": [
                Document("A duplicate", {"chunk_id": "a", "bm25_score": 8.0}),
                Document("B", {"chunk_id": "b", "bm25_score": 7.0}),
            ],
        }
    )
    result = _run(EvidenceAgent(), model, registry, tool_selection="model")

    assert {tool["function"]["name"] for tool in model.requests[0]["tools"]} == {
        "retrieve_vector",
        "retrieve_bm25",
        "retrieve_hybrid",
    }
    assert [row.metadata["chunk_id"] for row in result["retrievedDocuments"]] == ["a", "b"]
    assert result["retrievedDocuments"][0].metadata["matched_query_count"] == 2
    assert result["tool_call_count"] == 2
    assert result["response"] == "Answer [1] [2]"


def test_invalid_hidden_tool_uses_original_query_locked_mode_fallback():
    model = _SequenceModel([_call("retrieve_vector", "attempt")])
    result = _run(
        EvidenceAgent(),
        model,
        _registry({"retrieve_hybrid": [Document("A", {"chunk_id": "a"})]}),
    )

    assert result["queries"] == ["original legal question"]
    assert result["tool_calls_trace"][0]["fallback"] is True
    assert result["tool_calling_used"] is False
    assert "server-exposed" in result["tool_calling_fallback_reason"]
    assert result["evidence_stop_reason"] == "fallback"


def test_three_calls_force_answer_without_a_fourth_retrieval():
    model = _SequenceModel(
        [
            _call("retrieve_vector", "q1", "1"),
            _call("retrieve_bm25", "q2", "2"),
            _call("retrieve_hybrid", "q3", "3"),
        ]
    )
    result = _run(EvidenceAgent(), model, _registry({}), tool_selection="model")

    assert MAX_TOOL_CALLS == 3
    assert result["tool_call_count"] == 3
    assert result["evidence_stop_reason"] == "max_calls"
    assert model.requests[-1]["forced"] is True


def test_contractnli_keeps_original_hypothesis_in_state_and_prompt():
    hypothesis = "The Receiving Party shall not disclose all information."
    model = _SequenceModel(
        [
            _call("retrieve_hybrid", "confidential disclosure"),
            {"content": "Final classification: neutral", "tool_calls": []},
        ]
    )
    agent = EvidenceAgent()
    with patch("EvidenceAgent.agent.get_default_llm", return_value=model), patch.object(
        agent, "_capability_registry", return_value=_registry({})
    ), patch(
        "EvidenceAgent.agent.rerank",
        return_value={"responseContext": [], "reranker_telemetry": {}},
    ):
        result = agent.search(
            hypothesis,
            config={
                "mode": "hybrid",
                "response_mode": "contractnli_classification",
                "defer_citations": True,
            },
            session_id="session-a",
        )
    assert result["query"] == hypothesis
    assert hypothesis in model.requests[0]["messages"][1]["content"]
    assert result["response"] == "Final classification: neutral"


def test_tool_schema_and_validator_reject_extra_arguments_and_multiple_calls():
    definitions = retrieval_tool_definitions("hybrid", "model")
    assert all(
        item["function"]["parameters"]["additionalProperties"] is False
        for item in definitions
    )
    with pytest.raises(ValueError, match="only the query"):
        validate_retrieval_tool_call(
            {
                "tool_calls": [
                    {
                        "name": "retrieve_hybrid",
                        "arguments": {"query": "x", "session_id": "other"},
                    }
                ]
            },
            allowed_tools=["retrieve_hybrid"],
        )
    with pytest.raises(ValueError, match="exactly one"):
        validate_retrieval_tool_call(
            {"tool_calls": [_call("retrieve_hybrid", "x")["tool_calls"][0]] * 2},
            allowed_tools=["retrieve_hybrid"],
        )


def test_fusion_counts_distinct_queries_and_is_deterministic():
    rows = fuse_retrieval_results(
        [
            {
                "query": "one",
                "documents": [Document("A", {"chunk_id": "a"}), Document("B", {"chunk_id": "b"})],
            },
            {"query": "two", "documents": [Document("A2", {"chunk_id": "a"})]},
        ],
        rrf_constant=60,
    )
    assert [row.metadata["chunk_id"] for row in rows] == ["a", "b"]
    assert rows[0].page_content == "A"
    assert rows[0].metadata["matched_query_count"] == 2
    assert rows[0].metadata["multi_query_rrf_score"] > rows[1].metadata["multi_query_rrf_score"]


def test_evidence_context_is_reserved_and_has_independent_defaults():
    first = EvidenceContext()
    second = EvidenceContext()
    first.scope_document_ids.append("not-authoritative")
    assert second.scope_document_ids == []


def test_referenced_chunk_is_retained_inside_final_context_budget():
    first = Document("first", {"chunk_id": "a"})
    second = Document("second", {"chunk_id": "b"})
    rows = _retain_referenced_documents(
        "answer [[chunk:a]]", [second], [first, second], limit=1
    )
    assert [row.metadata["chunk_id"] for row in rows] == ["a"]
