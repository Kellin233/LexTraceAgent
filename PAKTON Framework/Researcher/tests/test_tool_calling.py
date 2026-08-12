from types import SimpleNamespace
from unittest.mock import patch

import pytest

from Researcher.agent import Researcher
from Researcher.models.openai import OpenAIModel
from Researcher.retrieval_tools import (
    build_retrieval_executor,
    parse_retrieval_tool_call,
    retrieval_tool_definition,
)
from Researcher.graph.nodes.query_extractor import extract_query
from Researcher.types import Document


class _Completions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _Client:
    def __init__(self, response):
        self.chat = SimpleNamespace(completions=_Completions(response))


def _tool_response(*calls, content=None, finish_reason="tool_calls"):
    tool_calls = [
        SimpleNamespace(
            id=f"call-{index}",
            type="function",
            function=SimpleNamespace(name=name, arguments=arguments),
        )
        for index, (name, arguments) in enumerate(calls, 1)
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ]
    )


def test_complete_with_tools_normalizes_sdk_response_and_request():
    client = _Client(_tool_response(("retrieve_hybrid", '{"query":"termination"}')))
    model = OpenAIModel(client=client, model_id="planner")
    tools = [retrieval_tool_definition("hybrid")]

    result = model.complete_with_tools(
        [{"role": "user", "content": "termination"}],
        tools,
        tool_choice="auto",
    )

    call = client.chat.completions.calls[0]
    assert call["tools"] == tools
    assert call["tool_choice"] == "auto"
    assert call["parallel_tool_calls"] is False
    assert result["content"] == ""
    assert result["tool_calls"][0]["name"] == "retrieve_hybrid"
    assert result["tool_calls"][0]["arguments"] == {"query": "termination"}


def test_complete_with_tools_rejects_malformed_arguments():
    client = _Client(_tool_response(("retrieve_vector", "not-json")))
    model = OpenAIModel(client=client, model_id="planner")

    with pytest.raises(ValueError, match="valid JSON"):
        model.complete_with_tools(
            [{"role": "user", "content": "q"}],
            [retrieval_tool_definition("vector")],
            tool_choice="auto",
        )


def test_tool_call_parser_is_strict_and_mode_bound():
    valid = {
        "tool_calls": [{"name": "retrieve_bm25", "arguments": {"query": "notice"}}]
    }
    assert parse_retrieval_tool_call(valid, "bm25") == "notice"

    with pytest.raises(ValueError):
        parse_retrieval_tool_call(valid, "vector")
    with pytest.raises(ValueError):
        parse_retrieval_tool_call(
            {"tool_calls": [{"name": "retrieve_bm25", "arguments": {"query": "x", "session_id": "other"}}]},
            "bm25",
        )
    with pytest.raises(ValueError):
        parse_retrieval_tool_call({"tool_calls": []}, "bm25")


def test_retrieval_executor_injects_scope_and_top_k_from_python():
    calls = []

    class Retriever:
        def retrieve(self, query, **kwargs):
            calls.append((query, kwargs))
            return [Document("evidence", {"document_id": "doc-a"})]

    execute = build_retrieval_executor(
        Retriever(),
        "vector",
        session_id="session-a",
        top_k=4,
        document_ids=["doc-a"],
    )
    result = execute("  clause  ")

    assert result[0].page_content == "evidence"
    assert calls == [
        (
            "clause",
            {"session_id": "session-a", "k": 4, "document_ids": ["doc-a"]},
        )
    ]


def test_researcher_search_uses_fixed_mode_tool_calling_and_keeps_response_shape():
    class FakeDatabase:
        def vector(self, query, **kwargs):
            assert query == "refined termination"
            assert kwargs == {"session_id": "session-a", "limit": 2, "document_ids": ["doc-a"]}
            return [Document("evidence", {"chunk_id": "chunk-a", "document_id": "doc-a"})]

        def bm25(self, query, **kwargs):
            raise AssertionError("BM25 must not run for vector mode")

        def hybrid(self, query, **kwargs):
            raise AssertionError("Hybrid must not run for vector mode")

    planner = _tool_response(("retrieve_vector", '{"query":"refined termination"}'))
    planner_model = OpenAIModel(client=_Client(planner), model_id="planner")

    class AnswerModel:
        def complete(self, messages, **kwargs):
            return "Answer [1]"

    researcher = Researcher(config={"tool_calling": {"enabled": True}})
    researcher._database = FakeDatabase()
    with patch(
        "Researcher.graph.nodes.query_extractor.get_default_llm",
        return_value=planner_model,
    ), patch(
        "Researcher.graph.nodes.response_generator.get_default_llm",
        return_value=AnswerModel(),
    ):
        result = researcher.search(
            "original question",
            config={
                "mode": "vector",
                "top_k": 2,
                "scope_document_ids": ["doc-a"],
                "defer_citations": True,
            },
            session_id="session-a",
        )

    assert result["response"] == "Answer [1]"
    assert result["responseContext"][0].page_content == "evidence"
    assert result["citation_map"] == {1: "chunk-a"}
    assert result["tool_calling_used"] is True


def test_researcher_tool_calling_falls_back_to_original_query():
    class FakeDatabase:
        def vector(self, query, **kwargs):
            assert query == "original question"
            return []

        def bm25(self, query, **kwargs):
            return []

        def hybrid(self, query, **kwargs):
            return []

    class BrokenPlanner:
        def complete_with_tools(self, *args, **kwargs):
            raise RuntimeError("endpoint does not support tools")

    class AnswerModel:
        def complete(self, messages, **kwargs):
            return "No evidence"

    researcher = Researcher(config={"tool_calling": {"enabled": True}})
    researcher._database = FakeDatabase()
    with patch(
        "Researcher.graph.nodes.query_extractor.get_default_llm",
        return_value=BrokenPlanner(),
    ), patch(
        "Researcher.graph.nodes.response_generator.get_default_llm",
        return_value=AnswerModel(),
    ):
        result = researcher.search(
            "original question",
            config={"mode": "vector", "top_k": 1},
            session_id="session-a",
        )

    assert result["query"] == "original question"
    assert result["tool_calling_used"] is False
    assert "endpoint does not support tools" in result["tool_calling_fallback_reason"]


def test_disabled_tool_calling_clears_fallback_reason():
    class BrokenJsonPlanner:
        def complete(self, *args, **kwargs):
            raise RuntimeError("json planner unavailable")

    state = {
        "query": "original question",
        "instructions": "",
        "config": {"tool_calling_enabled": False},
        "messages": [],
    }
    with patch(
        "Researcher.graph.nodes.query_extractor.get_default_llm",
        return_value=BrokenJsonPlanner(),
    ):
        extract_query(state, mode="vector", use_tool_calling=False)

    assert state["tool_calling_used"] is False
    assert state["tool_calling_fallback_reason"] is None
