import threading

import pytest

from EvidenceAgent.graph.nodes import reranking as reranking_node
from EvidenceAgent.retrievers.postgres import PostgresRetriever, _build_bm25_query
from EvidenceAgent.types import Document


class _FakePostgres(PostgresRetriever):
    def __init__(self):
        pass

    def vector(self, query, **kwargs):
        return [Document("vector A", {"chunk_id": "a"}), Document("vector B", {"chunk_id": "b"})]

    def bm25(self, query, **kwargs):
        return [Document("bm25 B", {"chunk_id": "b"}), Document("bm25 C", {"chunk_id": "c"})]


def test_rrf_deduplicates_by_chunk_id():
    rows = _FakePostgres().hybrid("termination", session_id="session-a", limit=3)
    assert [row.metadata["chunk_id"] for row in rows] == ["b", "a", "c"]
    assert all(row.metadata["retriever"] == "hybrid" for row in rows)


class _BudgetPostgres(PostgresRetriever):
    def __init__(self):
        self.calls = []

    def vector(self, query, **kwargs):
        self.calls.append(("vector", kwargs["limit"]))
        return [Document(str(index), {"chunk_id": f"v-{index}"}) for index in range(kwargs["limit"])]

    def bm25(self, query, **kwargs):
        self.calls.append(("bm25", kwargs["limit"]))
        return [Document(str(index), {"chunk_id": f"b-{index}"}) for index in range(kwargs["limit"])]


def test_hybrid_uses_independent_100_source_candidates_and_64_rrf_output():
    retriever = _BudgetPostgres()
    rows = retriever.hybrid(
        "termination",
        session_id="session-a",
        limit=64,
        vector_candidate_limit=100,
        bm25_candidate_limit=100,
    )

    assert retriever.calls == [("vector", 100), ("bm25", 100)]
    assert len(rows) == 64
    telemetry = retriever.get_last_retrieval_telemetry()
    assert telemetry["vector_count"] == 100
    assert telemetry["bm25_count"] == 100
    assert telemetry["hybrid_count"] == 64


def test_new_source_candidate_fields_override_legacy_candidate_alias():
    class RoutePostgres(PostgresRetriever):
        def __init__(self):
            self.calls = []

        def vector(self, query, **kwargs):
            self.calls.append(("vector", kwargs["limit"]))
            return []

        def bm25(self, query, **kwargs):
            self.calls.append(("bm25", kwargs["limit"]))
            return []

    retriever = RoutePostgres()
    retriever.retrieve(
        "query",
        mode="vector",
        session_id="session-a",
        candidate_k=10,
        vector_candidate_k=100,
    )
    retriever.retrieve(
        "query",
        mode="bm25",
        session_id="session-a",
        candidate_k=10,
        bm25_candidate_k=100,
    )
    assert retriever.calls == [("vector", 100), ("bm25", 100)]


class _CapturePostgres(PostgresRetriever):
    def __init__(self):
        self.calls = []

    def _execute(self, statement, params, mode, **kwargs):
        self.calls.append((statement.text, params, mode))
        return []


def test_bm25_query_reuses_lextrace_tokens_and_removes_query_syntax():
    value = _build_bm25_query(" Receiving Party's (Confidential): Information 50% ")
    assert value == "search_tokens:(receiving party s confidential information 50)"
    assert "'" not in value and ":" not in value.removeprefix("search_tokens:")
    assert "%" not in value


def test_bm25_passes_safe_query_and_scope_to_postgres():
    retriever = _CapturePostgres()
    retriever.bm25(
        "Receiving Party's Confidential Information",
        session_id="session-a",
        limit=64,
        document_ids=["doc-a"],
    )
    assert len(retriever.calls) == 1
    _, params, mode = retriever.calls[0]
    assert mode == "bm25"
    assert params["query"] == "search_tokens:(receiving party s confidential information)"
    assert params["session_id"] == "session-a"
    assert params["limit"] == 64
    assert params["document_ids"] == ["doc-a"]


def test_bm25_skips_empty_token_query():
    retriever = _CapturePostgres()
    assert retriever.bm25("(%):", session_id="session-a") == []
    assert retriever.calls == []


def test_bm25_empty_query_still_requires_session_scope():
    retriever = _CapturePostgres()
    try:
        retriever.bm25("(%):", session_id=None)
    except ValueError as exc:
        assert "session_id is required" in str(exc)
    else:
        raise AssertionError("unscoped BM25 search must be rejected")


def test_bm25_tokenization_failure_propagates(monkeypatch):
    import EvidenceAgent.retrievers.postgres as postgres

    def boom(query):
        raise RuntimeError("tokenizer down")

    monkeypatch.setattr(postgres, "_build_bm25_query", boom)
    retriever = _CapturePostgres()
    with pytest.raises(RuntimeError, match="tokenizer down"):
        retriever.bm25("question", session_id="session-a")
    # A failed tokenizer must never look like a legitimate zero-hit result.
    assert retriever.calls == []


def test_hybrid_propagates_bm25_tokenization_failure(monkeypatch):
    import EvidenceAgent.retrievers.postgres as postgres

    def boom(query):
        raise RuntimeError("tokenizer down")

    monkeypatch.setattr(postgres, "_build_bm25_query", boom)
    retriever = _CapturePostgres()
    # vector() needs the BGE-M3 embedding lock/model; stub it to isolate the
    # lexical-side propagation under test.
    monkeypatch.setattr(retriever, "vector", lambda query, **kwargs: [])
    with pytest.raises(RuntimeError, match="tokenizer down"):
        retriever.hybrid("question", session_id="session-a")


def test_vector_keeps_original_query_text():
    retriever = PostgresRetriever.__new__(PostgresRetriever)
    retriever._embedding_lock = threading.Lock()
    captured = []
    retriever.embed_query = lambda query: captured.append(query) or [0.0]
    retriever._execute = lambda *args, **kwargs: []
    query = "Receiving Party's Confidential Information"
    assert retriever.vector(query, session_id="session-a") == []
    assert captured == [query]


def test_bge_reranker_orders_64_candidates_and_returns_64(monkeypatch):
    monkeypatch.delenv("PAKTON_RERANKER_ENABLED", raising=False)
    class FakeModel:
        def compute_score(self, pairs, **kwargs):
            return [float(pair[1]) for pair in pairs]

    monkeypatch.setattr(
        reranking_node.config,
        "get",
        lambda key, default=None: (
            {
                "use_reranker": True,
                "candidate_k": 64,
                "rerank_top_k": 64,
                "top_k": 64,
                "batch_size": 4,
                "max_length": 512,
            }
            if key == "reranking"
            else default
        ),
    )
    monkeypatch.setattr(
        reranking_node,
        "_load_reranker",
        lambda settings: (
            FakeModel(),
            {"model": "BAAI/bge-reranker-v2-m3", "revision": "test", "device": "cpu"},
        ),
    )
    state = {
        "query": "termination",
        "retrievedDocuments": [
            Document(str(index), {"chunk_id": str(index)})
            for index in range(64)
        ],
        "config": {
            "candidate_k": 64,
            "rerank_top_k": 64,
            "context_top_k": 64,
        },
    }
    result = reranking_node.rerank(state)
    assert len(result["responseContext"]) == 64
    assert result["responseContext"][0].page_content == "63"
    assert result["reranker_telemetry"]["applied"] is True
    assert result["reranker_telemetry"]["candidate_count"] == 64
    assert result["reranker_telemetry"]["rerank_top_k"] == 64


def test_reranker_environment_override_disables_model_loading(monkeypatch):
    monkeypatch.setenv("PAKTON_RERANKER_ENABLED", "false")
    monkeypatch.setattr(
        reranking_node.config,
        "get",
        lambda key, default=None: {"use_reranker": True, "top_k": 64}
        if key == "reranking"
        else default,
    )
    monkeypatch.setattr(
        reranking_node,
        "_load_reranker",
        lambda settings: (_ for _ in ()).throw(AssertionError("model must not load")),
    )
    result = reranking_node.rerank(
        {
            "query": "termination",
            "retrievedDocuments": [Document("text", {"chunk_id": "a"})],
            "config": {"candidate_k": 64, "rerank_top_k": 64, "context_top_k": 16},
        }
    )
    assert result["reranker_telemetry"]["enabled"] is False
    assert result["reranker_telemetry"]["applied"] is False
