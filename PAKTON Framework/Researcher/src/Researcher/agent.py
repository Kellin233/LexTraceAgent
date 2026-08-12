"""Hand-written Researcher orchestration compatible with the old PAKTON API."""

from __future__ import annotations

from typing import Any, Optional

from Researcher.graph.nodes.query_extractor import extract_query
from Researcher.graph.nodes.reranking import rerank
from Researcher.graph.nodes.response_generator import generate_response
from Researcher.retrievers import BM25RetrieverWrapper, HybridRetriever, PostgresRetriever, VectorDBRetriever
from Researcher.retrieval_tools import build_retrieval_executor
from Researcher.types import RetrievalState
from Researcher.utils import config
from Researcher.citations import materialize_citations
from Researcher.types import Document


def _citation_id(document: Document) -> str:
    metadata = document.metadata or {}
    return str(metadata.get("chunk_id") or metadata.get("document_id") or "")


def _tool_calling_enabled(
    request_config: dict[str, Any],
    researcher_config: dict[str, Any],
) -> bool:
    """Resolve the opt-in Tool Calling flag without trusting model input."""
    for values in (request_config, researcher_config):
        if "tool_calling_enabled" in values:
            return bool(values["tool_calling_enabled"])
        nested = values.get("tool_calling")
        if isinstance(nested, dict) and "enabled" in nested:
            return bool(nested["enabled"])
    return bool(config.get("tool_calling.enabled", False))


class Researcher:
    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}
        self.retrievers: dict[str, Any] = {}
        self.graph = None  # compatibility attribute; no graph framework is used
        self._database: PostgresRetriever | None = None
        self._setup_retrievers()

    def _setup_retrievers(self):
        """Create only the three document retrievers requested by PAKTON."""
        enabled = self.config.get("mode") or self.config.get("retrieval_mode")
        if enabled and enabled not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        # Delay DB connections and embedding model loading until a query is made.
        self.retrievers = {}

    def _get_database(self) -> PostgresRetriever:
        if self._database is None:
            self._database = PostgresRetriever()
        return self._database

    def _retriever(self, mode: str):
        if mode not in self.retrievers:
            database = self._get_database()
            self.retrievers[mode] = {
                "vector": VectorDBRetriever(database),
                "bm25": BM25RetrieverWrapper(database),
                "hybrid": HybridRetriever(database),
            }[mode]
        return self.retrievers[mode]

    def _build_graph(self):
        """Retained as a no-op compatibility hook for old callers."""
        self.graph = None

    def search(
        self,
        query: str,
        instructions: Optional[str] = "",
        max_num_turns: int = 1,
        config: Optional[dict[str, Any]] = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        run_config = dict(config or {})
        mode = run_config.get("mode", run_config.get("retrieval_mode", self.config.get("mode", "hybrid")))
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        session_id = session_id or run_config.get("session_id")
        state: RetrievalState = {
            "query": query,
            "instructions": instructions or "",
            "retrievedDocuments": [],
            "responseContext": [],
            "response": None,
            "config": {**run_config, "mode": mode},
            "max_num_turns": max_num_turns,
            "messages": [],
            "session_id": session_id,
            "retrieval_mode": mode,
            "tool_calling_enabled": False,
            "tool_calling_used": False,
            "tool_calling_fallback_reason": None,
        }
        top_k = int(run_config.get("retriever_top_k", run_config.get("top_k", config_get_top_k(mode))))
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        use_tool_calling = _tool_calling_enabled(run_config, self.config)
        state["tool_calling_enabled"] = use_tool_calling
        extract_query(state, mode=mode, use_tool_calling=use_tool_calling)
        retriever = self._retriever(mode)
        execute_retrieval = build_retrieval_executor(
            retriever,
            mode,
            session_id=session_id,
            top_k=top_k,
            document_ids=run_config.get("scope_document_ids"),
        )
        state["retrievedDocuments"] = execute_retrieval(state["query"])
        state.update(rerank(state))
        state["citation_map"] = {
            index: _citation_id(document)
            for index, document in enumerate(state.get("responseContext", []) or [], 1)
        }
        state.update(generate_response(state))
        if not run_config.get("defer_citations", False):
            state["response"] = materialize_citations(
                state.get("response", ""), state.get("responseContext", []) or []
            )
        state["response"] = state.get("response", "")
        return state

    def answer_documents(
        self,
        query: str,
        documents: list[Document],
        instructions: str = "",
        config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Generate an answer from supplied context without running retrieval."""
        state: RetrievalState = {
            "query": query,
            "instructions": instructions or "",
            "retrievedDocuments": list(documents),
            "responseContext": list(documents),
            "response": None,
            "config": dict(config or {}),
            "max_num_turns": 1,
            "messages": [],
            "retrieval_mode": None,
            "tool_calling_enabled": False,
            "tool_calling_used": False,
            "tool_calling_fallback_reason": None,
        }
        state["citation_map"] = {
            index: _citation_id(document)
            for index, document in enumerate(documents, 1)
        }
        state.update(generate_response(state))
        state["response"] = state.get("response", "")
        return state


def config_get_top_k(mode: str) -> int:
    return int((config.get(f"retrievers.{mode}", {}) or {}).get("top_k", 5))
