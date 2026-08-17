"""PostgreSQL-backed vector, BM25 and RRF retrieval."""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Any, Callable

from sqlalchemy import bindparam, create_engine, text

from EvidenceAgent.types import Document
from EvidenceAgent.utils import config, logger


def _build_bm25_query(query: str) -> str:
    """Build a pg_search-safe query from natural-language input.

    ``document_chunks.search_tokens`` is generated with LexTrace's tokenizer.
    Reusing it here keeps query and index tokenization aligned and prevents
    pg_search from interpreting apostrophes and punctuation as query syntax.
    """

    try:
        from API.core.lextrace_documents.search_text import tokenize_search_text
    except ModuleNotFoundError:
        # EvidenceAgent unit tests can run with only the API source directory on
        # PYTHONPATH.  This is the same package, not a second tokenizer.
        from core.lextrace_documents.search_text import tokenize_search_text

    tokens = tokenize_search_text(query or "")
    if not tokens:
        return ""
    return f"search_tokens:({' '.join(tokens)})"


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.9g}" for value in values) + "]"


class PostgresRetriever:
    """The only database adapter used by the three public retrieval modes."""

    def __init__(self, *, engine=None, embed_query: Callable[[str], list[float]] | None = None):
        database_url = os.getenv("DATABASE_URL") or os.getenv("PAKTON_DATABASE_URL")
        if engine is None and not database_url:
            raise ValueError("DATABASE_URL is required for PostgreSQL retrieval")
        self.engine = engine or create_engine(database_url, pool_pre_ping=True)
        self.embed_query = embed_query or _default_query_encoder()
        self._embedding_lock = threading.Lock()
        self._telemetry = threading.local()

    def _set_retrieval_telemetry(self, value: dict[str, Any]) -> None:
        if not hasattr(self, "_telemetry"):
            self._telemetry = threading.local()
        self._telemetry.value = value

    def get_last_retrieval_telemetry(self) -> dict[str, Any]:
        return dict(getattr(getattr(self, "_telemetry", None), "value", {}) or {})

    @staticmethod
    def _document(row: dict[str, Any], mode: str, score: float, *, distance: bool = False) -> Document:
        metadata = {
            "source": row.get("file_name", ""),
            "title": row.get("title", ""),
            "retriever": mode,
            "document_id": row["document_id"],
            "chunk_id": row["chunk_id"],
            "locator": row.get("locator") or {},
            "source_section_id": row.get("source_section_id"),
            "heading_path": row.get("heading_path") or [],
            "chunk_type": row.get("chunk_type"),
            "context_metadata": row.get("context_metadata") or {},
            "content_sha256": row.get("content_sha256", ""),
        }
        metadata["vectordb_similarity_score" if mode == "vector" else "bm25_score" if mode == "bm25" else "rrf_score"] = score
        if distance:
            metadata["vectordb_similarity_score"] = 1.0 - score
        return Document(page_content=row["page_content"], metadata=metadata)

    @staticmethod
    def _scope(session_id: str | None) -> str:
        if not session_id or not str(session_id).strip():
            raise ValueError("session_id is required; refusing an unscoped search")
        return str(session_id)

    def vector(
        self,
        query: str,
        *,
        session_id: str,
        limit: int = 64,
        document_ids: list[str] | None = None,
    ) -> list[Document]:
        if document_ids is not None and not document_ids:
            return []
        # ponytail: serialize shared BGE-M3 inference; replace with a model pool
        # only if profiling shows query encoding is the bottleneck.
        with self._embedding_lock:
            vector = self.embed_query(query)
        document_filter = ""
        params: dict[str, Any] = {
            "vector": _vector_literal(vector),
            "session_id": self._scope(session_id),
            "limit": limit,
        }
        if document_ids is not None:
            document_filter = " AND c.document_id IN :document_ids"
            params["document_ids"] = list(document_ids)
        statement = text(
            f"""
            SELECT c.chunk_id, c.document_id, c.page_content, c.locator,
                   c.source_section_id, c.heading_path, c.chunk_type,
                   c.context_metadata, c.content_sha256,
                   d.title, d.file_name,
                   c.embedding <=> CAST(:vector AS vector) AS distance
            FROM document_chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE d.session_id = :session_id AND d.processing_status = 'ready'{document_filter}
            ORDER BY distance ASC, c.ordinal ASC
            LIMIT :limit
            """
        )
        if document_ids is not None:
            statement = statement.bindparams(bindparam("document_ids", expanding=True))
        documents = self._execute(statement, params, "vector", distance=True)
        self._set_retrieval_telemetry(
            {
                "mode": "vector",
                "vector_count": len(documents),
                "bm25_count": 0,
                "hybrid_count": len(documents),
                "ranked_chunks": [
                    {"chunk_id": (item.metadata or {}).get("chunk_id"), "rank": rank}
                    for rank, item in enumerate(documents, 1)
                ],
            }
        )
        return documents

    def bm25(
        self,
        query: str,
        *,
        session_id: str,
        limit: int = 64,
        document_ids: list[str] | None = None,
    ) -> list[Document]:
        if document_ids is not None and not document_ids:
            return []
        scoped_session = self._scope(session_id)
        # Tokenization failures must propagate: a broken tokenizer is an
        # infrastructure failure, not a legitimate zero-hit result. Only a
        # genuinely empty token list (e.g. punctuation-only input) is treated
        # as an empty search.
        safe_query = _build_bm25_query(query)
        if not safe_query:
            logger.warning("BM25 query is empty after tokenization")
            return []
        document_filter = ""
        params: dict[str, Any] = {
            "query": safe_query,
            "session_id": scoped_session,
            "limit": limit,
        }
        if document_ids is not None:
            document_filter = " AND c.document_id IN :document_ids"
            params["document_ids"] = list(document_ids)
        # pg_search's @@@ operator and paradedb.score are intentionally isolated here.
        statement = text(
            f"""
            SELECT c.chunk_id, c.document_id, c.page_content, c.locator,
                   c.source_section_id, c.heading_path, c.chunk_type,
                   c.context_metadata, c.content_sha256,
                   d.title, d.file_name, paradedb.score(c.chunk_id) AS score
            FROM document_chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE d.session_id = :session_id AND d.processing_status = 'ready'{document_filter}
              AND c.search_tokens @@@ :query
            ORDER BY score DESC, c.ordinal ASC
            LIMIT :limit
            """
        )
        if document_ids is not None:
            statement = statement.bindparams(bindparam("document_ids", expanding=True))
        documents = self._execute(statement, params, "bm25")
        self._set_retrieval_telemetry(
            {
                "mode": "bm25",
                "vector_count": 0,
                "bm25_count": len(documents),
                "hybrid_count": len(documents),
                "ranked_chunks": [
                    {"chunk_id": (item.metadata or {}).get("chunk_id"), "rank": rank}
                    for rank, item in enumerate(documents, 1)
                ],
            }
        )
        return documents

    def hybrid(
        self,
        query: str,
        *,
        session_id: str,
        limit: int = 10,
        candidate_limit: int | None = None,
        vector_candidate_limit: int | None = None,
        bm25_candidate_limit: int | None = None,
        rrf_k: int = 60,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        document_ids: list[str] | None = None,
    ) -> list[Document]:
        candidate_limit = candidate_limit or max(limit * 4, 100)
        vector_candidate_limit = vector_candidate_limit or candidate_limit
        bm25_candidate_limit = bm25_candidate_limit or candidate_limit
        vector_rows = self.vector(query, session_id=session_id, limit=vector_candidate_limit, document_ids=document_ids)
        lexical_rows = self.bm25(query, session_id=session_id, limit=bm25_candidate_limit, document_ids=document_ids)
        if vector_rows and not lexical_rows:
            logger.warning("Hybrid retrieval: BM25 returned no results")
        elif lexical_rows and not vector_rows:
            logger.warning("Hybrid retrieval: vector search returned no results")
        merged: dict[str, Document] = {}
        scores: defaultdict[str, float] = defaultdict(float)
        for rank, row in enumerate(vector_rows, 1):
            key = row.metadata["chunk_id"]
            merged.setdefault(key, row)
            scores[key] += vector_weight / (rrf_k + rank)
        for rank, row in enumerate(lexical_rows, 1):
            key = row.metadata["chunk_id"]
            current = merged.setdefault(key, row)
            current.metadata.update(row.metadata)
            current.metadata["retriever"] = "hybrid"
            scores[key] += bm25_weight / (rrf_k + rank)
        rows = sorted(merged.values(), key=lambda item: scores[item.metadata["chunk_id"]], reverse=True)[:limit]
        for row in rows:
            row.metadata["retriever"] = "hybrid"
            row.metadata["rrf_score"] = scores[row.metadata["chunk_id"]]
        self._set_retrieval_telemetry(
            {
                "mode": "hybrid",
                "vector_count": len(vector_rows),
                "bm25_count": len(lexical_rows),
                "hybrid_count": len(rows),
                "rrf_constant": rrf_k,
                "vector_weight": vector_weight,
                "bm25_weight": bm25_weight,
                "vector_ranked_chunks": [
                    {"chunk_id": (item.metadata or {}).get("chunk_id"), "rank": rank}
                    for rank, item in enumerate(vector_rows, 1)
                ],
                "bm25_ranked_chunks": [
                    {"chunk_id": (item.metadata or {}).get("chunk_id"), "rank": rank}
                    for rank, item in enumerate(lexical_rows, 1)
                ],
                "ranked_chunks": [
                    {"chunk_id": (item.metadata or {}).get("chunk_id"), "rank": rank}
                    for rank, item in enumerate(rows, 1)
                ],
            }
        )
        return rows

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        session_id: str | None = None,
        limit: int = 10,
        candidate_k: int | None = None,
        vector_candidate_k: int | None = None,
        bm25_candidate_k: int | None = None,
        rrf_top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[Document]:
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        source_candidate_k = candidate_k or max(limit * 4, 100)
        if mode == "vector":
            return self.vector(query, session_id=self._scope(session_id), limit=vector_candidate_k or source_candidate_k, document_ids=document_ids)
        if mode == "bm25":
            return self.bm25(query, session_id=self._scope(session_id), limit=bm25_candidate_k or source_candidate_k, document_ids=document_ids)
        return self.hybrid(
            query,
            session_id=self._scope(session_id),
            limit=rrf_top_k or limit,
            candidate_limit=source_candidate_k,
            vector_candidate_limit=vector_candidate_k or source_candidate_k,
            bm25_candidate_limit=bm25_candidate_k or source_candidate_k,
            document_ids=document_ids,
        )

    def _execute(self, statement, params: dict[str, Any], mode: str, *, distance: bool = False) -> list[Document]:
        try:
            with self.engine.connect() as connection:
                rows = [dict(row) for row in connection.execute(statement, params).mappings().all()]
            return [self._document(row, mode, float(row.get("distance", row.get("score", 0.0)) or 0.0), distance=distance) for row in rows]
        except Exception as exc:
            logger.error("%s retrieval failed: %s", mode, exc)
            return []


def _default_query_encoder() -> Callable[[str], list[float]]:
    model = None

    def encode(query: str) -> list[float]:
        nonlocal model
        if model is None:
            from API.core.lextrace_documents.embeddings import BgeM3TextModel

            revision = os.getenv("BGE_M3_REVISION", "")
            if not revision:
                raise ValueError("BGE_M3_REVISION must be configured")
            model = BgeM3TextModel(revision=revision, device=os.getenv("BGE_DEVICE", "cpu"))
        return model.embed([query])[0]

    return encode


__all__ = ["PostgresRetriever"]
