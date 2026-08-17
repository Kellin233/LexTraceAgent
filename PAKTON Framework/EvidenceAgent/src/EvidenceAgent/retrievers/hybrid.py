from __future__ import annotations

from typing import Any

from .base import BaseRetriever
from .postgres import PostgresRetriever


class HybridRetriever(BaseRetriever):
    name = "hybrid"

    def __init__(self, database: PostgresRetriever | None = None):
        self.database = database or PostgresRetriever()

    def retrieve(self, query: str, **kwargs: Any):
        candidate_k = int(kwargs.get("candidate_k", kwargs.get("k", 100)))
        vector_candidate_k = int(kwargs.get("vector_candidate_k", candidate_k))
        bm25_candidate_k = int(kwargs.get("bm25_candidate_k", candidate_k))
        rrf_top_k = int(kwargs.get("rrf_top_k", kwargs.get("limit", 64)))
        rrf_constant = int(kwargs.get("rrf_constant", 60))
        vector_weight = float(kwargs.get("vector_weight", 0.5))
        bm25_weight = float(kwargs.get("bm25_weight", 0.5))
        return self.database.hybrid(
            query,
            session_id=kwargs.get("session_id"),
            limit=rrf_top_k,
            candidate_limit=candidate_k,
            vector_candidate_limit=vector_candidate_k,
            bm25_candidate_limit=bm25_candidate_k,
            rrf_k=rrf_constant,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            document_ids=kwargs.get("document_ids"),
        )
