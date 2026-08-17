from __future__ import annotations

from typing import Any

from .base import BaseRetriever
from .postgres import PostgresRetriever


class BM25RetrieverWrapper(BaseRetriever):
    name = "bm25"

    def __init__(self, database: PostgresRetriever | None = None):
        self.database = database or PostgresRetriever()

    def retrieve(self, query: str, **kwargs: Any):
        return self.database.bm25(
            query,
            session_id=kwargs.get("session_id"),
            limit=int(
                kwargs.get("bm25_candidate_k", kwargs.get("candidate_k", kwargs.get("k", 100)))
            ),
            document_ids=kwargs.get("document_ids"),
        )
