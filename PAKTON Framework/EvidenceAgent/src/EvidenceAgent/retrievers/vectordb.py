from __future__ import annotations

from typing import Any

from .base import BaseRetriever
from .postgres import PostgresRetriever


class VectorDBRetriever(BaseRetriever):
    name = "vector"

    def __init__(self, database: PostgresRetriever | None = None):
        self.database = database or PostgresRetriever()

    def retrieve(self, query: str, **kwargs: Any):
        return self.database.vector(
            query,
            session_id=kwargs.get("session_id"),
            limit=int(
                kwargs.get("vector_candidate_k", kwargs.get("candidate_k", kwargs.get("k", 100)))
            ),
            document_ids=kwargs.get("document_ids"),
        )
