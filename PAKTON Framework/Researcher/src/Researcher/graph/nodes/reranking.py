"""PAKTON response-context selection."""

from Researcher.types import RetrievalState
from Researcher.utils import config


def rerank(state: RetrievalState) -> RetrievalState:
    documents = state.get("retrievedDocuments", []) or []
    settings = config.get("reranking", {}) or {}
    top_k = int((state.get("config", {}) or {}).get("top_k", settings.get("top_k", 5)))
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    # Keep the old default: retrieval order is the response order.
    return {"responseContext": documents[:top_k]}

