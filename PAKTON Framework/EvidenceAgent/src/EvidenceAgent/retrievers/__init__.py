"""
Description:
Retrievers module containing all document retrieval implementations for the EvidenceAgent agent.
Provides various retrieval strategies including web search, Wikipedia, vector databases,
BM25, hybrid fusion, and LightRAG graph-based retrieval.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""

from .base import BaseRetriever
from .vectordb import VectorDBRetriever
from .bm25 import BM25RetrieverWrapper
from .hybrid import HybridRetriever
from .postgres import PostgresRetriever

__all__ = [
    "BaseRetriever",
    "VectorDBRetriever",
    "BM25RetrieverWrapper",
    "HybridRetriever",
    "PostgresRetriever",
]
