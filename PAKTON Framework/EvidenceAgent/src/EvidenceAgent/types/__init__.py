"""
Description:
Type definitions and data structures for the EvidenceAgent agent.
Defines state management types, query models, and other data structures
used throughout the retrieval workflow.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""
from .state import RetrievalState
from .search_query import SearchQuery
from .document import Document
from .context import EvidenceContext

__all__ = ["Document", "EvidenceContext", "RetrievalState", "SearchQuery"]
