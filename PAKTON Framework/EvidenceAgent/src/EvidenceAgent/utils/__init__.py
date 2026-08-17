"""
Description:
Utility functions and helpers for the EvidenceAgent agent.
Provides configuration management, logging, formatting, prompts,
and various helper functions used across the application.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""

from .formatters import format_documents, sanitize_with_bleach, extract_texts_from_json
from .prompts import (
    CONTRACTNLI_SYSTEM_PROMPT,
    CONTRACTNLI_HUMAN_PROMPT,
    CONTRACTNLI_SEARCH_QUERY_PROMPT,
    RAG_SYSTEM_PROMPT,
    RAG_HUMAN_PROMPT,
    SEARCH_QUERY_PROMPT,
    LEGALBENCHRAG_SEARCH_QUERY_PROMPT,
)

from .logging import logger
from .config import config

__all__ = [
    "format_documents",
    "RAG_SYSTEM_PROMPT",
    "RAG_HUMAN_PROMPT",
    "CONTRACTNLI_SYSTEM_PROMPT",
    "CONTRACTNLI_HUMAN_PROMPT",
    "CONTRACTNLI_SEARCH_QUERY_PROMPT",
    "SEARCH_QUERY_PROMPT",
    "LEGALBENCHRAG_SEARCH_QUERY_PROMPT",
    "logger",
    "config",
    "sanitize_with_bleach",
    "extract_texts_from_json",
]
