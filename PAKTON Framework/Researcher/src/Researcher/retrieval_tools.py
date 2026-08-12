"""Fixed-mode retrieval Tool Calling helpers for Researcher."""

from __future__ import annotations

import json
from typing import Any, Callable

from Researcher.types import Document


MODE_TO_TOOL = {
    "vector": "retrieve_vector",
    "bm25": "retrieve_bm25",
    "hybrid": "retrieve_hybrid",
}


def retrieval_tool_definition(mode: str) -> dict[str, Any]:
    """Return the only retrieval tool permitted for ``mode``."""
    try:
        name = MODE_TO_TOOL[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported retrieval mode: {mode}") from exc
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (
                f"Search the current session's contract documents using {mode} retrieval. "
                "The server controls document scope and retrieval settings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A concise search query for the current legal question.",
                        "minLength": 1,
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def parse_retrieval_tool_call(result: dict[str, Any], mode: str) -> str:
    """Validate one normalized model call and return only its query argument."""
    calls = result.get("tool_calls") if isinstance(result, dict) else None
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("exactly one retrieval tool call is required")
    call = calls[0]
    expected_name = MODE_TO_TOOL.get(mode)
    if not isinstance(call, dict) or call.get("name") != expected_name:
        raise ValueError("tool call does not match the requested retrieval mode")
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("tool call arguments are not valid JSON") from exc
    if not isinstance(arguments, dict) or set(arguments) != {"query"}:
        raise ValueError("retrieval tool accepts only the query argument")
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("retrieval query must be a non-empty string")
    return query.strip()


def build_retrieval_executor(
    retriever: Any,
    mode: str,
    *,
    session_id: str | None,
    top_k: int,
    document_ids: list[str] | None,
) -> Callable[[str], list[Document]]:
    """Bind security-sensitive retrieval arguments on the Python side."""
    if mode not in MODE_TO_TOOL:
        raise ValueError(f"unsupported retrieval mode: {mode}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    def execute(query: str) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("retrieval query must be a non-empty string")
        return retriever.retrieve(
            query.strip(),
            session_id=session_id,
            k=top_k,
            document_ids=document_ids,
        )

    return execute


__all__ = [
    "MODE_TO_TOOL",
    "build_retrieval_executor",
    "parse_retrieval_tool_call",
    "retrieval_tool_definition",
]
