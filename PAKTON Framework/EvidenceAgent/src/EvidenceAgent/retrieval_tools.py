"""Retrieval tool definitions, validation, execution and multi-call fusion."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable, Iterable

from EvidenceAgent.types import Document


MODE_TO_TOOL = {
    "vector": "retrieve_vector",
    "bm25": "retrieve_bm25",
    "hybrid": "retrieve_hybrid",
}
MAX_TOOL_CALLS = 3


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


def retrieval_tool_definitions(mode: str, tool_selection: str = "server") -> list[dict[str, Any]]:
    """Expose one server-selected tool or all three model-selectable tools."""
    if mode not in MODE_TO_TOOL:
        raise ValueError(f"unsupported retrieval mode: {mode}")
    if tool_selection == "server":
        modes = [mode]
    elif tool_selection == "model":
        modes = list(MODE_TO_TOOL)
    else:
        raise ValueError("tool_selection must be one of: server, model")
    return [retrieval_tool_definition(item) for item in modes]


def validate_retrieval_tool_call(
    result: dict[str, Any],
    *,
    allowed_tools: Iterable[str],
) -> tuple[str, str, str]:
    """Validate exactly one model call and return id, tool name and query."""
    calls = result.get("tool_calls") if isinstance(result, dict) else None
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("exactly one retrieval tool call is required per model turn")
    call = calls[0]
    if not isinstance(call, dict):
        raise ValueError("retrieval tool call must be an object")
    name = str(call.get("name") or "")
    if name not in set(allowed_tools):
        raise ValueError("tool call is not in the server-exposed tool set")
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
    normalized = " ".join(query.split())
    return str(call.get("id") or f"call-{name}"), name, normalized


def parse_retrieval_tool_calls(
    result: dict[str, Any],
    mode: str,
    *,
    max_calls: int | None = None,
) -> list[str]:
    """Validate and normalize the configured number of calls.

    Compatibility parser for a single model response.  Agent execution itself
    validates one call per model turn and may run up to MAX_TOOL_CALLS turns.
    """
    allowed_calls = MAX_TOOL_CALLS if max_calls is None else int(max_calls)
    if not 1 <= allowed_calls <= MAX_TOOL_CALLS:
        raise ValueError(f"max_calls must be between 1 and {MAX_TOOL_CALLS}")
    calls = result.get("tool_calls") if isinstance(result, dict) else None
    if not isinstance(calls, list) or not 1 <= len(calls) <= allowed_calls:
        raise ValueError(f"between 1 and {allowed_calls} retrieval tool calls are required")
    expected_name = MODE_TO_TOOL.get(mode)
    queries: list[str] = []
    seen: set[str] = set()
    for call in calls:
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
        normalized = " ".join(query.split())
        if normalized.casefold() not in seen:
            seen.add(normalized.casefold())
            queries.append(normalized)
    if not queries:
        raise ValueError("retrieval tool calls contain no distinct queries")
    return queries


def parse_retrieval_tool_call(result: dict[str, Any], mode: str) -> str:
    """Backward-compatible single-call parser."""
    queries = parse_retrieval_tool_calls(result, mode)
    if len(queries) != 1:
        raise ValueError("exactly one retrieval tool call is required")
    return queries[0]


def fuse_retrieval_results(
    calls: Iterable[dict[str, Any]],
    *,
    rrf_constant: int = 60,
) -> list[Document]:
    """Fuse ranked call results by chunk identity with deterministic RRF."""
    if rrf_constant <= 0:
        raise ValueError("rrf_constant must be positive")
    merged: dict[str, Document] = {}
    scores: defaultdict[str, float] = defaultdict(float)
    matched_queries: defaultdict[str, set[str]] = defaultdict(set)
    first_seen: dict[str, int] = {}
    sequence = 0
    for call_index, call in enumerate(calls):
        query = " ".join(str(call.get("query") or "").split()).casefold()
        for rank, document in enumerate(call.get("documents") or [], 1):
            metadata = dict(document.metadata or {})
            identity = str(
                metadata.get("chunk_id")
                or metadata.get("document_id")
                or f"anonymous:{call_index}:{rank}"
            )
            if identity not in merged:
                merged[identity] = Document(document.page_content, metadata)
                first_seen[identity] = sequence
                sequence += 1
            else:
                # Preserve the first text and identity while retaining scores
                # contributed by later vector/BM25/hybrid calls.
                merged[identity].metadata.update(metadata)
            scores[identity] += 1.0 / (rrf_constant + rank)
            if query:
                matched_queries[identity].add(query)
    rows = list(merged.items())
    for identity, document in rows:
        document.metadata["multi_query_rrf_score"] = scores[identity]
        document.metadata["matched_query_count"] = len(matched_queries[identity])
    rows.sort(key=lambda item: (-scores[item[0]], first_seen[item[0]], item[0]))
    return [document for _, document in rows]


def build_retrieval_executor(
    retriever: Any,
    mode: str,
    *,
    session_id: str | None,
    top_k: int | None = None,
    candidate_k: int | None = None,
    vector_candidate_k: int | None = None,
    bm25_candidate_k: int | None = None,
    rrf_top_k: int | None = None,
    rrf_constant: int | None = None,
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    document_ids: list[str] | None,
    telemetry: bool = False,
) -> Callable[[str], list[Document]]:
    """Bind security-sensitive retrieval arguments on the Python side."""
    if mode not in MODE_TO_TOOL:
        raise ValueError(f"unsupported retrieval mode: {mode}")
    candidate_k = candidate_k if candidate_k is not None else top_k
    if candidate_k is None or candidate_k <= 0:
        raise ValueError("candidate_k must be positive")

    def execute(query: str) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("retrieval query must be a non-empty string")
        options = {
            "session_id": session_id,
            "candidate_k": candidate_k,
            "document_ids": document_ids,
        }
        options.update(
            {
                key: value
                for key, value in {
                    "vector_candidate_k": vector_candidate_k,
                    "bm25_candidate_k": bm25_candidate_k,
                    "rrf_top_k": rrf_top_k,
                    "rrf_constant": rrf_constant,
                    "vector_weight": vector_weight,
                    "bm25_weight": bm25_weight,
                }.items()
                if value is not None
            }
        )
        documents = retriever.retrieve(query.strip(), **options)
        if not telemetry:
            return documents
        details = None
        getter = getattr(getattr(retriever, "database", retriever), "get_last_retrieval_telemetry", None)
        if callable(getter):
            details = getter()
        details = dict(details or {})
        details.setdefault("result_count", len(documents))
        details.setdefault(
            "ranked_chunks",
            [
                {
                    "chunk_id": (document.metadata or {}).get("chunk_id"),
                    "rank": rank,
                }
                for rank, document in enumerate(documents, 1)
            ],
        )
        return documents, details

    return execute


__all__ = [
    "MODE_TO_TOOL",
    "MAX_TOOL_CALLS",
    "build_retrieval_executor",
    "fuse_retrieval_results",
    "parse_retrieval_tool_call",
    "parse_retrieval_tool_calls",
    "retrieval_tool_definition",
    "retrieval_tool_definitions",
    "validate_retrieval_tool_call",
]
