"""Query planning for the Researcher retrieval pipeline."""

from __future__ import annotations

import json

from Researcher.models import get_default_llm
from Researcher.retrieval_tools import (
    parse_retrieval_tool_call,
    retrieval_tool_definition,
)
from Researcher.types import RetrievalState
from Researcher.utils import SEARCH_QUERY_PROMPT, logger


def _tool_calling_enabled(state: RetrievalState) -> bool:
    request_config = state.get("config") or {}
    if "tool_calling_enabled" in request_config:
        return bool(request_config["tool_calling_enabled"])
    configured = request_config.get("tool_calling")
    if isinstance(configured, dict) and "enabled" in configured:
        return bool(configured["enabled"])
    return bool(state.get("tool_calling_enabled", False))


def _extract_with_tool_calling(state: RetrievalState, mode: str) -> RetrievalState:
    query = (state.get("query") or "").strip()
    if not query:
        raise ValueError("No query provided in the state. A search query is required.")
    prompt = (
        f"{SEARCH_QUERY_PROMPT.format(query=query, instructions=state.get('instructions', ''))}\n\n"
        "The server has already selected the retrieval mode. Call the provided retrieval tool "
        "exactly once with only a concise refined query. Do not provide session IDs, document "
        "IDs, scope, top_k, or a different retrieval mode."
    )
    result = get_default_llm("query_extractor").complete_with_tools(
        [{"role": "user", "content": prompt}],
        [retrieval_tool_definition(mode)],
        tool_choice="auto",
        parallel_tool_calls=False,
    )
    refined = parse_retrieval_tool_call(result, mode)
    state["query"] = refined
    state["messages"] = [
        {
            "role": "assistant",
            "content": str(result.get("content", "") or ""),
            "tool_calls": [
                {
                    **call,
                    "args": call.get("arguments", {}),
                }
                for call in result.get("tool_calls", [])
            ],
        }
    ]
    state["tool_calling_used"] = True
    state["tool_calling_fallback_reason"] = None
    return state


def _extract_with_json(state: RetrievalState) -> RetrievalState:
    query = (state.get("query") or "").strip()
    if not query:
        raise ValueError("No query provided in the state. A search query is required.")
    prompt = SEARCH_QUERY_PROMPT.format(query=query, instructions=state.get("instructions", ""))
    raw = get_default_llm("query_extractor").complete(
        [{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    refined = str(json.loads(raw).get("search_query", "")).strip()
    if refined:
        state["query"] = refined
    state["messages"] = [{"role": "assistant", "content": state["query"]}]
    state["tool_calling_used"] = False
    state["tool_calling_fallback_reason"] = None
    return state


def extract_query(
    state: RetrievalState,
    tools=None,
    *,
    mode: str | None = None,
    use_tool_calling: bool | None = None,
) -> RetrievalState:
    """Refine a query, with deterministic fallback to the original query."""
    del tools  # retained for compatibility with the former graph node
    query = (state.get("query") or "").strip()
    if not query:
        raise ValueError("No query provided in the state. A search query is required.")
    enabled = _tool_calling_enabled(state) if use_tool_calling is None else use_tool_calling
    try:
        if enabled:
            if mode not in {"vector", "bm25", "hybrid"}:
                raise ValueError("a valid retrieval mode is required for Tool Calling")
            return _extract_with_tool_calling(state, mode)
        return _extract_with_json(state)
    except Exception as exc:
        logger.warning("Query refinement failed; using original query: %s", exc)
        state["query"] = query
        state["messages"] = [{"role": "assistant", "content": query}]
        state["tool_calling_used"] = False
        # A JSON query-rewrite failure is not a Tool Calling fallback when
        # Tool Calling was disabled; keep the external status unambiguous.
        state["tool_calling_fallback_reason"] = str(exc) if enabled else None
        return state
