"""Small, optional query refinement step."""

from __future__ import annotations

import json

from Researcher.models import get_default_llm
from Researcher.types import RetrievalState
from Researcher.utils import SEARCH_QUERY_PROMPT, logger


def extract_query(state: RetrievalState, tools=None) -> RetrievalState:
    query = (state.get("query") or "").strip()
    if not query:
        raise ValueError("No query provided in the state. A search query is required.")
    # ponytail: one refinement call, fallback to the original query when a model
    # does not support JSON output or returns malformed content.
    try:
        prompt = SEARCH_QUERY_PROMPT.format(query=query, instructions=state.get("instructions", ""))
        raw = get_default_llm("query_extractor").complete(
            [{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        refined = str(json.loads(raw).get("search_query", "")).strip()
        if refined:
            state["query"] = refined
    except Exception as exc:
        logger.warning("Query refinement failed; using original query: %s", exc)
    state["messages"] = [{"role": "assistant", "content": state["query"]}]
    return state
