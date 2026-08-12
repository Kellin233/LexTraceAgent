"""Response generation using plain dictionaries and strings."""

from __future__ import annotations

from typing import Any

from Researcher.models import get_default_llm
from Researcher.types import RetrievalState
from Researcher.utils import RAG_HUMAN_PROMPT, RAG_SYSTEM_PROMPT, format_documents, logger


def generate_response(state: RetrievalState) -> dict[str, Any]:
    query = state.get("query", "")
    documents = state.get("responseContext", []) or []
    context_text = format_documents(documents)
    user_prompt = RAG_HUMAN_PROMPT.format(
        context=context_text,
        query=query or "Please provide information based on the retrieved data.",
    )
    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    response = get_default_llm("response_generator").complete(messages)
    logger.info("Generated response: %s", response)
    return {"response": response}
