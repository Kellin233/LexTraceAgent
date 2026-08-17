"""Response generation using plain dictionaries and strings."""

from __future__ import annotations

from typing import Any

from EvidenceAgent.models import get_default_llm
from EvidenceAgent.types import RetrievalState
from EvidenceAgent.utils import (
    CONTRACTNLI_HUMAN_PROMPT,
    CONTRACTNLI_SYSTEM_PROMPT,
    RAG_HUMAN_PROMPT,
    RAG_SYSTEM_PROMPT,
    format_documents,
    logger,
)

RESPONSE_MODES = {"legal_rag", "contractnli_classification"}


def generate_response(state: RetrievalState) -> dict[str, Any]:
    query = state.get("query", "")
    documents = state.get("responseContext", []) or []
    context_text = format_documents(documents)
    response_mode = state.get("response_mode") or (state.get("config") or {}).get("response_mode") or "legal_rag"
    if response_mode not in RESPONSE_MODES:
        raise ValueError("response_mode must be one of: legal_rag, contractnli_classification")
    instructions = str(state.get("instructions") or "").strip()
    if response_mode == "contractnli_classification":
        user_prompt = CONTRACTNLI_HUMAN_PROMPT.format(
            context=context_text,
            query=query or "Classify the hypothesis from the supplied contract context.",
            instructions=instructions or "Follow the ContractNLI classification output format exactly.",
        )
        messages = [
            {"role": "system", "content": CONTRACTNLI_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    else:
        user_prompt = RAG_HUMAN_PROMPT.format(
            context=context_text,
            query=query or "Please provide information based on the retrieved data.",
        )
        if instructions:
            user_prompt += (
                "\n\n### Task-specific instructions (authoritative for this request; "
                "follow them before generic response-format guidance)\n" + instructions
            )
        messages = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    response = get_default_llm("response_generator").complete(messages)
    logger.info("Generated response: %s", response)
    return {"response": response}
