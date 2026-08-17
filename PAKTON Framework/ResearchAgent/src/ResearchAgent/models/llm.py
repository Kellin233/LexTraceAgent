from __future__ import annotations

import os
from typing import Any

from ResearchAgent.utils import config
from EvidenceAgent.models.openai import get_openai_llm


_NODE_ALIASES = {
    "first_question": "question_generator",
    "follow_up_question": "question_generator",
    "final_question": "question_generator",
    "answer_refiner": "report_generator",
}


def get_default_llm(node_name: str | None = None):
    config_name = _NODE_ALIASES.get(node_name or "default", node_name or "default")
    model_config = config.get(f"models.{config_name}") or config.get("models.default", {})
    if config_name == "write_conclusion" and not config.get("models.write_conclusion"):
        raise ValueError("models.write_conclusion must be configured explicitly")
    api = str(model_config.get("API", "openai")).lower()
    if api != "openai":
        raise ValueError(f"Only the OpenAI API is supported; got {api!r} for {config_name}")
    args: dict[str, Any] = dict(model_config.get("args") or {})
    model_id = model_config.get("model_id")
    if config_name == "write_conclusion" and not model_id:
        raise ValueError("models.write_conclusion.model_id must be configured explicitly")
    model_id = model_id or os.getenv("OPENAI_MODEL", "deepseek-v4-flash")
    return get_openai_llm(
        model_id,
        endpoint_url=model_config.get("endpoint_url"),
        api_key_env=model_config.get("api_key_env", "DEEPSEEK_API_KEY"),
        **args,
    )


def get_llm(config: dict | None = None):
    del config
    return get_default_llm()
