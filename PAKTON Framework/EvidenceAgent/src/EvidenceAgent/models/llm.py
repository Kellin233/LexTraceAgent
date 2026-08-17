"""Minimal model factory; all model calls use the official OpenAI SDK."""

from __future__ import annotations

import os
from typing import Any

from EvidenceAgent.utils import config, logger
from .openai import get_openai_llm


def get_default_llm(node_name: str | None = None):
    """Return the configured OpenAI-compatible model for a node."""
    model_config = config.get(f"models.{node_name}") if node_name else None
    if node_name == "response_generator" and not model_config:
        raise ValueError("models.response_generator must be configured explicitly")
    model_config = model_config or config.get("models.default", {})
    return _create_llm_from_config(model_config, node_name or "default")


def _create_llm_from_config(model_config: dict[str, Any], config_name: str):
    api = str(model_config.get("API", "openai")).lower()
    if api != "openai":
        raise ValueError(f"Only the OpenAI API is supported; got {api!r} for {config_name}")
    model_id = model_config.get("model_id")
    if config_name == "response_generator" and not model_id:
        raise ValueError("models.response_generator.model_id must be configured explicitly")
    model_id = model_id or os.getenv("OPENAI_MODEL", "deepseek-v4-flash")
    if not model_id:
        raise ValueError(f"The {config_name} models config must include an 'model_id'.")
    args = dict(model_config.get("args") or {})
    return get_openai_llm(
        model_id,
        endpoint_url=model_config.get("endpoint_url"),
        api_key_env=model_config.get("api_key_env", "DEEPSEEK_API_KEY"),
        **args,
    )
