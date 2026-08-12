from __future__ import annotations

from Researcher.models import get_default_llm as _get_default_llm


def get_default_llm(node_name: str | None = None):
    return _get_default_llm(node_name)


def get_llm(config: dict | None = None):
    return _get_default_llm()

