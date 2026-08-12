"""Interrogator model factory backed by the official OpenAI SDK."""

from Researcher.models.openai import OpenAIModel, get_openai_llm

__all__ = ["OpenAIModel", "get_openai_llm"]

