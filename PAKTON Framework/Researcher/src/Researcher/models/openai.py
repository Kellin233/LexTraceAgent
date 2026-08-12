"""Official OpenAI SDK adapter used by the PAKTON agents."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass(slots=True)
class OpenAIModel:
    client: Any
    model_id: str
    temperature: float = 0.0
    max_tokens: int | None = None
    reasoning_effort: str | None = None

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, str] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if response_format is not None:
            kwargs["response_format"] = response_format
        response = self.client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "").strip()

def get_openai_llm(
    model_id: str,
    endpoint_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    **kwargs: Any,
) -> OpenAIModel:
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} environment variable is not set.")
    base_url = endpoint_url or os.getenv("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    return OpenAIModel(
        client=client,
        model_id=model_id,
        temperature=float(kwargs.get("temperature", 0.0)),
        max_tokens=kwargs.get("max_tokens"),
        reasoning_effort=kwargs.get("reasoning_effort"),
    )
