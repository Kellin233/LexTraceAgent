"""Official OpenAI SDK adapter used by the PAKTON agents."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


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

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str | dict[str, Any] | None = "auto",
        *,
        parallel_tool_calls: bool = False,
    ) -> dict[str, Any]:
        """Request one structured tool-planning response.

        The regular ``complete`` contract intentionally remains string-only.
        This separate method normalizes OpenAI SDK response objects into plain
        dictionaries so callers never need to depend on SDK model classes.
        ``function.arguments`` is decoded here and must be a JSON object.
        """
        if not tools:
            raise ValueError("at least one tool definition is required")
        if tool_choice is not None and not isinstance(tool_choice, (str, dict)):
            raise TypeError("tool_choice must be a string, mapping, or None")

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.temperature,
            "tools": tools,
            "parallel_tool_calls": parallel_tool_calls,
        }
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        response = self.client.chat.completions.create(**kwargs)
        choices = _field(response, "choices", []) or []
        if not choices:
            raise ValueError("tool-calling response contains no choices")
        message = _field(choices[0], "message")
        if message is None:
            raise ValueError("tool-calling response contains no message")

        normalized_calls: list[dict[str, Any]] = []
        for call in _field(message, "tool_calls", []) or []:
            function = _field(call, "function")
            if function is None:
                raise ValueError("tool call is missing its function payload")
            name = _field(function, "name")
            raw_arguments = _field(function, "arguments")
            if not name or raw_arguments is None:
                raise ValueError("tool call is missing function name or arguments")
            if isinstance(raw_arguments, str):
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("tool call arguments are not valid JSON") from exc
            else:
                arguments = raw_arguments
            if not isinstance(arguments, dict):
                raise ValueError("tool call arguments must be a JSON object")
            normalized_calls.append(
                {
                    "id": str(_field(call, "id", "") or ""),
                    "type": str(_field(call, "type", "function") or "function"),
                    "name": str(name),
                    "arguments": arguments,
                }
            )

        finish_reason = _field(choices[0], "finish_reason")
        return {
            "content": str(_field(message, "content") or ""),
            "tool_calls": normalized_calls,
            "finish_reason": finish_reason,
        }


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
        reasoning_effort=kwargs.get("reasoning_effort") or kwargs.get("effort"),
    )
