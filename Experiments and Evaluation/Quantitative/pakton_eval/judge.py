"""Official PAKTON-compatible G-EVAL judging for ContractNLI results.

The criteria strings are copied verbatim from the official PAKTON notebook.
This module is evaluation-only: importing the normal benchmark runners does
not import DeepEval until a Judge run is requested.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any


OFFICIAL_GEVAL_CRITERIA: tuple[tuple[str, str], ...] = (
    (
        "Explainability and Reasoning",
        "Evaluate whether the report clearly and transparently explains not only the final conclusion, but also the reasoning process and supporting evidence in a step-by-step, understandable manner. "
        "The explanation should guide the reader through the logic in a way that supports comprehension, allowing the reader to see how and why each inference was made. "
        "Assess whether the structure of the reasoning helps build an intuitive understanding of the issue, making the conclusion feel not only justified but inevitable. "
        "The report should avoid unexplained jumps in logic and instead provide a smooth progression that educates the reader along the way, enhancing trust and clarity.",
    ),
    (
        "Justification with Evidence",
        "Determine whether the statements and claims made in the report are explicitly justified with relevant, specific, and clearly cited evidence from the source document(s). "
        "This includes direct quotations, clause references, or document identifiers that can be independently verified. "
        "The justification should be traceable, meaning a reader should be able to locate the original source material and see how it supports the statement. "
        "Also consider whether the report references multiple relevant sources where appropriate, to build a more complete and contextually grounded justification rather than relying on a single source. ",
    ),
    (
        "Contextual and Legal Understanding",
        "Evaluate whether the report demonstrates a deep and accurate understanding of the document itself, the legal terminology it uses, and the broader context in which it is situated. "
        "Assess the correctness of interpretations of clauses, definitions, and legal constructs, including any implicit legal norms or common contractual language. "
        "Additionally, evaluate whether the user's query is correctly understood and interpreted in its full scope — including its legal, contextual, and practical dimensions. "
        "This includes identifying the legal issue(s) being raised, any implied assumptions or concerns, and the broader objectives behind the question.",
    ),
    (
        "Handling Ambiguity",
        "Determine if the report identifies and handles ambiguities in the source material appropriately, such as by discussing multiple interpretations or providing reasoning for one over another.",
    ),
    (
        "Acknowledgment of Knowledge Gaps",
        "Evaluate whether the report explicitly acknowledges when there is insufficient information in the source material to draw a conclusion, and avoids speculation.",
    ),
    (
        "Conciseness and Precision",
        "Assess whether the report communicates clearly and efficiently, avoiding unnecessary repetition or verbosity while still conveying key points thoroughly.",
    ),
    (
        "Coherence and Organization",
        "Check if the report is logically structured, easy to follow, and transitions smoothly between sections or ideas.",
    ),
    (
        "Relevance and Focus",
        "Determine whether the report stays on topic and maintains a clear focus on answering the user's query without introducing off-topic content.",
    ),
    (
        "Completeness",
        "Evaluate if the report covers all important aspects of the query and does not omit any key points that may affect the conclusion or understanding. "
        "The report should demonstrate a broad and holistic view of the problem, approaching the solution from multiple relevant angles or perspectives. "
        "It should avoid overly narrow reasoning and instead include a contextually complete analysis.",
    ),
)


def _context_text(record: dict[str, Any]) -> str:
    chunks = record.get("chunks") or []
    if isinstance(chunks, list):
        parts = [str(chunk.get("page_content", "")) for chunk in chunks if isinstance(chunk, dict)]
    else:
        parts = []
    context = "\n".join(part for part in parts if part)
    if not context:
        context = str(record.get("responseContext") or record.get("context") or "")
    return context


def _judge_input(record: dict[str, Any]) -> str:
    query = record.get("hypothesis") or record.get("query") or record.get("request_query") or ""
    return f"{query}\n{_context_text(record)}"


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
    else:
        text = json.dumps(value, ensure_ascii=False)
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _model_value(schema: Any, data: dict[str, Any]) -> Any:
    if schema is None:
        return data
    if hasattr(schema, "model_validate"):
        return schema.model_validate(data)
    return schema.parse_obj(data)


class OpenAICompatibleDeepEvalModel:
    """Small DeepEvalBaseLLM adapter around the official OpenAI SDK."""

    def __new__(cls, *args: Any, **kwargs: Any):
        try:
            from deepeval.models import DeepEvalBaseLLM
        except ImportError as exc:  # pragma: no cover - exercised by CLI only
            raise RuntimeError(
                "LLM-Judge requires the evaluation dependency; install "
                "Experiments and Evaluation/Quantitative/requirements-judge.txt"
            ) from exc

        class _Model(DeepEvalBaseLLM):
            def __init__(self, model_id: str, temperature: float, api_key: str | None, base_url: str | None):
                self._model_id = model_id
                self._temperature = temperature
                self._api_key = api_key
                self._base_url = base_url
                super().__init__(model_name=model_id)

            def load_model(self):
                from openai import OpenAI

                if not self._api_key:
                    raise ValueError("OPENAI_API_KEY environment variable is not set")
                kwargs: dict[str, Any] = {"api_key": self._api_key}
                if self._base_url:
                    kwargs["base_url"] = self._base_url
                return OpenAI(**kwargs)

            def generate(self, prompt: str, schema: Any = None, **_: Any) -> Any:
                kwargs = {
                    "model": self._model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self._temperature,
                    "response_format": {"type": "json_object"},
                }
                try:
                    response = self.model.chat.completions.create(**kwargs)
                except Exception as exc:
                    # Some OpenAI-compatible gateways do not implement JSON
                    # mode. DeepEval still validates the returned JSON below.
                    if "response_format" not in str(exc).lower() and "json" not in str(exc).lower():
                        raise
                    kwargs.pop("response_format")
                    response = self.model.chat.completions.create(**kwargs)
                data = json.loads(_json_text(response.choices[0].message.content or "{}"))
                return _model_value(schema, data)

            async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
                return await asyncio.to_thread(self.generate, prompt, schema, **kwargs)

            def get_model_name(self) -> str:
                return self._model_id

        return _Model(*args, **kwargs)


def _build_metrics(model: Any) -> dict[str, Any]:
    try:
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCaseParams
    except ImportError as exc:  # pragma: no cover - exercised by CLI only
        raise RuntimeError(
            "LLM-Judge requires DeepEval; install requirements-judge.txt"
        ) from exc
    return {
        name: GEval(
            name=name,
            criteria=criteria,
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            model=model,
        )
        for name, criteria in OFFICIAL_GEVAL_CRITERIA
    }


def _judge_record(record: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    from deepeval.test_case import LLMTestCase

    case = LLMTestCase(
        input=_judge_input(record),
        actual_output=str(record.get("response") or ""),
        name=f"ContractNLI-{record.get('index', '')}",
    )
    criteria: dict[str, dict[str, Any]] = {}
    for name, metric in metrics.items():
        metric.measure(case)
        criteria[name] = {
            "score": float(metric.score),
            "reason": str(metric.reason),
        }
    return {
        "status": "success",
        "input": _judge_input(record),
        "output": str(record.get("response") or ""),
        "criteria": criteria,
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, _ in OFFICIAL_GEVAL_CRITERIA:
        scores = [
            float((record.get("judge") or {}).get("criteria", {}).get(name, {}).get("score"))
            for record in records
            if (record.get("judge") or {}).get("status") == "success"
            and (record.get("judge") or {}).get("criteria", {}).get(name, {}).get("score") is not None
        ]
        result[name] = {
            "score": mean(scores) if scores else None,
            "evaluated": len(scores),
        }
    return result


def judge_result(
    result: dict[str, Any],
    *,
    output_path: str | Path | None = None,
    model_id: str = "deepseek-v4-pro",
    temperature: float = 0.0,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Judge an existing ContractNLI result, saving after every record."""
    if result.get("benchmark") != "contractnli":
        raise ValueError("LLM-Judge currently supports ContractNLI only")
    records = result.get("records")
    if not isinstance(records, list):
        raise ValueError("result does not contain a records list")
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model = OpenAICompatibleDeepEvalModel(
        model_id=model_id,
        temperature=temperature,
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url or os.getenv("OPENAI_BASE_URL"),
    )
    metrics = _build_metrics(model)
    for record in records:
        if (record.get("judge") or {}).get("status") == "success":
            continue
        try:
            record["judge"] = {
                "model_id": model_id,
                "temperature": temperature,
                **_judge_record(record, metrics),
            }
        except Exception as exc:
            record["judge"] = {
                "model_id": model_id,
                "temperature": temperature,
                "status": "failed",
                "error": str(exc),
            }
        if output_path:
            Path(output_path).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    succeeded = sum((record.get("judge") or {}).get("status") == "success" for record in records)
    failed = sum((record.get("judge") or {}).get("status") == "failed" for record in records)
    result["judge"] = {
        "enabled": True,
        "model_id": model_id,
        "temperature": temperature,
        "evaluated": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "criteria": _aggregate(records),
    }
    if output_path:
        Path(output_path).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


__all__ = ["OFFICIAL_GEVAL_CRITERIA", "judge_result"]
