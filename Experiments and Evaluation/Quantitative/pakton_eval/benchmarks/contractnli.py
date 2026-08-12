"""ContractNLI evaluation against the refactored PAKTON API."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import zipfile
from typing import Any, Iterable

import requests
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ..client import PaktonClient, VARIANTS


DATASET_URL = "https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/main/contract_nli_long.zip?download=true"
LABELS = ("entailment", "contradiction", "neutral")
_RESULT_RE = re.compile(
    r"(?:final\s+classification|final\s+conclusion|final\s+answer|prediction|"
    r"conclusion|answer|verdict)\s*[:\-]\s*\**\s*"
    r"(entailment|contradiction|neutral)[ \t]*\**[ \t]*(?:[.!?,;)]?[ \t]*(?=\n|$))",
    re.IGNORECASE,
)
_LAST_LABEL_RE = re.compile(
    r"(?:\*\*)?\s*(entailment|contradiction|neutral)\s*(?:\*\*)?",
    re.IGNORECASE,
)


def load_rows(
    *,
    split: str = "test",
    dataset_zip: str | Path | None = None,
    cache_dir: str | Path = "data/cache",
) -> list[dict[str, Any]]:
    """Read the complete-contract ContractNLI (contractnli_b) export."""
    zip_path = Path(dataset_zip) if dataset_zip else Path(cache_dir) / "contract_nli_long.zip"
    if not zip_path.exists():
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(DATASET_URL, timeout=120)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
    with zipfile.ZipFile(zip_path) as archive:
        candidates = [
            name for name in archive.namelist() if name.endswith("contract_nli_long.jsonl")
        ]
        if not candidates:
            raise ValueError(
                "ContractNLI archive does not contain contract_nli_long.jsonl (contractnli_b)"
            )
        with archive.open(candidates[0]) as handle:
            source_rows = [json.loads(line) for line in handle if line.strip()]

    # Match the original Hugging Face contractnli_b builder: one full
    # contract row expands into one request per hypothesis/label pair.
    selected: list[dict[str, Any]] = []
    contract_index = 0
    for source_row in source_rows:
        if source_row.get("subset") != split:
            continue
        contract_index += 1
        hypotheses = source_row.get("hypothesises/labels")
        if not isinstance(hypotheses, list):
            raise ValueError(
                "ContractNLI data is not contractnli_b: missing hypothesises/labels"
            )
        for item in hypotheses:
            if not isinstance(item, dict):
                raise ValueError("ContractNLI hypothesis entry must be an object")
            selected.append(
                {
                    "premise": source_row.get("premise", ""),
                    "hypothesis": item.get("hypothesis", ""),
                    "label": item.get("label", ""),
                    "subset": source_row.get("subset"),
                    # The long export contains two distinct test records with
                    # identical premise text. Keep the source-record identity
                    # so they remain two contracts and two isolated Sessions.
                    "contract_id": contract_index,
                }
            )
    for index, row in enumerate(selected, 1):
        if not row.get("premise") or not row.get("hypothesis"):
            raise ValueError(f"ContractNLI row {index} is missing premise or hypothesis")
        if str(row.get("label", "")).lower() not in LABELS:
            raise ValueError(f"ContractNLI row {index} has an unknown label")
        row["index"] = index
    return selected


def _groups(rows: Iterable[dict[str, Any]]) -> OrderedDict[str, list[dict[str, Any]]]:
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        # contract_id is assigned by load_rows; the premise fallback keeps
        # compatibility with callers that construct rows manually.
        key = str(row.get("contract_id", row["premise"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def parse_label(response: str) -> str | None:
    """Parse only an explicit result field or an isolated final label line."""
    matches = list(_RESULT_RE.finditer(response or ""))
    if matches:
        return matches[-1].group(1).lower()
    lines = [line.strip() for line in (response or "").splitlines() if line.strip()]
    if lines:
        match = _LAST_LABEL_RE.fullmatch(lines[-1])
        if match:
            return match.group(1).lower()
    return None


def _metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful_tasks = sum(record.get("task_status") == "SUCCESS" for record in records)
    tool_records = [
        record.get("tool_calling")
        for record in records
        if isinstance(record.get("tool_calling"), dict)
    ]
    tool_enabled = sum(bool(status.get("enabled")) for status in tool_records)
    tool_used = sum(bool(status.get("used")) for status in tool_records)
    tool_fallbacks = sum(
        bool(status.get("enabled")) and not bool(status.get("used")) and bool(status.get("fallback_reason"))
        for status in tool_records
    )
    valid = [record for record in records if record.get("prediction") in LABELS]
    y_true = [record["expected"] for record in valid]
    y_pred = [record["prediction"] for record in valid]
    if not valid:
        return {
            "tasks": len(records),
            "valid_predictions": 0,
            "valid_prediction_rate": 0.0,
            "task_success_rate": 0.0,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "f1_weighted": None,
            "f1_per_class": {},
            "per_class_recall": {},
            "classification_report": {},
            "confusion_matrix_labels": list(LABELS),
            "confusion_matrix": [[0] * len(LABELS) for _ in LABELS],
            "tool_calling": {
                "records": len(tool_records),
                "enabled": tool_enabled,
                "used": tool_used,
                "fallbacks": tool_fallbacks,
                "use_rate": tool_used / tool_enabled if tool_enabled else 0.0,
            },
        }
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    weighted_f1 = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    return {
        "tasks": len(records),
        "valid_predictions": len(valid),
        "valid_prediction_rate": len(valid) / len(records) if records else 0.0,
        "task_success_rate": successful_tasks / len(records) if records else 0.0,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": weighted_f1,
        # Keep the original evaluator's names alongside the new runner names.
        "f1_weighted": weighted_f1,
        "f1_per_class": {label: report[label]["f1-score"] for label in LABELS},
        "per_class_recall": {label: report[label]["recall"] for label in LABELS},
        "classification_report": report,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "tool_calling": {
            "records": len(tool_records),
            "enabled": tool_enabled,
            "used": tool_used,
            "fallbacks": tool_fallbacks,
            "use_rate": tool_used / tool_enabled if tool_enabled else 0.0,
        },
    }


def run(
    client: PaktonClient,
    rows: list[dict[str, Any]],
    *,
    variant: str,
    top_k: int = 5,
    direct_max_chars: int = 100000,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported ContractNLI variant: {variant}")
    records: list[dict[str, Any]] = []
    instructions = (
        "Classify the hypothesis as exactly one of entailment, contradiction, or neutral. "
        "Use only the supplied contract context. End your response with a final line in "
        "the exact format 'Final classification: entailment' (or contradiction/neutral)."
    )
    for hypothesis_rows in _groups(rows).values():
        premise = str(hypothesis_rows[0]["premise"])
        contract_id = hypothesis_rows[0].get("contract_id", hypothesis_rows[0]["index"])
        session_id = client.create_session()
        upload = client.upload_text(
            session_id,
            premise,
            filename=f"contractnli-{contract_id}.txt",
            title="ContractNLI contract",
        )
        indexing_task_id = upload.get("task_id")
        indexing_status = None
        indexing_error = None
        if indexing_task_id:
            indexing_result = client.wait_for_task(str(indexing_task_id))
            indexing_status = str(indexing_result.get("task_status", "")).upper()
            if indexing_status != "SUCCESS":
                task_response = indexing_result.get("task_response") or {}
                indexing_error = (
                    task_response.get("message") if isinstance(task_response, dict) else None
                ) or (indexing_result.get("research_job") or {}).get("error") or indexing_status
        if indexing_status and indexing_status != "SUCCESS":
            # Every hypothesis for a failed indexing job is failed explicitly;
            # do not accidentally measure an API error as a model prediction.
            for row in hypothesis_rows:
                records.append(
                    {
                        "index": row["index"],
                        "expected": str(row["label"]).lower(),
                        "hypothesis": row["hypothesis"],
                        "session_id": session_id,
                        "document_id": upload.get("document_id"),
                        "variant": variant,
                        "retrieval_mode": None if variant == "direct" else variant,
                        "query_rewrite": variant != "direct",
                        "context_source": "full_document" if variant == "direct" else "retrieved_chunks",
                        "direct_context_variant": None,
                        "task_status": "INDEX_FAILURE",
                        "prediction": None,
                        "response": "",
                        "chunks": [],
                        "tool_calling": {
                            "enabled": False,
                            "used": False,
                            "fallback_reason": None,
                        },
                        "error": indexing_error or "document indexing failed",
                    }
                )
            continue
        for row in hypothesis_rows:
            classification_query = (
                "Classify the following contract hypothesis as exactly one of "
                "entailment, contradiction, or neutral: "
                f"{row['hypothesis']}"
            )
            record = {
                "index": row["index"],
                "expected": str(row["label"]).lower(),
                "hypothesis": row["hypothesis"],
                "request_query": classification_query,
                "session_id": session_id,
                "document_id": upload.get("document_id"),
                "variant": variant,
                "retrieval_mode": None if variant == "direct" else variant,
                "query_rewrite": variant != "direct",
                "context_source": "full_document" if variant == "direct" else "retrieved_chunks",
                "direct_context_variant": None,
            }
            try:
                result = client.research(
                    session_id,
                    classification_query,
                    variant=variant,
                    top_k=top_k,
                    instructions=instructions,
                    return_chunks=variant != "direct",
                    direct_max_chars=direct_max_chars,
                )
                record.update(
                    {
                        "task_id": result.task_id,
                        "job_id": result.job_id,
                        "task_status": result.status,
                        "response": result.response,
                        "chunks": result.chunks,
                        "tool_calling": result.tool_calling,
                        "prediction": parse_label(result.response),
                        "elapsed_ms": result.elapsed_ms,
                        "error": result.error,
                    }
                )
                context_meta = result.context_metadata
                if context_meta:
                    record.update(context_meta)
                    documents_meta = context_meta.get("documents") or []
                    if documents_meta:
                        # Keep direct truncation fields at record level so
                        # aggregators do not need to understand nested API data.
                        record["source_document_chars"] = sum(
                            int(item.get("source_document_chars", 0)) for item in documents_meta
                        )
                        record["context_chars"] = sum(
                            int(item.get("context_chars", 0)) for item in documents_meta
                        )
                        record["context_truncated"] = any(
                            bool(item.get("context_truncated")) for item in documents_meta
                        )
                        record["context_overflow"] = any(
                            bool(item.get("context_overflow")) for item in documents_meta
                        )
                        record["direct_context_variant"] = (
                            "direct_truncated_document"
                            if record["context_truncated"]
                            else "direct_full_document"
                        )
                elif result.chunks:
                    record["context_chars"] = sum(len(str(chunk.get("page_content", ""))) for chunk in result.chunks)
            except Exception as exc:
                record.update(
                    {
                        "task_status": "ERROR",
                        "prediction": None,
                        "response": "",
                        "chunks": [],
                        "error": str(exc),
                    }
                )
            records.append(record)
    records.sort(key=lambda record: record["index"])
    return {
        "benchmark": "contractnli",
        "dataset": {
            "source": DATASET_URL,
            "config": "contractnli_b",
            "split": "test",
            "contracts": len(_groups(rows)),
            "rows": len(rows),
        },
        "retrieval": {
            "variant": variant,
            "mode": None if variant == "direct" else variant,
            "top_k": top_k,
            "direct_max_chars": direct_max_chars if variant == "direct" else None,
        },
        "model_source": "server_config",
        "model_roles": {
            "query_rewrite": "deepseek-v4-flash" if variant != "direct" else None,
            "response": "deepseek-v4-pro",
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
        "summary": _metrics(records),
        "records": records,
        "errors": [record for record in records if record.get("error")],
    }


__all__ = ["LABELS", "load_rows", "parse_label", "run"]
