"""ContractNLI evaluation against the refactored PAKTON API."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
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
MATRIX_SAMPLE_SEED = "contractnli-matrix-15-v1"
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
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.IGNORECASE)
_STOP_WORDS = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "by",
    "with", "from", "that", "this", "any", "all", "some", "shall", "may",
    "party", "receiving", "disclosing", "confidential", "information", "agreement",
}
_LOGIC_PHRASES = (
    "only", "all", "some", "may", "shall", "not", "expressly", "unless",
    "except", "upon request", "subject to", "prior written consent",
)


def load_rows(
    *,
    split: str = "test",
    dataset_zip: str | Path | None = None,
    cache_dir: str | Path = "data/cache",
    task_index: str | Path | None = None,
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
    if task_index is not None:
        index_path = Path(task_index)
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        dataset = payload.get("dataset") or {}
        if dataset.get("config") not in (None, "contractnli_b"):
            raise ValueError(f"task index config is not contractnli_b: {dataset.get('config')}")
        if dataset.get("split") not in (None, split):
            raise ValueError(f"task index split is not {split}: {dataset.get('split')}")
        tasks = payload.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("task index must contain a non-empty tasks list")
        by_index = {int(row["index"]): row for row in selected}
        indexed: list[dict[str, Any]] = []
        seen: set[int] = set()
        for item in tasks:
            if not isinstance(item, dict) or "index" not in item:
                raise ValueError("each task index entry must contain index")
            row_index = int(item["index"])
            if row_index in seen or row_index not in by_index:
                raise ValueError(f"invalid or duplicate ContractNLI task index: {row_index}")
            row = by_index[row_index]
            if str(item.get("label", "")).lower() != str(row["label"]).lower():
                raise ValueError(f"task index label mismatch at row {row_index}")
            if item.get("hypothesis") is not None and item["hypothesis"] != row["hypothesis"]:
                raise ValueError(f"task index hypothesis mismatch at row {row_index}")
            expected_hash = item.get("premise_sha256")
            if expected_hash:
                actual_hash = hashlib.sha256(str(row["premise"]).encode("utf-8")).hexdigest()
                if expected_hash != actual_hash:
                    raise ValueError(f"task index premise mismatch at row {row_index}")
            if item.get("contract_id") is not None and int(item["contract_id"]) != int(row["contract_id"]):
                raise ValueError(f"task index contract mismatch at row {row_index}")
            indexed.append(row)
            seen.add(row_index)
        selected = indexed
    return selected


def select_matrix_rows(rows: list[dict[str, Any]], *, per_label: int = 5) -> list[dict[str, Any]]:
    """Select a stable, label-balanced sample spread across contracts."""
    if per_label <= 0:
        raise ValueError("per_label must be positive")
    import random

    selected: list[dict[str, Any]] = []
    for label in LABELS:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if str(row.get("label", "")).lower() == label:
                groups.setdefault(str(row.get("contract_id", row.get("premise", ""))), []).append(row)
        keys = list(groups)
        random.Random(f"{MATRIX_SAMPLE_SEED}:{label}").shuffle(keys)
        for key in keys:
            groups[key].sort(key=lambda row: int(row.get("index", 0)))
        chosen: list[dict[str, Any]] = []
        # First pass gives each selected contract at most one hypothesis.
        for key in keys:
            if len(chosen) >= per_label:
                break
            chosen.append(groups[key][0])
        # Contract scarcity fallback: fill remaining slots deterministically.
        if len(chosen) < per_label:
            remaining = [row for key in keys for row in groups[key][1:]]
            remaining.sort(key=lambda row: int(row.get("index", 0)))
            chosen.extend(remaining[: per_label - len(chosen)])
        if len(chosen) != per_label:
            raise ValueError(f"not enough ContractNLI rows for label {label}")
        selected.extend(chosen)
    return sorted(selected, key=lambda row: int(row.get("index", 0)))


def build_task_manifest(rows: list[dict[str, Any]], *, per_label: int = 5) -> dict[str, Any]:
    selected = select_matrix_rows(rows, per_label=per_label)
    tasks = [
        {
            "index": int(row["index"]),
            "contract_id": int(row["contract_id"]),
            "label": str(row["label"]).lower(),
            "hypothesis": row["hypothesis"],
            "premise_sha256": hashlib.sha256(str(row["premise"]).encode("utf-8")).hexdigest(),
        }
        for row in selected
    ]
    return {
        "schema_version": 1,
        "seed": MATRIX_SAMPLE_SEED,
        "dataset": {"config": "contractnli_b", "split": "test", "rows": len(tasks)},
        "tasks": tasks,
    }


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


def _evidence_diagnostics(hypothesis: str, result) -> dict[str, Any]:
    """Compute deterministic coverage signals without inferring a label."""
    chunks = list(getattr(result, "chunks", []) or [])
    context = " ".join(str(item.get("page_content", "")) for item in chunks).casefold()
    context_words = set(_WORD_RE.findall(context))
    hypothesis_words = {
        word for word in _WORD_RE.findall(hypothesis.casefold())
        if len(word) > 2 and word not in _STOP_WORDS
    }
    covered_words = {word for word in hypothesis_words if word in context_words}
    logic_terms = [term for term in _LOGIC_PHRASES if term in hypothesis.casefold()]
    covered_logic_terms = [term for term in logic_terms if term in context]
    query_hits = []
    telemetry_queries = list(
        (getattr(result, "evidence_telemetry", {}) or {}).get("queries") or []
    )
    for index, query in enumerate(list(getattr(result, "queries", []) or [])):
        telemetry = telemetry_queries[index] if index < len(telemetry_queries) else {}
        if isinstance(telemetry, dict) and "result_count" in telemetry:
            query_hits.append(int(telemetry.get("result_count") or 0) > 0)
            continue
        query_words = {
            word for word in _WORD_RE.findall(str(query).casefold())
            if len(word) > 2 and word not in _STOP_WORDS
        }
        query_hits.append(bool(query_words & context_words))
    return {
        "content_word_coverage": len(covered_words) / len(hypothesis_words) if hypothesis_words else 0.0,
        "logic_word_coverage": len(covered_logic_terms) / len(logic_terms) if logic_terms else 1.0,
        "hypothesis_content_words": sorted(hypothesis_words),
        "covered_content_words": sorted(covered_words),
        "logic_terms": logic_terms,
        "covered_logic_terms": covered_logic_terms,
        "key_predicate_hit": bool(covered_words),
        "support_query_hit": bool(query_hits[1]) if len(query_hits) > 1 else False,
        "counter_query_hit": bool(query_hits[2]) if len(query_hits) > 2 else False,
        "final_context_chunks": len(chunks),
    }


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
            "task_success_rate": successful_tasks / len(records) if records else 0.0,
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


def _run_sequential(
    client: PaktonClient,
    rows: list[dict[str, Any]],
    *,
    variant: str,
    top_k: int = 64,
    direct_max_chars: int = 100000,
    session_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported ContractNLI variant: {variant}")
    records: list[dict[str, Any]] = []
    instructions = (
        "Classify the hypothesis as exactly one of entailment, contradiction, or neutral. "
        "Use only the supplied contract context. End your response with a final line in "
        "the exact format 'Final classification: entailment' (or contradiction/neutral)."
    )
    response_mode = "contractnli_classification"
    for hypothesis_rows in _groups(rows).values():
        premise = str(hypothesis_rows[0]["premise"])
        contract_id = hypothesis_rows[0].get("contract_id", hypothesis_rows[0]["index"])
        session_info = (session_map or {}).get(str(contract_id)) if session_map is not None else None
        if session_info:
            expected_hash = hashlib.sha256(premise.encode("utf-8")).hexdigest()
            if session_info.get("premise_sha256") not in (None, expected_hash):
                raise ValueError(f"ContractNLI session manifest premise mismatch: {contract_id}")
            session_id = str(session_info["session_id"])
            upload = {"document_id": session_info.get("document_id")}
            indexing_status = "SUCCESS"
            indexing_error = None
        else:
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
            if session_map is not None and (not indexing_status or indexing_status == "SUCCESS"):
                session_map[str(contract_id)] = {
                    "session_id": session_id,
                    "document_id": upload.get("document_id"),
                    "premise_sha256": hashlib.sha256(premise.encode("utf-8")).hexdigest(),
                }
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
                        "response_mode": response_mode,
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
                        "evidence_telemetry": {},
                        "evidence_diagnostics": {},
                        "error": indexing_error or "document indexing failed",
                    }
                )
            continue
        for row in hypothesis_rows:
            # The response mode supplies the classification instruction. Keep
            # the query itself equal to the hypothesis so retrieval preserves
            # its quantifiers, negation and conditions verbatim.
            classification_query = str(row["hypothesis"])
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
                    response_mode=response_mode,
                )
                record.update(
                    {
                        "task_id": result.task_id,
                        "job_id": result.job_id,
                        "task_status": result.status,
                        "response_mode": result.response_mode,
                        "response": result.response,
                        "chunks": result.chunks,
                        "tool_calling": result.tool_calling,
                        "queries": result.queries,
                        "tool_call_count": result.tool_call_count,
                        "candidate_k": result.candidate_k,
                        "vector_candidate_k": result.vector_candidate_k,
                        "bm25_candidate_k": result.bm25_candidate_k,
                        "hybrid_rrf_top_k": result.hybrid_rrf_top_k,
                        "rerank_top_k": result.rerank_top_k,
                        "context_top_k": result.context_top_k,
                        "query_prompt_profile": result.query_prompt_profile,
                        "prediction": parse_label(result.response),
                        "evidence_telemetry": result.evidence_telemetry,
                        "evidence_diagnostics": _evidence_diagnostics(row["hypothesis"], result),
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
            "response_mode": response_mode,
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


def run(
    client: PaktonClient,
    rows: list[dict[str, Any]],
    *,
    variant: str,
    top_k: int = 64,
    direct_max_chars: int = 100000,
    max_workers: int = 1,
    session_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run ContractNLI, optionally processing independent contracts concurrently."""
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    if session_map is not None and max_workers != 1:
        raise ValueError("session_map reuse requires serial ContractNLI execution")
    if max_workers == 1 or len(_groups(rows)) <= 1:
        return _run_sequential(
            client,
            rows,
            variant=variant,
            top_k=top_k,
            direct_max_chars=direct_max_chars,
            session_map=session_map,
        )
    if not isinstance(client, PaktonClient):
        raise TypeError("max_workers > 1 requires a PaktonClient instance")

    from concurrent.futures import ThreadPoolExecutor

    groups = list(_groups(rows).values())

    def run_group(group: list[dict[str, Any]]) -> dict[str, Any]:
        worker_client = PaktonClient(
            client.base_url,
            poll_interval=client.poll_interval,
            poll_timeout=client.poll_timeout,
        )
        try:
            return _run_sequential(
                worker_client,
                group,
                variant=variant,
                top_k=top_k,
                direct_max_chars=direct_max_chars,
            )
        finally:
            worker_client.close()

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="contractnli") as executor:
        for partial in executor.map(run_group, groups):
            records.extend(partial["records"])
    records.sort(key=lambda record: record["index"])
    response_mode = "contractnli_classification"
    return {
        "benchmark": "contractnli",
        "dataset": {
            "source": DATASET_URL,
            "config": "contractnli_b",
            "split": "test",
            "contracts": len(groups),
            "rows": len(rows),
        },
        "retrieval": {
            "variant": variant,
            "mode": None if variant == "direct" else variant,
            "response_mode": response_mode,
            "top_k": top_k,
            "direct_max_chars": direct_max_chars if variant == "direct" else None,
            "max_workers": max_workers,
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


__all__ = [
    "LABELS",
    "MATRIX_SAMPLE_SEED",
    "build_task_manifest",
    "load_rows",
    "parse_label",
    "run",
    "select_matrix_rows",
]
