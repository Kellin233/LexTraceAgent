"""Run and summarize the fixed Hybrid retrieval parameter matrix.

The API/worker must be restarted between chunk-size and reranker profiles with
the environment values printed by this script.  The script owns manifests,
session reuse, result metadata and validation; it does not mutate production
configuration or add public request fields.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
from typing import Any

from pakton_eval import PaktonClient
from pakton_eval.benchmarks.contractnli import (
    build_task_manifest as build_contractnli_manifest,
    load_rows as load_contractnli_rows,
    run as run_contractnli,
)
from pakton_eval.benchmarks.legalbenchrag import (
    build_task_manifest as build_legalbench_manifest,
    run as run_legalbenchrag,
)


MATRIX_PROFILES: dict[str, dict[str, Any]] = {
    "LB-1000-OFF": {"benchmark": "legalbenchrag", "chunk_size": 1000, "reranker": False, "context_top_k": 64},
    "LB-1000-ON": {"benchmark": "legalbenchrag", "chunk_size": 1000, "reranker": True, "context_top_k": 64},
    "LB-500-OFF": {"benchmark": "legalbenchrag", "chunk_size": 500, "reranker": False, "context_top_k": 64},
    "LB-500-ON": {"benchmark": "legalbenchrag", "chunk_size": 500, "reranker": True, "context_top_k": 64},
    "CN-1000-OFF-C16": {"benchmark": "contractnli", "chunk_size": 1000, "reranker": False, "context_top_k": 16},
    "CN-1000-OFF-C64": {"benchmark": "contractnli", "chunk_size": 1000, "reranker": False, "context_top_k": 64},
    "CN-1000-ON-C16": {"benchmark": "contractnli", "chunk_size": 1000, "reranker": True, "context_top_k": 16},
    "CN-1000-ON-C64": {"benchmark": "contractnli", "chunk_size": 1000, "reranker": True, "context_top_k": 64},
    "CN-500-OFF-C16": {"benchmark": "contractnli", "chunk_size": 500, "reranker": False, "context_top_k": 16},
    "CN-500-OFF-C64": {"benchmark": "contractnli", "chunk_size": 500, "reranker": False, "context_top_k": 64},
    "CN-500-ON-C16": {"benchmark": "contractnli", "chunk_size": 500, "reranker": True, "context_top_k": 16},
    "CN-500-ON-C64": {"benchmark": "contractnli", "chunk_size": 500, "reranker": True, "context_top_k": 64},
}

FIXED_RETRIEVAL = {
    "vector_candidate_k": 100,
    "bm25_candidate_k": 100,
    "hybrid_rrf_top_k": 64,
    "rrf_constant": 60,
    "vector_weight": 0.5,
    "bm25_weight": 0.5,
    "rerank_top_k": 64,
    "tool_calling_max_calls": 1,
    "multi_query_enabled": False,
    "chunk_overlap": 0,
    "parser_mode": "naive",
}


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile_env(profile: dict[str, Any]) -> dict[str, str]:
    return {
        "PAKTON_DOCUMENT_PARSER": "naive",
        "PAKTON_CHUNK_SIZE": str(profile["chunk_size"]),
        "PAKTON_CHUNK_OVERLAP": "0",
        "PAKTON_RERANKER_ENABLED": "true" if profile["reranker"] else "false",
    }


def _record_index_profile(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("index_profile"):
        return dict(record["index_profile"])
    profiles = {
        (
            str((chunk.get("metadata") or {}).get("chunk_type") or ""),
            ((chunk.get("metadata") or {}).get("context_metadata") or {}).get("chunk_size"),
            ((chunk.get("metadata") or {}).get("context_metadata") or {}).get("chunk_overlap"),
        )
        for chunk in record.get("chunks", [])
    }
    if len(profiles) != 1:
        return {"mixed": bool(profiles), "profiles": [list(profile) for profile in sorted(profiles, key=str)]}
    parser_mode, chunk_size, chunk_overlap = profiles.pop()
    return {"parser_mode": parser_mode, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap}


def _stamp_result(
    result: dict[str, Any],
    *,
    profile_name: str,
    profile: dict[str, Any],
    task_manifest: Path,
    document_manifest: Any,
) -> dict[str, Any]:
    metadata = {
        "profile": profile_name,
        **FIXED_RETRIEVAL,
        "chunk_size": profile["chunk_size"],
        "reranker_enabled": bool(profile["reranker"]),
        "reranker_model": "BAAI/bge-reranker-v2-m3" if profile["reranker"] else None,
        "reranker_revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e" if profile["reranker"] else None,
        "context_top_k": profile["context_top_k"],
        "task_manifest_sha256": _file_sha256(task_manifest),
        "document_manifest_sha256": _sha256_json(document_manifest),
        "profile_environment": _profile_env(profile),
    }
    result["matrix"] = metadata
    applied: list[bool] = []
    for record in result.get("records", []):
        for key, value in metadata.items():
            record.setdefault(key, value)
        telemetry = record.get("evidence_telemetry") or {}
        reranker = telemetry.get("reranker") or {}
        record["index_profile"] = _record_index_profile(record)
        record["reranker_applied"] = bool(reranker.get("applied"))
        record["reranker_fallback_reason"] = reranker.get("fallback_reason")
        applied.append(bool(reranker.get("applied")))
    result["matrix"]["reranker_applied"] = bool(applied) and all(applied)
    return result


def _validate_result(result: dict[str, Any], profile_name: str) -> list[str]:
    profile = MATRIX_PROFILES[profile_name]
    errors: list[str] = []
    records = result.get("records") or []
    if profile["benchmark"] == "contractnli":
        expected = 15
        if len(records) != expected:
            errors.append(f"expected {expected} ContractNLI records, got {len(records)}")
        if any(record.get("task_status") != "SUCCESS" for record in records):
            errors.append("one or more ContractNLI tasks did not succeed")
        valid = result.get("summary", {}).get("valid_prediction_rate")
        if valid != 1.0:
            errors.append(f"valid_prediction_rate={valid}, expected 1.0")
    else:
        expected = 20 * 5
        if len(records) != expected:
            errors.append(f"expected {expected} LegalBench cutoff records, got {len(records)}")
        if result.get("errors"):
            errors.append("one or more LegalBench tasks did not succeed")
    seen_task_ids: set[str] = set()
    for record in records:
        telemetry = record.get("evidence_telemetry") or {}
        if record.get("tool_call_count") != 1:
            errors.append(f"tool_call_count={record.get('tool_call_count')}")
        for key, expected_value in (
            ("vector_candidate_k", 100),
            ("bm25_candidate_k", 100),
            ("hybrid_rrf_top_k", 64),
            ("rerank_top_k", 64),
            ("context_top_k", profile["context_top_k"]),
        ):
            if record.get(key) != expected_value:
                errors.append(f"{key}={record.get(key)}, expected {expected_value}")
        if telemetry.get("vector_count", 0) > 100 or telemetry.get("bm25_count", 0) > 100:
            errors.append("source candidate count exceeds 100")
        if telemetry.get("hybrid_count", 0) > 64 or telemetry.get("final_context_count", 0) > profile["context_top_k"]:
            errors.append("hybrid/final context count exceeds profile limit")
        record_key = str(record.get("index") or record.get("query") or "")
        if record_key in seen_task_ids and profile["benchmark"] == "contractnli":
            errors.append(f"duplicate task {record_key}")
        seen_task_ids.add(record_key)
        reranker = telemetry.get("reranker") or {}
        if record.get("index_profile") != {
            "parser_mode": "naive",
            "chunk_size": profile["chunk_size"],
            "chunk_overlap": 0,
        }:
            errors.append("indexed chunk profile does not match matrix profile")
        for key, expected_value in (("rrf_constant", 60), ("vector_weight", 0.5), ("bm25_weight", 0.5)):
            if telemetry.get(key) != expected_value:
                errors.append(f"{key} telemetry does not match matrix profile")
        if bool(reranker.get("enabled")) != bool(profile["reranker"]):
            errors.append("reranker telemetry does not match profile")
        if profile["reranker"] and not reranker.get("applied"):
            errors.append("reranker ON profile did not apply reranker")
        if profile["reranker"] and reranker.get("fallback_reason"):
            errors.append("reranker ON profile used fallback")
        if profile["reranker"] and (
            reranker.get("model") != "BAAI/bge-reranker-v2-m3"
            or reranker.get("revision") != "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
        ):
            errors.append("reranker model/revision does not match matrix profile")
        if not profile["reranker"] and reranker.get("applied"):
            errors.append("reranker OFF profile unexpectedly applied reranker")
    return sorted(set(errors))


def _manifest_paths(output: Path) -> tuple[Path, Path]:
    directory = output / "manifests"
    return directory / "legalbenchrag_20.json", directory / "contractnli_15.json"


def write_manifests(args: argparse.Namespace) -> None:
    output = Path(args.output)
    legal_path, contract_path = _manifest_paths(output)
    legal_path.parent.mkdir(parents=True, exist_ok=True)
    legal_payload = build_legalbench_manifest(args.legalbench_root, limit_per_benchmark=5)
    contract_rows = load_contractnli_rows(
        dataset_zip=args.dataset_zip,
        cache_dir=args.cache_dir,
    )
    contract_payload = build_contractnli_manifest(contract_rows, per_label=5)
    legal_path.write_text(json.dumps(legal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    contract_path.write_text(json.dumps(contract_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"legalbench": str(legal_path), "contractnli": str(contract_path)}, ensure_ascii=False, indent=2))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_profile(args: argparse.Namespace) -> None:
    profile_name = args.profile
    profile = MATRIX_PROFILES[profile_name]
    output = Path(args.output)
    legal_manifest, contract_manifest = _manifest_paths(output)
    task_manifest = legal_manifest if profile["benchmark"] == "legalbenchrag" else contract_manifest
    if not task_manifest.exists():
        raise FileNotFoundError(f"missing manifest; run --action manifests first: {task_manifest}")
    state_dir = output / "sessions"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_key = f"{profile['benchmark']}-{profile['chunk_size']}"
    state_path = state_dir / f"{state_key}.json"
    state = _load_json(state_path) if state_path.exists() else {}
    client = PaktonClient(args.api_url, poll_interval=args.poll_interval, poll_timeout=args.poll_timeout)
    try:
        if profile["benchmark"] == "legalbenchrag":
            result = run_legalbenchrag(
                client,
                variant="hybrid",
                root=args.legalbench_root,
                limit_per_benchmark=5,
                top_k=64,
                task_manifest=task_manifest,
                session_id=state.get("session_id"),
            )
            state = {"session_id": result.get("session_id") or state.get("session_id")}
            document_manifest = (_load_json(task_manifest).get("documents") or [])
        else:
            rows = load_contractnli_rows(
                dataset_zip=args.dataset_zip,
                cache_dir=args.cache_dir,
                task_index=task_manifest,
            )
            session_map = state.get("sessions") or {}
            result = run_contractnli(
                client,
                rows,
                variant="hybrid",
                top_k=profile["context_top_k"],
                max_workers=1,
                session_map=session_map,
            )
            state = {"sessions": session_map}
            document_manifest = [
                {"contract_id": item.get("contract_id"), "premise_sha256": item.get("premise_sha256")}
                for item in _load_json(task_manifest).get("tasks", [])
            ]
    finally:
        client.close()
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    result = _stamp_result(
        result,
        profile_name=profile_name,
        profile=profile,
        task_manifest=task_manifest,
        document_manifest=document_manifest,
    )
    errors = _validate_result(result, profile_name)
    result["matrix"]["validation_errors"] = errors
    result_path = output / profile["benchmark"] / profile_name / "hybrid.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"profile": profile_name, "output": str(result_path), "validation_errors": errors}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(2)


def _comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {row["profile"]: row for row in rows}
    comparisons: list[dict[str, Any]] = []

    def add(kind: str, experiment: str, baseline: str, metric: str) -> None:
        if experiment not in by_name or baseline not in by_name:
            return
        experiment_value = by_name[experiment].get(metric)
        baseline_value = by_name[baseline].get(metric)
        if experiment_value is None or baseline_value is None:
            return
        delta = float(experiment_value) - float(baseline_value)
        comparisons.append(
            {
                "comparison": kind,
                "benchmark": by_name[experiment]["benchmark"],
                "experiment": experiment,
                "baseline": baseline,
                "metric": metric,
                "experiment_value": experiment_value,
                "baseline_value": baseline_value,
                "absolute_delta": delta,
                "relative_change_percent": delta / float(baseline_value) * 100 if baseline_value else None,
            }
        )

    for chunk in (500, 1000):
        add("reranker_on_minus_off", f"LB-{chunk}-ON", f"LB-{chunk}-OFF", "f1_at_16")
        for context in (16, 64):
            add("reranker_on_minus_off", f"CN-{chunk}-ON-C{context}", f"CN-{chunk}-OFF-C{context}", "macro_f1")
    for reranker in ("OFF", "ON"):
        add("chunk_500_minus_1000", f"LB-500-{reranker}", f"LB-1000-{reranker}", "f1_at_16")
        for context in (16, 64):
            add("chunk_500_minus_1000", f"CN-500-{reranker}-C{context}", f"CN-1000-{reranker}-C{context}", "macro_f1")
        for chunk in (500, 1000):
            add("context_16_minus_64", f"CN-{chunk}-{reranker}-C16", f"CN-{chunk}-{reranker}-C64", "macro_f1")
    return comparisons


def summarize(args: argparse.Namespace) -> None:
    output = Path(args.output)
    rows: list[dict[str, Any]] = []
    for name, profile in MATRIX_PROFILES.items():
        path = output / profile["benchmark"] / name / "hybrid.json"
        if not path.exists():
            continue
        result = _load_json(path)
        summary = result.get("summary", {})
        metric_records = result.get("records", [])
        if profile["benchmark"] == "legalbenchrag":
            metric_records = [record for record in metric_records if record.get("cutoff") == 64]
        elapsed = [float(record["elapsed_ms"]) for record in metric_records if record.get("elapsed_ms") is not None]
        reranker_elapsed = [
            float(((record.get("evidence_telemetry") or {}).get("reranker") or {}).get("elapsed_ms"))
            for record in metric_records
            if ((record.get("evidence_telemetry") or {}).get("reranker") or {}).get("elapsed_ms") is not None
        ]
        if profile["benchmark"] == "legalbenchrag":
            metrics = summary.get("top_16", {})
            row = {"profile": name, "benchmark": "legalbenchrag", "f1_at_16": metrics.get("f1"), "recall_at_64": (summary.get("top_64") or {}).get("recall")}
        else:
            row = {"profile": name, "benchmark": "contractnli", "accuracy": summary.get("accuracy"), "macro_f1": summary.get("macro_f1"), "contradiction_recall": (summary.get("per_class_recall") or {}).get("contradiction")}
        row.update({key: profile[key] for key in ("chunk_size", "reranker", "context_top_k")})
        row["validation_errors"] = len((result.get("matrix") or {}).get("validation_errors") or [])
        row["average_task_elapsed_ms"] = sum(elapsed) / len(elapsed) if elapsed else None
        row["average_reranker_elapsed_ms"] = sum(reranker_elapsed) / len(reranker_elapsed) if reranker_elapsed else None
        row["failed_tasks"] = len(result.get("errors") or [])
        rows.append(row)
    rows.sort(key=lambda row: row["profile"])
    comparisons = _comparisons(rows)
    json_path = output / "matrix_summary.json"
    csv_path = output / "matrix_summary.csv"
    payload = {"profiles": rows, "comparisons": comparisons}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_rows = [
        {"row_type": "profile", **row} for row in rows
    ] + [{"row_type": "comparison", **row} for row in comparisons]
    if csv_rows:
        fieldnames = sorted({key for row in csv_rows for key in row})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid retrieval parameter matrix")
    parser.add_argument("--action", choices=("env", "manifests", "run", "summary"), required=True)
    parser.add_argument("--profile", choices=sorted(MATRIX_PROFILES))
    parser.add_argument("--output", default="results/pakton_eval/matrix_naive_chunk_reranker")
    parser.add_argument("--legalbench-root")
    parser.add_argument("--dataset-zip")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--api-url", default=os.getenv("PAKTON_API_URL", "http://localhost:5001"))
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--poll-timeout", type=float, default=600.0)
    args = parser.parse_args()
    if args.action == "env":
        if not args.profile:
            parser.error("--profile is required for --action env")
        print(json.dumps(_profile_env(MATRIX_PROFILES[args.profile]), indent=2))
    elif args.action == "manifests":
        write_manifests(args)
    elif args.action == "run":
        if not args.profile:
            parser.error("--profile is required for --action run")
        run_profile(args)
    else:
        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
