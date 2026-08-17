"""LegalBench-RAG evaluation through the shared PAKTON client.

The sampling and weighting deliberately mirror the original benchmark runner:
each of the four benchmark subsets contributes at most 194 queries and exactly
one quarter of the final score.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

_LEGALBENCH_PROJECT = (
    Path(__file__).resolve().parents[2]
    / "RAG Performance - LegalBenchRAG"
    / "legalbenchrag"
)
if str(_LEGALBENCH_PROJECT) not in sys.path:
    sys.path.insert(0, str(_LEGALBENCH_PROJECT))

from legalbenchrag.benchmark_types import Benchmark, Document, QAGroundTruth
from legalbenchrag.methods.pakton import PAKTON
from legalbenchrag.run_benchmark import BenchmarkResult, QAResult

from ..client import PaktonClient


DEFAULT_ROOT = _LEGALBENCH_PROJECT
DATASET_NAMES = ("contractnli", "cuad", "maud", "privacy_qa")
MAX_TESTS_PER_BENCHMARK = 194
BENCHMARK_WEIGHTS = {name: 0.25 for name in DATASET_NAMES}
EXPECTED_FULL_QUERIES = {
    "contractnli": 977,
    "cuad": 4042,
    "maud": 1676,
    "privacy_qa": 194,
}
EXPECTED_FULL_DOCUMENTS = {
    "contractnli": 95,
    "cuad": 462,
    "maud": 150,
    "privacy_qa": 7,
}
DEFAULT_CUTOFFS = (1, 4, 16, 32, 64)


def _data_root(root: Path) -> Path:
    """Accept both upstream ``data/*`` and LexTrace's direct dataset layout."""
    return root if (root / "benchmarks").is_dir() else root / "data"


def _sample_tests(
    benchmark_name: str,
    tests: list[QAGroundTruth],
    limit_per_benchmark: int,
) -> list[QAGroundTruth]:
    """Use the same per-subset seed and shuffle as legacy benchmark.py."""
    selected = list(tests)
    if len(selected) > limit_per_benchmark:
        random.Random(benchmark_name).shuffle(selected)
        selected = selected[:limit_per_benchmark]
    for test in selected:
        test.tags = [benchmark_name]
    return selected


def build_task_manifest(
    root: str | Path | None = None,
    *,
    limit_per_benchmark: int = 5,
) -> dict[str, Any]:
    """Create one deterministic manifest for all LegalBench matrix cells."""
    data_root = Path(root) if root else DEFAULT_ROOT
    tests, corpus = load_data(data_root, limit_per_benchmark)
    document_hashes = {
        document.file_path: hashlib.sha256(document.content.encode("utf-8")).hexdigest()
        for document in corpus
    }
    tasks = [
        {
            "benchmark": test.tags[0],
            "query": test.query,
            "snippets": [
                {"file_path": snippet.file_path, "span": list(snippet.span)}
                for snippet in test.snippets
            ],
            "file_path": test.snippets[0].file_path if test.snippets else "",
            "document_sha256": document_hashes.get(test.snippets[0].file_path, "") if test.snippets else "",
            "ground_truth_spans": [
                {"file_path": snippet.file_path, "span": list(snippet.span)}
                for snippet in test.snippets
            ],
        }
        for test in tests
    ]
    documents = [
        {
            "file_path": document.file_path,
            "sha256": hashlib.sha256(document.content.encode("utf-8")).hexdigest(),
        }
        for document in sorted(corpus, key=lambda item: item.file_path)
    ]
    return {
        "schema_version": 1,
        "seed": {name: name for name in DATASET_NAMES},
        "tasks": tasks,
        "documents": documents,
    }


def write_task_manifest(
    root: str | Path | None,
    path: str | Path,
    *,
    limit_per_benchmark: int = 5,
) -> dict[str, Any]:
    payload = build_task_manifest(root, limit_per_benchmark=limit_per_benchmark)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_data(
    root: str | Path | None = None,
    limit_per_benchmark: int = MAX_TESTS_PER_BENCHMARK,
    *,
    limit: int | None = None,
    task_manifest: str | Path | None = None,
) -> tuple[list[QAGroundTruth], list[Document]]:
    """Load four LegalBench-RAG subsets and sample each independently.

    The corpus is restricted to files referenced by the sampled queries. This
    is the frozen Session scope used by every individual retrieval variant.
    """
    if limit is not None:
        if limit_per_benchmark != MAX_TESTS_PER_BENCHMARK:
            raise ValueError("use either limit or limit_per_benchmark, not both")
        limit_per_benchmark = limit
    if limit_per_benchmark <= 0:
        raise ValueError("limit_per_benchmark must be positive")
    data_root = Path(root) if root else DEFAULT_ROOT
    dataset_root = _data_root(data_root)
    benchmark_root = dataset_root / "benchmarks"
    corpus_root = dataset_root / "corpus"
    all_tests: list[QAGroundTruth] = []
    expected_document_hashes: dict[str, str] = {}
    if task_manifest is not None:
        payload = json.loads(Path(task_manifest).read_text(encoding="utf-8"))
        expected_document_hashes = {
            str(item["file_path"]): str(item["sha256"])
            for item in payload.get("documents", [])
            if isinstance(item, dict) and item.get("file_path") and item.get("sha256")
        }
        tasks = payload.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("LegalBench task manifest must contain tasks")
        for item in tasks:
            if not isinstance(item, dict) or not item.get("query"):
                raise ValueError("invalid LegalBench task manifest entry")
            snippets = item.get("snippets")
            if not isinstance(snippets, list):
                snippets = [
                    {"file_path": span["file_path"], "span": span["span"]}
                    for span in item.get("ground_truth_spans", [])
                ]
            all_tests.append(
                QAGroundTruth.model_validate(
                    {
                        "query": item["query"],
                        "snippets": snippets,
                        "tags": [item.get("benchmark", "unknown")],
                    }
                )
            )
    else:
        for name in DATASET_NAMES:
            path = benchmark_root / f"{name}.json"
            if not path.exists():
                raise FileNotFoundError(f"Missing LegalBench-RAG benchmark file: {path}")
            benchmark = Benchmark.model_validate_json(path.read_text(encoding="utf-8"))
            selected = _sample_tests(name, benchmark.tests, limit_per_benchmark)
            all_tests.extend(selected)
    used_paths = sorted({snippet.file_path for test in all_tests for snippet in test.snippets})
    corpus: list[Document] = []
    for file_path in used_paths:
        path = corpus_root / file_path
        if not path.exists():
            raise FileNotFoundError(f"Missing LegalBench-RAG corpus file: {path}")
        content = path.read_text(encoding="utf-8")
        expected_hash = expected_document_hashes.get(file_path)
        if expected_hash and hashlib.sha256(content.encode("utf-8")).hexdigest() != expected_hash:
            raise ValueError(f"LegalBench corpus hash mismatch: {file_path}")
        corpus.append(Document(file_path=file_path, content=content))
    # Keep metadata available to run() without changing the long-standing
    # load_data() return contract.
    for test in all_tests:
        test.tags = [tag for tag in test.tags if tag in DATASET_NAMES]
        if not test.tags:
            raise ValueError("LegalBench task manifest contains an unknown benchmark")
    return all_tests, corpus


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _metric_summary(
    qa_results: list[QAResult],
    weights: list[float],
    tag: str | None = None,
) -> dict[str, Any]:
    benchmark_result = BenchmarkResult(qa_result_list=qa_results, weights=weights)
    recall, precision = benchmark_result.get_avg_recall_and_precision(tag)
    return {
        "recall": recall,
        "precision": precision,
        "f1": _f1(precision, recall),
        "queries": sum(1 for result in qa_results if tag is None or tag in result.qa_gt.tags),
    }


def _cutoff_summary(
    qa_results: dict[int, list[QAResult]],
    weights: list[float],
    tags: tuple[str, ...] = DATASET_NAMES,
) -> dict[str, Any]:
    """Return the legacy top_k shape plus explicit @K aliases."""
    summary: dict[str, Any] = {}
    for cutoff, results in qa_results.items():
        summary[f"top_{cutoff}"] = _metric_summary(results, weights)
        summary[f"top_{cutoff}"]["benchmarks"] = {
            name: _metric_summary(results, weights, name) for name in tags
        }
    summary["precision_at_k"] = {
        str(cutoff): summary[f"top_{cutoff}"]["precision"]
        for cutoff in DEFAULT_CUTOFFS
    }
    summary["recall_at_k"] = {
        str(cutoff): summary[f"top_{cutoff}"]["recall"]
        for cutoff in DEFAULT_CUTOFFS
    }
    summary["f1_at_k"] = {
        str(cutoff): summary[f"top_{cutoff}"]["f1"]
        for cutoff in DEFAULT_CUTOFFS
    }
    return summary


async def _run_async(
    client: PaktonClient,
    tests: list[QAGroundTruth],
    corpus: list[Document],
    variant: str,
    data_root: Path,
    top_k: int,
    session_id: str | None = None,
    task_manifest: str | Path | None = None,
) -> dict[str, Any]:
    if top_k < DEFAULT_CUTOFFS[-1]:
        raise ValueError("LegalBench-RAG top_k must be at least 64")
    method = PAKTON(
        mode=variant,
        client=client,
        top_k=top_k,
        session_id=session_id,
        reuse_session=session_id is not None,
    )
    for document in corpus:
        await method.ingest_document(document)

    cutoffs = list(DEFAULT_CUTOFFS)
    by_cutoff: dict[int, list[QAResult]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    counts = {name: sum(1 for test in tests if name in test.tags) for name in DATASET_NAMES}
    weights = [BENCHMARK_WEIGHTS.get(test.tags[0], 0.25) / counts[test.tags[0]] for test in tests]

    try:
        for test in tests:
            responses = await method.query(test.query)
            response_by_cutoff = {
                int(str(item.get("description", "")).removeprefix("top_")): item
                for item in responses
                if str(item.get("description", "")).startswith("top_")
            }
            error_items = [item for item in responses if item.get("description") == "error"]
            error_text = "retrieval failed" if error_items else None
            error_tool_calling = error_items[0].get("tool_calling") if error_items else None
            for cutoff in cutoffs:
                item = response_by_cutoff.get(cutoff) or {}
                query_response = item.get("query_response")
                tool_calling = item.get("tool_calling") or error_tool_calling or {
                    "enabled": False,
                    "used": False,
                    "fallback_reason": None,
                }
                retrieved = list(getattr(query_response, "retrieved_snippets", []) or [])
                qa_result = QAResult(qa_gt=test, retrieved_snippets=retrieved)
                by_cutoff[cutoff].append(qa_result)
                record = {
                    "benchmark": test.tags[0] if test.tags else "unknown",
                    "cutoff": cutoff,
                    "description": f"top_{cutoff}",
                    "query": test.query,
                    "original_query": item.get("original_query", test.query),
                    "file_path": test.snippets[0].file_path,
                    "recall": qa_result.recall,
                    "precision": qa_result.precision,
                    "f1": _f1(qa_result.precision, qa_result.recall),
                    "tool_calling": tool_calling,
                    "queries": list(item.get("queries") or []),
                    "tool_call_count": int(item.get("tool_call_count") or 0),
                    "query_input": item.get("query_input"),
                    "instructions": item.get("instructions"),
                    "query_prompt_profile": item.get("query_prompt_profile"),
                    "candidate_k": item.get("candidate_k"),
                    "vector_candidate_k": item.get("vector_candidate_k"),
                    "bm25_candidate_k": item.get("bm25_candidate_k"),
                    "hybrid_rrf_top_k": item.get("hybrid_rrf_top_k"),
                    "rerank_top_k": item.get("rerank_top_k"),
                    "context_top_k": item.get("context_top_k"),
                    "evidence_telemetry": item.get("evidence_telemetry") or {},
                    "elapsed_ms": item.get("elapsed_ms"),
                    "index_profile": item.get("index_profile") or {},
                }
                if error_text:
                    record["error"] = error_text
                    errors.append(record.copy())
                records.append(record)
    finally:
        await method.cleanup()

    summary = _cutoff_summary(by_cutoff, weights)
    final_records = [record for record in records if record.get("cutoff") == DEFAULT_CUTOFFS[-1]]
    summary["tasks"] = len(final_records)
    summary["task_success_rate"] = (
        sum(not record.get("error") for record in final_records) / len(final_records)
        if final_records
        else 0.0
    )
    summary["task_success_by_benchmark"] = {
        name: (
            sum(not record.get("error") for record in final_records if record.get("benchmark") == name)
            / sum(record.get("benchmark") == name for record in final_records)
            if any(record.get("benchmark") == name for record in final_records)
            else 0.0
        )
        for name in DATASET_NAMES
    }
    return {
        "benchmark": "legalbenchrag",
        "variant": variant,
        "retrieval_mode": variant,
        "dataset_root": str(data_root.resolve()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "records": records,
        "errors": errors,
        "session_id": method.session_id,
        "task_manifest": str(Path(task_manifest).resolve()) if task_manifest else None,
    }


def run(
    client: PaktonClient,
    *,
    variant: str,
    root: str | Path | None = None,
    limit_per_benchmark: int = MAX_TESTS_PER_BENCHMARK,
    top_k: int = 64,
    limit: int | None = None,
    session_id: str | None = None,
    task_manifest: str | Path | None = None,
) -> dict[str, Any]:
    if variant not in {"vector", "bm25", "hybrid"}:
        raise ValueError("LegalBench-RAG supports vector, bm25 and hybrid only")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if limit is not None:
        if limit_per_benchmark != MAX_TESTS_PER_BENCHMARK:
            raise ValueError("use either limit or limit_per_benchmark, not both")
        limit_per_benchmark = limit
    data_root = Path(root) if root else DEFAULT_ROOT
    tests, corpus = load_data(data_root, limit_per_benchmark, task_manifest=task_manifest)
    result = asyncio.run(
        _run_async(client, tests, corpus, variant, data_root, top_k, session_id, task_manifest)
    )
    full_counts = {}
    full_documents = {}
    dataset_root = _data_root(data_root)
    for name in DATASET_NAMES:
        path = dataset_root / "benchmarks" / f"{name}.json"
        benchmark = Benchmark.model_validate_json(path.read_text(encoding="utf-8"))
        full_counts[name] = len(benchmark.tests)
        full_documents[name] = len(
            {snippet.file_path for test in benchmark.tests for snippet in test.snippets}
        )
    result["dataset"] = {
        "benchmarks": DATASET_NAMES,
        "full_queries": full_counts,
        "full_documents": full_documents,
        "selected_queries": {
            name: sum(name in test.tags for test in tests) for name in DATASET_NAMES
        },
        "queries": len(tests),
        "documents": len(corpus),
        "limit_per_benchmark": limit_per_benchmark,
        "weights": BENCHMARK_WEIGHTS,
        "reused_session_id": session_id,
        "session_id": result.get("session_id"),
        "task_manifest": str(Path(task_manifest).resolve()) if task_manifest else None,
        "expected_full_queries": EXPECTED_FULL_QUERIES,
        "expected_full_documents": EXPECTED_FULL_DOCUMENTS,
    }
    result["top_k"] = top_k
    result["model_source"] = "server_config"
    result["model_roles"] = {
        "query_rewrite": "deepseek-v4-flash",
        "response": "deepseek-v4-pro",
    }
    return result


__all__ = [
    "DATASET_NAMES",
    "MAX_TESTS_PER_BENCHMARK",
    "build_task_manifest",
    "load_data",
    "run",
    "write_task_manifest",
]
