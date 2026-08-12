"""LegalBench-RAG evaluation through the shared PAKTON client.

The sampling and weighting deliberately mirror the original benchmark runner:
each of the four benchmark subsets contributes at most 194 queries and exactly
one quarter of the final score.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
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


def load_data(
    root: str | Path | None = None,
    limit_per_benchmark: int = MAX_TESTS_PER_BENCHMARK,
    *,
    limit: int | None = None,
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
    benchmark_root = data_root / "data" / "benchmarks"
    corpus_root = data_root / "data" / "corpus"
    all_tests: list[QAGroundTruth] = []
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
        corpus.append(Document(file_path=file_path, content=path.read_text(encoding="utf-8")))
    # Keep metadata available to run() without changing the long-standing
    # load_data() return contract.
    for test in all_tests:
        test.tags = [tag for tag in test.tags if tag in DATASET_NAMES]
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


async def _run_async(
    client: PaktonClient,
    tests: list[QAGroundTruth],
    corpus: list[Document],
    variant: str,
    data_root: Path,
    top_k: int,
) -> dict[str, Any]:
    method = PAKTON(mode=variant, client=client, top_k=top_k)
    for document in corpus:
        await method.ingest_document(document)

    cutoffs = sorted({min(limit, top_k) for limit in (1, 2, 4, 8, 16, 32, 64)})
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
                    "file_path": test.snippets[0].file_path,
                    "recall": qa_result.recall,
                    "precision": qa_result.precision,
                    "f1": _f1(qa_result.precision, qa_result.recall),
                    "tool_calling": tool_calling,
                }
                if error_text:
                    record["error"] = error_text
                    errors.append(record.copy())
                records.append(record)
    finally:
        await method.cleanup()

    summary: dict[str, Any] = {}
    for cutoff in cutoffs:
        qa_results = by_cutoff[cutoff]
        cutoff_summary = _metric_summary(qa_results, weights)
        cutoff_summary["benchmarks"] = {
            name: _metric_summary(qa_results, weights, name) for name in DATASET_NAMES
        }
        summary[f"top_{cutoff}"] = cutoff_summary
    return {
        "benchmark": "legalbenchrag",
        "variant": variant,
        "retrieval_mode": variant,
        "dataset_root": str(data_root.resolve()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "records": records,
        "errors": errors,
    }


def run(
    client: PaktonClient,
    *,
    variant: str,
    root: str | Path | None = None,
    limit_per_benchmark: int = MAX_TESTS_PER_BENCHMARK,
    top_k: int = 64,
    limit: int | None = None,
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
    tests, corpus = load_data(data_root, limit_per_benchmark)
    result = asyncio.run(_run_async(client, tests, corpus, variant, data_root, top_k))
    full_counts = {}
    full_documents = {}
    for name in DATASET_NAMES:
        path = data_root / "data" / "benchmarks" / f"{name}.json"
        benchmark = Benchmark.model_validate_json(path.read_text(encoding="utf-8"))
        full_counts[name] = len(benchmark.tests)
        full_documents[name] = len(
            {snippet.file_path for test in benchmark.tests for snippet in test.snippets}
        )
    result["dataset"] = {
        "benchmarks": DATASET_NAMES,
        "full_queries": full_counts,
        "full_documents": full_documents,
        "selected_queries": {name: min(count, limit_per_benchmark) for name, count in full_counts.items()},
        "queries": len(tests),
        "documents": len(corpus),
        "limit_per_benchmark": limit_per_benchmark,
        "weights": BENCHMARK_WEIGHTS,
        "expected_full_queries": EXPECTED_FULL_QUERIES,
        "expected_full_documents": EXPECTED_FULL_DOCUMENTS,
    }
    result["top_k"] = top_k
    return result


__all__ = [
    "DATASET_NAMES",
    "MAX_TESTS_PER_BENCHMARK",
    "load_data",
    "run",
]
