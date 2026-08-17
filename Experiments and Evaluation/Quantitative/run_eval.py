"""Unified entry point for refactored PAKTON benchmark runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

from pakton_eval import PaktonClient
from pakton_eval.benchmarks.contractnli import load_rows, run as run_contractnli
from pakton_eval.judge import judge_result


SUPPORTED_VARIANTS = {
    "contractnli": {"vector", "bm25", "hybrid", "direct"},
    "legalbenchrag": {"vector", "bm25", "hybrid"},
}


def _variants(raw: str, benchmark: str) -> list[str]:
    values = [value.strip().lower() for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("--variants must not be empty")
    unknown = set(values) - SUPPORTED_VARIANTS[benchmark]
    if unknown:
        allowed = ", ".join(sorted(SUPPORTED_VARIANTS[benchmark]))
        raise ValueError(f"Unsupported {benchmark} variants: {', '.join(sorted(unknown))}; allowed: {allowed}")
    if len(set(values)) != len(values):
        raise ValueError("--variants must not contain duplicates")
    return values


def _select_variants(mode: str | None, variants: str | None, benchmark: str) -> list[str]:
    if mode is not None and variants is not None:
        raise ValueError("use either --mode or --variants, not both")
    if mode is not None:
        return [mode]
    return _variants(variants if variants is not None else "hybrid", benchmark)


def _write_result(result: dict, output_dir: Path, variant: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{variant}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _limit_contractnli_rows(rows: list[dict], limit: int | None) -> list[dict]:
    """Choose a deterministic, label-balanced ContractNLI smoke subset."""
    if limit is None or limit >= len(rows):
        return rows
    labels = ("entailment", "contradiction", "neutral")
    base, remainder = divmod(limit, len(labels))
    quotas = {label: base for label in labels}
    for label in labels[:remainder]:
        quotas[label] += 1
    selected = []
    for label in labels:
        selected.extend(
            [row for row in rows if row.get("label") == label][: quotas[label]]
        )
    return sorted(selected, key=lambda row: row.get("index", 0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run refactored PAKTON evaluations")
    parser.add_argument("--benchmark", choices=sorted(SUPPORTED_VARIANTS), default="contractnli")
    parser.add_argument("--variants", default=None, help="Comma-separated variants")
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid"], help="Compatibility alias for one variant")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Final context size; defaults to 64 for ContractNLI and LegalBench-RAG",
    )
    parser.add_argument("--limit", type=int, help="ContractNLI total request limit")
    parser.add_argument(
        "--limit-per-benchmark",
        type=int,
        default=194,
        help="LegalBench-RAG request limit for each of its four subsets",
    )
    parser.add_argument("--direct-max-chars", type=int, default=100000)
    parser.add_argument("--api-url", default=os.getenv("PAKTON_API_URL", "http://localhost:5001"))
    parser.add_argument("--dataset-zip")
    parser.add_argument("--task-index", help="ContractNLI task_index.json to select and validate exact requests")
    parser.add_argument("--legalbench-root", help="LegalBench-RAG project root (contains data/)")
    parser.add_argument(
        "--reuse-session-id",
        help="LegalBench-RAG: reuse an existing ready Session and skip document upload/indexing",
    )
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output", default="results/pakton_eval")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--poll-timeout", type=float, default=600.0)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="ContractNLI contract-level workers; LegalBench-RAG remains one-shot",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Run official PAKTON-compatible DeepEval GEval for ContractNLI",
    )
    parser.add_argument("--judge-model", default="deepseek-v4-pro")
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    args = parser.parse_args()
    effective_top_k = args.top_k if args.top_k is not None else 64
    if (
        effective_top_k <= 0
        or args.direct_max_chars <= 0
        or (args.limit is not None and args.limit <= 0)
        or args.limit_per_benchmark <= 0
        or args.concurrency <= 0
    ):
        parser.error("top-k, direct-max-chars, limit and limit-per-benchmark must be positive")
    if args.benchmark == "legalbenchrag" and args.limit is not None:
        parser.error("LegalBench-RAG uses --limit-per-benchmark; --limit is only for ContractNLI")
    if args.benchmark == "legalbenchrag" and args.llm_judge:
        parser.error("--llm-judge is currently supported for ContractNLI only")
    if args.benchmark == "legalbenchrag" and effective_top_k < 64:
        parser.error("LegalBench-RAG --top-k must be at least 64")
    if args.benchmark == "legalbenchrag" and args.task_index:
        parser.error("--task-index is only for ContractNLI")
    if args.benchmark == "contractnli" and args.limit_per_benchmark != 194:
        parser.error("ContractNLI uses --limit; --limit-per-benchmark is only for LegalBench-RAG")
    try:
        variant_values = _select_variants(args.mode, args.variants, args.benchmark)
    except ValueError as exc:
        parser.error(str(exc))

    for variant in variant_values:
        client = PaktonClient(
            args.api_url,
            poll_interval=args.poll_interval,
            poll_timeout=args.poll_timeout,
        )
        try:
            if args.benchmark == "contractnli":
                rows = load_rows(
                    dataset_zip=args.dataset_zip,
                    cache_dir=args.cache_dir,
                    task_index=args.task_index,
                )
                rows = _limit_contractnli_rows(rows, args.limit)
                result = run_contractnli(
                    client,
                    rows,
                    variant=variant,
                    top_k=effective_top_k,
                    direct_max_chars=args.direct_max_chars,
                    max_workers=args.concurrency,
                )
            else:
                from pakton_eval.benchmarks.legalbenchrag import run as run_legalbenchrag

                result = run_legalbenchrag(
                    client,
                    variant=variant,
                    root=args.legalbench_root,
                    limit_per_benchmark=args.limit_per_benchmark,
                    top_k=effective_top_k,
                    session_id=args.reuse_session_id,
                )
        finally:
            client.close()
        path = _write_result(result, Path(args.output) / args.benchmark, variant)
        if args.llm_judge:
            result = judge_result(
                result,
                output_path=path,
                model_id=args.judge_model,
                temperature=args.judge_temperature,
            )
        print(json.dumps({"variant": variant, "summary": result["summary"], "output": str(path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
