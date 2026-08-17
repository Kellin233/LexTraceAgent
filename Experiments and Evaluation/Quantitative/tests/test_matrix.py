from collections import Counter
import json

from pakton_eval.benchmarks.contractnli import build_task_manifest as build_contract_manifest
from pakton_eval.benchmarks.legalbenchrag import (
    DATASET_NAMES,
    build_task_manifest as build_legalbench_manifest,
    load_data,
)
from run_matrix import FIXED_RETRIEVAL, MATRIX_PROFILES, _comparisons


def test_matrix_profiles_cover_only_the_requested_hybrid_cells():
    legal = [profile for profile in MATRIX_PROFILES.values() if profile["benchmark"] == "legalbenchrag"]
    contract = [profile for profile in MATRIX_PROFILES.values() if profile["benchmark"] == "contractnli"]
    assert len(legal) == 4
    assert len(contract) == 8
    assert {profile["chunk_size"] for profile in MATRIX_PROFILES.values()} == {500, 1000}
    assert {profile["context_top_k"] for profile in legal} == {64}
    assert {profile["context_top_k"] for profile in contract} == {16, 64}
    assert FIXED_RETRIEVAL["vector_candidate_k"] == 100
    assert FIXED_RETRIEVAL["hybrid_rrf_top_k"] == 64


def test_contract_manifest_is_balanced_and_spread_across_contracts():
    rows = []
    index = 0
    for label in ("entailment", "contradiction", "neutral"):
        for contract_id in range(1, 8):
            index += 1
            rows.append(
                {
                    "index": index,
                    "contract_id": contract_id,
                    "label": label,
                    "hypothesis": f"{label}-{contract_id}",
                    "premise": f"contract-{contract_id}",
                }
            )
    first = build_contract_manifest(rows)
    second = build_contract_manifest(rows)
    assert first == second
    assert Counter(task["label"] for task in first["tasks"]) == {
        "entailment": 5,
        "contradiction": 5,
        "neutral": 5,
    }
    for label in ("entailment", "contradiction", "neutral"):
        assert len({task["contract_id"] for task in first["tasks"] if task["label"] == label}) == 5


def test_legalbench_manifest_freezes_five_tasks_per_subset(tmp_path):
    root = tmp_path
    benchmark_root = root / "data" / "benchmarks"
    corpus_root = root / "data" / "corpus"
    benchmark_root.mkdir(parents=True)
    corpus_root.mkdir(parents=True)
    for name in DATASET_NAMES:
        file_path = f"{name}.txt"
        (corpus_root / file_path).write_text("contract text", encoding="utf-8")
        tests = [
            {"query": f"{name} query {index}", "snippets": [{"file_path": file_path, "span": [0, 8]}]}
            for index in range(7)
        ]
        (benchmark_root / f"{name}.json").write_text(json.dumps({"tests": tests}), encoding="utf-8")

    manifest = build_legalbench_manifest(root, limit_per_benchmark=5)
    assert Counter(task["benchmark"] for task in manifest["tasks"]) == {name: 5 for name in DATASET_NAMES}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    tests, documents = load_data(root, task_manifest=path)
    assert len(tests) == 20
    assert len(documents) == 4
    assert all(task.get("document_sha256") for task in manifest["tasks"])


def test_matrix_comparisons_use_paired_profiles():
    rows = [
        {"profile": "LB-500-ON", "benchmark": "legalbenchrag", "f1_at_16": 0.6},
        {"profile": "LB-500-OFF", "benchmark": "legalbenchrag", "f1_at_16": 0.5},
    ]
    comparison = _comparisons(rows)[0]
    assert comparison["experiment"] == "LB-500-ON"
    assert abs(comparison["absolute_delta"] - 0.1) < 1e-12
