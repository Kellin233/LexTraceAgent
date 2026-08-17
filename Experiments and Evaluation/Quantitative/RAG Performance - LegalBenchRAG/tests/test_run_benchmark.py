import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "legalbenchrag"))

from legalbenchrag.benchmark_types import QAGroundTruth, RetrievedSnippet, Snippet
from legalbenchrag.run_benchmark import QAResult


def test_qa_metrics_union_overlapping_retrieved_spans() -> None:
    ground_truth = QAGroundTruth(
        query="q",
        snippets=[Snippet(file_path="doc.txt", span=(10, 20))],
    )
    result = QAResult(
        qa_gt=ground_truth,
        retrieved_snippets=[
            RetrievedSnippet(file_path="doc.txt", span=(0, 15), score=1.0),
            RetrievedSnippet(file_path="doc.txt", span=(12, 25), score=0.5),
        ],
    )

    assert result.precision == 10 / 25
    assert result.recall == 1.0
