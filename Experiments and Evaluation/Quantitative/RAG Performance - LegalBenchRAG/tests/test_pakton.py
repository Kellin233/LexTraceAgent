import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "legalbenchrag"))

from legalbenchrag.benchmark_types import Document
from legalbenchrag.methods.pakton import PAKTON, find_unique_substring_position


def _method() -> PAKTON:
    return PAKTON(client=object())


def test_snippet_requires_known_document_id() -> None:
    method = _method()
    method.documents = {
        "a.txt": Document(file_path="a.txt", content="alpha target"),
        "b.txt": Document(file_path="b.txt", content="unrelated target"),
    }
    method.document_ids = {"doc-a": "a.txt", "doc-b": "b.txt"}
    method.last_ingested_document = "b.txt"

    assert method._snippet({"page_content": "target", "metadata": {}}, 1) is None
    assert method._snippet(
        {"page_content": "target", "metadata": {"document_id": "missing"}}, 1
    ) is None

    method.document_ids["doc-a"] = "removed.txt"
    assert method._snippet(
        {"page_content": "target", "metadata": {"document_id": "doc-a"}}, 1
    ) is None


def test_snippet_uses_chunk_document_id_not_last_document() -> None:
    method = _method()
    method.documents = {
        "a.txt": Document(file_path="a.txt", content="alpha target"),
        "b.txt": Document(file_path="b.txt", content="unrelated target"),
    }
    method.document_ids = {"doc-a": "a.txt", "doc-b": "b.txt"}
    method.last_ingested_document = "b.txt"

    snippet = method._snippet(
        {"page_content": "target", "metadata": {"document_id": "doc-a"}}, 1
    )

    assert snippet is not None
    assert snippet.file_path == "a.txt"
    assert snippet.span == (6, 12)


def test_snippet_keeps_valid_locator_fast_path() -> None:
    method = _method()
    method.documents = {"a.txt": Document(file_path="a.txt", content="alpha target")}
    method.document_ids = {"doc-a": "a.txt"}

    snippet = method._snippet(
        {
            "page_content": "target",
            "metadata": {
                "document_id": "doc-a",
                "locator": {"character_start": 6, "character_end": 12},
            },
        },
        1,
    )

    assert snippet is not None
    assert snippet.span == (6, 12)


def test_snippet_does_not_search_other_documents_on_fallback() -> None:
    method = _method()
    method.documents = {
        "a.txt": Document(file_path="a.txt", content="document a"),
        "b.txt": Document(file_path="b.txt", content="shared target"),
    }
    method.document_ids = {"doc-a": "a.txt", "doc-b": "b.txt"}

    assert method._snippet(
        {"page_content": "target", "metadata": {"document_id": "doc-a"}}, 1
    ) is None


def test_snippet_maps_normalized_fallback_span_to_source() -> None:
    method = _method()
    source = "Header\nalpha   beta\r\nTail"
    method.documents = {"a.txt": Document(file_path="a.txt", content=source)}
    method.document_ids = {"doc-a": "a.txt"}

    snippet = method._snippet(
        {
            "page_content": "alpha beta",
            "metadata": {"document_id": "doc-a", "locator": {}},
        },
        1,
    )

    assert snippet is not None
    assert snippet.span == (7, 19)
    assert " ".join(source[snippet.span[0] : snippet.span[1]].split()) == "alpha beta"


def test_unique_position_supports_whitespace_normalization() -> None:
    source = "Header\nalpha   beta\r\nTail"
    chunk = "alpha beta"

    start = find_unique_substring_position(source, chunk)

    assert start == source.index("alpha")
    assert " ".join(source[start : source.index("Tail")].split()) == "alpha beta"


def test_unique_position_rejects_ambiguous_matches() -> None:
    assert find_unique_substring_position("prefix foo middle foo suffix", "foo") == -1


def test_unique_position_handles_empty_chunk() -> None:
    assert find_unique_substring_position("source", "") == -1
