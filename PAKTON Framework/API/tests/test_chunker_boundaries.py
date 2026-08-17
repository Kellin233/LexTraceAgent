from API.core.lextrace_documents.chunker import DocumentChunker
from API.core.documents import document_chunking_settings


class _Model:
    model_name = "test"
    revision = "test"


def test_matrix_chunking_environment_preserves_production_defaults(monkeypatch):
    for key in ("PAKTON_DOCUMENT_PARSER", "PAKTON_CHUNK_SIZE", "PAKTON_CHUNK_OVERLAP"):
        monkeypatch.delenv(key, raising=False)
    assert document_chunking_settings() == ("structural", 500, 100)
    monkeypatch.setenv("PAKTON_DOCUMENT_PARSER", "naive")
    monkeypatch.setenv("PAKTON_CHUNK_SIZE", "1000")
    monkeypatch.setenv("PAKTON_CHUNK_OVERLAP", "0")
    assert document_chunking_settings() == ("naive", 1000, 0)


def test_recursive_slices_do_not_start_inside_words():
    chunker = DocumentChunker(_Model(), chunk_size=500, chunk_overlap=100)
    text = " ".join(f"contractualword{index}" for index in range(500))
    slices = chunker._recursive_slices(text)

    assert slices
    assert all(end - start <= 500 for start, end in slices)
    assert all(text[start:end] for start, end in slices)
    assert all(
        start == 0
        or not (
            text[start - 1].isalnum()
            and text[start].isalnum()
        )
        for start, _ in slices
    )
    assert all(
        end == len(text)
        or not (text[end - 1].isalnum() and text[end].isalnum())
        for _, end in slices
    )


def test_long_token_fallback_is_bounded_and_covers_text():
    chunker = DocumentChunker(_Model(), chunk_size=500, chunk_overlap=100)
    text = "x" * 2500
    slices = chunker._recursive_slices(text)
    assert slices[-1][1] == len(text)
    assert all(end - start <= 500 for start, end in slices)
    assert set().union(*(set(range(start, end)) for start, end in slices)) == set(range(len(text)))
