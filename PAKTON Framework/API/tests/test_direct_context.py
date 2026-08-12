import hashlib
import json
from types import SimpleNamespace

from API.core.direct_context import read_direct_source


def test_read_direct_source_prefers_source_text_and_recomputes_hash(tmp_path):
    artifact = tmp_path / "parsed.json"
    artifact.write_text(
        json.dumps({"source_text": "canonical source", "complete_source_text": "fallback"}),
        encoding="utf-8",
    )
    document = SimpleNamespace(
        document_id="doc-1",
        parsed_artifact_key=str(artifact),
        extension="pdf",
        storage_key="",
    )
    source, digest = read_direct_source(document)
    assert source == "canonical source"
    assert digest == hashlib.sha256(source.encode()).hexdigest()


def test_read_direct_source_uses_txt_storage_when_artifact_has_no_source(tmp_path):
    artifact = tmp_path / "parsed.json"
    artifact.write_text("{}", encoding="utf-8")
    source_file = tmp_path / "source.txt"
    source_file.write_text("plain text", encoding="utf-8")
    document = SimpleNamespace(
        document_id="doc-2",
        parsed_artifact_key=str(artifact),
        extension="txt",
        storage_key=str(source_file),
    )
    source, _ = read_direct_source(document)
    assert source == "plain text"
