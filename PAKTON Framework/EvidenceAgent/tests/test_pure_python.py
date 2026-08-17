import hashlib
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

from EvidenceAgent.agent import _citation_id
from EvidenceAgent.citations import _citation_quote, materialize_citations
from EvidenceAgent.graph.nodes.response_generator import generate_response
from EvidenceAgent.types import Document
from EvidenceAgent.utils import format_documents


def test_document_and_context_format():
    value = Document("clause text", {"source": "contract.pdf", "title": "Contract", "retriever": "vector"})
    assert '<Document index="1" href="contract.pdf" title="Contract" retriever="vector"/>' in format_documents([value])


def test_citation_is_server_materialized():
    value = Document("exact source quote", {"title": "Contract", "locator": {"page": 2}, "heading_path": ["5.2"]})
    result = materialize_citations("Answer [1] [99]", [value])
    assert "[1]" in result and "[99]" not in result and "exact source quote" in result


def test_citation_rejection_records_structured_reason():
    value = Document(
        "some text",
        {"document_id": "doc-1", "chunk_id": "c-1", "locator": {}},
    )
    diagnostics: list[dict] = []
    result = materialize_citations(
        "Answer [1]",
        [value],
        db=None,
        session_id="session-1",
        scope_document_ids=["doc-other"],
        diagnostics=diagnostics,
    )
    assert result == "Answer "
    assert len(diagnostics) == 2
    entry = diagnostics[0]
    assert entry["stage"] == "validation"
    assert entry["reason_code"] == "scope_mismatch"
    assert entry["citation_number"] == 1
    assert entry["document_id"] == "doc-1"
    # The same citation also becomes a dangling reference after the document is
    # rejected; both causes are observable.
    assert diagnostics[1]["stage"] == "reference"
    assert diagnostics[1]["reason_code"] == "not_in_candidate_set"


def test_citation_missing_reference_is_structured():
    value = Document("valid content", {"title": "Contract", "locator": {}})
    diagnostics: list[dict] = []
    result = materialize_citations("Answer [1] ghost [99]", [value], diagnostics=diagnostics)
    assert "[1]" in result
    assert "[99]" not in result
    reference_entries = [entry for entry in diagnostics if entry["stage"] == "reference"]
    assert len(reference_entries) == 1
    assert reference_entries[0]["reason_code"] == "not_in_candidate_set"
    assert reference_entries[0]["citation_number"] == 99


def test_citation_valid_produces_no_diagnostics():
    value = Document("valid content", {"title": "Contract", "locator": {}})
    diagnostics: list[dict] = []
    result = materialize_citations("Answer [1]", [value], diagnostics=diagnostics)
    assert "[1]" in result
    assert diagnostics == []


def test_citation_content_hash_mismatch_is_structured():
    value = Document(
        "inconsistent content",
        {
            "document_id": "doc-1",
            "chunk_id": "c-1",
            "locator": {},
            "content_sha256": hashlib.sha256(b"totally different").hexdigest(),
        },
    )
    diagnostics: list[dict] = []
    result = materialize_citations(
        "Answer [1]",
        [value],
        db=None,
        session_id="session-1",
        diagnostics=diagnostics,
    )
    assert result == "Answer "
    assert diagnostics[0]["stage"] == "validation"
    assert diagnostics[0]["reason_code"] == "content_hash_mismatch"


def test_response_uses_plain_messages():
    class FakeModel:
        def complete(self, messages, **kwargs):
            assert all(isinstance(message, dict) for message in messages)
            return "Answer [1]"

    state = {
        "query": "question",
        "responseContext": [Document("context", {"title": "Contract", "retriever": "vector"})],
        "config": {},
    }
    with patch("EvidenceAgent.graph.nodes.response_generator.get_default_llm", return_value=FakeModel()):
        assert generate_response(state)["response"] == "Answer [1]"


def test_response_injects_instructions_without_changing_legal_mode():
    class FakeModel:
        def complete(self, messages, **kwargs):
            assert messages[0]["role"] == "system"
            assert "Task-specific instructions" in messages[1]["content"]
            assert "answer briefly" in messages[1]["content"]
            return "Answer [1]"

    state = {
        "query": "question",
        "instructions": "answer briefly",
        "responseContext": [Document("context", {"title": "Contract"})],
        "config": {},
    }
    with patch("EvidenceAgent.graph.nodes.response_generator.get_default_llm", return_value=FakeModel()):
        assert generate_response(state)["response"] == "Answer [1]"


def test_contractnli_response_mode_uses_strict_classification_prompt():
    class FakeModel:
        def complete(self, messages, **kwargs):
            assert "ContractNLI classification task" in messages[0]["content"]
            assert "Final classification: entailment" in messages[1]["content"]
            assert "Final classification: contradiction" in messages[1]["content"]
            return "Final classification: neutral"

    state = {
        "query": "Classify the hypothesis",
        "instructions": "Use only the supplied contract context.",
        "responseContext": [Document("context", {"title": "Contract"})],
        "response_mode": "contractnli_classification",
        "config": {},
    }
    with patch("EvidenceAgent.graph.nodes.response_generator.get_default_llm", return_value=FakeModel()):
        assert generate_response(state)["response"] == "Final classification: neutral"


def test_citation_quote_is_bounded_and_keeps_boundaries():
    short = "short text"
    assert _citation_quote(short) == short
    sentence = "A complete sentence. " + "x" * 240
    quote = _citation_quote(sentence)
    assert quote == "A complete sentence."
    assert quote in sentence and len(quote) <= 240
    words = "word " * 100
    quote = _citation_quote(words)
    assert quote in words and len(quote) <= 240 and not quote.endswith(" ")


def test_citation_id_prefers_chunk_then_document():
    assert _citation_id(Document("x", {"chunk_id": "c", "document_id": "d"})) == "c"
    assert _citation_id(Document("x", {"document_id": "d"})) == "d"
    assert _citation_id(Document("x", {})) == ""


def test_full_document_citation_uses_canonical_source(tmp_path, monkeypatch):
    from EvidenceAgent.citations import materialize_citations

    class StoredDocument:
        pass

    class ResearchJob:
        pass

    database = types.ModuleType("API.database")
    database.StoredDocument = StoredDocument
    database.ResearchJob = ResearchJob
    monkeypatch.setitem(sys.modules, "API.database", database)

    source = "canonical source text"
    artifact = tmp_path / "parsed.json"
    artifact.write_text(json.dumps({"source_text": source}), encoding="utf-8")
    stored = SimpleNamespace(
        document_id="doc-1",
        session_id="session-1",
        processing_status="ready",
        parsed_artifact_key=str(artifact),
        extension="pdf",
        storage_key="",
        file_name="contract.pdf",
        title="Contract",
    )
    job = SimpleNamespace(job_id="job-1", session_id="session-1", scope_document_ids=["doc-1"])

    class FakeDB:
        def get(self, model, key):
            if model is StoredDocument and key == "doc-1":
                return stored
            if model is ResearchJob and key == "job-1":
                return job
            return None

    content = source[:10]
    document = Document(
        content,
        {
            "context_source": "full_document",
            "document_id": "doc-1",
            "locator": {},
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "source_content_sha256": hashlib.sha256(source.encode()).hexdigest(),
        },
    )
    result = materialize_citations(
        "Answer [1]",
        [document],
        db=FakeDB(),
        session_id="session-1",
        job_id="job-1",
        scope_document_ids=["doc-1"],
    )
    assert '[1] "contract.pdf"' in result
    assert '"canonical"' in result
