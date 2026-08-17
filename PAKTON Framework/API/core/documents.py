"""PAKTON document service backed by the LexTrace parser/chunker code."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

from API.core.lextrace_documents.chunker import DocumentChunker
from API.core.lextrace_documents.docling_v2 import DoclingV2Parser, build_v2_structure
from API.core.lextrace_documents.embeddings import BgeM3TextModel
from API.core.lextrace_documents.models import DocumentRecord
from API.core.lextrace_documents.normalizer import DocumentNormalizer


def document_chunking_settings() -> tuple[str, int, int]:
    """Resolve evaluation overrides while preserving production defaults."""
    parser_mode = os.getenv("PAKTON_DOCUMENT_PARSER", "structural").strip().lower()
    if parser_mode not in {"structural", "naive"}:
        raise ValueError("PAKTON_DOCUMENT_PARSER must be structural or naive")
    chunk_size = int(os.getenv("PAKTON_CHUNK_SIZE", "500"))
    chunk_overlap = int(os.getenv("PAKTON_CHUNK_OVERLAP", "100"))
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("PAKTON_CHUNK_OVERLAP must satisfy 0 <= overlap < chunk size")
    return parser_mode, chunk_size, chunk_overlap


def parse_and_chunk(path: str | Path, *, session_id: str, title: str = ""):
    """Parse one English document and return LexTrace records/chunks."""
    source = Path(path)
    extension = source.suffix.lower().lstrip(".")
    if extension not in {"pdf", "docx", "txt"}:
        raise ValueError("Only .pdf, .docx and .txt are supported")
    content = source.read_bytes()
    document_id = f"document-{uuid.uuid4().hex[:20]}"
    parser_mode, chunk_size, chunk_overlap = document_chunking_settings()
    record = DocumentRecord(
        document_id=document_id,
        title=title.strip() or source.stem,
        file_name=source.name,
        media_type="application/octet-stream",
        extension=extension,
        size_bytes=len(content),
        file_sha256=hashlib.sha256(content).hexdigest(),
        storage_key=str(source),
        requested_parser_mode=parser_mode,
        effective_parser_mode=parser_mode,
    )
    revision = os.getenv("BGE_M3_REVISION", "")
    if not revision:
        raise ValueError("BGE_M3_REVISION must be configured for document indexing")
    model = BgeM3TextModel(
        revision=revision,
        device=os.getenv("BGE_DEVICE", "cpu"),
        batch_size=int(os.getenv("BGE_BATCH_SIZE", "4")),
    )
    parsed = DocumentNormalizer().normalize(DoclingV2Parser().parse(record, source))
    chunker = DocumentChunker(model, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if parser_mode == "naive":
        chunks = chunker.build_naive(record, parsed).chunks
    else:
        chunks = chunker.build_structural(record, parsed, build_v2_structure(parsed)).chunks
    return record, parsed, chunks, session_id


__all__ = ["document_chunking_settings", "parse_and_chunk"]
