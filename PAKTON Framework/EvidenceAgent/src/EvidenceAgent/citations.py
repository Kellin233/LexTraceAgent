"""Server-side citation materialization for PAKTON's existing [n] format."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from EvidenceAgent.types import Document
from EvidenceAgent.utils import logger

_CITATION = re.compile(r"\[(\d+)\]")

# Stable machine-readable codes for citation rejections.  Prose reasons are
# mapped here so telemetry and task payloads stay comparable across versions.
REASON_CODES = {
    "document outside research scope": "scope_mismatch",
    "content hash mismatch": "content_hash_mismatch",
    "invalid locator": "invalid_locator",
    "missing citation identity": "missing_identity",
    "missing content hash": "missing_hash",
    "missing source content hash": "missing_hash",
    "research job/session mismatch": "job_session_mismatch",
    "document outside research job scope": "scope_mismatch",
    "chunk is not in the current session": "chunk_not_found",
    "chunk is outside the research job scope": "scope_mismatch",
    "stored chunk hash mismatch": "stored_hash_mismatch",
    "retrieved content does not match stored chunk": "stored_content_mismatch",
    "citation validation failed": "exception",
    "canonical document not found": "not_found",
    "canonical job/session mismatch": "job_session_mismatch",
    "canonical source hash mismatch": "source_hash_mismatch",
    "canonical content mismatch": "content_mismatch",
    "canonical stored chunk not found": "chunk_not_found",
    "citation is not in the final context": "not_in_candidate_set",
}
FALLBACK_REASON_CODE = "invalid"


def _reason_code(reason: str) -> str:
    return REASON_CODES.get(reason, FALLBACK_REASON_CODE)


def _record_rejection(
    diagnostics: list[dict[str, Any]] | None,
    *,
    stage: str,
    reason: str,
    citation_number: int | None = None,
    document_index: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if diagnostics is None:
        return
    entry = {
        "stage": stage,
        "reason_code": _reason_code(reason),
        "reason": reason,
        "citation_number": citation_number,
        "document_index": document_index,
        "document_id": (metadata or {}).get("document_id"),
        "chunk_id": (metadata or {}).get("chunk_id"),
    }
    diagnostics.append(entry)
    logger.warning("Citation rejected: %s", entry)


def _citation_quote(page_content: str, limit: int = 240) -> str:
    """Return a bounded, unchanged prefix that is always an original substring."""
    if len(page_content) <= limit:
        return page_content.rstrip()
    prefix = page_content[:limit]
    boundaries = ".!?。！？；;"
    end = max((prefix.rfind(mark) + 1 for mark in boundaries), default=0)
    if not end:
        whitespace = max(prefix.rfind(" "), prefix.rfind("\t"), prefix.rfind("\n"))
        end = whitespace if whitespace > 0 else limit
    return page_content[:end].rstrip()


def _valid_locator(locator: dict[str, Any]) -> bool:
    for key, minimum in (("page", 1), ("paragraph_index", 0), ("table_index", 0), ("character_start", 0), ("character_end", 0)):
        value = locator.get(key)
        if value is not None and (not isinstance(value, int) or value < minimum):
            return False
    start, end = locator.get("character_start"), locator.get("character_end")
    return start is None or end is None or start <= end


def _valid_document(
    document: Document,
    *,
    db: Any = None,
    session_id: str | None = None,
    job_id: str | None = None,
    scope_document_ids: set[str] | None = None,
) -> tuple[bool, str]:
    """Validate a retrieved chunk before using it as a server citation."""
    metadata = document.metadata or {}
    document_id = metadata.get("document_id")
    chunk_id = metadata.get("chunk_id")
    if scope_document_ids is not None and document_id not in scope_document_ids:
        return False, "document outside research scope"
    expected_hash = metadata.get("content_sha256")
    if expected_hash and hashlib.sha256(document.page_content.encode("utf-8")).hexdigest() != expected_hash:
        return False, "content hash mismatch"
    locator = metadata.get("locator") or {}
    if not isinstance(locator, dict) or not _valid_locator(locator):
        return False, "invalid locator"
    start, end = locator.get("character_start"), locator.get("character_end")
    if start is not None or end is not None:
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
            return False, "invalid locator"
    if db is None:
        return True, ""
    if not document_id or not session_id:
        return False, "missing citation identity"
    if not expected_hash:
        return False, "missing content hash"
    if metadata.get("context_source") == "full_document":
        if not metadata.get("source_content_sha256"):
            return False, "missing source content hash"
        return True, ""
    if not chunk_id:
        return False, "missing citation identity"
    try:
        from API.database import ResearchJob, StoredChunk, StoredDocument

        if job_id:
            job = db.get(ResearchJob, job_id)
            if job is None or job.session_id != session_id:
                return False, "research job/session mismatch"
            if document_id not in set(job.scope_document_ids or []):
                return False, "document outside research job scope"

        row = (
            db.query(StoredChunk, StoredDocument)
            .join(StoredDocument, StoredDocument.document_id == StoredChunk.document_id)
            .filter(
                StoredChunk.chunk_id == chunk_id,
                StoredChunk.document_id == document_id,
                StoredDocument.session_id == session_id,
                StoredDocument.processing_status == "ready",
            )
            .first()
        )
        if row is None:
            return False, "chunk is not in the current session"
        chunk, stored_document = row
        if scope_document_ids is not None and stored_document.document_id not in scope_document_ids:
            return False, "chunk is outside the research job scope"
        if chunk.content_sha256 != hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest():
            return False, "stored chunk hash mismatch"
        if chunk.content_sha256 != expected_hash or chunk.page_content != document.page_content:
            return False, "retrieved content does not match stored chunk"
    except Exception:
        return False, "citation validation failed"
    return True, ""


def _canonical_full_document(
    document: Document,
    db: Any,
    session_id: str,
    *,
    job_id: str | None = None,
    scope_document_ids: set[str] | None = None,
) -> tuple[Document | None, str]:
    """Canonicalize a direct context from the persisted source artifact.

    Returns ``(document, reason)`` where ``reason`` is non-empty when the
    document is ``None`` (fail-closed with an observable cause).
    """
    try:
        from API.core.direct_context import read_direct_source
        from API.database import StoredDocument

        metadata = document.metadata or {}
        document_id = metadata.get("document_id")
        stored = db.get(StoredDocument, document_id)
        if (
            stored is None
            or stored.document_id != document_id
            or stored.session_id != session_id
            or stored.processing_status != "ready"
        ):
            return None, "canonical document not found"
        if scope_document_ids is not None and document_id not in scope_document_ids:
            return None, "document outside research scope"
        if job_id:
            from API.database import ResearchJob

            job = db.get(ResearchJob, job_id)
            if (
                job is None
                or job.session_id != session_id
                or document_id not in set(job.scope_document_ids or [])
            ):
                return None, "canonical job/session mismatch"

        source, source_hash = read_direct_source(stored)
        if metadata.get("source_content_sha256") != source_hash:
            return None, "canonical source hash mismatch"
        content = document.page_content
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if metadata.get("content_sha256") != content_hash or not source.startswith(content):
            return None, "canonical content mismatch"

        canonical_metadata = dict(metadata)
        canonical_metadata.update(
            {
                "source": stored.file_name,
                "title": stored.title,
                "document_id": stored.document_id,
                "locator": {},
                "content_sha256": content_hash,
                "source_content_sha256": source_hash,
            }
        )
        return (
            Document(page_content=source[: len(content)], metadata=canonical_metadata),
            "",
        )
    except Exception as exc:
        return None, f"citation validation failed: {type(exc).__name__}: {exc}"


def _canonical_document(
    document: Document,
    db: Any,
    session_id: str,
    *,
    job_id: str | None = None,
    scope_document_ids: set[str] | None = None,
) -> tuple[Document | None, str]:
    """Use only title, locator and text read back from PostgreSQL/artifacts.

    Returns ``(document, reason)`` where ``reason`` is non-empty when the
    document is ``None`` (fail-closed with an observable cause).
    """
    if (document.metadata or {}).get("context_source") == "full_document":
        return _canonical_full_document(
            document,
            db,
            session_id,
            job_id=job_id,
            scope_document_ids=scope_document_ids,
        )
    try:
        from API.database import StoredChunk, StoredDocument

        row = (
            db.query(StoredChunk, StoredDocument)
            .join(StoredDocument, StoredDocument.document_id == StoredChunk.document_id)
            .filter(
                StoredChunk.chunk_id == document.metadata.get("chunk_id"),
                StoredChunk.document_id == document.metadata.get("document_id"),
                StoredDocument.session_id == session_id,
                StoredDocument.processing_status == "ready",
            )
            .first()
        )
        if row is None:
            return None, "canonical stored chunk not found"
        chunk, stored = row
        if not isinstance(chunk.locator, dict) or not _valid_locator(chunk.locator):
            return None, "invalid locator"
        metadata = dict(document.metadata)
        metadata.update(
            {
                "source": stored.file_name,
                "title": stored.title,
                "document_id": stored.document_id,
                "chunk_id": chunk.chunk_id,
                "locator": chunk.locator or {},
                "heading_path": chunk.heading_path or [],
                "content_sha256": chunk.content_sha256,
            }
        )
        return Document(page_content=chunk.page_content, metadata=metadata), ""
    except Exception as exc:
        return None, f"citation validation failed: {type(exc).__name__}: {exc}"


def materialize_citations(
    answer: str,
    documents: list[Document],
    *,
    db: Any = None,
    session_id: str | None = None,
    job_id: str | None = None,
    scope_document_ids: list[str] | set[str] | None = None,
    diagnostics: list[dict[str, Any]] | None = None,
) -> str:
    if not answer:
        return answer
    scope = set(scope_document_ids) if scope_document_ids is not None else None
    valid: dict[str, Document] = {}
    for index, document in enumerate(documents, 1):
        ok, reason = _valid_document(
            document,
            db=db,
            session_id=session_id,
            job_id=job_id,
            scope_document_ids=scope,
        )
        if not ok:
            _record_rejection(
                diagnostics,
                stage="validation",
                reason=reason,
                citation_number=index,
                document_index=index,
                metadata=document.metadata,
            )
            continue
        if db is not None:
            canonical, canonical_reason = _canonical_document(
                document,
                db,
                session_id,
                job_id=job_id,
                scope_document_ids=scope,
            )
            if canonical is None:
                _record_rejection(
                    diagnostics,
                    stage="canonicalization",
                    reason=canonical_reason,
                    citation_number=index,
                    document_index=index,
                    metadata=document.metadata,
                )
                continue
            valid[str(index)] = canonical
        else:
            valid[str(index)] = document
    referenced: list[str] = []
    reported_reference: set[str] = set()

    def keep(match: re.Match[str]) -> str:
        number = match.group(1)
        if number not in valid:
            if number not in reported_reference:
                reported_reference.add(number)
                _record_rejection(
                    diagnostics,
                    stage="reference",
                    reason="citation is not in the final context",
                    citation_number=int(number),
                )
            return ""
        if number not in referenced:
            referenced.append(number)
        return match.group(0)

    answer = _CITATION.sub(keep, answer)
    if not referenced:
        return answer
    rows = []
    for number in referenced:
        document = valid[number]
        metadata = document.metadata
        locator = metadata.get("locator") or {}
        heading_path = metadata.get("heading_path") or []
        section = heading_path[-1] if heading_path else ""
        page = locator.get("page")
        location = ", ".join(item for item in (f"Section {section}" if section else "", f"p. {page}" if page else "") if item)
        quote = _citation_quote(document.page_content)
        suffix = f" ({location})" if location else ""
        rows.append(f'[{number}] "{metadata.get("source") or metadata.get("title", "document")}"{suffix}: "{quote}"')
    return answer.rstrip() + "\n\nSources:\n" + "\n".join(rows)


__all__ = ["materialize_citations"]
