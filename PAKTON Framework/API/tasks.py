"""Celery tasks; messages contain identifiers, never document bytes."""

from __future__ import annotations

import traceback
import re
import hashlib
from pathlib import Path

from celery import Celery

from .config import Config
from .database import DocumentProcessingJob, ResearchJob, SessionLocal, StoredChunk, StoredDocument
from .response_template import create_task_response
from .logger import logger
from .core.direct_context import read_direct_source


celery_app = Celery(
    Config.SERVICE_NAME,
    broker=Config.CELERY_BROKER_URL,
    backend=Config.CELERY_RESULT_BACKEND,
)
celery_app.conf.task_routes = Config.TASK_ROUTES
celery_app.conf.worker_hijack_root_logger = False


def _db():
    return SessionLocal()


def _tool_calling_status(result: dict) -> dict:
    """Expose only a normalized Tool Calling status in task results."""
    enabled = bool(result.get("tool_calling_enabled", False))
    used = bool(result.get("tool_calling_used", False)) if enabled else False
    reason = result.get("tool_calling_fallback_reason") if enabled and not used else None
    return {
        "enabled": enabled,
        "used": used,
        "fallback_reason": str(reason) if reason else None,
    }


def _direct_documents(db, document_ids: list[str], max_chars: int):
    """Build deterministic full-document context from persisted parse artifacts."""
    from Researcher.types import Document

    documents = []
    context_info = []
    rows = (
        db.query(StoredDocument)
        .filter(
            StoredDocument.document_id.in_(document_ids),
            StoredDocument.processing_status == "ready",
        )
        .order_by(StoredDocument.document_id.asc())
        .all()
    )
    for row in rows:
        source, source_hash = read_direct_source(row)
        limit = max_chars if max_chars > 0 else len(source)
        content = source[:limit]
        truncated = len(content) < len(source)
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": row.file_name,
                    "title": row.title,
                    "retriever": "direct",
                    "context_source": "full_document",
                    "document_id": row.document_id,
                    "locator": {},
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "source_content_sha256": source_hash,
                    "context_truncated": truncated,
                },
            )
        )
        context_info.append(
            {
                "document_id": row.document_id,
                "source": row.file_name,
                "source_document_chars": len(source),
                "context_chars": len(content),
                "context_truncated": truncated,
                "context_overflow": truncated,
                "context_variant": "direct_truncated_document" if truncated else "direct_full_document",
            }
        )
    if not documents:
        raise ValueError("No ready documents remain in the frozen Session scope")
    return documents, context_info


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.index_document", bind=True, max_retries=3)
def async_index_document(self, document_id: str, processing_job_id: str | None = None):
    """Parse, chunk, embed and persist one document by ID."""
    db = _db()
    try:
        document = db.get(StoredDocument, document_id)
        if document is None:
            raise ValueError("document does not exist")
        processing_job = db.get(DocumentProcessingJob, processing_job_id) if processing_job_id else None
        from API.core.documents import parse_and_chunk

        document.processing_status = "processing"
        document.processing_stage = "parsing"
        if processing_job is not None:
            processing_job.status = "processing"
            processing_job.stage = "parsing"
            processing_job.attempt_count += 1
        db.commit()
        record, parsed, chunks, _ = parse_and_chunk(
            document.storage_key, session_id=document.session_id, title=document.title
        )
        document.file_sha256 = record.file_sha256
        artifact_path = Path(document.storage_key).with_name("parsed.json")
        artifact_path.write_text(parsed.model_dump_json(), encoding="utf-8")
        document.parsed_artifact_key = str(artifact_path)
        document.parser_backend = parsed.parser_backend
        document.parser_version = parsed.parser_version
        document.embedding_model = chunks[0].embedding_model if chunks else "BAAI/bge-m3"
        document.embedding_revision = chunks[0].embedding_revision if chunks else ""
        document.chunk_count = len(chunks)
        document.processing_status = "ready"
        document.processing_stage = "completed"
        if processing_job is not None:
            processing_job.status = "completed"
            processing_job.stage = "completed"
        db.query(StoredChunk).filter(StoredChunk.document_id == document_id).delete()
        for chunk in chunks:
            db.add(
                StoredChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=document_id,
                    source_section_id=chunk.source_section_id,
                    parent_section_id=chunk.parent_section_id,
                    chunk_type=chunk.chunk_type,
                    ordinal=chunk.ordinal,
                    page_content=chunk.page_content,
                    normalized_text=chunk.normalized_text,
                    search_tokens=chunk.search_tokens,
                    heading_path=chunk.heading_path,
                    locator=chunk.locator.model_dump(mode="json"),
                    context_metadata=chunk.context_metadata,
                    content_sha256=chunk.content_sha256,
                    embedding_model=chunk.embedding_model,
                    embedding_revision=chunk.embedding_revision,
                    embedding=chunk.embedding,
                )
            )
        db.commit()
        return create_task_response("SUCCESS", self.request.id, "Indexing Document completed")
    except Exception as exc:
        db.rollback()
        logger.error("Document indexing failed: %s\n%s", exc, traceback.format_exc())
        failed_document = db.get(StoredDocument, document_id)
        if failed_document is not None:
            failed_document.processing_status = "unreadable"
            failed_document.processing_stage = "completed"
        failed_job = db.get(DocumentProcessingJob, processing_job_id) if processing_job_id else None
        if failed_job is not None:
            failed_job.status = "failed" if self.request.retries >= self.max_retries else "retrying"
            failed_job.error_message = str(exc)
            db.commit()
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"Failed to index document: {exc}")
    finally:
        db.close()


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.research", bind=True, max_retries=3)
def async_research(self, job_id: str):
    """Run one frozen ResearchJob; the Celery message contains only its ID."""
    db = _db()
    try:
        job = db.get(ResearchJob, job_id)
        if job is None:
            raise ValueError("research job does not exist")
        job.status = "processing"
        job.celery_task_id = self.request.id or ""
        db.commit()

        from Researcher import Researcher
        from Researcher.citations import materialize_citations

        options = dict(job.search_config or {})
        context_info = []
        if job.context_mode == "full_document":
            documents, context_info = _direct_documents(
                db,
                list(job.scope_document_ids or []),
                int(job.context_limit_chars or Config.DIRECT_CONTEXT_MAX_CHARS),
            )
            result = Researcher(config=dict(job.agent_config or {})).answer_documents(
                query=job.question,
                instructions=job.instructions,
                documents=documents,
                config={"return_chunks": False},
            )
            raw_response = str(result.get("response", "") or "")
            # Direct context is assembled from server-read parse artifacts and
            # is validated against the same canonical source before citation use.
            response = materialize_citations(
                raw_response,
                documents,
                db=db,
                session_id=job.session_id,
                job_id=job.job_id,
                scope_document_ids=job.scope_document_ids or [],
            )
        else:
            options["mode"] = job.retrieval_mode
            options["scope_document_ids"] = list(job.scope_document_ids or [])
            options["defer_citations"] = True
            if job.retrieval_mode not in {"vector", "bm25", "hybrid"}:
                raise ValueError("mode must be one of: vector, bm25, hybrid")
            result = Researcher(config=dict(job.agent_config or {})).search(
                query=job.question,
                instructions=job.instructions,
                config=options,
                session_id=job.session_id,
            )
            documents = result.get("responseContext", []) or []
            raw_response = str(result.get("response", "") or "")
            response = materialize_citations(
                raw_response,
                documents,
                db=db,
                session_id=job.session_id,
                job_id=job.job_id,
                scope_document_ids=job.scope_document_ids or [],
            )
        chunks = []
        include_chunks = (
            bool((job.agent_config or {}).get("return_chunks", False))
            if job.context_mode == "full_document"
            else bool(options.get("return_chunks", False))
        )
        if include_chunks:
            chunks = [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in documents
            ]
        data = {
            "response": response,
            "chunks": chunks,
            "tool_calling": _tool_calling_status(result),
        }
        if job.context_mode == "full_document":
            data["context_metadata"] = {
                "context_source": "full_document",
                "context_limit_chars": int(job.context_limit_chars or Config.DIRECT_CONTEXT_MAX_CHARS),
                "documents": context_info,
            }
        job.retrieval_snapshot = [
            {
                "index": index,
                "chunk_id": doc.metadata.get("chunk_id"),
                "document_id": doc.metadata.get("document_id"),
                "locator": doc.metadata.get("locator") or {},
                "content_sha256": doc.metadata.get("content_sha256", ""),
                "context_mode": job.context_mode,
            }
            for index, doc in enumerate(documents, 1)
        ]
        invalid_numbers = sorted(
            set(re.findall(r"\[(\d+)\]", raw_response))
            - set(re.findall(r"\[(\d+)\]", response))
        )
        job.result_json = data
        job.status = "completed"
        job.error_message = (
            f"invalid citations removed: {', '.join(invalid_numbers)}"
            if invalid_numbers else ""
        )
        db.commit()
        return create_task_response(
            "SUCCESS", self.request.id, "Research completed",
            data=data,
        )
    except Exception as exc:
        db.rollback()
        logger.error("Research failed: %s\n%s", exc, traceback.format_exc())
        job = db.get(ResearchJob, job_id)
        if job is not None:
            job.status = "failed" if self.request.retries >= self.max_retries else "retrying"
            job.error_message = str(exc)
            db.commit()
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"Failed to research: {exc}")
    finally:
        db.close()


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.process_query", bind=True, max_retries=3)
def async_process_query(self, query: str, thread_id: str | None = None, config: dict | None = None, user_email: str | None = None, session_id: str | None = None):
    """Compatibility alias for the old query task."""
    try:
        from Researcher import Researcher

        options = dict(config or {})
        mode = options.get("mode", "hybrid")
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        result = Researcher(config=options).search(
            query=query,
            config=options,
            session_id=session_id,
        )
        chunks = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in result.get("responseContext", [])
        ] if options.get("return_chunks", False) else []
        return create_task_response(
            "SUCCESS", self.request.id, "Research completed",
            data={
                "response": result.get("response", ""),
                "chunks": chunks,
                "tool_calling": _tool_calling_status(result),
            },
        )
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"Failed to research: {exc}")


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.interrogation", bind=True, max_retries=3)
def async_interrogation(self, userQuery: str, userContext: str = "", userInstructions: str = "", session_id: str | None = None):
    """Compatibility task: the old iterative workflow is now a direct model call."""
    try:
        from Interrogator import Interrogator

        result = Interrogator({}).interrogation(userQuery, userContext, userInstructions)
        return create_task_response("SUCCESS", self.request.id, "Interrogation completed", data=result)
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"Failed to interrogate: {exc}")
