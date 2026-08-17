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


def _tool_calling_status(result: dict | None) -> dict:
    """Normalize Tool Calling state without turning missing data into disabled."""
    if not isinstance(result, dict):
        return {"status": "unknown", "reported": False, "enabled": None, "used": None, "fallback_reason": None, "call_count": 0}
    has_enabled = "tool_calling_enabled" in result or "tool_calling" in result
    nested = result.get("tool_calling") if isinstance(result.get("tool_calling"), dict) else {}
    if not has_enabled and not nested:
        return {"status": "unknown", "reported": False, "enabled": None, "used": None, "fallback_reason": None}
    enabled_value = result.get("tool_calling_enabled", nested.get("enabled"))
    used_value = result.get("tool_calling_used", nested.get("used"))
    enabled = bool(enabled_value) if enabled_value is not None else None
    used = (
        False
        if enabled is False
        else bool(used_value) if used_value is not None else None
    )
    reason = result.get("tool_calling_fallback_reason", nested.get("fallback_reason"))
    call_count = int(result.get("tool_call_count", nested.get("call_count", 0)) or 0)
    reported = enabled_value is not None and used_value is not None
    status = "disabled" if enabled is False else ("reported" if reported else "unknown")
    return {
        "enabled": enabled,
        "used": used,
        "fallback_reason": (str(reason) if reason else None) if enabled is not False else None,
        "call_count": call_count,
        "status": status,
        "reported": reported,
    }


def _failure_tool_calling_status(results) -> dict:
    known = [_tool_calling_status(item) for item in (results or []) if isinstance(item, dict)]
    known = [item for item in known if item["reported"]]
    if not known:
        return {"status": "unknown", "reported": False, "enabled": None, "used": None, "fallback_reason": None, "call_count": 0}
    return {
        "status": "partial" if len(known) < len(results or []) else "reported",
        "reported": True,
        "enabled": any(item["enabled"] for item in known),
        "used": any(item["used"] for item in known),
        "fallback_reason": next((item["fallback_reason"] for item in known if item["fallback_reason"]), None),
        "call_count": sum(item.get("call_count", 0) for item in known),
        "per_turn": known,
    }


def _direct_documents(db, document_ids: list[str], max_chars: int):
    """Build deterministic full-document context from persisted parse artifacts."""
    from EvidenceAgent.types import Document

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


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.evidence", bind=True, max_retries=3)
def async_evidence(self, job_id: str):
    """Run one frozen ResearchJob; the Celery message contains only its ID."""
    db = _db()
    try:
        job = db.get(ResearchJob, job_id)
        if job is None:
            raise ValueError("research job does not exist")
        job.status = "processing"
        job.celery_task_id = self.request.id or ""
        db.commit()

        from EvidenceAgent import EvidenceAgent
        from EvidenceAgent.citations import materialize_citations

        options = dict(job.search_config or {})
        citation_diagnostics: list[dict[str, Any]] = []
        context_info = []
        if job.context_mode == "full_document":
            documents, context_info = _direct_documents(
                db,
                list(job.scope_document_ids or []),
                int(job.context_limit_chars or Config.DIRECT_CONTEXT_MAX_CHARS),
            )
            result = EvidenceAgent(config=dict(job.agent_config or {})).answer_documents(
                query=job.question,
                instructions=job.instructions,
                documents=documents,
                config={
                    "return_chunks": False,
                    "response_mode": (job.agent_config or {}).get("response_mode", "legal_rag"),
                },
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
                diagnostics=citation_diagnostics,
            )
        else:
            options["mode"] = job.retrieval_mode
            options["scope_document_ids"] = list(job.scope_document_ids or [])
            options["defer_citations"] = True
            if job.retrieval_mode not in {"vector", "bm25", "hybrid"}:
                raise ValueError("mode must be one of: vector, bm25, hybrid")
            result = EvidenceAgent(config=dict(job.agent_config or {})).search(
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
                diagnostics=citation_diagnostics,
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
            "response_mode": (result or {}).get("response_mode", (job.agent_config or {}).get("response_mode", "legal_rag")),
            "tool_calling": _tool_calling_status(result),
            "queries": list((result or {}).get("queries") or []),
            "tool_call_count": int((result or {}).get("tool_call_count") or 0),
            "tool_selection": (result or {}).get("tool_selection"),
            "tool_calls_trace": (result or {}).get("tool_calls_trace") or [],
            "evidence_stop_reason": (result or {}).get("evidence_stop_reason"),
            "candidate_k": ((result or {}).get("config") or {}).get("candidate_k"),
            "vector_candidate_k": ((result or {}).get("config") or {}).get("vector_candidate_k"),
            "bm25_candidate_k": ((result or {}).get("config") or {}).get("bm25_candidate_k"),
            "hybrid_rrf_top_k": ((result or {}).get("config") or {}).get("hybrid_rrf_top_k"),
            "rerank_top_k": ((result or {}).get("config") or {}).get("rerank_top_k"),
            "context_top_k": ((result or {}).get("config") or {}).get("context_top_k"),
            "query_prompt_profile": ((result or {}).get("config") or {}).get("query_prompt_profile"),
            "evidence_telemetry": (result or {}).get("evidence_telemetry"),
            "citation_validation": {
                "status": "reported" if citation_diagnostics else "clean",
                "accepted_count": len(set(re.findall(r"\[(\d+)\]", response))),
                "rejected_count": len(citation_diagnostics),
                "rejections": citation_diagnostics,
            },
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
            "SUCCESS", self.request.id, "Evidence completed",
            data=data,
        )
    except Exception as exc:
        db.rollback()
        logger.error("EvidenceAgent failed: %s\n%s", exc, traceback.format_exc())
        job = db.get(ResearchJob, job_id)
        if job is not None:
            job.status = "failed" if self.request.retries >= self.max_retries else "retrying"
            job.error_message = str(exc)
            db.commit()
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"EvidenceAgent failed: {exc}")
    finally:
        db.close()


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.process_query", bind=True, max_retries=3)
def async_process_query(self, query: str, thread_id: str | None = None, config: dict | None = None, user_email: str | None = None, session_id: str | None = None):
    """Compatibility alias for the old query task."""
    try:
        from EvidenceAgent import EvidenceAgent

        options = dict(config or {})
        mode = options.get("mode", "hybrid")
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        result = EvidenceAgent(config=options).search(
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
                "response_mode": result.get("response_mode", options.get("response_mode", "legal_rag")),
                "tool_calling": _tool_calling_status(result),
                "queries": list(result.get("queries") or []),
                "tool_call_count": int(result.get("tool_call_count") or 0),
                "candidate_k": (result.get("config") or {}).get("candidate_k"),
                "vector_candidate_k": (result.get("config") or {}).get("vector_candidate_k"),
                "bm25_candidate_k": (result.get("config") or {}).get("bm25_candidate_k"),
                "hybrid_rrf_top_k": (result.get("config") or {}).get("hybrid_rrf_top_k"),
                "rerank_top_k": (result.get("config") or {}).get("rerank_top_k"),
                "context_top_k": (result.get("config") or {}).get("context_top_k"),
                "query_prompt_profile": (result.get("config") or {}).get("query_prompt_profile"),
                "evidence_telemetry": result.get("evidence_telemetry"),
            },
        )
    except Exception as exc:
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response("FAILURE", self.request.id, f"Failed to research: {exc}")


def _json_safe(value):
    """Convert agent values (including EvidenceAgent Documents) to JSON-safe data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump(mode="json"))
        except TypeError:
            return _json_safe(value.model_dump())
    if hasattr(value, "page_content") and hasattr(value, "metadata"):
        return {
            "page_content": str(value.page_content or ""),
            "metadata": _json_safe(dict(value.metadata or {})),
        }
    return str(value)


def _as_document(value, document_type):
    """Normalize a Document-like value returned by an agent."""
    if isinstance(value, document_type):
        return value
    if isinstance(value, dict) and "page_content" in value:
        return document_type(
            page_content=str(value.get("page_content") or ""),
            metadata=dict(value.get("metadata") or {}),
        )
    if hasattr(value, "page_content") and hasattr(value, "metadata"):
        return document_type(
            page_content=str(value.page_content or ""),
            metadata=dict(value.metadata or {}),
        )
    return None


def _dedupe_documents(values, document_type):
    """Preserve final evidence order while removing repeated chunks."""
    documents = []
    seen = set()
    for value in values:
        document = _as_document(value, document_type)
        if document is None:
            continue
        metadata = document.metadata or {}
        chunk_id = metadata.get("chunk_id")
        document_id = metadata.get("document_id")
        content_hash = metadata.get("content_sha256")
        if chunk_id:
            key = ("chunk", str(chunk_id))
        elif content_hash:
            key = ("content", str(document_id or ""), str(content_hash))
        else:
            key = (
                "text",
                str(document_id or ""),
                hashlib.sha256(document.page_content.encode("utf-8")).hexdigest(),
            )
        if key in seen:
            continue
        seen.add(key)
        documents.append(document)
    return documents


def _research_agent_metadata(job):
    """Read ResearchAgent-specific values stored in existing ResearchJob JSON."""
    agent_config = dict(job.agent_config or {})
    search_config = dict(job.search_config or {})
    metadata = {}
    for container in (
        agent_config,
        search_config,
        agent_config.get("_research_agent"),
        search_config.get("_research_agent"),
    ):
        if isinstance(container, dict):
            metadata.update(container)
    return {
        "user_context": metadata.get("user_context", metadata.get("userContext", "")) or "",
        "thread_id": metadata.get("thread_id", metadata.get("threadId")),
        "max_num_turns": int(metadata.get("max_num_turns", 1)),
        "initial_state": metadata.get("initial_state"),
        "state_revision": metadata.get("state_revision"),
        "owner_email": metadata.get("owner_email"),
    }


def _research_agent_tool_status(results):
    """Aggregate EvidenceAgent Tool Calling status while retaining turn detail."""
    statuses = []
    for turn, result in enumerate(results, 1):
        if not isinstance(result, dict):
            continue
        status = _tool_calling_status(result)
        status["turn"] = turn
        status["turn_index"] = turn
        status["fallback"] = bool(status["enabled"] is True and status["used"] is False)
        statuses.append(status)
    enabled_count = sum(1 for status in statuses if status["enabled"])
    used_count = sum(1 for status in statuses if status["used"])
    fallback_count = sum(1 for status in statuses if status["fallback"])
    first_reason = next(
        (status["fallback_reason"] for status in statuses if status["fallback_reason"]),
        None,
    )
    enabled_values = [status["enabled"] for status in statuses if status["enabled"] is not None]
    used_values = [status["used"] for status in statuses if status["used"] is not None]
    reported_count = sum(1 for status in statuses if status.get("reported"))
    unknown = not statuses or reported_count == 0
    aggregate_status = "unknown" if unknown else ("partial" if reported_count < len(statuses) else "reported")
    return {
        "status": aggregate_status,
        "reported": reported_count > 0,
        "enabled": any(enabled_values) if enabled_values else None,
        "used": any(used_values) if used_values else None,
        "fallback": any(status["fallback"] for status in statuses),
        "fallback_reason": first_reason,
        "enabled_count": enabled_count,
        "used_count": used_count,
        "fallback_count": fallback_count,
        "call_count": sum(status.get("call_count", 0) for status in statuses),
        "turns": statuses,
        "per_turn": statuses,
    }


@celery_app.task(name=f"{Config.SERVICE_NAME}.tasks.research", bind=True, max_retries=3)
def async_research(self, job_id: str):
    """Run a frozen, ResearchJob-backed ResearchAgent workflow."""
    db = _db()
    try:
        job = db.get(ResearchJob, job_id)
        if job is None:
            raise ValueError("research job does not exist")
        job.status = "processing"
        job.celery_task_id = self.request.id or ""
        db.commit()

        from ResearchAgent import ResearchAgent
        from EvidenceAgent import EvidenceAgent
        from EvidenceAgent.citations import materialize_citations
        from EvidenceAgent.types import Document

        scope_document_ids = list(job.scope_document_ids or [])
        if not scope_document_ids:
            raise ValueError("No ready documents remain in the frozen Session scope")
        if job.retrieval_mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")

        metadata = _research_agent_metadata(job)
        initial_state = metadata.get("initial_state")
        max_num_turns = metadata["max_num_turns"]
        if max_num_turns < 1 or max_num_turns > 5:
            raise ValueError("max_num_turns must be between 1 and 5")
        requested_thread_id = metadata["thread_id"]
        search_config = dict(job.search_config or {})
        search_config.pop("_research_agent", None)
        mode = job.retrieval_mode
        evidence_agent_config = dict(job.agent_config or {})
        evidence_agent_config.pop("_research_agent", None)
        evidence_agent = EvidenceAgent(config=evidence_agent_config)
        evidence_results = []

        def evidence_callback(*args, **kwargs):
            """Retrieve once per question emitted by ResearchAgent; each EvidenceAgent turn may use up to three queries."""
            query = kwargs.get("query") or kwargs.get("userQuery") or kwargs.get("question")
            if query is None and args:
                query = args[0]
            if isinstance(query, dict):
                query = query.get("query") or query.get("question") or query.get("userQuery")
            query = str(query or job.question)
            instructions = (
                kwargs.get("instructions")
                or kwargs.get("userInstructions")
                or job.instructions
                or ""
            )
            if len(args) > 1 and not kwargs.get("instructions") and isinstance(args[1], str):
                instructions = args[1]
            turn_config = dict(search_config)
            turn_config.update(
                {
                    "mode": mode,
                    "scope_document_ids": list(scope_document_ids),
                    "defer_citations": True,
                }
            )
            turn_result = evidence_agent.search(
                query=query,
                instructions=instructions,
                config=turn_config,
                session_id=job.session_id,
                context=kwargs.get("context"),
            )
            return turn_result

        research_agent_config = dict(evidence_agent_config)
        research_agent_config["max_num_turns"] = max_num_turns
        research_agent = ResearchAgent(config=research_agent_config)
        result = research_agent.research(
            job.question,
            metadata["user_context"],
            job.instructions,
            research_agent_config,
            evidence_callback=evidence_callback,
            session_id=job.session_id,
            job_id=job.job_id,
            scope_document_ids=scope_document_ids,
            thread_id=requested_thread_id,
            initial_state=initial_state,
        )
        if not isinstance(result, dict):
            raise ValueError("ResearchAgent returned an invalid result")
        if str(result.get("status", "success")).lower() != "success":
            raise RuntimeError(result.get("error") or "ResearchAgent failed")

        # Concurrency completion order must never define citations or telemetry.
        # ResearchAgent returns branch traces in generated-question order.
        evidence_results = [
            dict(turn.get("evidence_result"))
            for turn in result.get("turns", []) or []
            if isinstance(turn, dict) and isinstance(turn.get("evidence_result"), dict)
        ]

        # Prefer the ResearchAgent's final context, then add any evidence seen by
        # callback turns.  The resulting list is the sole citation index space.
        final_context = []
        final_context.extend(result.get("responseContext", []) or [])
        for turn_result in evidence_results:
            final_context.extend(turn_result.get("responseContext", []) or [])
        documents = _dedupe_documents(final_context, Document)
        raw_report = str(result.get("report", "") or "")
        raw_conclusion = str(result.get("conclusion", "") or "")
        raw_response = str(result.get("response", "") or raw_conclusion or raw_report)
        report_diagnostics: list[dict[str, Any]] = []
        conclusion_diagnostics: list[dict[str, Any]] = []
        response_diagnostics: list[dict[str, Any]] = []
        report = materialize_citations(
            raw_report,
            documents,
            db=db,
            session_id=job.session_id,
            job_id=job.job_id,
            scope_document_ids=scope_document_ids,
            diagnostics=report_diagnostics,
        )
        conclusion = materialize_citations(
            raw_conclusion,
            documents,
            db=db,
            session_id=job.session_id,
            job_id=job.job_id,
            scope_document_ids=scope_document_ids,
            diagnostics=conclusion_diagnostics,
        )
        response = materialize_citations(
            raw_response,
            documents,
            db=db,
            session_id=job.session_id,
            job_id=job.job_id,
            scope_document_ids=scope_document_ids,
            diagnostics=response_diagnostics,
        )
        citation_diagnostics = [
            {**entry, "output": "report"}
            for entry in report_diagnostics
        ] + [
            {**entry, "output": "conclusion"}
            for entry in conclusion_diagnostics
        ] + [
            {**entry, "output": "response"}
            for entry in response_diagnostics
        ]
        include_chunks = bool((job.search_config or {}).get("return_chunks", False))
        external_chunks = [
            {"page_content": document.page_content, "metadata": _json_safe(document.metadata)}
            for document in documents
        ] if include_chunks else []
        turns = result.get("turns", evidence_results)
        loop = result.get("loop", result.get("loop_data", {}))
        thread_id = result.get("thread_id") or requested_thread_id or f"research_{job.job_id}"
        tool_calling = _research_agent_tool_status(evidence_results)
        evidence_telemetry = {
            "turn_count": len(evidence_results),
            "round_count": int(result.get("round_count", 0) or 0),
            "stop_reason": result.get("stop_reason"),
            "convergence": result.get("convergence_telemetry") or [],
            "turns": [
                item.get("evidence_telemetry")
                for item in evidence_results
                if item.get("evidence_telemetry") is not None
            ],
        }
        data = {
            "response": response,
            "report": report,
            "conclusion": conclusion,
            "chunks": external_chunks,
            "responseContext": external_chunks,
            "turns": _json_safe(turns),
            "rounds": _json_safe(result.get("rounds") or []),
            "gaps": _json_safe(result.get("gaps") or []),
            "convergence_telemetry": _json_safe(
                result.get("convergence_telemetry") or []
            ),
            "stop_reason": result.get("stop_reason"),
            "round_count": int(result.get("round_count", 0) or 0),
            "turn_count": int(result.get("turn_count", len(evidence_results)) or 0),
            "loop": _json_safe(loop),
            "tool_calling": tool_calling,
            "evidence_telemetry": evidence_telemetry,
            "userQuery": job.question,
            "userContext": metadata["user_context"],
            "userInstructions": job.instructions,
            "thread_id": thread_id,
            "citation_validation": {
                "status": "reported" if citation_diagnostics else "clean",
                "accepted_count": len(
                    set(re.findall(r"\[(\d+)\]", response))
                    | set(re.findall(r"\[(\d+)\]", report))
                    | set(re.findall(r"\[(\d+)\]", conclusion))
                ),
                "rejected_count": len(citation_diagnostics),
                "rejections": citation_diagnostics,
            },
        }
        job.retrieval_snapshot = [
            {
                "index": index,
                "chunk_id": document.metadata.get("chunk_id"),
                "document_id": document.metadata.get("document_id"),
                "locator": document.metadata.get("locator") or {},
                "content_sha256": document.metadata.get("content_sha256", ""),
                "context_mode": job.context_mode,
            }
            for index, document in enumerate(documents, 1)
        ]
        referenced_before = set()
        referenced_after = set()
        for text_before, text_after in (
            (raw_report, report),
            (raw_conclusion, conclusion),
            (raw_response, response),
        ):
            referenced_before.update(re.findall(r"\[(\d+)\]", text_before))
            referenced_after.update(re.findall(r"\[(\d+)\]", text_after))
        invalid_numbers = sorted(referenced_before - referenced_after, key=int)
        if thread_id:
            try:
                from .database import ConversationStateRepository

                continuation_turns = []
                for turn in result.get("turns", []) or []:
                    if not isinstance(turn, dict):
                        continue
                    continuation_turns.append(
                        {
                            key: value
                            for key, value in turn.items()
                            if key not in {"evidence_result", "responseContext", "messages"}
                        }
                    )
                continuation_state = {
                    "status": "success",
                    "userQuery": job.question,
                    "userContext": metadata["user_context"],
                    "userInstructions": job.instructions,
                    "thread_id": thread_id,
                    "session_id": job.session_id,
                    "job_id": job.job_id,
                    "scope_document_ids": scope_document_ids,
                    "config": dict(research_agent_config),
                    "max_num_turns": max_num_turns,
                    "messages": result.get("messages") or [],
                    "questions": result.get("questions") or [],
                    "answers": result.get("answers") or [],
                    "turn_traces": continuation_turns,
                    "turns": continuation_turns,
                    "rounds": result.get("rounds") or [],
                    "gaps": result.get("gaps") or [],
                    "convergence_telemetry": result.get("convergence_telemetry") or [],
                    "research_context": result.get("research_context") or {},
                    "report": raw_report,
                    "conclusion": raw_conclusion,
                    "final_summary": result.get("final_summary") or "",
                    "interrogation": result.get("interrogation") or "",
                    "tool_calling": result.get("tool_calling") or [],
                    "tool_calling_by_turn": result.get("tool_calling_by_turn") or [],
                    "responseContext": [
                        {
                            "page_content": document.page_content,
                            "metadata": _json_safe(document.metadata),
                        }
                        for document in documents
                    ],
                    "chunks": [
                        {
                            "page_content": document.page_content,
                            "metadata": _json_safe(document.metadata),
                        }
                        for document in documents
                    ],
                    "citation_map": result.get("citation_map") or {},
                    "stop_reason": result.get("stop_reason"),
                }
                ConversationStateRepository.upsert(
                    db,
                    thread_id=thread_id,
                    session_id=job.session_id,
                    owner_email=metadata.get("owner_email"),
                    state=_json_safe(continuation_state),
                    status="completed",
                    last_job_id=job.job_id,
                    expected_revision=metadata.get("state_revision"),
                )
            except Exception:
                logger.exception("Failed to persist ResearchAgent conversation state")
        job.result_json = _json_safe(data)
        job.status = "completed"
        job.error_message = (
            f"invalid citations removed: {', '.join(invalid_numbers)}"
            if invalid_numbers else ""
        )
        db.commit()
        return create_task_response(
            "SUCCESS", self.request.id, "Research completed", data=data
        )
    except Exception as exc:
        db.rollback()
        logger.error("ResearchAgent failed: %s\\n%s", exc, traceback.format_exc())
        job = db.get(ResearchJob, job_id)
        if job is not None:
            diagnostic = {
                "status": "FAILURE",
                "error": str(exc),
                "tool_calling": _failure_tool_calling_status(locals().get("evidence_results")),
            }
            job.status = "failed" if self.request.retries >= self.max_retries else "retrying"
            job.error_message = str(exc)
            job.result_json = diagnostic
            db.commit()
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=5)
        return create_task_response(
            "FAILURE", self.request.id, f"Failed to research: {exc}",
            data={"error": str(exc), "tool_calling": _failure_tool_calling_status(locals().get("evidence_results"))},
        )
    finally:
        db.close()
