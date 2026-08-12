from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Protocol

from .models import DocumentChunk, DocumentRecord, ProcessingJob, utc_now
from .search_text import token_overlap_score, tokenize_search_text


class DocumentRepository(Protocol):
    def save_document(self, value: DocumentRecord) -> None: ...
    def get_document(self, document_id: str) -> DocumentRecord: ...
    def list_documents(self) -> list[DocumentRecord]: ...
    def find_by_sha256(self, file_sha256: str) -> DocumentRecord | None: ...
    def delete_document(self, document_id: str) -> None: ...
    def create_job(self, value: ProcessingJob) -> None: ...
    def get_job(self, job_id: str) -> ProcessingJob: ...
    def list_jobs(
        self,
        *,
        document_id: str | None = None,
    ) -> list[ProcessingJob]: ...
    def claim_job(
        self,
        worker_id: str,
        *,
        max_attempts: int = 3,
        lease_seconds: int = 180,
        job_id: str | None = None,
    ) -> ProcessingJob | None: ...
    def save_job(self, value: ProcessingJob, *, expected_attempt: int) -> None: ...
    def renew_job_lease(self, job_id: str, worker_id: str, *, expected_attempt: int) -> None: ...
    def reset_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        *,
        expected_attempt: int,
    ) -> None: ...
    def commit_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        *,
        expected_attempt: int,
    ) -> None: ...
    def replace_chunks(
        self, document: DocumentRecord, chunks: list[DocumentChunk]
    ) -> None: ...
    def list_chunks(self, document_id: str) -> list[DocumentChunk]: ...
    def search_lexical(self, scope, query: str, limit: int = 50): ...
    def search_dense(self, scope, vector: list[float], limit: int = 50, **kwargs): ...
    def search_dense_exact(self, scope, vector: list[float], limit: int = 50): ...
    def get_chunks_by_ids(self, scope, chunk_ids: list[str]) -> list[DocumentChunk]: ...
    def get_related_chunks(
        self,
        scope,
        chunk_ids: list[str],
        *,
        adjacent: int = 1,
    ) -> dict[str, list[DocumentChunk]]: ...


def _validate_chunk_range(
    document: DocumentRecord, chunks: list[DocumentChunk]
) -> None:
    if len({item.chunk_id for item in chunks}) != len(chunks):
        raise ValueError("Chunk ID重复")
    for chunk in chunks:
        if chunk.document_id != document.document_id:
            raise ValueError("Chunk与所属文档的数据范围不一致")


class InMemoryDocumentRepository:
    def __init__(self) -> None:
        self._lock = RLock()
        self.documents: dict[str, DocumentRecord] = {}
        self.jobs: dict[str, ProcessingJob] = {}
        self.chunks: dict[str, list[DocumentChunk]] = {}

    @staticmethod
    def _copy(value):
        return (
            value.model_copy(deep=True)
            if hasattr(value, "model_copy")
            else copy.deepcopy(value)
        )

    def save_document(self, value: DocumentRecord) -> None:
        with self._lock:
            self.documents[value.document_id] = self._copy(value)

    def get_document(self, document_id: str) -> DocumentRecord:
        try:
            return self._copy(self.documents[document_id])
        except KeyError as exc:
            raise KeyError("文档不存在") from exc

    def list_documents(self) -> list[DocumentRecord]:
        rows = [self._copy(value) for value in self.documents.values()]
        return sorted(rows, key=lambda item: item.created_at)

    def find_by_sha256(self, file_sha256: str) -> DocumentRecord | None:
        return next((self._copy(row) for row in self.documents.values() if row.file_sha256 == file_sha256), None)

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            if any(row.document_id == document_id and row.status in {"pending", "processing"} for row in self.jobs.values()):
                raise RuntimeError("文档存在活动处理任务")
            if self.documents.pop(document_id, None) is None:
                raise KeyError("文档不存在")
            self.chunks.pop(document_id, None)
            self.jobs = {key: row for key, row in self.jobs.items() if row.document_id != document_id}

    def create_job(self, value: ProcessingJob) -> None:
        with self._lock:
            if any(
                item.document_id == value.document_id
                and item.status in {"pending", "processing"}
                for item in self.jobs.values()
            ):
                raise ValueError("文档已有活动处理任务")
            self.jobs[value.job_id] = self._copy(value)

    def get_job(self, job_id: str) -> ProcessingJob:
        try:
            return self._copy(self.jobs[job_id])
        except KeyError as exc:
            raise KeyError("文档处理任务不存在") from exc

    def list_jobs(
        self,
        *,
        document_id: str | None = None,
    ) -> list[ProcessingJob]:
        rows = [self._copy(value) for value in self.jobs.values()]
        if document_id:
            rows = [item for item in rows if item.document_id == document_id]
        return sorted(rows, key=lambda item: item.created_at)

    def claim_job(
        self,
        worker_id: str,
        *,
        max_attempts: int = 3,
        lease_seconds: int = 180,
        job_id: str | None = None,
    ) -> ProcessingJob | None:
        now = datetime.now(timezone.utc)
        stale_before = now - timedelta(seconds=lease_seconds)
        with self._lock:
            for key, raw in list(self.jobs.items()):
                if (
                    raw.status == "processing"
                    and raw.locked_at
                    and datetime.fromisoformat(raw.locked_at) < stale_before
                    and (job_id is None or raw.job_id == job_id)
                ):
                    value = self._copy(raw)
                    value.status = (
                        "pending" if value.attempt_count < max_attempts else "failed"
                    )
                    value.error_code = (
                        "" if value.status == "pending" else "document_lease_expired"
                    )
                    value.locked_at = None
                    value.worker_id = ""
                    value.updated_at = utc_now()
                    self.jobs[key] = value
            rows = sorted(
                (
                    value
                    for value in self.jobs.values()
                    if value.status == "pending"
                    and value.attempt_count < max_attempts
                    and datetime.fromisoformat(value.available_at) <= now
                    and (job_id is None or value.job_id == job_id)
                ),
                key=lambda item: (item.available_at, item.created_at, item.job_id),
            )
            if not rows:
                return None
            value = self._copy(rows[0])
            value.status = "processing"
            value.worker_id = worker_id
            value.locked_at = utc_now()
            value.attempt_count += 1
            value.error_code = ""
            value.error_message = ""
            value.updated_at = utc_now()
            self.jobs[value.job_id] = self._copy(value)
            return value

    def save_job(self, value: ProcessingJob, *, expected_attempt: int) -> None:
        with self._lock:
            key = value.job_id
            current = self.jobs.get(key)
            if current is None:
                raise KeyError("文档处理任务不存在")
            if current.attempt_count != expected_attempt:
                raise ValueError("文档处理任务已被重新领取")
            self.jobs[key] = self._copy(value)

    def renew_job_lease(self, job_id: str, worker_id: str, *, expected_attempt: int) -> None:
        with self._lock:
            current = self.jobs.get(job_id)
            if current is None or current.status != "processing" or current.worker_id != worker_id or current.attempt_count != expected_attempt:
                raise ValueError("文档处理任务租约已失效")
            current.locked_at = utc_now()
            current.updated_at = current.locked_at

    def reset_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        *,
        expected_attempt: int,
    ) -> None:
        if job.document_id != document.document_id:
            raise ValueError("文档处理任务与文档不匹配")
        with self._lock:
            current = self.jobs.get(job.job_id)
            if current is None:
                raise KeyError("文档处理任务不存在")
            if current.attempt_count != expected_attempt:
                raise ValueError("文档处理任务已被重新领取")
            if document.document_id not in self.documents:
                raise KeyError("文档不存在")
            self.documents[document.document_id] = self._copy(document)
            self.jobs[job.job_id] = self._copy(job)

    def commit_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        *,
        expected_attempt: int,
    ) -> None:
        _validate_chunk_range(document, chunks)
        with self._lock:
            key = job.job_id
            current = self.jobs.get(key)
            if current is None or current.attempt_count != expected_attempt:
                raise ValueError("文档处理任务已被重新领取")
            self.chunks[document.document_id] = self._copy(chunks)
            self.documents[document.document_id] = self._copy(document)
            self.jobs[key] = self._copy(job)

    def replace_chunks(
        self, document: DocumentRecord, chunks: list[DocumentChunk]
    ) -> None:
        _validate_chunk_range(document, chunks)
        with self._lock:
            self.chunks[document.document_id] = self._copy(chunks)
            self.documents[document.document_id] = self._copy(document)

    def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        return self._copy(self.chunks.get(document_id, []))

    def _scoped_chunks(self, scope) -> list[DocumentChunk]:
        allowed_documents = set(scope.document_ids)
        rows: list[DocumentChunk] = []
        for document_id, chunks in self.chunks.items():
            document = self.documents.get(document_id)
            if (
                document is None
                or document.processing_status != "ready"
                or (allowed_documents and document_id not in allowed_documents)
            ):
                continue
            rows.extend(self._copy(chunks))
        return rows

    def search_lexical(self, scope, query: str, limit: int = 50):
        rows = [
            (chunk, token_overlap_score(query, chunk.normalized_text))
            for chunk in self._scoped_chunks(scope)
        ]
        rows = [item for item in rows if item[1] > 0]
        rows.sort(key=lambda item: (item[1], -item[0].ordinal), reverse=True)
        return rows[:limit]

    def search_dense(
        self,
        scope,
        vector: list[float],
        limit: int = 50,
        *,
        ef_search: int | None = None,
        force_hnsw: bool = False,
    ):
        if ef_search is not None and ef_search <= 0:
            raise ValueError("HNSW ef_search必须为正数")

        def cosine(left, right):
            dot = sum(float(a) * float(b) for a, b in zip(left, right))
            a = sum(float(value) ** 2 for value in left) ** 0.5
            b = sum(float(value) ** 2 for value in right) ** 0.5
            return dot / (a * b) if a and b else 0.0

        rows = [
            (chunk, cosine(vector, chunk.embedding))
            for chunk in self._scoped_chunks(scope)
            if (
                not scope.embedding_revision
                or (
                    chunk.embedding_revision == scope.embedding_revision
                    and chunk.embedding_model == scope.embedding_model
                )
            )
        ]
        rows.sort(key=lambda item: (item[1], -item[0].ordinal), reverse=True)
        return rows[:limit]

    def search_dense_exact(self, scope, vector: list[float], limit: int = 50):
        return self.search_dense(scope, vector, limit=limit)

    def get_chunks_by_ids(self, scope, chunk_ids: list[str]) -> list[DocumentChunk]:
        wanted = set(chunk_ids)
        return [item for item in self._scoped_chunks(scope) if item.chunk_id in wanted]

    def get_related_chunks(
        self,
        scope,
        chunk_ids: list[str],
        *,
        adjacent: int = 1,
    ) -> dict[str, list[DocumentChunk]]:
        anchors = {
            item.chunk_id: item for item in self.get_chunks_by_ids(scope, chunk_ids)
        }
        all_rows = self._scoped_chunks(scope)
        by_document: dict[str, list[DocumentChunk]] = {}
        for row in all_rows:
            by_document.setdefault(row.document_id, []).append(row)
        result: dict[str, list[DocumentChunk]] = {}
        for chunk_id, anchor in anchors.items():
            rows = by_document.get(anchor.document_id, [])
            if anchor.chunk_type == "naive":
                related = [
                    item
                    for item in rows
                    if item.chunk_type == "naive"
                    and item.chunk_id != chunk_id
                    and abs(item.ordinal - anchor.ordinal) <= max(0, adjacent)
                ]
            else:
                related = [
                    item
                    for item in rows
                    if item.chunk_type == "single_node"
                    and item.source_section_id == anchor.source_section_id
                    and item.chunk_id != chunk_id
                ]
            result[chunk_id] = sorted(related, key=lambda item: item.ordinal)
        return result


class SqlDocumentRepository:
    def __init__(self, engine, *, hnsw_ef_search: int = 100) -> None:
        from pgvector.sqlalchemy import Vector
        from sqlalchemy import (
            JSON,
            BigInteger,
            Column,
            Computed,
            DateTime,
            Integer,
            MetaData,
            String,
            Table,
            Text,
            UniqueConstraint,
        )
        from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

        if hnsw_ef_search <= 0:
            raise ValueError("HNSW ef_search必须为正数")
        self.engine = engine
        self.hnsw_ef_search = hnsw_ef_search
        metadata = MetaData()
        json_type = JSON().with_variant(JSONB(), "postgresql")
        timestamp = DateTime(timezone=True)
        self.documents = Table(
            "documents",
            metadata,
            Column("document_id", String(128), primary_key=True),
            Column("title", String(500), nullable=False),
            Column("file_name", String(500), nullable=False),
            Column("media_type", String(160), nullable=False),
            Column("extension", String(16), nullable=False),
            Column("size_bytes", BigInteger, nullable=False),
            Column("file_sha256", String(64), nullable=False),
            Column("storage_key", Text, nullable=False),
            Column("parsed_artifact_key", Text, nullable=False),
            Column("processing_status", String(32), nullable=False),
            Column("processing_stage", String(32), nullable=False),
            Column("requested_parser_mode", String(32), nullable=False),
            Column("effective_parser_mode", String(32), nullable=False),
            Column("fallback_reason", Text, nullable=False),
            Column("document_summary", Text, nullable=False),
            Column("structure_diagnostics", json_type, nullable=False),
            Column("warnings", json_type, nullable=False),
            Column("parser_backend", String(160), nullable=False),
            Column("parser_version", String(160), nullable=False),
            Column("ocr_backend", String(160), nullable=False),
            Column("ocr_version", String(160), nullable=False),
            Column("embedding_model", String(240), nullable=False),
            Column("embedding_revision", String(240), nullable=False),
            Column("embedding_dimension", Integer, nullable=False),
            Column("chunk_count", Integer, nullable=False),
            Column("created_at", timestamp, nullable=False),
            Column("updated_at", timestamp, nullable=False),
            UniqueConstraint("file_sha256", name="uq_documents_file_sha256"),
        )
        self.chunks = Table(
            "document_chunks",
            metadata,
            Column("chunk_id", String(160), primary_key=True),
            Column("document_id", String(128), nullable=False),
            Column("source_section_id", String(160)),
            Column("parent_section_id", String(160)),
            Column("chunk_type", String(32), nullable=False),
            Column("ordinal", Integer, nullable=False),
            Column("page_content", Text, nullable=False),
            Column("normalized_text", Text, nullable=False),
            Column("search_tokens", Text, nullable=False),
            Column(
                "search_vector",
                TSVECTOR,
                Computed(
                    "to_tsvector('simple'::regconfig, coalesce(search_tokens, ''))",
                    persisted=True,
                ),
            ),
            Column("heading_path", json_type, nullable=False),
            Column("locator", json_type, nullable=False),
            Column("context_metadata", json_type, nullable=False),
            Column("content_sha256", String(64), nullable=False),
            Column("embedding_model", String(240), nullable=False),
            Column("embedding_revision", String(240), nullable=False),
            Column("embedding", Vector(1024), nullable=False),
            Column("created_at", timestamp, nullable=False),
        )
        self.jobs = Table(
            "document_processing_jobs",
            metadata,
            Column("job_id", String(128), primary_key=True),
            Column("document_id", String(128), nullable=False),
            Column("status", String(32), nullable=False),
            Column("stage", String(32), nullable=False),
            Column("attempt_count", Integer, nullable=False),
            Column("available_at", timestamp, nullable=False),
            Column("locked_at", timestamp),
            Column("worker_id", String(160), nullable=False),
            Column("error_code", String(160), nullable=False),
            Column("error_message", Text, nullable=False),
            Column("created_at", timestamp, nullable=False),
            Column("updated_at", timestamp, nullable=False),
        )

    @staticmethod
    def _dt(value: str | None):
        return datetime.fromisoformat(value) if value else None

    @staticmethod
    def _iso(value):
        return value.isoformat() if isinstance(value, datetime) else value

    def _document_row(self, value: DocumentRecord) -> dict:
        row = value.model_dump(mode="json")
        row["created_at"] = self._dt(value.created_at)
        row["updated_at"] = self._dt(value.updated_at)
        return row

    def _job_row(self, value: ProcessingJob) -> dict:
        row = value.model_dump(mode="json")
        for field in ("available_at", "locked_at", "created_at", "updated_at"):
            row[field] = self._dt(row[field])
        return row

    @staticmethod
    def _chunk_row(value: DocumentChunk) -> dict:
        row = value.model_dump(mode="json")
        row["created_at"] = datetime.fromisoformat(value.created_at)
        return row

    @classmethod
    def _model_row(cls, row) -> dict:
        return {key: cls._iso(value) for key, value in dict(row).items()}

    def _chunk_model_row(self, row) -> dict:
        return self._model_row(
            {key: row[key] for key in self.chunks.c.keys() if key != "search_vector"}
        )

    def save_document(self, value: DocumentRecord) -> None:
        from sqlalchemy.dialects.postgresql import insert

        row = self._document_row(value)
        statement = (
            insert(self.documents)
            .values(**row)
            .on_conflict_do_update(
                index_elements=[self.documents.c.document_id],
                set_=row,
            )
        )
        with self.engine.begin() as connection:
            connection.execute(statement)

    def get_document(self, document_id: str) -> DocumentRecord:
        from sqlalchemy import select

        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.documents).where(
                        self.documents.c.document_id == document_id,
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            raise KeyError("文档不存在")
        return DocumentRecord.model_validate(self._model_row(row))

    def list_documents(self) -> list[DocumentRecord]:
        from sqlalchemy import select

        query = select(self.documents)
        query = query.order_by(self.documents.c.created_at)
        with self.engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [DocumentRecord.model_validate(self._model_row(row)) for row in rows]

    def find_by_sha256(self, file_sha256: str) -> DocumentRecord | None:
        from sqlalchemy import select
        query = select(self.documents).where(self.documents.c.file_sha256 == file_sha256).limit(1)
        with self.engine.connect() as connection:
            row = connection.execute(query).mappings().first()
        return DocumentRecord.model_validate(self._model_row(row)) if row else None

    def delete_document(self, document_id: str) -> None:
        from sqlalchemy import delete, select
        with self.engine.begin() as connection:
            active = connection.execute(select(self.jobs.c.job_id).where(self.jobs.c.document_id == document_id, self.jobs.c.status.in_(["pending", "processing"]))).first()
            if active:
                raise RuntimeError("文档存在活动处理任务")
            if connection.execute(delete(self.documents).where(self.documents.c.document_id == document_id)).rowcount == 0:
                raise KeyError("文档不存在")

    def create_job(self, value: ProcessingJob) -> None:
        from sqlalchemy import select

        with self.engine.begin() as connection:
            active = connection.execute(
                select(self.jobs.c.job_id).where(
                    self.jobs.c.document_id == value.document_id,
                    self.jobs.c.status.in_(["pending", "processing"]),
                )
            ).first()
            if active:
                raise ValueError("文档已有活动处理任务")
            connection.execute(self.jobs.insert().values(**self._job_row(value)))

    def get_job(self, job_id: str) -> ProcessingJob:
        from sqlalchemy import select

        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.jobs).where(
                        self.jobs.c.job_id == job_id,
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            raise KeyError("文档处理任务不存在")
        return ProcessingJob.model_validate(self._model_row(row))

    def list_jobs(
        self,
        *,
        document_id: str | None = None,
    ) -> list[ProcessingJob]:
        from sqlalchemy import select

        query = select(self.jobs)
        if document_id:
            query = query.where(self.jobs.c.document_id == document_id)
        query = query.order_by(self.jobs.c.created_at)
        with self.engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [ProcessingJob.model_validate(self._model_row(row)) for row in rows]

    def claim_job(
        self,
        worker_id: str,
        *,
        max_attempts: int = 3,
        lease_seconds: int = 180,
        job_id: str | None = None,
    ) -> ProcessingJob | None:
        from sqlalchemy import select, update

        now = datetime.now(timezone.utc)
        stale = now - timedelta(seconds=lease_seconds)
        with self.engine.begin() as connection:
            stale_pending = update(self.jobs).where(
                self.jobs.c.status == "processing",
                self.jobs.c.locked_at < stale,
                self.jobs.c.attempt_count < max_attempts,
            )
            stale_failed = update(self.jobs).where(
                self.jobs.c.status == "processing",
                self.jobs.c.locked_at < stale,
                self.jobs.c.attempt_count >= max_attempts,
            )
            if job_id is not None:
                stale_pending = stale_pending.where(self.jobs.c.job_id == job_id)
                stale_failed = stale_failed.where(self.jobs.c.job_id == job_id)
            connection.execute(
                stale_pending.values(status="pending", locked_at=None, worker_id="", updated_at=now)
            )
            connection.execute(
                stale_failed.values(
                    status="failed",
                    locked_at=None,
                    worker_id="",
                    error_code="document_lease_expired",
                    updated_at=now,
                )
            )
            query = select(self.jobs).where(
                self.jobs.c.status == "pending",
                self.jobs.c.available_at <= now,
                self.jobs.c.attempt_count < max_attempts,
            )
            if job_id is not None:
                query = query.where(self.jobs.c.job_id == job_id)
            row = (
                connection.execute(
                    query
                    .order_by(self.jobs.c.available_at, self.jobs.c.created_at)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                .mappings()
                .first()
            )
            if row is None:
                return None
            attempt = int(row["attempt_count"]) + 1
            claimed = {
                **dict(row),
                "status": "processing",
                "attempt_count": attempt,
                "worker_id": worker_id,
                "locked_at": now,
                "error_code": "",
                "error_message": "",
                "updated_at": now,
            }
            connection.execute(
                update(self.jobs)
                .where(
                    self.jobs.c.job_id == row["job_id"],
                    self.jobs.c.attempt_count == row["attempt_count"],
                )
                .values(
                    **{
                        key: claimed[key]
                        for key in (
                            "status",
                            "attempt_count",
                            "worker_id",
                            "locked_at",
                            "error_code",
                            "error_message",
                            "updated_at",
                        )
                    }
                )
            )
        return ProcessingJob.model_validate(self._model_row(claimed))

    def save_job(self, value: ProcessingJob, *, expected_attempt: int) -> None:
        from sqlalchemy import update

        with self.engine.begin() as connection:
            result = connection.execute(
                update(self.jobs)
                .where(
                    self.jobs.c.job_id == value.job_id,
                    self.jobs.c.attempt_count == expected_attempt,
                )
                .values(**self._job_row(value))
            )
        if result.rowcount != 1:
            raise ValueError("文档处理任务已被重新领取")

    def renew_job_lease(self, job_id: str, worker_id: str, *, expected_attempt: int) -> None:
        from sqlalchemy import update

        now = datetime.now(timezone.utc)
        with self.engine.begin() as connection:
            result = connection.execute(
                update(self.jobs)
                .where(
                    self.jobs.c.job_id == job_id,
                    self.jobs.c.status == "processing",
                    self.jobs.c.worker_id == worker_id,
                    self.jobs.c.attempt_count == expected_attempt,
                )
                .values(locked_at=now, updated_at=now)
            )
        if result.rowcount != 1:
            raise ValueError("文档处理任务租约已失效")

    def reset_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        *,
        expected_attempt: int,
    ) -> None:
        from sqlalchemy import select, update

        if job.document_id != document.document_id:
            raise ValueError("文档处理任务与文档不匹配")
        with self.engine.begin() as connection:
            current = (
                connection.execute(
                    select(self.jobs.c.document_id, self.jobs.c.attempt_count)
                    .where(self.jobs.c.job_id == job.job_id)
                    .with_for_update()
                )
                .mappings()
                .first()
            )
            if current is None:
                raise KeyError("文档处理任务不存在")
            if current["document_id"] != document.document_id:
                raise ValueError("文档处理任务与文档不匹配")
            if current["attempt_count"] != expected_attempt:
                raise ValueError("文档处理任务已被重新领取")
            if (
                connection.execute(
                    update(self.documents)
                    .where(self.documents.c.document_id == document.document_id)
                    .values(**self._document_row(document))
                ).rowcount
                != 1
            ):
                raise KeyError("文档不存在")
            connection.execute(
                update(self.jobs)
                .where(self.jobs.c.job_id == job.job_id)
                .values(**self._job_row(job))
            )

    def commit_processing(
        self,
        job: ProcessingJob,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        *,
        expected_attempt: int,
    ) -> None:
        from sqlalchemy import delete, select, update

        _validate_chunk_range(document, chunks)
        with self.engine.begin() as connection:
            current = connection.execute(
                select(self.jobs.c.attempt_count)
                .where(
                    self.jobs.c.job_id == job.job_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            if current != expected_attempt:
                raise ValueError("文档处理任务已被重新领取")
            connection.execute(
                delete(self.chunks).where(
                    self.chunks.c.document_id == document.document_id,
                )
            )
            if chunks:
                connection.execute(
                    self.chunks.insert(), [self._chunk_row(item) for item in chunks]
                )
            if (
                connection.execute(
                    update(self.documents)
                    .where(
                        self.documents.c.document_id == document.document_id,
                    )
                    .values(**self._document_row(document))
                ).rowcount
                != 1
            ):
                raise KeyError("文档不存在")
            if (
                connection.execute(
                    update(self.jobs)
                    .where(
                        self.jobs.c.job_id == job.job_id,
                        self.jobs.c.attempt_count == expected_attempt,
                    )
                    .values(**self._job_row(job))
                ).rowcount
                != 1
            ):
                raise ValueError("文档处理任务已被重新领取")

    def replace_chunks(
        self, document: DocumentRecord, chunks: list[DocumentChunk]
    ) -> None:
        from sqlalchemy import delete, update

        _validate_chunk_range(document, chunks)
        with self.engine.begin() as connection:
            connection.execute(
                delete(self.chunks).where(
                    self.chunks.c.document_id == document.document_id,
                )
            )
            if chunks:
                connection.execute(
                    self.chunks.insert(), [self._chunk_row(item) for item in chunks]
                )
            if (
                connection.execute(
                    update(self.documents)
                    .where(
                        self.documents.c.document_id == document.document_id,
                    )
                    .values(**self._document_row(document))
                ).rowcount
                != 1
            ):
                raise KeyError("文档不存在")

    def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        from sqlalchemy import select

        query = (
            select(self.chunks)
            .where(
                self.chunks.c.document_id == document_id,
            )
            .order_by(self.chunks.c.ordinal, self.chunks.c.chunk_type)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [
            DocumentChunk.model_validate(self._chunk_model_row(row)) for row in rows
        ]

    def _scope_where(self, scope):
        where = [
            self.documents.c.document_id == self.chunks.c.document_id,
            self.documents.c.processing_status == "ready",
        ]
        if scope.document_ids:
            where.append(self.chunks.c.document_id.in_(scope.document_ids))
        return where

    def search_lexical(self, scope, query: str, limit: int = 50):
        from sqlalchemy import func, select

        query_tokens = " ".join(tokenize_search_text(query))
        if not query_tokens:
            return []
        tsquery = func.plainto_tsquery("simple", query_tokens)
        vector = self.chunks.c.search_vector
        rank = func.ts_rank_cd(vector, tsquery).label("rank")
        statement = (
            select(self.chunks, rank)
            .select_from(
                self.chunks.join(
                    self.documents,
                    self.documents.c.document_id == self.chunks.c.document_id,
                )
            )
            .where(*self._scope_where(scope), vector.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(limit)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [
            (
                DocumentChunk.model_validate(self._chunk_model_row(row)),
                float(row["rank"] or 0),
            )
            for row in rows
        ]

    def _dense_statement(self, scope, vector: list[float], limit: int):
        from sqlalchemy import select

        distance = self.chunks.c.embedding.cosine_distance(vector).label("distance")
        where = self._scope_where(scope)
        if scope.embedding_revision:
            where.extend(
                [
                    self.chunks.c.embedding_model == scope.embedding_model,
                    self.chunks.c.embedding_revision == scope.embedding_revision,
                ]
            )
        return (
            select(self.chunks, distance)
            .select_from(
                self.chunks.join(
                    self.documents,
                    self.documents.c.document_id == self.chunks.c.document_id,
                )
            )
            .where(*where)
            .order_by(distance.asc())
            .limit(limit)
        )

    def search_dense(
        self,
        scope,
        vector: list[float],
        limit: int = 50,
        *,
        ef_search: int | None = None,
        force_hnsw: bool = False,
    ):
        from sqlalchemy import text

        selected = self.hnsw_ef_search if ef_search is None else int(ef_search)
        if selected <= 0:
            raise ValueError("HNSW ef_search必须为正数")
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT set_config('hnsw.ef_search', :value, true)"),
                {"value": str(selected)},
            )
            if force_hnsw:
                connection.execute(
                    text("SELECT set_config('enable_seqscan', 'off', true)")
                )
            rows = (
                connection.execute(self._dense_statement(scope, vector, limit))
                .mappings()
                .all()
            )
        return [
            (
                DocumentChunk.model_validate(self._chunk_model_row(row)),
                1.0 - float(row["distance"]),
            )
            for row in rows
        ]

    def search_dense_exact(self, scope, vector: list[float], limit: int = 50):
        from sqlalchemy import text

        with self.engine.begin() as connection:
            connection.execute(text("SELECT set_config('enable_seqscan', 'on', true)"))
            connection.execute(
                text("SELECT set_config('enable_indexscan', 'off', true)")
            )
            rows = (
                connection.execute(self._dense_statement(scope, vector, limit))
                .mappings()
                .all()
            )
        return [
            (
                DocumentChunk.model_validate(self._chunk_model_row(row)),
                1.0 - float(row["distance"]),
            )
            for row in rows
        ]

    def get_chunks_by_ids(self, scope, chunk_ids: list[str]) -> list[DocumentChunk]:
        from sqlalchemy import select

        if not chunk_ids:
            return []
        statement = (
            select(self.chunks)
            .select_from(
                self.chunks.join(
                    self.documents,
                    self.documents.c.document_id == self.chunks.c.document_id,
                )
            )
            .where(*self._scope_where(scope), self.chunks.c.chunk_id.in_(chunk_ids))
        )
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [
            DocumentChunk.model_validate(self._chunk_model_row(row)) for row in rows
        ]

    def get_related_chunks(
        self,
        scope,
        chunk_ids: list[str],
        *,
        adjacent: int = 1,
    ) -> dict[str, list[DocumentChunk]]:
        anchors = self.get_chunks_by_ids(scope, chunk_ids)
        by_document = {
            document_id: self.list_chunks(document_id)
            for document_id in {item.document_id for item in anchors}
        }
        result: dict[str, list[DocumentChunk]] = {}
        for anchor in anchors:
            rows = by_document[anchor.document_id]
            if anchor.chunk_type == "naive":
                related = [
                    item
                    for item in rows
                    if item.chunk_type == "naive"
                    and item.chunk_id != anchor.chunk_id
                    and abs(item.ordinal - anchor.ordinal) <= max(0, adjacent)
                ]
            else:
                related = [
                    item
                    for item in rows
                    if item.chunk_type == "single_node"
                    and item.source_section_id == anchor.source_section_id
                    and item.chunk_id != anchor.chunk_id
                ]
            result[anchor.chunk_id] = sorted(related, key=lambda item: item.ordinal)
        return result


__all__ = ["DocumentRepository", "InMemoryDocumentRepository", "SqlDocumentRepository"]
