from __future__ import annotations

import hashlib
import io
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pypdf import PdfReader

from .models import DocumentRecord, ParserMode, ProcessingJob
from .repository import DocumentRepository
from .storage import DocumentObjectStore

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


class DocumentIngestError(RuntimeError):
    pass


class DocumentIngestService:
    def __init__(
        self,
        repository: DocumentRepository,
        storage: DocumentObjectStore,
        *,
        max_file_bytes: int = 10 * 1024 * 1024,
        max_pdf_pages: int = 200,
        max_docx_expanded_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.max_file_bytes = max_file_bytes
        self.max_pdf_pages = max_pdf_pages
        self.max_docx_expanded_bytes = max_docx_expanded_bytes

    def ingest(
        self,
        *,
        title: str,
        file_name: str,
        media_type: str,
        content: bytes,
        parser_mode: ParserMode = "structural",
        queue_delay_seconds: int = 0,
    ) -> tuple[DocumentRecord, ProcessingJob]:
        if parser_mode not in {"naive", "structural"}:
            raise DocumentIngestError("parser_mode只能是naive或structural")
        extension = Path(file_name).suffix.lower().lstrip(".")
        self._validate(extension, content)
        digest = hashlib.sha256(content).hexdigest()
        existing = self.repository.find_by_sha256(digest)
        if existing is not None:
            jobs = self.repository.list_jobs(document_id=existing.document_id)
            if jobs:
                return existing, jobs[-1]
            raise DocumentIngestError("重复文档缺少处理任务记录")
        document_id = f"document-{uuid.uuid4().hex[:20]}"
        storage_key = self.storage.put_original(
            document_id=document_id,
            extension=extension,
            content=content,
        )
        record = DocumentRecord(
            document_id=document_id,
            title=title.strip() or Path(file_name).stem,
            file_name=Path(file_name).name,
            media_type=media_type,
            extension=extension,
            size_bytes=len(content),
            file_sha256=digest,
            storage_key=storage_key,
            requested_parser_mode=parser_mode,
            effective_parser_mode=parser_mode,
        )
        available_at = (datetime.now(timezone.utc) + timedelta(seconds=max(0, queue_delay_seconds))).isoformat()
        job = ProcessingJob(
            job_id=f"docjob-{uuid.uuid4().hex[:20]}",
            document_id=document_id,
            available_at=available_at,
        )
        self.repository.save_document(record)
        self.repository.create_job(job)
        return record, job

    def _validate(self, extension: str, content: bytes) -> None:
        if not content:
            raise DocumentIngestError("文件为空")
        if len(content) > self.max_file_bytes:
            raise DocumentIngestError(f"单个文件超过{self.max_file_bytes}字节")
        if extension not in ALLOWED_EXTENSIONS:
            raise DocumentIngestError(f"不支持的文件格式: {extension or 'unknown'}")
        if extension == "pdf":
            if not content.startswith(b"%PDF"):
                raise DocumentIngestError("文件扩展名与PDF内容不一致")
            try:
                reader = PdfReader(io.BytesIO(content))
                if reader.is_encrypted and not reader.decrypt(""):
                    raise DocumentIngestError("PDF需要密码")
                if len(reader.pages) > self.max_pdf_pages:
                    raise DocumentIngestError(f"PDF页数超过上限: {self.max_pdf_pages}页")
            except DocumentIngestError:
                raise
            except Exception as exc:
                raise DocumentIngestError("PDF文件损坏") from exc
        elif extension == "docx":
            if not content.startswith(b"PK"):
                raise DocumentIngestError("文件扩展名与DOCX内容不一致")
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    if "word/document.xml" not in archive.namelist():
                        raise DocumentIngestError("DOCX缺少word/document.xml")
                    expanded = sum(item.file_size for item in archive.infolist())
                    if expanded > self.max_docx_expanded_bytes:
                        raise DocumentIngestError(f"DOCX解压后超过{self.max_docx_expanded_bytes}字节")
            except DocumentIngestError:
                raise
            except zipfile.BadZipFile as exc:
                raise DocumentIngestError("DOCX文件损坏") from exc
        else:
            try:
                content.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DocumentIngestError("TXT必须使用UTF-8编码") from exc


__all__ = ["DocumentIngestError", "DocumentIngestService"]
