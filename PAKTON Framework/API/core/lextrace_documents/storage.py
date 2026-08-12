from __future__ import annotations

import re
import shutil
from pathlib import Path

from .models import DocumentRecord, ParsedDocument


class DocumentStorageError(RuntimeError):
    pass


class DocumentObjectStore:
    """保存原文件和可复用解析产物的本地对象存储。"""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe(value: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9._-]", "_", str(value))
        if not normalized or normalized in {".", ".."}:
            raise DocumentStorageError("文档对象标识无效")
        return normalized

    def put_original(
        self,
        *,
        document_id: str,
        extension: str,
        content: bytes,
    ) -> str:
        directory = self._directory(
            "lextrace_document",
            document_id,
        )
        path = (directory / f"original.{self._safe(extension)}").resolve()
        if directory not in path.parents:
            raise DocumentStorageError("文档对象路径越界")
        try:
            path.write_bytes(content)
        except OSError as exc:
            raise DocumentStorageError(f"文档保存失败: {exc}") from exc
        return str(path.relative_to(self.root))

    def put_parsed(self, record: DocumentRecord, parsed: ParsedDocument) -> str:
        original = self.resolve(record.storage_key)
        path = original.parent / "parsed.json"
        temporary = original.parent / "parsed.json.tmp"
        try:
            temporary.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError as exc:
            raise DocumentStorageError(f"解析产物保存失败: {exc}") from exc
        return str(path.relative_to(self.root))

    def get_parsed(self, record: DocumentRecord) -> ParsedDocument:
        if not record.parsed_artifact_key:
            raise DocumentStorageError("文档没有可复用的解析产物")
        path = self.resolve(record.parsed_artifact_key)
        try:
            return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DocumentStorageError("解析产物损坏或格式无效") from exc

    def get_docling_v2(self, record: DocumentRecord) -> dict:
        parsed = self.get_parsed(record)
        if parsed.docling_v2 is None:
            raise DocumentStorageError("文档没有Docling V2解析产物")
        return parsed.docling_v2

    def resolve(self, storage_key: str) -> Path:
        path = (self.root / storage_key).resolve()
        if self.root not in path.parents or not path.is_file():
            raise DocumentStorageError("文档对象不存在或路径越界")
        return path

    def delete_document(
        self, record: DocumentRecord, *, missing_ok: bool = False
    ) -> None:
        try:
            original = self.resolve(record.storage_key)
        except DocumentStorageError:
            path = (self.root / record.storage_key).resolve()
            if missing_ok and self.root in path.parents and not path.exists():
                return
            raise
        directory = original.parent.resolve()
        if self.root not in directory.parents:
            raise DocumentStorageError("文档对象路径越界")
        shutil.rmtree(directory)

    def _directory(self, *parts: str) -> Path:
        path = self.root.joinpath(*(self._safe(value) for value in parts)).resolve()
        if self.root not in path.parents:
            raise DocumentStorageError("文档对象路径越界")
        path.mkdir(parents=True, exist_ok=True)
        return path


__all__ = ["DocumentObjectStore", "DocumentStorageError"]
