from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


ParserMode = Literal["naive", "structural"]
ChunkType = Literal["naive", "single_node", "with_ancestors", "with_descendants"]
ProcessingStatus = Literal[
    "uploaded", "processing", "ready", "unreadable", "technical_unavailable"
]
ProcessingStage = Literal[
    "stored",
    "parsing",
    "ocr",
    "normalizing",
    "chunking",
    "embedding",
    "persisting",
    "completed",
]


class SourceLocator(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int | None = Field(default=None, ge=1)
    paragraph_index: int | None = Field(default=None, ge=0)
    table_index: int | None = Field(default=None, ge=0)
    bounding_box: dict[str, float] | None = None
    character_start: int | None = Field(default=None, ge=0)
    character_end: int | None = Field(default=None, ge=0)


class DocumentNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_id: str
    node_type: Literal[
        "title", "heading", "paragraph", "list_item", "table", "image_text"
    ]
    raw_text: str
    text: str
    heading_level: int | None = Field(default=None, ge=1, le=10)
    heading_path: list[str] = Field(default_factory=list)
    locator: SourceLocator = Field(default_factory=SourceLocator)
    table: dict | None = None
    # Docling V2 metadata.  The legacy projection leaves these fields empty.
    element_label: str = ""
    element_ref: str = ""
    parent_ref: str = ""
    group_ref: str = ""
    element_metadata: dict = Field(default_factory=dict)
    ocr_used: bool = False
    confidence: float = Field(default=1.0, ge=0, le=1)
    searchable: bool = True


class ParsedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    title: str
    nodes: list[DocumentNode]
    source_text: str = ""
    source_text_sha256: str = ""
    warnings: list[str] = Field(default_factory=list)
    parser_backend: str
    parser_version: str
    ocr_backend: str = ""
    ocr_version: str = ""
    parser_diagnostics: dict = Field(default_factory=dict)
    complete_source_text: str = ""
    docling_v2: dict | None = None

    @property
    def full_text(self) -> str:
        if self.source_text:
            return self.source_text
        return "\n".join(node.text for node in self.nodes if node.text.strip())

    def materialize_source(self) -> ParsedDocument:
        """固化规范原文和节点区间；不接受模型生成的正文。"""

        source = self.source_text or "\n".join(
            node.text for node in self.nodes if node.text.strip()
        )
        cursor = 0
        nodes: list[DocumentNode] = []
        for node in self.nodes:
            if not node.text:
                nodes.append(node)
                continue
            existing_start = node.locator.character_start
            existing_end = node.locator.character_end
            if self.parser_backend == "docling_v2":
                if (
                    existing_start is None
                    or existing_end is None
                    or not 0 <= existing_start <= existing_end <= len(source)
                    or source[existing_start:existing_end] != node.text
                ):
                    raise ValueError(f"节点字符区间无效: {node.node_id}")
                nodes.append(node)
                cursor = max(cursor, existing_end)
                continue
            start = source.find(node.text, cursor)
            if start < 0:
                raise ValueError(f"节点无法映射到规范原文: {node.node_id}")
            end = start + len(node.text)
            nodes.append(
                node.model_copy(
                    update={
                        "locator": node.locator.model_copy(
                            update={"character_start": start, "character_end": end}
                        )
                    }
                )
            )
            cursor = end
        return self.model_copy(
            update={
                "source_text": source,
                "source_text_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "nodes": nodes,
            }
        )


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    title: str
    file_name: str
    media_type: str
    extension: str
    size_bytes: int = Field(ge=1)
    file_sha256: str
    storage_key: str
    parsed_artifact_key: str = ""
    processing_status: ProcessingStatus = "uploaded"
    processing_stage: ProcessingStage = "stored"
    requested_parser_mode: ParserMode = "structural"
    effective_parser_mode: ParserMode = "structural"
    fallback_reason: str = ""
    document_summary: str = ""
    structure_diagnostics: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    parser_backend: str = "docling_v2"
    parser_version: str = ""
    ocr_backend: str = "docling"
    ocr_version: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_revision: str = ""
    embedding_dimension: int = Field(default=1024, ge=1)
    chunk_count: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    chunk_id: str
    source_section_id: str | None = None
    parent_section_id: str | None = None
    chunk_type: ChunkType
    ordinal: int = Field(ge=0)
    page_content: str
    normalized_text: str
    search_tokens: str
    heading_path: list[str] = Field(default_factory=list)
    locator: SourceLocator = Field(default_factory=SourceLocator)
    context_metadata: dict = Field(default_factory=dict)
    content_sha256: str
    embedding_model: str
    embedding_revision: str
    embedding: list[float] = Field(min_length=1)
    created_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_scope(self) -> DocumentChunk:
        if self.chunk_type == "naive" and (
            self.source_section_id or self.parent_section_id
        ):
            raise ValueError("普通Chunk不能包含章节树ID")
        if not self.page_content.strip():
            raise ValueError("Chunk内容不能为空")
        return self


class ProcessingJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    document_id: str
    status: Literal["pending", "processing", "completed", "failed"] = "pending"
    stage: ProcessingStage = "stored"
    attempt_count: int = Field(default=0, ge=0)
    available_at: str = Field(default_factory=utc_now)
    locked_at: str | None = None
    worker_id: str = ""
    error_code: str = ""
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


__all__ = [
    "ChunkType",
    "DocumentChunk",
    "DocumentNode",
    "DocumentRecord",
    "ParsedDocument",
    "ParserMode",
    "ProcessingJob",
    "ProcessingStage",
    "ProcessingStatus",
    "SourceLocator",
    "utc_now",
]
