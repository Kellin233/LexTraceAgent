from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Protocol

from .models import (
    DocumentChunk,
    DocumentNode,
    DocumentRecord,
    ParsedDocument,
    SourceLocator,
)
from .search_text import normalize_search_text, search_text, tokenize_search_text
from .docling_v2 import DocumentStructure, validate_structure


class TextModel(Protocol):
    model_name: str
    revision: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class ChunkBuildResult:
    chunks: list[DocumentChunk]
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Draft:
    chunk_type: str
    ordinal: int
    page_content: str
    source_section_id: str | None
    parent_section_id: str | None
    heading_path: list[str]
    locator: SourceLocator
    context_metadata: dict


@dataclass
class _SectionNode:
    section_id: str
    content: str
    parent: _SectionNode | None = None
    children: list[_SectionNode] = field(default_factory=list)


class DocumentChunker:
    """构建普通切片或 LexTrace 章节上下文 Document。"""

    def __init__(
        self,
        text_model: TextModel,
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> None:
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("普通切片参数必须满足0 <= overlap < size")
        self.text_model = text_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build_naive(self, record: DocumentRecord, parsed: ParsedDocument) -> ChunkBuildResult:
        full_text = parsed.full_text
        drafts: list[_Draft] = []
        for ordinal, (start, end) in enumerate(self._recursive_slices(full_text)):
            content = full_text[start:end]
            if not content.strip():
                continue
            nodes = self._nodes_for_range(parsed.nodes, start, end)
            heading_path = nodes[-1].heading_path if nodes else []
            metadata = {
                "parsing_method": "naive",
                "chunking_strategy": "naive",
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "character_start": start,
                "character_end": end,
            }
            metadata.update(self._element_context(nodes))
            drafts.append(
                _Draft(
                    chunk_type="naive",
                    ordinal=ordinal,
                    page_content=content,
                    source_section_id=None,
                    parent_section_id=None,
                    heading_path=heading_path,
                    locator=self._locator(nodes, start, end),
                    context_metadata=metadata,
                )
            )
        if not drafts:
            raise ValueError("文档没有可生成Chunk的正文")
        return ChunkBuildResult(chunks=self._embed(record, drafts))

    def build_structural(
        self,
        record: DocumentRecord,
        parsed: ParsedDocument,
        structure: DocumentStructure,
    ) -> ChunkBuildResult:
        parsed = parsed.materialize_source()
        full_text = parsed.full_text
        positions = validate_structure(full_text, structure)
        by_id = {item.id: item for item in structure.sections}
        root = _SectionNode(section_id="__root__", content="Root")
        tree_nodes = {item.id: _SectionNode(section_id=item.id, content=item.content) for item in structure.sections}
        for section in structure.sections:
            parent = tree_nodes.get(section.parent_section_id) or root
            node = tree_nodes[section.id]
            node.parent = parent
            parent.children.append(node)

        drafts: list[_Draft] = []
        for section in structure.sections:
            start, end = positions[section.id]
            ancestors = self._ancestors(tree_nodes[section.id], root)
            heading_path = self._compact_heading_path(
                [
                    by_id[item].heading_text or self._heading(by_id[item].content)
                    for item in [*ancestors, section.id]
                    if by_id[item].heading_text or (by_id[item].role != "preamble" and by_id[item].content)
                ]
            )
            direct_end = min([positions[item.section_id][0] for item in tree_nodes[section.id].children] or [end])
            if direct_end <= start:
                direct_end = end
            slices = self._recursive_slices(full_text[start:direct_end])
            for section_index, (relative_start, relative_end) in enumerate(slices):
                chunk_start = start + relative_start
                chunk_end = start + relative_end
                content = full_text[chunk_start:chunk_end]
                if not content.strip():
                    continue
                metadata = self._context_metadata(
                    "single_node",
                    section.id,
                    ancestors,
                    [],
                    positions,
                    source_spans=[(chunk_start, chunk_end)],
                )
                metadata.update(
                    {
                        "section_chunk_index": section_index,
                        "section_chunk_count": len(slices),
                    }
                )
                chunk_nodes = self._nodes_for_range(parsed.nodes, chunk_start, chunk_end)
                metadata.update(self._element_context(chunk_nodes))
                drafts.append(
                    _Draft(
                        chunk_type="single_node",
                        ordinal=len(drafts),
                        page_content=content,
                        source_section_id=section.id,
                        parent_section_id=section.parent_section_id,
                        heading_path=heading_path,
                        context_metadata=metadata,
                        locator=self._locator(chunk_nodes, chunk_start, chunk_end),
                    )
                )

        return ChunkBuildResult(chunks=self._embed(record, drafts))

    def _embed(self, record: DocumentRecord, drafts: list[_Draft]) -> list[DocumentChunk]:
        searchable_texts = [search_text(record.title, item.heading_path, item.page_content) for item in drafts]
        vectors = self.text_model.embed(searchable_texts)
        if len(vectors) != len(drafts):
            raise ValueError("Embedding数量与Chunk数量不一致")
        chunks: list[DocumentChunk] = []
        for draft, searchable, vector in zip(drafts, searchable_texts, vectors):
            if len(vector) != 1024 or any(not math.isfinite(float(value)) for value in vector):
                raise ValueError("Embedding必须是1024维有限数值")
            content_sha = hashlib.sha256(draft.page_content.encode("utf-8")).hexdigest()
            stable_key = (
                f"{draft.source_section_id}|{draft.locator.character_start}"
                if draft.source_section_id
                else str(draft.ordinal)
            )
            digest = hashlib.sha256(
                f"{record.document_id}|{draft.chunk_type}|{stable_key}|{content_sha}".encode()
            ).hexdigest()[:32]
            chunks.append(
                DocumentChunk(
                    document_id=record.document_id,
                    chunk_id=f"chunk-{digest}",
                    source_section_id=draft.source_section_id,
                    parent_section_id=draft.parent_section_id,
                    chunk_type=draft.chunk_type,
                    ordinal=draft.ordinal,
                    page_content=draft.page_content,
                    normalized_text=normalize_search_text(searchable),
                    search_tokens=" ".join(tokenize_search_text(searchable)),
                    heading_path=draft.heading_path,
                    locator=draft.locator,
                    context_metadata=draft.context_metadata,
                    content_sha256=content_sha,
                    embedding_model=self.text_model.model_name,
                    embedding_revision=self.text_model.revision,
                    embedding=[float(value) for value in vector],
                )
            )
        self._validate_scope(record, chunks)
        return chunks

    def _recursive_slices(self, text: str) -> list[tuple[int, int]]:
        if not text:
            return []
        separators = ("\n\n", "\n", "。", "；", "，", ".", ";", ",", " ")
        result: list[tuple[int, int]] = []
        start = 0
        while start < len(text):
            maximum = min(len(text), start + self.chunk_size)
            end = maximum
            unsplittable_token = False
            if maximum < len(text):
                minimum = min(maximum, start + max(self.chunk_overlap + 1, self.chunk_size // 2))
                for separator in separators:
                    position = text.rfind(separator, minimum, maximum)
                    if position >= minimum:
                        end = position + len(separator)
                        break
                # If no separator was found, do not cut an English token at
                # ``maximum``.  A single token longer than the configured
                # chunk size is the explicit fallback and remains bounded.
                if (
                    end == maximum
                    and maximum < len(text)
                    and self._is_word_char(text[maximum - 1])
                    and self._is_word_char(text[maximum])
                ):
                    token_start = maximum - 1
                    while (
                        token_start > start
                        and self._is_word_char(text[token_start - 1])
                        and self._is_word_char(text[token_start])
                    ):
                        token_start -= 1
                    token_end = maximum
                    while (
                        token_end < len(text)
                        and self._is_word_char(text[token_end - 1])
                        and self._is_word_char(text[token_end])
                    ):
                        token_end += 1
                    if token_end - token_start > self.chunk_size:
                        # An unsplittable token is the explicit bounded
                        # fallback; allowing overlap to start inside it keeps
                        # the source fully covered and avoids a dead loop.
                        unsplittable_token = True
                    else:
                        end = token_start if token_start > start else token_end
            if end <= start:
                end = maximum
            result.append((start, end))
            if end >= len(text):
                break
            next_start = max(start + 1, end - self.chunk_overlap)
            # Keep overlap, but never begin inside an English word. Moving the
            # boundary forward is safe because the previous chunk already
            # covers the skipped overlap.
            if not unsplittable_token:
                while (
                    next_start < len(text)
                    and next_start > 0
                    and self._is_word_char(text[next_start - 1])
                    and self._is_word_char(text[next_start])
                ):
                    next_start += 1
                while next_start < len(text) and text[next_start].isspace():
                    next_start += 1
            start = next_start
        return result

    @staticmethod
    def _is_word_char(value: str) -> bool:
        return value.isalnum() or value in "-_'’"

    @staticmethod
    def _node_ranges(nodes: list[DocumentNode]) -> list[tuple[DocumentNode, int, int]]:
        rows: list[tuple[DocumentNode, int, int]] = []
        selected = [item for item in nodes if item.text.strip()]
        if all(
            node.locator.character_start is not None and node.locator.character_end is not None for node in selected
        ):
            return [
                (
                    node,
                    node.locator.character_start or 0,
                    node.locator.character_end or 0,
                )
                for node in selected
            ]
        cursor = 0
        for index, node in enumerate(selected):
            start = cursor
            end = start + len(node.text)
            rows.append((node, start, end))
            cursor = end + (1 if index < len(selected) - 1 else 0)
        return rows

    @classmethod
    def _nodes_for_range(
        cls,
        nodes: list[DocumentNode],
        start: int,
        end: int,
    ) -> list[DocumentNode]:
        return [node for node, left, right in cls._node_ranges(nodes) if left < end and right > start]

    @staticmethod
    def _element_context(nodes: list[DocumentNode]) -> dict:
        """Carry V2 native element relationships into persisted chunks."""

        selected = [node for node in nodes if node.element_ref]
        if not selected:
            return {}
        source_elements = [
            {
                "ref": node.element_ref,
                "label": node.element_label,
                "semantic_label": node.element_metadata.get("semantic_label", ""),
                "parent_ref": node.parent_ref or None,
                "group_ref": node.group_ref or None,
                "provenance": node.element_metadata.get("provenance", []),
            }
            for node in selected
        ]
        return {
            "element_refs": [row["ref"] for row in source_elements],
            "element_labels": list(dict.fromkeys(row["label"] for row in source_elements)),
            "semantic_labels": list(
                dict.fromkeys(row["semantic_label"] for row in source_elements if row["semantic_label"])
            ),
            "form_groups": list(
                dict.fromkeys(
                    node.group_ref
                    for node in selected
                    if node.group_ref and str(node.element_metadata.get("semantic_label", "")).startswith("field_")
                )
            ),
            "source_elements": source_elements,
            "tables": [
                {"element_ref": node.element_ref, "structure": node.table}
                for node in selected
                if node.table is not None
            ],
        }

    @staticmethod
    def _locator(nodes: list[DocumentNode], start: int, end: int) -> SourceLocator:
        pages = [item.locator.page for item in nodes if item.locator.page]
        paragraphs = [item.locator.paragraph_index for item in nodes if item.locator.paragraph_index is not None]
        tables = [item.locator.table_index for item in nodes if item.locator.table_index is not None]
        return SourceLocator(
            page=min(pages) if pages else None,
            paragraph_index=min(paragraphs) if paragraphs else None,
            table_index=min(tables) if tables else None,
            character_start=start,
            character_end=end,
        )

    @staticmethod
    def _heading(content: str) -> str:
        return next((line.strip() for line in content.splitlines() if line.strip()), "")[:160]

    @staticmethod
    def _compact_heading_path(values: list[str], maximum: int = 400) -> list[str]:
        selected: list[str] = []
        remaining = maximum
        for value in reversed(values):
            cleaned = " ".join(value.split())[:160]
            if not cleaned or remaining <= 0:
                continue
            selected.append(cleaned[:remaining])
            remaining -= len(selected[-1])
        return list(reversed(selected))

    @staticmethod
    def _heading_span(
        section,
        nodes: list[DocumentNode],
        position: tuple[int, int],
    ) -> tuple[int, int]:
        start, end = position
        if section.heading_block_id:
            for node in nodes:
                if node.node_id == section.heading_block_id:
                    node_end = node.locator.character_end
                    if node_end is not None and start <= node_end <= end:
                        return start, node_end
        heading_length = len(section.heading_text.strip())
        return start, min(end, start + heading_length) if heading_length else end

    @staticmethod
    def _ancestors(node: _SectionNode, root: _SectionNode) -> list[str]:
        result: list[str] = []
        current = node.parent
        while current is not None and current is not root:
            result.append(current.section_id)
            current = current.parent
        result.reverse()
        return result

    @staticmethod
    def _descendants(node: _SectionNode) -> list[str]:
        result: list[str] = []

        def visit(parent: _SectionNode) -> None:
            for child in parent.children:
                result.append(child.section_id)
                visit(child)

        visit(node)
        return result

    @staticmethod
    def _context_metadata(
        chunking_strategy: str,
        section_id: str,
        ancestors: list[str],
        descendants: list[str],
        positions: dict[str, tuple[int, int]],
        source_spans: list[tuple[int, int]] | None = None,
    ) -> dict:
        section_start, section_end = positions[section_id]
        spans = source_spans or [(section_start, section_end)]
        return {
            "parsing_method": "structural",
            "chunking_strategy": chunking_strategy,
            "ancestor_section_ids": ancestors,
            "descendant_section_ids": descendants,
            "character_start": min(left for left, _ in spans),
            "character_end": max(right for _, right in spans),
            "source_spans": [{"start": left, "end": right} for left, right in spans],
        }

    @staticmethod
    def _validate_scope(record: DocumentRecord, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("文档没有有效Chunk")
        ids: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in ids:
                raise ValueError("Chunk ID重复")
            ids.add(chunk.chunk_id)
            if chunk.document_id != record.document_id:
                raise ValueError("Chunk与所属文档的数据范围不一致")


__all__ = ["ChunkBuildResult", "DocumentChunker", "TextModel"]
