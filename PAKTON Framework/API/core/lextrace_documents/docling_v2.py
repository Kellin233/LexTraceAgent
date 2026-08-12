"""Docling 原生 V2 解析器。

这个模块只负责读取 Docling 原生文档和生成投影；不调用旧解析器或旧结构审核。
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import DocumentNode, DocumentRecord, ParsedDocument, SourceLocator


class DoclingV2Error(RuntimeError):
    pass


class DoclingProvenanceV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int | None = None
    coordinate_origin: str = ""
    raw_bbox: dict[str, float] | None = None
    top_left_bbox: dict[str, float] | None = None
    charspan: tuple[int, int] | None = None


class DoclingElementV2(BaseModel):
    model_config = ConfigDict(extra="allow")

    ref: str
    label: str
    semantic_label: str = ""
    text: str = ""
    level: int | None = None
    parent_ref: str | None = None
    group_ref: str | None = None
    children: list[str] = Field(default_factory=list)
    searchable: bool = True
    heading_candidate: bool = False
    character_start: int | None = Field(default=None, ge=0)
    character_end: int | None = Field(default=None, ge=0)
    complete_character_start: int | None = Field(default=None, ge=0)
    complete_character_end: int | None = Field(default=None, ge=0)
    serialized_text: str = ""
    provenance: list[DoclingProvenanceV2] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class DoclingGroupV2(BaseModel):
    model_config = ConfigDict(extra="allow")

    ref: str
    label: str
    name: str = ""
    parent_ref: str | None = None
    children: list[str] = Field(default_factory=list)


class DoclingDocumentV2(BaseModel):
    model_config = ConfigDict(extra="allow")

    document_id: str
    title: str
    source_text: str
    complete_source_text: str
    elements: list[DoclingElementV2]
    groups: list[DoclingGroupV2]
    docling_json: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class Section(BaseModel):
    """由 Docling 原生标题边界编译出的章节。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=200)
    heading_block_id: str | None = None
    role: Literal["preamble", "title", "heading"] = "heading"
    level: int = Field(default=1, ge=1, le=10)
    parent_section_id: str | None = None
    character_start: int | None = Field(default=None, ge=0)
    character_end: int | None = Field(default=None, ge=0)
    heading_text: str = ""
    content: str = ""


class DocumentStructure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sections: list[Section] = Field(min_length=1)
    source_text_sha256: str = ""
    method: Literal["rules"] = "rules"
    llm_used: bool = False
    warnings: list[str] = Field(default_factory=list)


def _version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _safe_json(value: Any, *, key: str = "") -> Any:
    """将 Docling 模型转为可持久化 JSON，并清除本地路径。"""

    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            lowered = str(name).lower()
            if lowered in {"uri", "path", "filepath", "file_path", "storage_key"}:
                if lowered == "uri" and item:
                    result[name] = Path(str(item)).name
                continue
            result[name] = _safe_json(item, key=str(name))
        return result
    if isinstance(value, (list, tuple)):
        return [_safe_json(item, key=key) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _label(item: Any) -> str:
    return str(getattr(item, "label", "text")).split(".")[-1].lower()


def _bbox(value: Any, page_height: float | None) -> tuple[str, dict[str, float] | None, dict[str, float] | None]:
    if value is None:
        return "", None, None
    raw_origin = getattr(value, "coord_origin", "")
    origin = str(getattr(raw_origin, "value", raw_origin)).split(".")[-1].upper()
    raw = {
        public: float(getattr(value, internal, getattr(value, public, 0.0)))
        for public, internal in (("left", "l"), ("top", "t"), ("right", "r"), ("bottom", "b"))
    }
    normalized = value
    if origin.endswith("BOTTOMLEFT"):
        if not page_height:
            raise DoclingV2Error("PDF页面高度缺失，无法归一化坐标")
        normalized = value.to_top_left_origin(page_height)
    top_left = {
        public: float(getattr(normalized, internal, getattr(normalized, public, 0.0)))
        for public, internal in (("left", "l"), ("top", "t"), ("right", "r"), ("bottom", "b"))
    }
    return origin, raw, top_left


def _page_height(doc: Any, page: int | None) -> float | None:
    page_item = (getattr(doc, "pages", {}) or {}).get(page) if page else None
    height = getattr(getattr(page_item, "size", None), "height", None)
    return float(height) if height else None


def _text(item: Any, doc: Any | None = None) -> str:
    if _label(item) == "table" and doc is not None:
        try:
            return str(item.export_to_markdown(doc=doc))
        except Exception:
            pass
    value = getattr(item, "text", None) or getattr(item, "orig", None) or ""
    return str(value)


def _serializer_parts(serializer: Any, raw_items: list[tuple[Any, Any]], doc: Any) -> list[tuple[str, list[str]]]:
    """Return native serializer parts and their Docling references."""

    try:
        parts = serializer.get_parts(traverse_pictures=True)
    except (AttributeError, TypeError, ValueError):
        return [
            (value, [str(getattr(item, "self_ref", ""))])
            for item, _level in raw_items
            if not _is_group_item(item)
            and (value := _text(item, doc).strip())
            and getattr(item, "self_ref", None)
        ]
    result: list[tuple[str, list[str]]] = []
    for part in parts:
        text = str(getattr(part, "text", ""))
        refs = list(dict.fromkeys(
            str(span.item.self_ref)
            for span in getattr(part, "spans", [])
            if getattr(span, "item", None) is not None and getattr(span.item, "self_ref", None)
        ))
        if text and refs:
            result.append((text, refs))
        elif text:
            raise DoclingV2Error("Docling序列化片段没有元素引用")
    return result


def _build_source_from_parts(
    parts: list[tuple[str, list[str]]],
    items_by_ref: dict[str, Any],
    _serializer: Any,
    _doc: Any,
) -> tuple[str, dict[str, tuple[int, int]], dict[str, str], int, int]:
    """Build source and ranges directly from native serializer parts."""

    source_parts: list[str] = []
    ranges_by_ref: dict[str, list[tuple[int, int]]] = {}
    text_by_ref: dict[str, str] = {}
    mapped_parts = 0
    unmapped_parts = 0
    source_cursor = 0
    for part_text, refs in parts:
        if source_parts:
            source_cursor += 2
        part_start = source_cursor
        source_parts.append(part_text)
        source_cursor += len(part_text)
        part_mapped = False
        for ref in refs:
            item = items_by_ref.get(ref)
            if item is None or _label(item) in {"picture", "chart"}:
                continue
            start, end = part_start, part_start + len(part_text)
            ranges_by_ref.setdefault(ref, []).append((start, end))
            text_by_ref[ref] = part_text
            part_mapped = True
        if part_mapped:
            mapped_parts += 1
        else:
            unmapped_parts += 1
    ranges: dict[str, tuple[int, int]] = {}
    for ref, spans in ranges_by_ref.items():
        unique = list(dict.fromkeys(spans))
        if len(unique) > 1:
            raise DoclingV2Error(f"Docling元素对应多个不连续序列化片段: {ref}")
        ranges[ref] = unique[0]
    return "\n\n".join(source_parts), ranges, text_by_ref, mapped_parts, unmapped_parts


def _picture_classification(payload: dict[str, Any]) -> str:
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    classification = meta.get("classification") if isinstance(meta.get("classification"), dict) else {}
    predictions = classification.get("predictions")
    if isinstance(predictions, list) and predictions:
        first = predictions[0]
        if isinstance(first, dict):
            return str(first.get("class_name", ""))
    annotations = payload.get("annotations")
    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict) or annotation.get("kind") != "classification":
                continue
            predicted = annotation.get("predicted_classes")
            if isinstance(predicted, list) and predicted and isinstance(predicted[0], dict):
                return str(predicted[0].get("class_name", ""))
    return ""


def _group_name(item: Any) -> str:
    return str(getattr(item, "name", "") or getattr(item, "label", "") or "").split(".")[-1].lower()


def _is_group_item(item: Any) -> bool:
    try:
        from docling_core.types.doc import GroupItem

        return isinstance(item, GroupItem) or _label(item) in {
            "form_area",
            "key_value_area",
        }
    except ImportError:
        name = type(item).__name__.lower()
        return name.endswith("group") or name.endswith("groupitem") or _label(item) in {"form_area", "key_value_area"}


def _is_form_group(group: DoclingGroupV2) -> bool:
    value = f"{group.label} {group.name}".lower()
    return any(token in value for token in ("form", "field", "key_value"))


def _is_form_element(label: str) -> bool:
    return label in {
        "form",
        "key_value_region",
        "field_region",
        "field_heading",
        "field_item",
        "field_key",
        "field_value",
        "field_hint",
        "checkbox_selected",
        "checkbox_unselected",
        "empty_value",
    }


def _ancestor_group_refs(ref: str | None, groups: dict[str, DoclingGroupV2]) -> list[str]:
    result: list[str] = []
    current = ref
    while current and current not in result:
        result.append(current)
        current = groups.get(current).parent_ref if current in groups else None
    return result


def _item_geometry(item: Any, doc: Any) -> tuple[int | None, dict[str, float] | None]:
    """Return the first item's page and normalized box for layout-only grouping."""

    prov = next(iter(getattr(item, "prov", []) or []), None)
    if prov is None:
        return None, None
    page = int(getattr(prov, "page_no", 0) or 0) or None
    _, _, box = _bbox(getattr(prov, "bbox", None), _page_height(doc, page))
    return page, box


def _looks_like_short_field(text: str) -> bool:
    value = " ".join(text.split())
    return bool(value) and len(value) <= 80 and not re.search(r"[.!?;。！？；]$", value)


def _infer_form_clusters(
    raw_items: list[tuple[Any, Any]],
    doc: Any,
    groups: dict[str, DoclingGroupV2],
) -> dict[str, tuple[str, list[str]]]:
    """Infer ungrouped form-like runs from layout only.

    This deliberately uses no vocabulary.  It only recognizes a short heading
    followed by a tight, aligned run of short field-like lines on one page.
    """

    items = [
        item
        for item, _level in raw_items
        if getattr(item, "self_ref", None)
        and not _is_group_item(item)
        and not any(
            _is_form_group(groups[ref])
            for ref in _ancestor_group_refs(getattr(getattr(item, "parent", None), "cref", None), groups)
            if ref in groups
        )
    ]
    inferred: dict[str, tuple[str, list[str]]] = {}
    occupied: set[str] = set()
    for index, heading in enumerate(items):
        heading_ref = str(getattr(heading, "self_ref", ""))
        if heading_ref in occupied or _label(heading) not in {"title", "section_header"}:
            continue
        heading_text = _text(heading, doc).strip()
        page, heading_box = _item_geometry(heading, doc)
        if not heading_ref or not heading_box or page is None or not _looks_like_short_field(heading_text):
            continue
        members = [heading_ref]
        previous_box = heading_box
        for candidate in items[index + 1 : index + 7]:
            candidate_ref = str(getattr(candidate, "self_ref", ""))
            candidate_page, candidate_box = _item_geometry(candidate, doc)
            candidate_text = _text(candidate, doc).strip()
            if (
                not candidate_ref
                or candidate_page != page
                or _label(candidate)
                not in {
                    "text",
                    "paragraph",
                    "field_item",
                    "field_key",
                    "field_value",
                    "field_hint",
                    "checkbox_selected",
                    "checkbox_unselected",
                    "empty_value",
                }
                or not candidate_box
                or not _looks_like_short_field(candidate_text)
            ):
                break
            gap = candidate_box["top"] - previous_box["bottom"]
            if gap < -2 or gap > 24 or abs(candidate_box["left"] - heading_box["left"]) > 20:
                break
            members.append(candidate_ref)
            previous_box = candidate_box
        if len(members) < 3:
            continue
        group_ref = "#/virtual_forms/" + hashlib.sha256("|".join(members).encode("utf-8")).hexdigest()[:24]
        occupied.update(members)
        inferred.update({ref: (group_ref, members) for ref in members})
    return inferred


def _is_furniture(
    label: str,
    text: str,
    repeated_texts: set[str],
    bbox: dict[str, float] | None,
    page_height: float | None,
) -> bool:
    if label in {"page_header", "page_footer"}:
        return True
    if label == "text" and re.fullmatch(r"[-—–]?\s*\d{1,4}\s*[-—–]?", text.strip()):
        return True
    if bbox and page_height and len(text.strip()) <= 160:
        if bbox["bottom"] <= page_height * 0.05 or bbox["top"] >= page_height * 0.95:
            return True
    # 跨 60% 以上页面重复的短文本是页眉/页脚家具；不再让坐标边界
    # 把居中的模板页眉漏掉。第一页只有明确 title 标签才可保留。
    return text.strip() in repeated_texts and len(text.strip()) <= 160


class DoclingV2Parser:
    name = "docling_v2"

    def __init__(self) -> None:
        self.version = _version("docling")
        self.converter = None

    def _converter(self):
        if self.converter is not None:
            return self.converter
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                HeadingHierarchyOptions,
                PdfPipelineOptions,
                TableFormerMode,
                TableStructureOptions,
            )
            from docling.document_converter import (
                DocumentConverter,
                PdfFormatOption,
                WordFormatOption,
            )
        except ImportError as exc:
            raise DoclingV2Error("Docling没有安装") from exc
        options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            table_structure_options=TableStructureOptions(
                mode=TableFormerMode.ACCURATE,
                do_cell_matching=True,
            ),
            heading_hierarchy_options=HeadingHierarchyOptions(
                enabled=True,
                use_bookmarks=True,
                use_numbering=True,
                use_style=True,
            ),
            enable_remote_services=False,
            allow_external_plugins=False,
            do_picture_classification=True,
            do_picture_description=False,
            do_chart_extraction=False,
            do_code_enrichment=False,
            do_formula_enrichment=False,
            generate_page_images=False,
            generate_picture_images=False,
            generate_table_images=False,
        )
        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                InputFormat.DOCX: WordFormatOption(),
            },
        )
        self.converter = converter
        return self.converter

    def parse_native(self, record: DocumentRecord, path: Path) -> DoclingDocumentV2:
        if record.extension == "txt":
            return self._parse_txt(record, path)
        if record.extension not in {"pdf", "docx"}:
            raise DoclingV2Error(f"不支持的文档格式: {record.extension}")
        try:
            doc = self._converter().convert(path).document
        except Exception as exc:
            raise DoclingV2Error(f"Docling解析失败: {type(exc).__name__}") from exc
        return self._from_docling(record, doc)

    def parse(self, record: DocumentRecord, path: Path) -> ParsedDocument:
        return self.project(record, self.parse_native(record, path))

    def _parse_txt(self, record: DocumentRecord, path: Path) -> DoclingDocumentV2:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise DoclingV2Error("TXT文件不是有效UTF-8文本") from exc
        rows = [
            match for match in re.finditer(r"[^\r\n]*(?:\r\n|\n|\r|$)", source) if match.group(0).rstrip("\r\n").strip()
        ]
        blank_separators = [
            {"character_start": match.start(), "character_end": match.end()}
            for match in re.finditer(r"(?:\r?\n|\r){2,}", source)
        ]
        markers = []
        for match in rows:
            value = match.group(0).rstrip("\r\n").strip()
            marker = re.match(
                r"^(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)]|[A-Z][.)]|\([A-Za-z0-9]+\)|[一二三四五六七八九十]+、)\s+",
                value,
            )
            if marker:
                token = marker.group(0).strip().rstrip(".)、")
                style = "decimal" if token[:1].isdigit() else token[:1]
                level = token.count(".") + 1 if token[:1].isdigit() else 1
                markers.append((style, level))
        confirmed = {key for key, count in Counter(markers).items() if count >= 2}
        elements = []
        blank_lines = 0
        previous_end = 0
        for index, match in enumerate(rows, 1):
            value = match.group(0).rstrip("\r\n")
            blank_lines += len(re.findall(r"(?:\r?\n){2,}", source[previous_end : match.start()]))
            previous_end = match.end()
            left = match.start() + len(value) - len(value.lstrip())
            text = value.strip()
            marker = re.match(
                r"^(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)]|[A-Z][.)]|\([A-Za-z0-9]+\)|[一二三四五六七八九十]+、)\s+",
                text,
            )
            heading = False
            level = None
            if marker and len(text) <= 160 and not re.search(r"[。!?！？;；]", text):
                token = marker.group(0).strip().rstrip(".)、")
                style = "decimal" if token[:1].isdigit() else token[:1]
                level = token.count(".") + 1 if token[:1].isdigit() else 1
                heading = (style, level) in confirmed
            elements.append(
                DoclingElementV2(
                    ref=f"#/texts/{index}",
                    label="section_header" if heading else "text",
                    semantic_label="heading" if heading else "text",
                    text=text,
                    level=level if heading else None,
                    searchable=True,
                    heading_candidate=heading,
                    character_start=left,
                    character_end=left + len(text),
                    complete_character_start=left,
                    complete_character_end=left + len(text),
                    serialized_text=text,
                    payload={"character_start": left, "character_end": left + len(text)},
                )
            )
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        return DoclingDocumentV2(
            document_id=record.document_id,
            title=record.title,
            source_text=source,
            complete_source_text=source,
            elements=elements,
            groups=[],
            diagnostics={
                "format": "txt",
                "blank_line_separator_count": blank_lines,
                "blank_line_separators": blank_separators,
                "element_count": len(elements),
                "element_labels": dict(Counter(item.label for item in elements)),
                "source_text_sha256": digest,
            },
        )

    def _from_docling(self, record: DocumentRecord, doc: Any) -> DoclingDocumentV2:
        raw_items = list(doc.iterate_items(with_groups=True, traverse_pictures=True))
        from docling_core.transforms.serializer.plain_text import PlainTextDocSerializer, PlainTextParams
        try:
            serializer = PlainTextDocSerializer(
                doc=doc,
                params=PlainTextParams(traverse_pictures=True, blocked_meta_names={"classification"}),
            )
        except (TypeError, ValueError):
            # Unit fixtures expose only Docling's iteration contract.
            class FixtureSerializer:
                def get_parts(self, **_kwargs: Any):
                    return [
                        SimpleSerializationPart(value, item)
                        for item, _level in raw_items
                        if not _is_group_item(item) and (value := _text(item, doc).strip())
                    ]

                def serialize(self, *, item: Any, **_kwargs: Any):
                    return type("Result", (), {"text": _text(item, doc).strip()})()

            class SimpleSerializationPart:
                def __init__(self, text: str, item: Any) -> None:
                    self.text = text
                    self.spans = [type("Span", (), {"item": item})()]

            serializer = FixtureSerializer()
        groups: list[DoclingGroupV2] = []
        group_by_ref: dict[str, DoclingGroupV2] = {}
        for item, _level in raw_items:
            ref = str(getattr(item, "self_ref", ""))
            if not ref or not _is_group_item(item):
                continue
            group = DoclingGroupV2(
                ref=ref,
                label=_label(item),
                name=_group_name(item),
                parent_ref=getattr(getattr(item, "parent", None), "cref", None),
                children=[getattr(child, "cref", str(child)) for child in getattr(item, "children", []) or []],
            )
            groups.append(group)
            group_by_ref[ref] = group
        pages = {
            int(getattr(prov, "page_no", 0))
            for item, _level in raw_items
            for prov in getattr(item, "prov", []) or []
            if getattr(prov, "page_no", None)
        }
        page_by_text: dict[str, set[int]] = {}
        for item, _level in raw_items:
            if _is_group_item(item):
                continue
            value = _text(item, doc).strip()
            if not value:
                continue
            for prov in getattr(item, "prov", []) or []:
                if page := int(getattr(prov, "page_no", 0) or 0):
                    page_by_text.setdefault(value, set()).add(page)
        repeated_texts = {
            value
            for value, found_pages in page_by_text.items()
            if len(found_pages) >= 2 and len(found_pages) / max(len(pages), 1) >= 0.60
        }
        first_page_title_ref = next(
            (
                str(getattr(item, "self_ref", ""))
                for item, _level in raw_items
                if _label(item) == "title" and _item_geometry(item, doc)[0] == 1
            ),
            "",
        )
        furniture_refs: set[str] = set()
        for item, _level in raw_items:
            ref = str(getattr(item, "self_ref", ""))
            if not ref or _is_group_item(item):
                continue
            label = _label(item)
            text = _text(item, doc).strip()
            page, box = _item_geometry(item, doc)
            furniture = _is_furniture(label, text, repeated_texts, box, _page_height(doc, page))
            if furniture and ref != first_page_title_ref:
                furniture_refs.add(ref)
        items_by_ref = {
            str(getattr(item, "self_ref", "")): item
            for item, _level in raw_items
            if getattr(item, "self_ref", None)
        }
        complete_parts = _serializer_parts(serializer, raw_items, doc)
        (
            complete_source,
            complete_ranges,
            _complete_text_by_ref,
            complete_mapped_parts,
            complete_unmapped_parts,
        ) = _build_source_from_parts(complete_parts, items_by_ref, serializer, doc)

        if isinstance(serializer, PlainTextDocSerializer):
            class FilteredPlainTextDocSerializer(PlainTextDocSerializer):
                excluded_item_refs: set[str] = Field(default_factory=set)

                def get_excluded_refs(self, **kwargs: Any) -> set[str]:
                    return super().get_excluded_refs(**kwargs) | self.excluded_item_refs

            filtered_serializer = FilteredPlainTextDocSerializer(
                doc=doc,
                excluded_item_refs=furniture_refs,
                params=PlainTextParams(traverse_pictures=True, blocked_meta_names={"classification"}),
            )
        else:
            class FilteredFixtureSerializer:
                def get_parts(self, **_kwargs: Any):
                    return [
                        SimpleSerializationPart(value, item)
                        for item, _level in raw_items
                        if not _is_group_item(item)
                        and str(getattr(item, "self_ref", "")) not in furniture_refs
                        and (value := _text(item, doc).strip())
                    ]

                def serialize(self, *, item: Any, **_kwargs: Any):
                    return type("Result", (), {"text": _text(item, doc).strip()})()

            filtered_serializer = FilteredFixtureSerializer()
        source_parts = _serializer_parts(filtered_serializer, raw_items, doc)
        source, source_ranges, source_text_by_ref, mapped_parts, unmapped_parts = _build_source_from_parts(
            source_parts, items_by_ref, filtered_serializer, doc
        )
        inferred_forms = _infer_form_clusters(raw_items, doc, group_by_ref)
        for group_ref, members in {group_ref: members for group_ref, members in inferred_forms.values()}.items():
            groups.append(
                DoclingGroupV2(
                    ref=group_ref,
                    label="form_area",
                    name="inferred_form_area",
                    parent_ref="#/body",
                    children=members,
                )
            )
            group_by_ref[group_ref] = groups[-1]
        elements: list[DoclingElementV2] = []
        labels = Counter()
        excluded_furniture = 0
        excluded_form_headings = 0
        mapped = 0
        searchable_text_count = 0
        provenance_count = 0
        chart_classifications: Counter[str] = Counter()
        for item, level in raw_items:
            ref = str(getattr(item, "self_ref", ""))
            if not ref or _is_group_item(item):
                continue
            label = _label(item)
            text = _text(item, doc).strip()
            parent_ref = getattr(getattr(item, "parent", None), "cref", None)
            group_refs = _ancestor_group_refs(parent_ref, group_by_ref)
            group_ref = next((ref for ref in group_refs if ref in group_by_ref), None)
            inferred_group = inferred_forms.get(ref)
            if inferred_group:
                group_ref = inferred_group[0]
                group_refs.append(group_ref)
            form_member = _is_form_element(label) or any(
                _is_form_group(group_by_ref[ref]) for ref in group_refs if ref in group_by_ref
            )
            semantic_label = label
            if inferred_group and label not in {"title", "section_header"}:
                # Ungrouped short rows have no native key/value label; preserve
                # them as generic field keys until a richer Docling label exists.
                semantic_label = "field_key"
            elif _is_form_element(label):
                semantic_label = label
            elif form_member:
                if label in {"title", "section_header"}:
                    semantic_label = "field_heading"
                elif text.rstrip().endswith(":"):
                    semantic_label = "field_key"
                elif label in {"text", "paragraph"}:
                    semantic_label = "field_value"
            provs: list[DoclingProvenanceV2] = []
            for prov in getattr(item, "prov", []) or []:
                page = int(getattr(prov, "page_no", 0) or 0) or None
                coordinate_origin, raw_bbox, top_left_bbox = _bbox(getattr(prov, "bbox", None), _page_height(doc, page))
                provs.append(
                    DoclingProvenanceV2(
                        page=page,
                        coordinate_origin=coordinate_origin,
                        raw_bbox=raw_bbox,
                        top_left_bbox=top_left_bbox,
                        charspan=getattr(prov, "charspan", None),
                    )
                )
            provenance_count += bool(provs)
            page = provs[0].page if provs else None
            top_left_bbox = provs[0].top_left_bbox if provs else None
            furniture = _is_furniture(
                label,
                text,
                repeated_texts,
                top_left_bbox,
                _page_height(doc, page),
            )
            first_page_title = ref == first_page_title_ref
            search_candidate = bool(text) and (not furniture or first_page_title)
            searchable = search_candidate
            heading_candidate = label in {"title", "section_header"} and not form_member and search_candidate
            if form_member and label in {"title", "section_header"}:
                heading_candidate = False
                excluded_form_headings += 1
            if furniture and not first_page_title:
                excluded_furniture += 1
            payload = _safe_json(item)
            complete_span = complete_ranges.get(ref)
            source_span = source_ranges.get(ref)
            element_text = source_text_by_ref.get(ref, "")
            complete_start, complete_end = complete_span or (None, None)
            character_start, character_end = source_span or (None, None)
            if label in {"picture", "chart"}:
                chart_classifications[_picture_classification(payload)] += 1
            if search_candidate and text and source_span is None:
                # Native picture/form children without a serializer span stay
                # in the audit JSON, but are not projected into retrieval.
                searchable = False
            element = DoclingElementV2(
                ref=ref,
                label=label,
                semantic_label=semantic_label,
                text=text,
                level=max(1, int(getattr(item, "level", level) or level or 1)) if heading_candidate else None,
                parent_ref=parent_ref,
                group_ref=group_ref,
                children=[getattr(child, "cref", str(child)) for child in getattr(item, "children", []) or []],
                searchable=searchable,
                heading_candidate=heading_candidate,
                character_start=character_start if searchable else None,
                character_end=character_end if searchable else None,
                complete_character_start=complete_start,
                complete_character_end=complete_end,
                serialized_text=element_text,
                provenance=provs,
                payload=payload if isinstance(payload, dict) else {"raw": payload},
            )
            elements.append(element)
            labels[label] += 1
            if search_candidate and text:
                searchable_text_count += 1
            if search_candidate and text and source_span:
                mapped += 1
        unmapped_element_count = searchable_text_count - mapped
        missing_required = [
            element.ref
            for element in elements
            if element.text
            and element.ref not in furniture_refs
            and element.label in {"title", "section_header", "table"}
            and element.character_start is None
        ]
        if missing_required:
            raise DoclingV2Error(f"Docling标题或表格缺少字符区间: {missing_required[0]}")
        mapped_candidate_count = searchable_text_count
        json_doc = _safe_json(doc.export_to_dict(mode="json"))
        diagnostics = {
            "format": "pdf",
            "page_count": len(getattr(doc, "pages", {}) or {}),
            "element_count": len(elements),
            "group_count": len(groups),
            "element_labels": dict(labels),
            "table_count": labels.get("table", 0),
            "page_header_count": labels.get("page_header", 0),
            "page_footer_count": labels.get("page_footer", 0),
            "picture_count": labels.get("picture", 0),
            "chart_count": labels.get("chart", 0),
            "picture_classifications": dict(chart_classifications),
            "formula_count": labels.get("formula", 0),
            "code_count": labels.get("code", 0),
            "enrichment": {
                "picture_description": "disabled",
                "chart_extraction": "disabled",
                "code": "disabled",
                "formula": "disabled",
            },
            "mapping_method": "docling_serializer_spans",
            "serialized_part_count": len(source_parts),
            "mapped_part_count": mapped_parts,
            "unmapped_part_count": unmapped_parts,
            "complete_serialized_part_count": len(complete_parts),
            "complete_mapped_part_count": complete_mapped_parts,
            "complete_unmapped_part_count": complete_unmapped_parts,
            "form_group_count": sum(_is_form_group(group) for group in groups),
            "native_form_element_count": sum(_is_form_element(item.label) for item in elements),
            "inferred_form_group_count": len({row[0] for row in inferred_forms.values()}),
            "semantic_labels": dict(Counter(item.semantic_label for item in elements)),
            "form_field_count": sum(item.semantic_label.startswith("field_") for item in elements),
            "excluded_furniture_count": excluded_furniture,
            "excluded_form_heading_count": excluded_form_headings,
            "character_mapping_rate": round(
                mapped_parts / len(source_parts) if source_parts else 1.0,
                6,
            ),
            "element_character_mapping_rate": round(
                mapped / mapped_candidate_count if mapped_candidate_count else 1.0,
                6,
            ),
            "searchable_text_element_count": mapped_candidate_count,
            "unmapped_searchable_element_count": unmapped_element_count,
            "unmapped_element_count": unmapped_element_count,
            "non_text_element_count": sum(not item.text for item in elements),
            "provenance_completeness": round(provenance_count / max(len(elements), 1), 6),
            "heading_level_count": len({item.level for item in elements if item.heading_candidate and item.level}),
            "heading_level_counts": dict(
                Counter(str(item.level) for item in elements if item.heading_candidate and item.level)
            ),
            "heading_count": sum(item.heading_candidate for item in elements),
            "mapped_heading_count": sum(
                item.heading_candidate and item.character_start is not None for item in elements
            ),
            "mapped_table_count": sum(
                item.label == "table" and item.character_start is not None for item in elements
            ),
            "source_text_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        }
        return DoclingDocumentV2(
            document_id=record.document_id,
            title=str(getattr(doc, "name", "") or record.title),
            source_text=source,
            complete_source_text=complete_source,
            elements=elements,
            groups=groups,
            docling_json=json_doc if isinstance(json_doc, dict) else {},
            diagnostics=diagnostics,
        )

    def project(self, record: DocumentRecord, document: DoclingDocumentV2) -> ParsedDocument:
        nodes: list[DocumentNode] = []
        heading_path: list[tuple[int, str]] = []
        for index, element in enumerate(document.elements, 1):
            content = element.serialized_text or element.text
            if not content:
                continue
            start = element.character_start if element.searchable else None
            end = element.character_end if element.searchable else None
            if element.searchable and (start is None or end is None):
                raise DoclingV2Error(f"Docling可检索元素缺少字符区间: {element.ref}")
            if element.heading_candidate and start is not None:
                level = element.level or 1
                heading_path = [item for item in heading_path if item[0] < level]
                heading_path.append((level, element.text or content))
            label = element.label
            node_type = "paragraph"
            if label == "title":
                node_type = "title"
            elif label == "section_header" and element.heading_candidate:
                node_type = "heading"
            elif label == "list_item":
                node_type = "list_item"
            elif label == "table":
                node_type = "table"
            elif label in {"picture", "chart", "formula", "code"}:
                node_type = "image_text"
            prov = element.provenance[0] if element.provenance else None
            table = element.payload if label == "table" else None
            context_metadata = {
                "element_label": element.label,
                "element_ref": element.ref,
                "parent_ref": element.parent_ref,
                "group_ref": element.group_ref,
                "searchable": element.searchable,
            }
            if element.group_ref:
                context_metadata["form_group"] = element.group_ref
            nodes.append(
                DocumentNode(
                    node_id=f"v2-{record.document_id}-{index}",
                    node_type=node_type,
                    raw_text=element.text,
                    text=content if element.searchable and start is not None else "",
                    heading_level=element.level if element.heading_candidate else None,
                    heading_path=[item[1] for item in heading_path] if element.searchable else [],
                    locator=SourceLocator(
                        page=prov.page if prov else None,
                        bounding_box=prov.top_left_bbox if prov else None,
                        character_start=start,
                        character_end=end,
                    ),
                    table=table,
                    element_label=element.label,
                    element_ref=element.ref,
                    parent_ref=element.parent_ref or "",
                    group_ref=element.group_ref or "",
                    element_metadata={
                        "searchable": element.searchable,
                        "heading_candidate": element.heading_candidate,
                        "semantic_label": element.semantic_label,
                        "complete_character_start": element.complete_character_start,
                        "complete_character_end": element.complete_character_end,
                        "children": element.children,
                        "provenance": element.model_dump(mode="json").get("provenance", []),
                        **context_metadata,
                    },
                    searchable=element.searchable and bool(start is not None),
                )
            )
        parsed = ParsedDocument(
            document_id=record.document_id,
            title=document.title,
            nodes=nodes,
            source_text=document.source_text,
            complete_source_text=document.complete_source_text,
            parser_backend=self.name,
            parser_version=self.version,
            ocr_backend="docling",
            ocr_version=self.version,
            parser_diagnostics={"docling_v2": document.diagnostics},
            docling_v2=document.model_dump(mode="json"),
        )
        return parsed.materialize_source()


def build_v2_structure(parsed: ParsedDocument) -> DocumentStructure:
    """仅依据 V2 投影中的 Docling 标题候选编译章节，不调用旧审核。"""

    by_id = {node.node_id: node for node in parsed.nodes}
    anchors = [
        node
        for node in parsed.nodes
        if node.text.strip()
        and node.element_metadata.get("heading_candidate")
        and node.locator.character_start is not None
    ]
    # A native serializer part may legitimately carry several Docling refs
    # (for example a list item plus its OCR/layout projection).  They share
    # one character range and must represent one section boundary.
    unique_anchors: list[DocumentNode] = []
    seen_anchor_ranges: set[tuple[int, int]] = set()
    for node in anchors:
        key = (node.locator.character_start or 0, node.locator.character_end or 0)
        if key in seen_anchor_ranges:
            continue
        seen_anchor_ranges.add(key)
        unique_anchors.append(node)
    anchors = unique_anchors
    if not anchors:
        if not parsed.full_text.strip():
            raise DoclingV2Error("Docling V2没有可用正文")
        section_id = "v2-section-" + hashlib.sha256(f"{parsed.source_text_sha256}|preamble".encode()).hexdigest()[:32]
        return DocumentStructure(
            sections=[
                Section(
                    id=section_id,
                    role="preamble",
                    level=1,
                    character_start=0,
                    character_end=len(parsed.full_text),
                    content=parsed.full_text,
                )
            ],
            source_text_sha256=parsed.source_text_sha256,
            method="rules",
            llm_used=False,
            warnings=[],
        )
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    for index, node in enumerate(anchors):
        level = min(max(node.heading_level or 1, 1), 10)
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1] if stack else None
        start = node.locator.character_start or 0
        end = len(parsed.full_text)
        for following in anchors[index + 1 :]:
            if (following.heading_level or 1) <= level:
                end = following.locator.character_start or end
                break
        section_id = (
            f"v2-section-{hashlib.sha256(f'{parsed.source_text_sha256}|{node.node_id}'.encode()).hexdigest()[:32]}"
        )
        sections.append(
            Section(
                id=section_id,
                heading_block_id=node.node_id,
                role="title" if node.node_type == "title" else "heading",
                level=level,
                parent_section_id=parent,
                character_start=start,
                character_end=end,
                heading_text=node.text[:160],
                content=parsed.full_text[start:end],
            )
        )
        stack.append((level, section_id))
    first = anchors[0].locator.character_start or 0
    if first > 0 and parsed.full_text[:first].strip():
        sections.insert(
            0,
            Section(
                id=f"v2-section-{hashlib.sha256(f'{parsed.source_text_sha256}|preamble'.encode()).hexdigest()[:32]}",
                role="preamble",
                level=1,
                character_start=0,
                character_end=first,
                content=parsed.full_text[:first],
            ),
        )
    return DocumentStructure(
        sections=sections,
        source_text_sha256=parsed.source_text_sha256,
        method="rules",
        llm_used=False,
        warnings=[],
    )


def validate_structure(
    full_text: str, structure: DocumentStructure
) -> dict[str, tuple[int, int]]:
    """校验章节区间树，并确保所有章节正文来自规范原文。"""

    section_ids = [item.id for item in structure.sections]
    if len(section_ids) != len(set(section_ids)):
        raise DoclingV2Error("章节ID重复")
    known = set(section_ids)
    positions: dict[str, tuple[int, int]] = {}
    parent_by_id = {item.id: item.parent_section_id for item in structure.sections}
    for section in structure.sections:
        start = section.character_start
        end = section.character_end
        if start is None or end is None or start < 0 or end <= start or end > len(full_text):
            raise DoclingV2Error("章节区间无效")
        if section.parent_section_id == section.id:
            raise DoclingV2Error("章节不能以自身作为父章节")
        if section.parent_section_id and section.parent_section_id not in known:
            raise DoclingV2Error("父章节不存在")
        if section.content and section.content != full_text[start:end]:
            raise DoclingV2Error("章节正文不是规范原文区间切片")
        positions[section.id] = (start, end)
    for section_id in section_ids:
        visited: set[str] = set()
        current: str | None = section_id
        while current:
            if current in visited:
                raise DoclingV2Error("章节树存在循环")
            visited.add(current)
            current = parent_by_id[current]
    for child in structure.sections:
        if child.parent_section_id:
            parent_start, parent_end = positions[child.parent_section_id]
            if not (
                parent_start <= positions[child.id][0]
                and positions[child.id][1] <= parent_end
            ):
                raise DoclingV2Error("子章节区间超出父章节范围")
    top_level = sorted(
        (item for item in structure.sections if item.parent_section_id is None),
        key=lambda item: positions[item.id][0],
    )
    cursor = 0
    for section in top_level:
        start, end = positions[section.id]
        if full_text[cursor:start].strip():
            raise DoclingV2Error("顶层章节之间存在未覆盖正文")
        cursor = max(cursor, end)
    if full_text[cursor:].strip():
        raise DoclingV2Error("顶层章节未覆盖全部原文")
    return positions


__all__ = [
    "DocumentStructure",
    "DoclingDocumentV2",
    "DoclingElementV2",
    "DoclingGroupV2",
    "DoclingProvenanceV2",
    "DoclingV2Error",
    "DoclingV2Parser",
    "Section",
    "build_v2_structure",
    "validate_structure",
]
