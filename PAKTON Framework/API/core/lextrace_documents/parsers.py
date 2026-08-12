from __future__ import annotations

import re
from difflib import SequenceMatcher
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .models import DocumentNode, DocumentRecord, ParsedDocument, SourceLocator


class DocumentParseError(RuntimeError):
    pass


def _as_sequence(value: Any) -> list[Any]:
    """把 Docling/RapidOCR 的数组风格返回值安全归一化为列表。

    某些版本会返回 NumPy ndarray；不能使用 ``value or []``，因为 ndarray
    的真假判断会抛出“truth value is ambiguous”。
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            converted = value
        if converted is not value:
            return _as_sequence(converted)
    try:
        return list(value)
    except TypeError:
        return [value]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            converted = value
        if converted is not value:
            return _as_text(converted)
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(item) for item in value)
    return str(value)


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


class RapidOCRBackend:
    name = "rapidocr"

    def __init__(self) -> None:
        if find_spec("rapidocr") is None:
            raise DocumentParseError("RapidOCR没有安装")
        self.engine = None
        self.version = package_version("rapidocr")

    def _engine(self):
        if self.engine is not None:
            return self.engine
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise DocumentParseError("RapidOCR没有安装") from exc
        self.engine = RapidOCR()
        return self.engine

    def recognize_page(
        self, pdf_path: Path, page_index: int
    ) -> list[tuple[str, float, dict[str, float]]]:
        try:
            import pypdfium2 as pdfium

            document = pdfium.PdfDocument(str(pdf_path))
            bitmap = document[page_index].render(scale=2).to_pil()
            output = self._engine()(bitmap)
        except Exception as exc:
            raise DocumentParseError(f"OCR执行失败: {type(exc).__name__}") from exc
        if isinstance(output, tuple):
            rows = _as_sequence(output[0] if output else None)
            texts = [row[1] for row in rows]
            scores = [row[2] for row in rows]
            boxes = [row[0] for row in rows]
        else:
            texts = _as_sequence(getattr(output, "txts", None))
            scores = _as_sequence(getattr(output, "scores", None))
            boxes = _as_sequence(getattr(output, "boxes", None))
        result = []
        for text, score, box in zip(texts, scores, boxes):
            text_value = _as_text(text)
            if not text_value.strip():
                continue
            points = _as_sequence(box)
            xs = [float(item[0]) for item in points] if points else [0.0]
            ys = [float(item[1]) for item in points] if points else [0.0]
            result.append(
                (
                    text_value,
                    float(score),
                    {
                        "left": min(xs),
                        "top": min(ys),
                        "right": max(xs),
                        "bottom": max(ys),
                    },
                )
            )
        return result


class DoclingParser:
    name = "docling"

    def __init__(
        self,
        *,
        ocr_backend: RapidOCRBackend | None = None,
        ocr_min_characters: int = 20,
    ) -> None:
        self.ocr_backend = ocr_backend
        self.ocr_min_characters = ocr_min_characters
        self.version = package_version("docling")
        self.converter = None

    def _converter(self):
        if self.converter is not None:
            return self.converter
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise DocumentParseError("Docling没有安装") from exc
        self.converter = DocumentConverter()
        return self.converter

    def parse(self, record: DocumentRecord, path: Path) -> ParsedDocument:
        if record.extension == "txt":
            return self._text(record, path)
        if record.extension not in {"pdf", "docx"}:
            raise DocumentParseError(f"不支持的文档格式: {record.extension}")
        try:
            result = self._converter().convert(path)
            doc = result.document
        except Exception as exc:
            raise DocumentParseError(f"Docling解析失败: {type(exc).__name__}") from exc
        nodes: list[DocumentNode] = []
        heading_stack: list[tuple[int, str]] = []
        page_text: dict[int, list[str]] = {}
        table_index = 0
        for index, pair in enumerate(doc.iterate_items(), start=1):
            item, level = pair if isinstance(pair, tuple) else (pair, 1)
            label = str(getattr(item, "label", "paragraph")).lower().split(".")[-1]
            node_type = self._node_type(label)
            raw_text = _as_text(getattr(item, "text", None))
            table: dict[str, Any] | None = None
            if node_type == "table":
                table_index += 1
                try:
                    raw_text = _as_text(item.export_to_markdown(doc=doc))
                except Exception:
                    raw_text = _as_text(getattr(item, "text", None))
                table = {"markdown": raw_text, "table_index": table_index}
                try:
                    frame = item.export_to_dataframe(doc=doc)
                    table["columns"] = [str(value) for value in frame.columns]
                    table["rows"] = [
                        ["" if value is None else str(value) for value in row]
                        for row in frame.itertuples(index=False, name=None)
                    ]
                except Exception:
                    columns, rows = self._markdown_table(raw_text)
                    table["columns"] = columns
                    table["rows"] = rows
            if not raw_text.strip():
                continue
            if node_type in {"title", "heading"}:
                heading_level = max(1, int(level or 1))
                heading_stack = [
                    entry for entry in heading_stack if entry[0] < heading_level
                ]
                heading_stack.append((heading_level, raw_text.strip()))
            else:
                heading_level = None
            provenance = _as_sequence(getattr(item, "prov", None))
            page = (
                int(getattr(provenance[0], "page_no", 0) or 0) or None
                if provenance
                else None
            )
            bbox = None
            if provenance:
                bbox = self._bbox(
                    getattr(provenance[0], "bbox", None),
                    page_height=self._page_height(doc, page),
                )
            if page:
                page_text.setdefault(page, []).append(raw_text)
            nodes.append(
                DocumentNode(
                    node_id=f"node-{record.document_id}-{index}",
                    node_type=node_type,
                    raw_text=raw_text,
                    text=raw_text,
                    heading_level=heading_level,
                    heading_path=[entry[1] for entry in heading_stack],
                    locator=SourceLocator(
                        page=page,
                        paragraph_index=index - 1
                        if record.extension == "docx"
                        else None,
                        table_index=table_index if table else None,
                        bounding_box=bbox,
                    ),
                    table=table,
                )
            )
        warnings: list[str] = []
        if record.extension == "pdf":
            nodes, ocr_warnings = self._supplement_ocr(record, path, nodes, page_text)
            warnings.extend(ocr_warnings)
            nodes = self._rebuild_heading_paths(nodes)
        page_count = len(getattr(doc, "pages", {}) or {})
        parser_diagnostics = (
            {"reading_order": self._reading_order_diagnostics(nodes, page_count)}
            if record.extension == "pdf"
            else {}
        )
        title = str(getattr(doc, "name", "") or record.title)
        return ParsedDocument(
            document_id=record.document_id,
            title=title,
            nodes=nodes,
            warnings=warnings,
            parser_backend=self.name,
            parser_version=self.version,
            ocr_backend=self.ocr_backend.name if self.ocr_backend else "",
            ocr_version=self.ocr_backend.version if self.ocr_backend else "",
            parser_diagnostics=parser_diagnostics,
        ).materialize_source()

    def _supplement_ocr(
        self,
        record: DocumentRecord,
        path: Path,
        nodes: list[DocumentNode],
        page_text: dict[int, list[str]],
    ) -> tuple[list[DocumentNode], list[str]]:
        try:
            import pypdfium2 as pdfium

            page_count = len(pdfium.PdfDocument(str(path)))
        except Exception as exc:
            raise DocumentParseError(f"PDF页面读取失败: {type(exc).__name__}") from exc
        warnings: list[str] = []
        incomplete_pages: list[int] = []
        supplemented_pages: set[int] = set()
        for page in range(1, page_count + 1):
            valid = len(
                re.findall(
                    r"[\u4e00-\u9fffA-Za-z0-9]", "".join(page_text.get(page, []))
                )
            )
            has_body_block = any(
                item.locator.page == page
                and item.node_type in {"paragraph", "list_item", "table"}
                and item.text.strip()
                for item in nodes
            )
            if valid >= self.ocr_min_characters and has_body_block:
                continue
            if self.ocr_backend is None:
                incomplete_pages.append(page)
                continue
            rows = self.ocr_backend.recognize_page(path, page - 1)
            if not rows:
                incomplete_pages.append(page)
                continue
            for offset, (text, confidence, bbox) in enumerate(rows, start=1):
                if self._ocr_duplicate(
                    text, bbox, [item for item in nodes if item.locator.page == page]
                ):
                    continue
                nodes.append(
                    DocumentNode(
                        node_id=f"node-{record.document_id}-ocr-{page}-{offset}",
                        node_type="image_text",
                        raw_text=text,
                        text=text,
                        heading_path=[],
                        locator=SourceLocator(page=page, bounding_box=bbox),
                        ocr_used=True,
                        confidence=confidence,
                    )
                )
                supplemented_pages.add(page)
                if confidence < 0.70:
                    warnings.append(f"第{page}页包含低置信度OCR文本")
            page_nodes = [item for item in nodes if item.locator.page == page]
            recovered = len(
                re.findall(
                    r"[\u4e00-\u9fffA-Za-z0-9]",
                    "".join(item.text for item in page_nodes),
                )
            )
            has_recovered_body = any(
                item.node_type in {"paragraph", "list_item", "table", "image_text"}
                and item.text.strip()
                for item in page_nodes
            )
            if recovered < self.ocr_min_characters or not has_recovered_body:
                incomplete_pages.append(page)
        if incomplete_pages:
            pages = ",".join(map(str, incomplete_pages[:20]))
            raise DocumentParseError(f"PDF页面正文覆盖不完整: {pages}")
        if supplemented_pages:
            nodes = self._merge_ocr_pages(nodes, supplemented_pages)
        return nodes, list(dict.fromkeys(warnings))

    @staticmethod
    def _merge_ocr_pages(
        nodes: list[DocumentNode], supplemented_pages: set[int]
    ) -> list[DocumentNode]:
        positions = {node.node_id: index for index, node in enumerate(nodes)}
        page_nodes = {
            page: sorted(
                (node for node in nodes if node.locator.page == page),
                key=lambda node: (
                    node.locator.bounding_box.get("top", float("inf"))
                    if node.locator.bounding_box
                    else float("inf"),
                    node.locator.bounding_box.get("left", float("inf"))
                    if node.locator.bounding_box
                    else float("inf"),
                    positions[node.node_id],
                ),
            )
            for page in supplemented_pages
        }
        emitted: set[int] = set()
        merged: list[DocumentNode] = []
        for node in nodes:
            page = node.locator.page
            if page not in supplemented_pages:
                merged.append(node)
            elif page not in emitted:
                merged.extend(page_nodes[page])
                emitted.add(page)
        return merged

    @staticmethod
    def _rebuild_heading_paths(nodes: list[DocumentNode]) -> list[DocumentNode]:
        heading_stack: list[tuple[int, str]] = []
        rebuilt: list[DocumentNode] = []
        for node in nodes:
            if node.node_type in {"title", "heading"} and node.heading_level:
                heading_stack = [
                    entry for entry in heading_stack if entry[0] < node.heading_level
                ]
                heading_stack.append((node.heading_level, node.text.strip()))
            rebuilt.append(
                node.model_copy(
                    update={"heading_path": [entry[1] for entry in heading_stack]}
                )
            )
        return rebuilt

    @staticmethod
    def _reading_order_diagnostics(
        nodes: list[DocumentNode], page_count: int
    ) -> dict[str, int | str]:
        positioned = sum(node.locator.bounding_box is not None for node in nodes)
        counts = {"normal": 0, "mixed": 0, "reversed": 0, "unscored": 0}
        for page in range(1, page_count + 1):
            tops = [
                node.locator.bounding_box["top"]
                for node in nodes
                if node.locator.page == page
                and node.locator.bounding_box
                and "top" in node.locator.bounding_box
            ]
            directions = [
                next_top > current_top
                for current_top, next_top in zip(tops, tops[1:])
                if abs(next_top - current_top) > 2
            ]
            if len(directions) < 2:
                counts["unscored"] += 1
                continue
            ascending = sum(directions) / len(directions)
            if ascending >= 0.75:
                counts["normal"] += 1
            elif ascending <= 0.25:
                counts["reversed"] += 1
            else:
                counts["mixed"] += 1
        return {
            "coordinate_normalization": "top_left",
            "page_count": page_count,
            "positioned_node_count": positioned,
            "unpositioned_node_count": len(nodes) - positioned,
            "normal_page_count": counts["normal"],
            "mixed_page_count": counts["mixed"],
            "reversed_page_count": counts["reversed"],
            "unscored_page_count": counts["unscored"],
        }

    @staticmethod
    def _ocr_duplicate(
        text: str, bbox: dict[str, float], native_nodes: list[DocumentNode]
    ) -> bool:
        normalized = "".join(text.split())
        for node in native_nodes:
            other = "".join(node.text.split())
            similarity = SequenceMatcher(None, normalized, other).ratio()
            native_box = node.locator.bounding_box
            if similarity >= 0.88 and (
                native_box is None or _box_overlap(bbox, native_box) >= 0.30
            ):
                return True
        return False

    def _text(self, record: DocumentRecord, path: Path) -> ParsedDocument:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise DocumentParseError("TXT文件不是有效UTF-8文本") from exc
        from .structural import confirmed_outline_styles, generic_outline_markers

        lines: list[tuple[int, str]] = []
        all_markers = []
        for match in re.finditer(r"[^\r\n]*(?:\r\n|\n|\r|$)", text):
            content = match.group(0).rstrip("\r\n")
            if not content.strip():
                continue
            lines.append((match.start(), content))
            all_markers.extend(generic_outline_markers(content))
        confirmed_styles = confirmed_outline_styles(all_markers)
        nodes: list[DocumentNode] = []
        paragraph_index = 0
        for line_start, content in lines:
            internal_boundaries = [
                marker.start
                for marker in generic_outline_markers(content)
                if marker.start > 0
                and (marker.style, marker.level) in confirmed_styles
            ]
            boundaries = [0, *internal_boundaries, len(content)]
            for left, right in zip(boundaries, boundaries[1:]):
                raw = content[left:right]
                leading = len(raw) - len(raw.lstrip())
                value = raw.strip()
                if not value:
                    continue
                start = line_start + left + leading
                end = start + len(value)
                paragraph_index += 1
                nodes.append(
                    DocumentNode(
                        node_id=f"node-{record.document_id}-{paragraph_index}",
                        node_type="paragraph",
                        raw_text=value,
                        text=value,
                        locator=SourceLocator(
                            paragraph_index=paragraph_index - 1,
                            character_start=start,
                            character_end=end,
                        ),
                    )
                )
        return ParsedDocument(
            document_id=record.document_id,
            title=record.title,
            nodes=nodes,
            source_text=text,
            parser_backend="text",
            parser_version="1",
        ).materialize_source()

    @staticmethod
    def _node_type(label: str) -> str:
        if "title" in label:
            return "title"
        if "section" in label or "heading" in label:
            return "heading"
        if "list" in label:
            return "list_item"
        if "table" in label:
            return "table"
        return "paragraph"

    @staticmethod
    def _bbox(
        value, *, page_height: float | None = None
    ) -> dict[str, float] | None:
        if value is None:
            return None
        origin = str(getattr(value, "coord_origin", "")).upper()
        if origin.endswith("BOTTOMLEFT"):
            if not page_height:
                raise DocumentParseError("PDF页面高度缺失，无法归一化坐标")
            value = value.to_top_left_origin(page_height)
        names = {"left": "l", "top": "t", "right": "r", "bottom": "b"}
        result = {}
        for public, internal in names.items():
            number = getattr(value, internal, getattr(value, public, None))
            if number is not None:
                result[public] = float(number)
        return result or None

    @staticmethod
    def _page_height(doc, page: int | None) -> float | None:
        if page is None:
            return None
        page_item = (getattr(doc, "pages", {}) or {}).get(page)
        height = getattr(getattr(page_item, "size", None), "height", None)
        return float(height) if height else None

    @staticmethod
    def _markdown_table(value: str) -> tuple[list[str], list[list[str]]]:
        rows = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in value.splitlines()
            if "|" in line
        ]
        if not rows:
            return [], []
        columns = rows[0]
        start = (
            2
            if len(rows) > 1
            and all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1])
            else 1
        )
        return columns, rows[start:]


def _box_overlap(left: dict[str, float], right: dict[str, float]) -> float:
    width = max(
        0.0, min(left["right"], right["right"]) - max(left["left"], right["left"])
    )
    height = max(
        0.0, min(left["bottom"], right["bottom"]) - max(left["top"], right["top"])
    )
    intersection = width * height
    left_area = max(0.0, left["right"] - left["left"]) * max(
        0.0, left["bottom"] - left["top"]
    )
    right_area = max(0.0, right["right"] - right["left"]) * max(
        0.0, right["bottom"] - right["top"]
    )
    return (
        intersection / min(left_area, right_area)
        if intersection and left_area and right_area
        else 0.0
    )


__all__ = ["DoclingParser", "DocumentParseError", "RapidOCRBackend"]
