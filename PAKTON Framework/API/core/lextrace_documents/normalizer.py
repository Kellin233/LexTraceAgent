from __future__ import annotations

import re
import unicodedata

from .models import DocumentNode, ParsedDocument


class DocumentNormalizer:
    version = "document-normalizer-v1"

    def normalize(self, parsed: ParsedDocument) -> ParsedDocument:
        parsed = parsed.materialize_source()
        candidate_pages: dict[str, set[int]] = {}
        for node in parsed.nodes:
            text = self._clean(node.text)
            if node.locator.page and text and len(text) <= 80:
                candidate_pages.setdefault(text, set()).add(node.locator.page)
        pages = {node.locator.page for node in parsed.nodes if node.locator.page}
        repeated = {
            text
            for text, found_pages in candidate_pages.items()
            if pages and len(found_pages) / len(pages) >= 0.60
        }
        nodes: list[DocumentNode] = []
        preserved_titles: set[str] = set()
        for node in parsed.nodes:
            text = self._clean(node.text)
            preserve_title = (
                text in repeated
                and text not in preserved_titles
                and node.locator.page == 1
                and node.node_type == "title"
            )
            if preserve_title:
                preserved_titles.add(text)
            excluded = (
                not text
                or (text in repeated and not preserve_title)
                or bool(re.fullmatch(r"[-—–]?\s*\d{1,4}\s*[-—–]?", text))
            )
            nodes.append(
                node.model_copy(
                    update={
                        "searchable": node.searchable and not excluded,
                    }
                )
            )
        return parsed.model_copy(update={"nodes": nodes})

    @staticmethod
    def _clean(value: str) -> str:
        value = unicodedata.normalize("NFKC", value).replace("\u00a0", " ")
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()


__all__ = ["DocumentNormalizer"]
