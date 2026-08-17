"""LegalBench-RAG adapter backed by the refactored PAKTON HTTP API."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from legalbenchrag.benchmark_types import (
    Document,
    QueryResponse,
    RetrievalMethod,
    RetrievedSnippet,
)


FORCE_DOCUMENT_SEARCH_INSTRUCTION = (
    "**USE DOCUMENT SEARCH TOOL ALWAYS DESPITE THE QUERY BEING A GENERAL DEFINITION REQUEST**"
)


def _split_legalbench_query(value: str) -> tuple[str, str]:
    """Split the official document instruction from the retrieval question."""
    parts = value.split(";", 1)
    query = parts[1].strip() if len(parts) == 2 else value.strip()
    instructions = parts[0].strip() if len(parts) == 2 else ""
    if FORCE_DOCUMENT_SEARCH_INSTRUCTION not in instructions:
        instructions = "; ".join(
            item for item in (instructions, FORCE_DOCUMENT_SEARCH_INSTRUCTION) if item
        )
    return query, instructions


def _pakton_client_type():
    """Import the one shared evaluation client in both repo and installed runs."""
    try:
        from pakton_eval.client import PaktonClient
        return PaktonClient
    except ModuleNotFoundError:
        quantitative = Path(__file__).resolve().parents[6] / "Experiments and Evaluation" / "Quantitative"
        sys.path.insert(0, str(quantitative))
        from pakton_eval.client import PaktonClient
        return PaktonClient


def _normalize_with_offsets(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Collapse whitespace while retaining each normalized character's source span."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    in_whitespace = False
    for index, char in enumerate(text):
        if char.isspace():
            if not in_whitespace:
                chars.append(" ")
                starts.append(index)
                ends.append(index + 1)
                in_whitespace = True
            else:
                ends[-1] = index + 1
            continue
        chars.append(char)
        starts.append(index)
        ends.append(index + 1)
        in_whitespace = False

    left = 0
    right = len(chars)
    while left < right and chars[left] == " ":
        left += 1
    while right > left and chars[right - 1] == " ":
        right -= 1
    return "".join(chars[left:right]), list(zip(starts[left:right], ends[left:right], strict=True))


def _find_unique_span(original_text: str, chunk: str) -> tuple[int, int] | None:
    """Find one exact or whitespace-normalized occurrence without substring enumeration."""
    if not chunk:
        return None

    exact = original_text.find(chunk)
    if exact >= 0 and exact == original_text.rfind(chunk):
        return exact, exact + len(chunk)

    # ponytail: whitespace-only normalization; OCR substitutions need a separate locator.
    normalized_chunk = " ".join(chunk.split())
    if not normalized_chunk:
        return None
    normalized_source, offsets = _normalize_with_offsets(original_text)
    first = normalized_source.find(normalized_chunk)
    if first < 0 or first != normalized_source.rfind(normalized_chunk):
        return None
    last = first + len(normalized_chunk) - 1
    if last >= len(offsets):
        return None
    return offsets[first][0], offsets[last][1]


def find_unique_substring_position(original_text: str, chunk: str) -> int:
    """Return a deterministic source offset for legacy benchmark data."""
    span = _find_unique_span(original_text, chunk)
    return span[0] if span is not None else -1


def _index_profile(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    profiles = {
        (
            str((chunk.get("metadata") or {}).get("chunk_type") or ""),
            ((chunk.get("metadata") or {}).get("context_metadata") or {}).get("chunk_size"),
            ((chunk.get("metadata") or {}).get("context_metadata") or {}).get("chunk_overlap"),
        )
        for chunk in chunks
    }
    if len(profiles) != 1:
        return {"mixed": bool(profiles), "profiles": [list(profile) for profile in sorted(profiles, key=str)]}
    parser_mode, chunk_size, chunk_overlap = profiles.pop()
    return {
        "parser_mode": parser_mode,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


class PAKTON(RetrievalMethod):
    """Keep LegalBench-RAG's RetrievalMethod contract, use PaktonClient."""

    def __init__(
        self,
        mode: str = "hybrid",
        session_id: str | None = None,
        *,
        base_url: str | None = None,
        client: Any | None = None,
        top_k: int = 64,
        reuse_session: bool = False,
    ):
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("mode must be one of: vector, bm25, hybrid")
        Client = _pakton_client_type()
        self.client = client or Client(base_url or "http://localhost:5001")
        self._owns_client = client is None
        self.mode = mode
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = top_k
        self.session_id = session_id
        self.reuse_session = bool(reuse_session)
        self.documents: dict[str, Document] = {}
        self.document_ids: dict[str, str] = {}
        self.last_ingested_document: str | None = None

    async def ingest_document(self, document: Document, max_retries: int = 3) -> None:
        del max_retries  # retries/polling belong to the shared production client
        self.documents[document.file_path] = document
        if self.reuse_session:
            self.last_ingested_document = document.file_path
            return
        if not self.session_id:
            self.session_id = await asyncio.to_thread(self.client.create_session)
        if self.last_ingested_document == document.file_path:
            return
        upload = await asyncio.to_thread(
            self.client.upload_text,
            self.session_id,
            document.content,
            filename=Path(document.file_path).name,
            title=Path(document.file_path).stem,
        )
        if upload.get("document_id"):
            self.document_ids[str(upload["document_id"])] = document.file_path
        task_id = upload.get("task_id")
        if task_id:
            status = await asyncio.to_thread(self.client.wait_for_task, str(task_id))
            if str(status.get("task_status", "")).upper() != "SUCCESS":
                response = status.get("task_response") or {}
                message = response.get("message") if isinstance(response, dict) else None
                raise RuntimeError(message or "PAKTON document indexing failed")
        self.last_ingested_document = document.file_path

    async def sync_all_documents(self) -> None:
        return None

    def _snippet(self, chunk: dict[str, Any], rank: int) -> RetrievedSnippet | None:
        metadata = chunk.get("metadata") or {}
        if not isinstance(metadata, dict):
            return None
        document_id = metadata.get("document_id")
        if not document_id:
            return None
        source_path = self.document_ids.get(str(document_id)) or str(metadata.get("source") or "")
        if source_path not in self.documents:
            source_path = next(
                (key for key in self.documents if Path(key).name == source_path),
                "",
            )
        if not source_path or source_path not in self.documents:
            return None
        source = self.documents[source_path].content
        locator = metadata.get("locator") or {}
        start, end = locator.get("character_start"), locator.get("character_end")
        text = str(chunk.get("page_content") or "")
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not (0 <= start <= end <= len(source))
            or source[start:end] != text
        ):
            span = _find_unique_span(source, text)
            if span is None:
                return None
            start, end = span
        if start < 0 or end <= start:
            return None
        return RetrievedSnippet(file_path=source_path, span=(start, end), score=1.0 / rank)

    async def query(self, query: str, max_retries: int = 3):
        del max_retries
        if not self.session_id:
            return [{
                "description": "error",
                "query_response": QueryResponse(retrieved_snippets=[]),
                "tool_calling": {"enabled": False, "used": False, "fallback_reason": None},
            }]
        query_input, instructions = _split_legalbench_query(query)
        result = await asyncio.to_thread(
            self.client.research,
            self.session_id,
            query_input,
            variant=self.mode,
            top_k=self.top_k,
            instructions=instructions,
            return_chunks=True,
            query_prompt_profile="legalbenchragr_official",
        )
        if result.status != "SUCCESS":
            return [{
                "description": "error",
                "query_response": QueryResponse(retrieved_snippets=[]),
                "tool_calling": result.tool_calling,
                "tool_call_count": result.tool_call_count,
                "queries": result.queries,
                "original_query": query,
                "query_input": query_input,
                "instructions": instructions,
                "query_prompt_profile": "legalbenchragr_official",
                "evidence_telemetry": result.evidence_telemetry,
                "elapsed_ms": getattr(result, "elapsed_ms", None),
            }]
        snippets = [
            snippet
            for rank, chunk in enumerate(result.chunks, 1)
            if (snippet := self._snippet(chunk, rank)) is not None
        ]
        index_profile = _index_profile(result.chunks)
        limits = (1, 4, 16, 32, 64)
        if self.top_k < limits[-1]:
            raise ValueError("LegalBench-RAG top_k must be at least 64")
        return [
            {
                "description": f"top_{limit}",
                "query_response": QueryResponse(retrieved_snippets=snippets[:limit]),
                "tool_calling": result.tool_calling,
                "tool_call_count": result.tool_call_count,
                "queries": result.queries,
                "original_query": query,
                "query_input": query_input,
                "instructions": instructions,
                "query_prompt_profile": "legalbenchragr_official",
                "candidate_k": result.candidate_k,
                "vector_candidate_k": result.vector_candidate_k,
                "bm25_candidate_k": result.bm25_candidate_k,
                "hybrid_rrf_top_k": result.hybrid_rrf_top_k,
                "rerank_top_k": result.rerank_top_k,
                "context_top_k": result.context_top_k,
                "evidence_telemetry": result.evidence_telemetry,
                "elapsed_ms": getattr(result, "elapsed_ms", None),
                "index_profile": index_profile,
            }
            for limit in limits
        ]

    async def cleanup(self) -> None:
        if self._owns_client:
            self.client.close()


__all__ = ["PAKTON", "find_unique_substring_position"]
