"""Document and query facade using the PAKTON plain-Python pipeline."""

from __future__ import annotations

import uuid
from typing import Any, AsyncGenerator, Optional

from Archivist.utils import logger


class Archivist:
    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def index(self, filePath: str, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        try:
            from API.core.documents import parse_and_chunk

            _, parsed, chunks, _ = parse_and_chunk(filePath, session_id=(config or {}).get("session_id", "local"))
            return {"status": "success", "filePath": filePath, "chunk_count": len(chunks), "title": parsed.title}
        except Exception as exc:
            logger.exception("Indexing failed")
            return {"status": "error", "error": str(exc), "filePath": filePath}

    async def process_query(self, query: str, thread_id: Optional[str] = None, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        thread_id = thread_id or str(uuid.uuid4())
        options = dict(config or {})
        session_id = options.get("session_id") or thread_id
        try:
            from Researcher import Researcher

            result = Researcher({}).search(query, config=options, session_id=session_id)
            messages = [{"role": "assistant", "content": result.get("response", "")}]
            return {"thread_id": thread_id, "response": {"messages": messages}, "result": result}
        except Exception as exc:
            logger.exception("Query failed")
            return {"thread_id": thread_id, "response": {"messages": [{"role": "assistant", "content": str(exc)}]}, "status": "error", "error": str(exc)}

    async def process_query_stream(self, query: str, thread_id: Optional[str] = None, config: Optional[dict[str, Any]] = None) -> AsyncGenerator[dict[str, Any], None]:
        result = await self.process_query(query, thread_id, config)
        yield {"thread_id": result["thread_id"], "chunk": result["response"]}

    async def get_conversation_content(self, thread_id: str):
        return []
