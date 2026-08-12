"""Simple interrogation facade preserving the historical return fields."""

from __future__ import annotations

import time
from typing import Any, Optional

from Interrogator.models import get_default_llm
from Interrogator.utils import (
    LEGAL_CONCLUSION_USER_PROMPT,
    LEGAL_CONCLUSION_WRITER_PROMPT,
    LEGAL_REPORT_USER_PROMPT,
    LEGAL_REPORT_WRITER_PROMPT,
    logger,
)


class Interrogator:
    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}
        self.graph = None

    def _complete(self, system: str, user: str, node_name: str) -> str:
        return get_default_llm(node_name).complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )

    def interrogation(self, userQuery: str, userContext: Optional[str] = None, userInstructions: Optional[str] = None, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        try:
            context = userContext or ""
            report = self._complete(
                LEGAL_REPORT_WRITER_PROMPT,
                LEGAL_REPORT_USER_PROMPT.format(userQuery=userQuery, userContext=context, conversation=""),
                "report_generator",
            )
            conclusion = self._complete(
                LEGAL_CONCLUSION_WRITER_PROMPT,
                LEGAL_CONCLUSION_USER_PROMPT.format(userQuery=userQuery, userContext=context, report=report, interrogation_summary=report),
                "write_conclusion",
            )
            return {"status": "success", "report": report, "conclusion": conclusion, "userQuery": userQuery, "thread_id": f"indexing_{int(time.time() * 1000)}"}
        except Exception as exc:
            logger.exception("Interrogation failed")
            return {"status": "error", "error": str(exc), "userQuery": userQuery}

