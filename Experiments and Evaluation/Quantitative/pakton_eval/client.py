"""Small synchronous client for the public PAKTON evaluation API."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import requests


RETRIEVAL_MODES = {"vector", "bm25", "hybrid"}
VARIANTS = RETRIEVAL_MODES | {"direct"}
TERMINAL_STATUSES = {"SUCCESS", "FAILURE", "REVOKED", "IGNORED"}


@dataclass(slots=True)
class TaskResult:
    task_id: str
    job_id: str | None
    session_id: str
    status: str
    response: str = ""
    chunks: list[dict[str, Any]] = field(default_factory=list)
    tool_calling: dict[str, Any] = field(default_factory=dict)
    context_metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    elapsed_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class PaktonClient:
    """Use the same HTTP/Celery path as a production PAKTON caller."""

    def __init__(
        self,
        base_url: str = "http://localhost:5001",
        *,
        poll_interval: float = 1.0,
        poll_timeout: float = 600.0,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout
        self.session = session or requests.Session()

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = self.session.request(method, f"{self.base_url}{path}", **kwargs)
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"PAKTON returned non-JSON {response.status_code}: {response.text[:500]}") from exc
        if not 200 <= response.status_code < 300:
            raise RuntimeError(
                f"PAKTON {method} {path} failed ({response.status_code}): "
                f"{payload.get('message', payload)}"
            )
        return payload

    @staticmethod
    def _data(payload: dict[str, Any]) -> dict[str, Any]:
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    def create_session(self) -> str:
        data = self._data(self._request("POST", "/sessions", timeout=30))
        session_id = str(data.get("session_id", "")).strip()
        if not session_id:
            raise RuntimeError("PAKTON did not return session_id")
        return session_id

    def upload_text(
        self,
        session_id: str,
        text: str,
        *,
        filename: str = "document.txt",
        title: str | None = None,
    ) -> dict[str, Any]:
        metadata = {"title": title or Path(filename).stem, "session_id": session_id}
        response = self._request(
            "POST",
            "/index/document/",
            files={"file": (filename, text.encode("utf-8"), "text/plain")},
            data={"metadata": json.dumps(metadata)},
            timeout=60,
        )
        return self._data(response)

    def upload_file(self, session_id: str, path: str | Path, *, title: str | None = None) -> dict[str, Any]:
        file_path = Path(path)
        with file_path.open("rb") as handle:
            metadata = {"title": title or file_path.stem, "session_id": session_id}
            response = self._request(
                "POST",
                "/index/document/",
                files={"file": (file_path.name, handle, "text/plain")},
                data={"metadata": json.dumps(metadata)},
                timeout=60,
            )
        return self._data(response)

    def wait_for_task(self, task_id: str) -> dict[str, Any]:
        started = time.monotonic()
        while time.monotonic() - started <= self.poll_timeout:
            payload = self._request("GET", f"/task_status/{task_id}", timeout=30)
            data = self._data(payload)
            status = str(data.get("task_status", "")).upper()
            if status in TERMINAL_STATUSES:
                # Celery can report SUCCESS even when the task payload is a
                # structured FAILURE returned by a compatibility task.
                task_response = data.get("task_response") or {}
                if status == "SUCCESS" and isinstance(task_response, dict):
                    payload_status = str(task_response.get("status", "")).upper()
                    if payload_status in {"FAILURE", "REVOKED"}:
                        data["task_status"] = payload_status
                return data
            time.sleep(self.poll_interval)
        raise TimeoutError(f"Timed out waiting for PAKTON task {task_id}")

    def research(
        self,
        session_id: str,
        query: str,
        *,
        variant: str = "hybrid",
        top_k: int = 5,
        instructions: str = "",
        return_chunks: bool = False,
        direct_max_chars: int = 100000,
    ) -> TaskResult:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of: {', '.join(sorted(VARIANTS))}")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        started = time.monotonic()
        if variant == "direct":
            payload = {
                "query": query,
                "session_id": session_id,
                "instructions": instructions,
                "return_chunks": return_chunks,
                "max_chars": direct_max_chars,
            }
            response = self._request("POST", "/research/direct/", json=payload, timeout=60)
        else:
            payload = {
                "query": query,
                "session_id": session_id,
                "instructions": instructions,
                "search_config": {
                    "mode": variant,
                    "top_k": top_k,
                    "return_chunks": return_chunks,
                },
            }
            response = self._request("POST", "/research/", json=payload, timeout=60)
        request_data = self._data(response)
        task_id = str(request_data.get("task_id", "")).strip()
        if not task_id:
            raise RuntimeError("PAKTON did not return research task_id")
        task_data = self.wait_for_task(task_id)
        status = str(task_data.get("task_status", "")).upper()
        task_response = task_data.get("task_response") or {}
        result_data = task_response.get("data") if isinstance(task_response, dict) else {}
        result_data = result_data if isinstance(result_data, dict) else {}
        tool_calling = result_data.get("tool_calling")
        if not isinstance(tool_calling, dict):
            tool_calling = {"enabled": False, "used": False, "fallback_reason": None}
        else:
            enabled = bool(tool_calling.get("enabled", False))
            used = bool(tool_calling.get("used", False)) if enabled else False
            tool_calling = {
                "enabled": enabled,
                "used": used,
                "fallback_reason": (
                    tool_calling.get("fallback_reason")
                    if enabled and not used
                    else None
                ),
            }
        research_job = task_data.get("research_job") or {}
        error = None
        if status != "SUCCESS":
            error = str(task_response.get("message") or task_data.get("research_job", {}).get("error") or status)
        return TaskResult(
            task_id=task_id,
            job_id=request_data.get("job_id") or research_job.get("job_id"),
            session_id=session_id,
            status=status,
            response=str(result_data.get("response", "") or ""),
            chunks=list(result_data.get("chunks") or []),
            tool_calling=tool_calling,
            context_metadata=dict(result_data.get("context_metadata") or {}),
            error=error,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            raw=task_data,
        )

    def close(self) -> None:
        self.session.close()


__all__ = ["PaktonClient", "TaskResult", "RETRIEVAL_MODES", "VARIANTS"]
