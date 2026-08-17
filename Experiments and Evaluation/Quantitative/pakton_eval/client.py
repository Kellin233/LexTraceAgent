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
RESPONSE_MODES = {"legal_rag", "contractnli_classification"}
TERMINAL_STATUSES = {"SUCCESS", "FAILURE", "REVOKED", "IGNORED"}


def _normalize_tool_calling(value: Any) -> dict[str, Any]:
    """Keep the public evaluation shape stable and clear disabled state."""
    if not isinstance(value, dict):
        return {"enabled": None, "used": None, "fallback_reason": None, "call_count": 0}
    enabled_value = value.get("enabled")
    enabled = bool(enabled_value) if enabled_value is not None else None
    used_value = value.get("used")
    used = (
        False
        if enabled is False
        else bool(used_value) if used_value is not None else None
    )
    return {
        "enabled": enabled,
        "used": used,
        "fallback_reason": (
            value.get("fallback_reason") if enabled is not False else None
        ),
        "call_count": int(value.get("call_count", 0) or 0),
    }


@dataclass(slots=True)
class TaskResult:
    task_id: str
    job_id: str | None
    session_id: str
    status: str
    response: str = ""
    response_mode: str = "legal_rag"
    chunks: list[dict[str, Any]] = field(default_factory=list)
    tool_calling: dict[str, Any] = field(default_factory=dict)
    context_metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    elapsed_ms: int = 0
    raw: dict[str, Any] = field(default_factory=dict)
    # ResearchAgent responses are optional and deliberately appended after the
    # original fields. Existing research callers therefore keep both their
    # response/chunk semantics and positional construction compatibility.
    workflow: str = "one_shot"
    report: str = ""
    conclusion: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    loop: dict[str, Any] = field(default_factory=dict)
    thread_id: str | None = None
    loop_supported: bool = False
    queries: list[str] = field(default_factory=list)
    tool_call_count: int = 0
    candidate_k: int | None = None
    vector_candidate_k: int | None = None
    bm25_candidate_k: int | None = None
    hybrid_rrf_top_k: int | None = None
    context_top_k: int | None = None
    evidence_telemetry: dict[str, Any] = field(default_factory=dict)
    rerank_top_k: int | None = None
    query_prompt_profile: str | None = None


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
        top_k: int = 64,
        instructions: str = "",
        return_chunks: bool = False,
        direct_max_chars: int = 100000,
        response_mode: str = "legal_rag",
        query_prompt_profile: str | None = None,
    ) -> TaskResult:
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of: {', '.join(sorted(VARIANTS))}")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if response_mode not in RESPONSE_MODES:
            raise ValueError("response_mode must be one of: legal_rag, contractnli_classification")
        started = time.monotonic()
        if variant == "direct":
            payload = {
                "query": query,
                "session_id": session_id,
                "instructions": instructions,
                "return_chunks": return_chunks,
                "max_chars": direct_max_chars,
                "response_mode": response_mode,
            }
            response = self._request("POST", "/evidence/direct/", json=payload, timeout=60)
        else:
            agent_config: dict[str, Any] = {"response_mode": response_mode}
            if query_prompt_profile:
                agent_config["query_prompt_profile"] = query_prompt_profile
            payload = {
                "query": query,
                "session_id": session_id,
                "instructions": instructions,
                "search_config": {
                    "mode": variant,
                    "top_k": top_k,
                    "return_chunks": return_chunks,
                },
                "agent_config": agent_config,
            }
            response = self._request("POST", "/evidence/", json=payload, timeout=60)
        request_data = self._data(response)
        task_id = str(request_data.get("task_id", "")).strip()
        if not task_id:
            raise RuntimeError("PAKTON did not return research task_id")
        task_data = self.wait_for_task(task_id)
        status = str(task_data.get("task_status", "")).upper()
        task_response = task_data.get("task_response") or {}
        result_data = task_response.get("data") if isinstance(task_response, dict) else {}
        result_data = result_data if isinstance(result_data, dict) else {}
        research_job = task_data.get("research_job") or {}
        if not result_data and isinstance(research_job, dict) and isinstance(research_job.get("result"), dict):
            # Failed/retried jobs may persist diagnostics only in
            # ResearchJob.result_json rather than the Celery payload.
            result_data = dict(research_job["result"])
        tool_calling = _normalize_tool_calling(result_data.get("tool_calling"))
        error = None
        if status != "SUCCESS":
            error = str(task_response.get("message") or task_data.get("research_job", {}).get("error") or status)
        return TaskResult(
            task_id=task_id,
            job_id=request_data.get("job_id") or research_job.get("job_id"),
            session_id=session_id,
            status=status,
            response=str(result_data.get("response", "") or ""),
            response_mode=str(result_data.get("response_mode", response_mode) or response_mode),
            chunks=list(result_data.get("chunks") or []),
            tool_calling=tool_calling,
            context_metadata=dict(result_data.get("context_metadata") or {}),
            queries=[str(item) for item in result_data.get("queries") or []],
            tool_call_count=int(result_data.get("tool_call_count") or 0),
            candidate_k=result_data.get("candidate_k"),
            vector_candidate_k=result_data.get("vector_candidate_k"),
            bm25_candidate_k=result_data.get("bm25_candidate_k"),
            hybrid_rrf_top_k=result_data.get("hybrid_rrf_top_k"),
            rerank_top_k=result_data.get("rerank_top_k"),
            context_top_k=result_data.get("context_top_k"),
            evidence_telemetry=dict(result_data.get("evidence_telemetry") or {}),
            query_prompt_profile=result_data.get("query_prompt_profile", query_prompt_profile),
            workflow="one_shot",
            loop_supported=False,
            error=error,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            raw=task_data,
        )

    def research_agent(
        self,
        query: str,
        *,
        user_context: str = "",
        user_instructions: str = "",
        session_id: str | None = None,
        thread_id: str | None = None,
        max_num_turns: int | None = None,
        search_config: dict[str, Any] | None = None,
        agent_config: dict[str, Any] | None = None,
    ) -> TaskResult:
        """Run the optional ResearchAgent workflow through its own endpoint.

        This method is intentionally separate from :meth:`research`: the
        canonical benchmark paths remain one-shot EvidenceAgent calls.  The
        additional loop fields are sent only when requested.  A server that
        returns no loop trace is reported as
        ``loop_supported=False`` rather than being treated as a multi-turn
        result.
        """
        if max_num_turns is not None and max_num_turns <= 0:
            raise ValueError("max_num_turns must be positive")
        started = time.monotonic()
        payload: dict[str, Any] = {
            "userQuery": query,
            "userContext": user_context,
            "userInstructions": user_instructions,
        }
        if session_id is not None:
            payload["session_id"] = session_id
        if thread_id is not None:
            payload["thread_id"] = thread_id
        if max_num_turns is not None:
            payload["max_num_turns"] = max_num_turns
        if search_config is not None:
            payload["search_config"] = dict(search_config)
        if agent_config is not None:
            payload["agent_config"] = dict(agent_config)

        response = self._request("POST", "/research/", json=payload, timeout=60)
        request_data = self._data(response)
        task_id = str(request_data.get("task_id", "")).strip()
        if not task_id:
            raise RuntimeError("PAKTON did not return ResearchAgent task_id")
        task_data = self.wait_for_task(task_id)
        status = str(task_data.get("task_status", "")).upper()
        task_response = task_data.get("task_response") or {}
        if not isinstance(task_response, dict):
            task_response = {}
        result_data = task_response.get("data")
        result_data = result_data if isinstance(result_data, dict) else {}
        loop = result_data.get("loop")
        loop = dict(loop) if isinstance(loop, dict) else {}
        turns = result_data.get("turns")
        turns = list(turns) if isinstance(turns, list) else []
        workflow_value = loop.get("workflow") or result_data.get("workflow")
        if not workflow_value:
            workflow_value = "research_loop" if loop or turns else "research_agent"
        tool_calling = _normalize_tool_calling(result_data.get("tool_calling"))
        research_job = task_data.get("research_job") or {}
        error = None
        if status != "SUCCESS":
            error = str(
                task_response.get("message")
                or (research_job.get("error") if isinstance(research_job, dict) else None)
                or status
            )
        response_text = result_data.get("response")
        if response_text is None:
            response_text = result_data.get("conclusion", "")
        return TaskResult(
            task_id=task_id,
            job_id=request_data.get("job_id")
            or (research_job.get("job_id") if isinstance(research_job, dict) else None),
            session_id=session_id or str(result_data.get("session_id", "") or ""),
            status=status,
            response=str(response_text or ""),
            chunks=list(result_data.get("chunks") or []),
            tool_calling=tool_calling,
            context_metadata=dict(result_data.get("context_metadata") or {}),
            workflow=str(workflow_value),
            report=str(result_data.get("report", "") or ""),
            conclusion=str(result_data.get("conclusion", "") or ""),
            turns=[turn for turn in turns if isinstance(turn, dict)],
            loop=loop,
            thread_id=result_data.get("thread_id") or thread_id,
            loop_supported=bool(loop or turns or workflow_value == "research_loop"),
            error=error,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            raw=task_data,
        )

    def close(self) -> None:
        self.session.close()


__all__ = ["PaktonClient", "TaskResult", "RETRIEVAL_MODES", "VARIANTS"]
