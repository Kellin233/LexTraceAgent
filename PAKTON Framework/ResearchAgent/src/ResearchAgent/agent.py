"""Pure-Python research facade with an optional EvidenceAgent turn loop.

The positional ``research`` API preserves the original argument order.
Integrations that provide ``evidence_callback`` get the
multi-turn workflow; callers without one continue to use the historical direct
report/conclusion calls.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import inspect
import json
import re
import time
import unicodedata
from collections.abc import Mapping
from typing import Any, Callable, Optional

from EvidenceAgent.capabilities import Capability, CapabilityRegistry
from EvidenceAgent.context import normalise_turns
from ResearchAgent.models import get_default_llm
from ResearchAgent.utils import (
    ANSWER_REFINING_PROMPT,
    ANSWER_REFINING_USER_PROMPT,
    RESEARCH_SYSTEM_PROMPT,
    RESEARCH_SYSTEM_PROMPT_FINAL_QUESTION,
    RESEARCH_SYSTEM_PROMPT_FIRST_QUESTION,
    RESEARCH_USER_PROMPT,
    RESEARCH_USER_PROMPT_FINAL_QUESTION,
    RESEARCH_USER_PROMPT_FIRST_QUESTION,
    LEGAL_CONCLUSION_USER_PROMPT,
    LEGAL_CONCLUSION_WRITER_PROMPT,
    LEGAL_REPORT_USER_PROMPT,
    LEGAL_REPORT_WRITER_PROMPT,
    config as global_config,
    logger,
)


MAX_TURNS_DEFAULT = 3
MAX_TURNS_HARD_CAP = 5
COMPLETION_PHRASE = (
    "Thank you, I am now in a position to answer the question with confidence."
)


def _json_safe_event_value(value: Any, depth: int = 0) -> Any:
    """Keep emitted loop events small, JSON-safe, and free of prompt internals."""
    if depth > 4:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe_event_value(item, depth + 1)
            for key, item in list(value.items())[:40]
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_event_value(item, depth + 1) for item in list(value)[:40]]
    if hasattr(value, "page_content") and hasattr(value, "metadata"):
        return {
            "page_content": str(getattr(value, "page_content", "") or "")[:2000],
            "metadata": _json_safe_event_value(getattr(value, "metadata", {}) or {}, depth + 1),
        }
    return str(value)


# These names are deliberately kept small and framework-independent.  A
# EvidenceAgent result is normally a dict, but accepting a document-like object
# here keeps the facade useful with lightweight test and application doubles.
def _document_metadata(document: Any) -> Mapping[str, Any]:
    if isinstance(document, Mapping):
        metadata = document.get("metadata", {})
    else:
        metadata = getattr(document, "metadata", {})
    return metadata if isinstance(metadata, Mapping) else {}


def _document_key(document: Any) -> str | None:
    metadata = _document_metadata(document)
    chunk_id = metadata.get("chunk_id")
    if chunk_id not in (None, ""):
        return f"chunk:{chunk_id}"
    document_id = metadata.get("document_id")
    if document_id not in (None, ""):
        return f"document:{document_id}"
    # A document without either stable identity cannot safely be deduplicated.
    return None


def _citation_id(document: Any) -> str:
    metadata = _document_metadata(document)
    return str(metadata.get("chunk_id") or metadata.get("document_id") or "")


def _coerce_text(value: Any) -> str:
    """Extract model text without requiring an LLM framework response type."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        content = value.get("content", value.get("text", value.get("response")))
        if content is not None:
            return str(content)
    content = getattr(value, "content", None)
    return str(content if content is not None else value)


def _normalise_question(value: Any) -> str:
    """Normalize question text for empty/duplicate follow-up detection."""
    text = unicodedata.normalize("NFKC", _coerce_text(value)).casefold()
    # Removing punctuation means ``What law?`` and ``what law`` are the same
    # follow-up, while retaining unicode word characters for non-English users.
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def _conversation_text(messages: list[dict[str, Any]]) -> str:
    chunks = []
    for message in messages:
        role = message.get("role", "")
        label = "Question" if role == "user" else "EvidenceAgent"
        chunks.append(f"**{label}:**\n{message.get('content', '')}")
    return "\n\n---\n\n".join(chunks)


def _serialise_chunk(document: Any) -> Any:
    """Return the API-friendly chunk shape while preserving unknown doubles."""
    if isinstance(document, Mapping):
        return {
            "page_content": document.get("page_content", document.get("content", "")),
            "metadata": dict(document.get("metadata", {}) or {}),
        }
    page_content = getattr(document, "page_content", "")
    metadata = getattr(document, "metadata", {})
    return {"page_content": page_content, "metadata": dict(metadata or {})}


def _tool_calling_status(result: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize EvidenceAgent's per-turn tool-calling fields."""
    enabled = bool(result.get("tool_calling_enabled", False))
    used = bool(result.get("tool_calling_used", False)) if enabled else False
    reason = result.get("tool_calling_fallback_reason") if enabled and not used else None
    # Preserve additional status supplied by a callback, when present, while
    # keeping the stable fields used by the EvidenceAgent/API contract.
    status = {
        "enabled": enabled,
        "used": used,
        "fallback_reason": str(reason) if reason else None,
        "call_count": int(result.get("tool_call_count", 0) or 0),
    }
    if "tool_calling" in result and isinstance(result["tool_calling"], Mapping):
        status.update(result["tool_calling"])
    return status


def _config_value(values: Any, names: tuple[str, ...]) -> Any:
    if not isinstance(values, Mapping):
        return None
    for name in names:
        if name in values and values[name] is not None:
            return values[name]
    nested = values.get("research_agent")
    if isinstance(nested, Mapping):
        for name in names:
            if name in nested and nested[name] is not None:
                return nested[name]
    return None


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _sanitise_event_value(value: Any, *, depth: int = 0, seen: set[int] | None = None) -> Any:
    """Convert event data to bounded, JSON-friendly values.

    EvidenceAgent callbacks may return LangChain documents or other framework
    objects.  Events are an integration boundary, so they must not expose
    those objects (or fail serialization when a sink records them).
    """
    if seen is None:
        seen = set()
    if depth > 8:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    object_id = id(value)
    if object_id in seen:
        return "<circular>"
    seen.add(object_id)
    try:
        if isinstance(value, Mapping):
            return {
                str(key): _sanitise_event_value(item, depth=depth + 1, seen=seen)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [
                _sanitise_event_value(item, depth=depth + 1, seen=seen)
                for item in value
            ]
        if hasattr(value, "page_content") or hasattr(value, "metadata"):
            return {
                "page_content": _sanitise_event_value(
                    getattr(value, "page_content", ""), depth=depth + 1, seen=seen
                ),
                "metadata": _sanitise_event_value(
                    getattr(value, "metadata", {}), depth=depth + 1, seen=seen
                ),
            }
        return str(value)
    except Exception:
        return "<unserializable>"
    finally:
        seen.discard(object_id)


class ResearchAgent:
    """Generate a report directly or research through EvidenceAgent for up to five turns."""

    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}
        self.graph = None

    def _emit_event(
        self,
        event_sink: Optional[Callable[..., Any]],
        *,
        phase: str,
        state: Mapping[str, Any],
        **payload: Any,
    ) -> None:
        """Send one sanitized phase event without allowing sinks to interrupt."""
        if event_sink is None:
            return
        self._event_sequence = getattr(self, "_event_sequence", 0) + 1
        state_snapshot = {
            key: state.get(key)
            for key in (
                "thread_id", "session_id", "status", "messages", "questions",
                "answers", "turn_traces", "turns", "responseContext", "report",
                "conclusion", "tool_calling", "stop_reason", "rounds", "gaps",
                "convergence_telemetry",
            )
            if key in state
        }
        event = _sanitise_event_value(
            {
                "event_id": f"{state.get('thread_id', 'loop')}:{self._event_sequence}",
                "sequence": self._event_sequence,
                "phase": phase,
                "event": phase,
                "turn": len(state.get("questions", []) or []),
                "status": state.get("status", "success"),
                "payload": payload,
                "state_snapshot": state_snapshot,
            }
        )
        try:
            event_sink(event)
        except Exception:
            # Observability is deliberately best effort and cannot break the loop.
            logger.exception("ResearchAgent event sink failed")

    @staticmethod
    def _restore_state(initial_state: Mapping[str, Any] | None) -> dict[str, Any]:
        """Copy supported continuation fields from a prior result/state."""
        if not isinstance(initial_state, Mapping):
            return {}
        restored: dict[str, Any] = {}
        for key in (
            "userQuery", "userContext", "userInstructions", "messages", "questions",
            "answers", "turn_traces", "turns", "responseContext", "chunks",
            "citation_map", "report", "conclusion", "interrogation", "final_summary",
            "tool_calling", "tool_calling_by_turn",
            "tool_calling_enabled", "tool_calling_used", "stop_reason", "thread_id",
            "session_id", "job_id", "scope_document_ids", "config", "max_num_turns",
            "rounds", "gaps", "convergence_telemetry", "research_context",
        ):
            if key in initial_state:
                restored[key] = copy.deepcopy(initial_state[key])
        return restored

    def _state_event_snapshot(
        self,
        *,
        result: Mapping[str, Any],
        messages: list[dict[str, Any]],
        questions: list[str],
        answers: list[str],
        traces: list[dict[str, Any]],
        documents: list[Any],
        report: str,
        conclusion: str = "",
    ) -> dict[str, Any]:
        snapshot = dict(result)
        snapshot.update(
            {
                "messages": messages,
                "questions": questions,
                "answers": answers,
                "turn_traces": traces,
                "responseContext": documents,
                "report": report,
                "conclusion": conclusion,
            }
        )
        return snapshot

    def _complete(self, system: str, user: str, node_name: str) -> str:
        return _coerce_text(
            get_default_llm(node_name).complete(
                [{"role": "system", "content": system}, {"role": "user", "content": user}]
            )
        )

    def _complete_json(
        self, system: str, user: str, node_name: str
    ) -> dict[str, Any]:
        raw = get_default_llm(node_name).complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        value = json.loads(_coerce_text(raw))
        if not isinstance(value, dict):
            raise ValueError(f"{node_name} must return a JSON object")
        return value

    def _max_turns(self, request_config: Mapping[str, Any] | None) -> int:
        """Resolve request > instance > global, then enforce the hard cap."""
        value = _config_value(request_config, ("max_num_turns", "max_turns"))
        if value is None:
            value = _config_value(self.config, ("max_num_turns", "max_turns"))
        if value is None:
            try:
                value = global_config.get("research_agent.max_num_turns", MAX_TURNS_DEFAULT)
            except Exception:
                value = MAX_TURNS_DEFAULT
        return max(0, min(_safe_int(value, MAX_TURNS_DEFAULT), MAX_TURNS_HARD_CAP))

    @staticmethod
    def _resolve_identity(explicit: Any, request_config: Mapping[str, Any], key: str) -> Any:
        if explicit is not None:
            return explicit
        return request_config.get(key)

    @staticmethod
    def _call_callback(
        callback: Callable[..., Any],
        question: str,
        *,
        user_instructions: str,
        request_config: dict[str, Any],
        session_id: str | None,
        job_id: str | None,
        scope_document_ids: list[str] | None,
        thread_id: str | None,
        context: Mapping[str, Any] | None = None,
    ) -> Any:
        """Call callbacks with only the keyword arguments their signature accepts.

        The common integration shape is ``callback(query, **kwargs)``.  Filtering
        also permits a bound ``EvidenceAgent.search`` method or a tiny one-argument
        fake to be used without wrapping it in an adapter.
        """
        kwargs = {
            "instructions": user_instructions,
            "config": request_config,
            "session_id": session_id,
            "job_id": job_id,
            "scope_document_ids": scope_document_ids,
            "thread_id": thread_id,
            "context": dict(context or {}),
        }
        try:
            signature = inspect.signature(callback)
            parameters = signature.parameters
        except (TypeError, ValueError):
            return callback(question, **kwargs)

        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        filtered = kwargs if accepts_kwargs else {
            key: value for key, value in kwargs.items() if key in parameters
        }
        positional = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional:
            return callback(question, **filtered)
        if "query" in parameters:
            return callback(query=question, **filtered)
        if "question" in parameters:
            return callback(question=question, **filtered)
        return callback(**filtered)

    @staticmethod
    def _accumulate_documents(
        accumulated: list[Any], seen: set[str], documents: Any
    ) -> dict[int, int]:
        """Accumulate evidence and return local 1-based to global 1-based indexes."""
        local_to_global: dict[int, int] = {}
        for local_index, document in enumerate(documents or [], 1):
            key = _document_key(document)
            if key is None:
                accumulated.append(document)
                local_to_global[local_index] = len(accumulated)
            elif key not in seen:
                seen.add(key)
                accumulated.append(document)
                local_to_global[local_index] = len(accumulated)
            else:
                local_to_global[local_index] = next(
                    index
                    for index, existing in enumerate(accumulated, 1)
                    if _document_key(existing) == key
                )
        return local_to_global

    @staticmethod
    def _remap_citations(text: str, local_to_global: Mapping[int, int]) -> str:
        """Translate a turn-local ``[n]`` reference into global evidence indexes."""
        if not text or not local_to_global:
            return text

        def replace(match: re.Match[str]) -> str:
            index = int(match.group(1))
            return f"[{local_to_global.get(index, index)}]"

        return re.sub(r"\[(\d+)\]", replace, text)

    def _synthesis(
        self,
        *,
        user_query: str,
        user_context: str,
        user_instructions: str,
        messages: list[dict[str, Any]],
        questions: list[str],
        report: str,
        event_sink: Optional[Callable[..., Any]] = None,
        event_state: Mapping[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Run final-summary and conclusion prompts after interrogation stops."""
        summary = self._complete(
            RESEARCH_SYSTEM_PROMPT_FINAL_QUESTION.format(
                userQuery=user_query,
                userContext=user_context,
                userInstructions=user_instructions,
            ),
            RESEARCH_USER_PROMPT_FINAL_QUESTION.format(
                report=report,
                questions="\n".join(questions),
            ),
            "final_question",
        )
        if event_sink is not None:
            self._emit_event(event_sink, phase="final_question", state=event_state or {}, summary=summary)
        conclusion = self._complete(
            LEGAL_CONCLUSION_WRITER_PROMPT,
            LEGAL_CONCLUSION_USER_PROMPT.format(
                userQuery=user_query,
                userContext=user_context,
                report=report,
                research_summary=summary or report,
            ),
            "write_conclusion",
        )
        if event_sink is not None:
            self._emit_event(event_sink, phase="write_conclusion", state=event_state or {}, conclusion=conclusion)
        return report, conclusion, summary

    def _base_result(
        self,
        *,
        user_query: str,
        user_context: str,
        user_instructions: str,
        request_config: dict[str, Any],
        thread_id: str,
        session_id: str | None,
        job_id: str | None,
        scope_document_ids: list[str] | None,
    ) -> dict[str, Any]:
        return {
            "status": "success",
            "report": "",
            "conclusion": "",
            "userQuery": user_query,
            "userContext": user_context,
            "userInstructions": user_instructions,
            "thread_id": thread_id,
            "session_id": session_id,
            "job_id": job_id,
            "scope_document_ids": list(scope_document_ids or []),
            "config": dict(request_config),
            "interrogation": "",
            "messages": [],
            "questions": [],
            "answers": [],
            "turn_traces": [],
            "turns": [],
            "rounds": [],
            "gaps": [],
            "convergence_telemetry": [],
            "research_context": {},
            "tool_calling": [],
            "tool_calling_by_turn": [],
            "responseContext": [],
            "chunks": [],
            "citation_map": {},
            "stop_reason": None,
        }

    @staticmethod
    def build_research_context(report: str, gaps: list[str]) -> dict[str, Any]:
        """Reserved seam; context assembly is intentionally deferred."""
        del report, gaps
        return {}

    def _generate_subquestions(
        self,
        *,
        user_query: str,
        user_context: str,
        user_instructions: str,
        report: str,
        gaps: list[str],
        previous_questions: list[str],
        first_round: bool,
    ) -> tuple[list[str], str | None]:
        system = (
            "You are the supervising legal research Agent. Return JSON only with the key "
            "subquestions. Generate between one and three concise, mutually complementary "
            "evidence questions. Do not repeat a previous question. Each question must be "
            "answerable by searching the frozen session documents."
        )
        user = json.dumps(
            {
                "original_question": user_query,
                "user_context": user_context,
                "instructions": user_instructions,
                "current_report": report,
                "evidence_gaps": gaps,
                "previous_questions": previous_questions,
                "round": "first" if first_round else "follow_up",
                "schema": {"subquestions": ["question"]},
            },
            ensure_ascii=False,
        )
        raw_candidates: list[Any] = []
        try:
            value = self._complete_json(system, user, "question_generator")
            candidates = value.get("subquestions")
            if isinstance(candidates, list):
                raw_candidates = candidates
        except Exception as exc:
            logger.warning("Subquestion generation failed; using deterministic fallback: %s", exc)
            raw_candidates = [user_query] if first_round else list(gaps[:3])
        if not raw_candidates:
            raw_candidates = [user_query] if first_round else list(gaps[:3])
        previous = {_normalise_question(item) for item in previous_questions}
        selected: list[str] = []
        selected_normalized: set[str] = set()
        had_nonempty = False
        for candidate in raw_candidates:
            question = _coerce_text(candidate).strip()
            normalized = _normalise_question(question)
            if not normalized:
                continue
            had_nonempty = True
            if normalized in previous or normalized in selected_normalized:
                continue
            selected.append(question)
            selected_normalized.add(normalized)
            if len(selected) == 3:
                break
        if selected:
            return selected, None
        return [], "duplicate_follow_up" if had_nonempty else "empty_follow_up"

    def _evaluate_sufficiency(
        self,
        *,
        user_query: str,
        report: str,
        accumulated_document_count: int,
    ) -> dict[str, Any]:
        system = (
            "You are the supervising legal research Agent. Decide whether the accumulated "
            "document-grounded report is sufficient to answer the original question. Return "
            "JSON only: sufficient must be boolean and gaps must be a list of concise missing "
            "evidence questions. Do not mark sufficient when the report only acknowledges a gap."
        )
        user = json.dumps(
            {
                "original_question": user_query,
                "report": report,
                "accumulated_document_count": accumulated_document_count,
                "schema": {"sufficient": False, "gaps": ["missing evidence"]},
            },
            ensure_ascii=False,
        )
        try:
            value = self._complete_json(system, user, "sufficiency_evaluator")
            sufficient = value.get("sufficient")
            gaps = value.get("gaps")
            if not isinstance(sufficient, bool) or not isinstance(gaps, list):
                raise ValueError("invalid sufficiency response shape")
            normalized_gaps = [
                _coerce_text(item).strip() for item in gaps if _coerce_text(item).strip()
            ]
            if not sufficient and not normalized_gaps:
                normalized_gaps = ["Additional document evidence is required."]
            return {"sufficient": sufficient, "gaps": normalized_gaps, "error": None}
        except Exception as exc:
            logger.warning("Sufficiency evaluation failed; continuing within budget: %s", exc)
            return {
                "sufficient": False,
                "gaps": ["Sufficiency evaluation could not identify a complete evidence basis."],
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def _parallel_evidence(
        self,
        *,
        callback: Callable[..., Any],
        questions: list[str],
        user_instructions: str,
        request_config: dict[str, Any],
        session_id: str | None,
        job_id: str | None,
        scope_document_ids: list[str] | None,
        thread_id: str,
        contexts: list[Mapping[str, Any]],
    ) -> list[Any]:
        calls = [
            asyncio.to_thread(
                self._call_callback,
                callback,
                question,
                user_instructions=user_instructions,
                request_config=request_config,
                session_id=session_id,
                job_id=job_id,
                scope_document_ids=scope_document_ids,
                thread_id=thread_id,
                context=contexts[index],
            )
            for index, question in enumerate(questions)
        ]
        return list(await asyncio.gather(*calls, return_exceptions=True))

    @staticmethod
    def _run_coroutine(value: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(value)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, value).result()

    def _legacy_research(
        self,
        userQuery: str,
        userContext: Optional[str] = None,
        userInstructions: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
        *,
        evidence_callback: Optional[Callable[..., Any]] = None,
        session_id: str | None = None,
        job_id: str | None = None,
        scope_document_ids: Optional[list[str]] = None,
        thread_id: str | None = None,
        initial_state: Mapping[str, Any] | None = None,
        event_sink: Optional[Callable[..., Any]] = None,
        event_callback: Optional[Callable[..., Any]] = None,
    ) -> dict[str, Any]:
        """Research through EvidenceAgent and synthesize a final legal response.

        The first four parameters intentionally retain their historical order and
        meaning.  The callback and identity parameters are keyword-only so old
        positional callers cannot be broken.
        """
        request_config = dict(config or {})
        restored_state = self._restore_state(initial_state)
        if not request_config and isinstance(restored_state.get("config"), Mapping):
            request_config = dict(restored_state["config"])
        if event_sink is None:
            event_sink = event_callback
        context = userContext or ""
        instructions = userInstructions or ""
        if initial_state is not None:
            context = userContext if userContext is not None else str(restored_state.get("userContext", ""))
            instructions = userInstructions if userInstructions is not None else str(restored_state.get("userInstructions", ""))
        resolved_session_id = self._resolve_identity(
            session_id, request_config, "session_id"
        )
        if resolved_session_id is None:
            resolved_session_id = restored_state.get("session_id")
        resolved_job_id = self._resolve_identity(job_id, request_config, "job_id")
        if resolved_job_id is None:
            resolved_job_id = restored_state.get("job_id")
        resolved_thread_id = self._resolve_identity(thread_id, request_config, "thread_id")
        if resolved_thread_id is None:
            resolved_thread_id = restored_state.get("thread_id")
        if resolved_thread_id is None:
            resolved_thread_id = f"indexing_{int(time.time() * 1000)}"
        resolved_scope = self._resolve_identity(
            scope_document_ids, request_config, "scope_document_ids"
        )
        if resolved_scope is None:
            resolved_scope = restored_state.get("scope_document_ids")
        if resolved_scope is not None:
            resolved_scope = list(resolved_scope)

        result = self._base_result(
            user_query=userQuery,
            user_context=context,
            user_instructions=instructions,
            request_config=request_config,
            thread_id=str(resolved_thread_id),
            session_id=resolved_session_id,
            job_id=resolved_job_id,
            scope_document_ids=resolved_scope,
        )

        # No callback is the backwards-compatible direct facade.  In particular,
        # it must not introduce an unexpected question/model call for old users.
        if evidence_callback is None:
            try:
                report = self._complete(
                    LEGAL_REPORT_WRITER_PROMPT,
                    LEGAL_REPORT_USER_PROMPT.format(
                        userQuery=userQuery, userContext=context, conversation=""
                    ),
                    "report_generator",
                )
                conclusion = self._complete(
                    LEGAL_CONCLUSION_WRITER_PROMPT,
                    LEGAL_CONCLUSION_USER_PROMPT.format(
                        userQuery=userQuery,
                        userContext=context,
                        report=report,
                        research_summary=report,
                    ),
                    "write_conclusion",
                )
                result.update(
                    {
                        "report": report,
                        "conclusion": conclusion,
                        "interrogation": report,
                        "stop_reason": "direct",
                    }
                )
                self._emit_event(event_sink, phase="report", state=result, report=report)
                self._emit_event(event_sink, phase="write_conclusion", state=result, conclusion=conclusion)
                self._emit_event(event_sink, phase="complete", state=result, status=result["status"])
                return result
            except Exception as exc:
                logger.exception("ResearchAgent failed")
                result.update({"status": "error", "error": str(exc)})
                return result

        max_turns = self._max_turns(request_config)
        result["max_num_turns"] = max_turns
        messages: list[dict[str, Any]] = copy.deepcopy(restored_state.get("messages", []))
        questions: list[str] = copy.deepcopy(restored_state.get("questions", []))
        answers: list[str] = copy.deepcopy(restored_state.get("answers", []))
        traces: list[dict[str, Any]] = copy.deepcopy(restored_state.get("turn_traces", restored_state.get("turns", [])))
        tool_calling: list[dict[str, Any]] = copy.deepcopy(restored_state.get("tool_calling", restored_state.get("tool_calling_by_turn", [])))
        documents: list[Any] = copy.deepcopy(restored_state.get("responseContext", []))
        report = str(restored_state.get("report", "") or "")
        final_summary = str(restored_state.get("final_summary", "") or "")
        seen_documents: set[str] = {
            key for key in (_document_key(document) for document in documents) if key is not None
        }
        callback_error: str | None = None
        stop_reason: str | None = None
        next_question = ""

        try:
            if max_turns > len(questions):
                if questions:
                    if not report:
                        report = self._complete(
                            LEGAL_REPORT_WRITER_PROMPT,
                            LEGAL_REPORT_USER_PROMPT.format(
                                userQuery=userQuery,
                                userContext=context,
                                conversation=_conversation_text(messages),
                            ),
                            "report_generator",
                        )
                        self._emit_event(event_sink, phase="report", state=result, report=report)
                    next_question = self._complete(
                        RESEARCH_SYSTEM_PROMPT.format(
                            userQuery=userQuery,
                            userContext=context,
                            userInstructions=instructions,
                            remaining_questions=max_turns - len(questions),
                        ),
                        RESEARCH_USER_PROMPT.format(
                            report=report,
                            questions="\n".join(questions),
                        ),
                        "follow_up_question",
                    ).strip()
                    self._emit_event(
                        event_sink,
                        phase="follow_up",
                        state=result,
                        question=next_question,
                    )
                else:
                    next_question = self._complete(
                        RESEARCH_SYSTEM_PROMPT_FIRST_QUESTION.format(
                            userQuery=userQuery,
                            userContext=context,
                            userInstructions=instructions,
                            remaining_questions=max_turns,
                        ),
                        RESEARCH_USER_PROMPT_FIRST_QUESTION.format(userQuery=userQuery),
                        "first_question",
                    ).strip()
                    self._emit_event(
                        event_sink,
                        phase="first_question",
                        state=result,
                        question=next_question,
                    )
                if COMPLETION_PHRASE.casefold() in next_question.casefold():
                    stop_reason = "completion_phrase"
                elif not _normalise_question(next_question):
                    stop_reason = "empty_follow_up"
            else:
                stop_reason = "max_turns"

            while stop_reason is None and len(questions) < max_turns:
                question = next_question.strip()
                if not question:
                    stop_reason = "empty_follow_up"
                    break
                normalized = _normalise_question(question)
                if normalized in {_normalise_question(item) for item in questions}:
                    stop_reason = "duplicate_follow_up"
                    break

                try:
                    evidence_result = self._call_callback(
                        evidence_callback,
                        question,
                        user_instructions=instructions,
                        request_config=request_config,
                        session_id=resolved_session_id,
                        job_id=resolved_job_id,
                        scope_document_ids=resolved_scope,
                        thread_id=str(resolved_thread_id),
                    )
                    self._emit_event(
                        event_sink,
                        phase="evidence_agent",
                        state=self._state_event_snapshot(
                            result=result, messages=messages, questions=questions,
                            answers=answers, traces=traces, documents=documents, report=report,
                        ),
                        question=question,
                        evidence_result=evidence_result,
                    )
                except Exception as exc:
                    callback_error = str(exc)
                    stop_reason = "evidence_agent_exception"
                    traces.append(
                        {
                            "turn": len(questions) + 1,
                            "question": question,
                            "answer": "",
                            "messages": list(messages),
                            "evidence_result": None,
                            "tool_calling": None,
                            "error": callback_error,
                        }
                    )
                    break

                if isinstance(evidence_result, Mapping):
                    full_result = dict(evidence_result)
                    if str(full_result.get("status", "success")).lower() == "error":
                        callback_error = str(full_result.get("error", "EvidenceAgent failed"))
                        stop_reason = "evidence_agent_exception"
                        traces.append(
                            {
                                "turn": len(questions) + 1,
                                "question": question,
                                "answer": "",
                                "messages": list(messages),
                                "evidence_result": full_result,
                                "tool_calling": _tool_calling_status(full_result),
                                "error": callback_error,
                            }
                        )
                        break
                else:
                    full_result = {"response": evidence_result, "responseContext": []}

                answer = _coerce_text(full_result.get("response", ""))
                turn_tool_calling = _tool_calling_status(full_result)
                turn_number = len(questions) + 1
                questions.append(question)
                turn_documents = full_result.get("responseContext", []) or []
                local_to_global = self._accumulate_documents(
                    documents, seen_documents, turn_documents
                )
                answer = self._remap_citations(answer, local_to_global)
                answers.append(answer)
                messages.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                )
                tool_calling.append(turn_tool_calling)
                traces.append(
                    {
                        "turn": turn_number,
                        "question": question,
                        "answer": answer,
                        "messages": list(messages),
                        "evidence_result": full_result,
                        "responseContext": list(turn_documents),
                        "citation_index_map": local_to_global,
                        "tool_calling": turn_tool_calling,
                    }
                )

                # Every completed turn updates the report using the existing
                # report prompt, then either refines it or prepares a follow-up.
                report = self._complete(
                    LEGAL_REPORT_WRITER_PROMPT,
                    LEGAL_REPORT_USER_PROMPT.format(
                        userQuery=userQuery,
                        userContext=context,
                        conversation=_conversation_text(messages),
                    ),
                    "report_generator",
                )
                self._emit_event(
                    event_sink,
                    phase="report",
                    state=self._state_event_snapshot(
                        result=result, messages=messages, questions=questions,
                        answers=answers, traces=traces, documents=documents, report=report,
                    ),
                    report=report,
                )
                if len(questions) >= max_turns:
                    stop_reason = "max_turns"
                    break

                report = self._complete(
                    ANSWER_REFINING_PROMPT,
                    ANSWER_REFINING_USER_PROMPT.format(
                        userQuery=userQuery,
                        userContext=context,
                        conversation=_conversation_text(messages),
                        existingReport=report,
                    ),
                    "answer_refiner",
                )
                self._emit_event(
                    event_sink,
                    phase="refiner",
                    state=self._state_event_snapshot(
                        result=result, messages=messages, questions=questions,
                        answers=answers, traces=traces, documents=documents, report=report,
                    ),
                    report=report,
                )
                next_question = self._complete(
                    RESEARCH_SYSTEM_PROMPT.format(
                        userQuery=userQuery,
                        userContext=context,
                        userInstructions=instructions,
                        remaining_questions=max_turns - len(questions),
                    ),
                    RESEARCH_USER_PROMPT.format(
                        report=report,
                        questions="\n".join(questions),
                    ),
                    "follow_up_question",
                ).strip()
                self._emit_event(
                    event_sink,
                    phase="follow_up",
                    state=self._state_event_snapshot(
                        result=result, messages=messages, questions=questions,
                        answers=answers, traces=traces, documents=documents, report=report,
                    ),
                    question=next_question,
                )
                if COMPLETION_PHRASE.casefold() in next_question.casefold():
                    stop_reason = "completion_phrase"
                elif not _normalise_question(next_question):
                    stop_reason = "empty_follow_up"
                elif _normalise_question(next_question) in {
                    _normalise_question(item) for item in questions
                }:
                    stop_reason = "duplicate_follow_up"

            if stop_reason is None:
                stop_reason = "max_turns"

            # The final-question prompt is intentionally distinct from the
            # report and refinement prompts and is retained in the trace output.
            report, conclusion, final_summary = self._synthesis(
                user_query=userQuery,
                user_context=context,
                user_instructions=instructions,
                messages=messages,
                questions=questions,
                report=report,
                event_sink=event_sink,
                event_state=self._state_event_snapshot(
                    result=result, messages=messages, questions=questions,
                    answers=answers, traces=traces, documents=documents, report=report,
                ),
            )
            result.update(
                {
                    "report": report,
                    "conclusion": conclusion,
                    "interrogation": final_summary or report,
                    "messages": messages,
                    "questions": questions,
                    "answers": answers,
                    "turn_traces": traces,
                    "turns": traces,
                    "tool_calling": tool_calling,
                    "tool_calling_by_turn": tool_calling,
                    "responseContext": documents,
                    "chunks": [_serialise_chunk(document) for document in documents],
                    "citation_map": {
                        index: _citation_id(document)
                        for index, document in enumerate(documents, 1)
                    },
                    "stop_reason": stop_reason,
                    "final_summary": final_summary,
                    "max_num_turns": max_turns,
                    "turn_count": len(questions),
                    "loop": {
                        "workflow": "research_loop",
                        "max_num_turns": max_turns,
                        "turn_count": len(questions),
                        "stop_reason": stop_reason,
                    },
                    "tool_calling_enabled": any(item.get("enabled") for item in tool_calling),
                    "tool_calling_used": any(item.get("used") for item in tool_calling),
                }
            )
            if callback_error is not None:
                result.update({"status": "error", "error": callback_error})
                self._emit_event(event_sink, phase="error", state=result, error=callback_error)
            else:
                self._emit_event(event_sink, phase="complete", state=result, status="success")
            return result
        except Exception as exc:
            logger.exception("ResearchAgent failed")
            result.update(
                {
                    "status": "error",
                    "error": str(exc),
                    "report": report,
                    "messages": messages,
                    "questions": questions,
                    "answers": answers,
                    "turn_traces": traces,
                    "turns": traces,
                    "tool_calling": tool_calling,
                    "tool_calling_by_turn": tool_calling,
                    "responseContext": documents,
                    "chunks": [_serialise_chunk(document) for document in documents],
                    "citation_map": {
                        index: _citation_id(document)
                        for index, document in enumerate(documents, 1)
                    },
                    "stop_reason": stop_reason or "error",
                }
            )
            self._emit_event(event_sink, phase="error", state=result, error=str(exc))
            return result

    def research(
        self,
        userQuery: str,
        userContext: Optional[str] = None,
        userInstructions: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
        *,
        evidence_callback: Optional[Callable[..., Any]] = None,
        session_id: str | None = None,
        job_id: str | None = None,
        scope_document_ids: Optional[list[str]] = None,
        thread_id: str | None = None,
        initial_state: Mapping[str, Any] | None = None,
        event_sink: Optional[Callable[..., Any]] = None,
        event_callback: Optional[Callable[..., Any]] = None,
    ) -> dict[str, Any]:
        """Run the supervisor/sub-agent workflow while preserving the public facade."""
        if evidence_callback is None:
            return self._legacy_research(
                userQuery,
                userContext,
                userInstructions,
                config,
                evidence_callback=None,
                session_id=session_id,
                job_id=job_id,
                scope_document_ids=scope_document_ids,
                thread_id=thread_id,
                initial_state=initial_state,
                event_sink=event_sink,
                event_callback=event_callback,
            )

        request_config = dict(config or {})
        restored_state = self._restore_state(initial_state)
        if not request_config and isinstance(restored_state.get("config"), Mapping):
            request_config = dict(restored_state["config"])
        if event_sink is None:
            event_sink = event_callback
        context_text = userContext or ""
        instructions = userInstructions or ""
        if initial_state is not None:
            if userContext is None:
                context_text = str(restored_state.get("userContext", ""))
            if userInstructions is None:
                instructions = str(restored_state.get("userInstructions", ""))
        resolved_session_id = self._resolve_identity(session_id, request_config, "session_id")
        if resolved_session_id is None:
            resolved_session_id = restored_state.get("session_id")
        resolved_job_id = self._resolve_identity(job_id, request_config, "job_id")
        if resolved_job_id is None:
            resolved_job_id = restored_state.get("job_id")
        resolved_thread_id = self._resolve_identity(thread_id, request_config, "thread_id")
        if resolved_thread_id is None:
            resolved_thread_id = restored_state.get("thread_id")
        if resolved_thread_id is None:
            resolved_thread_id = f"indexing_{int(time.time() * 1000)}"
        resolved_scope = self._resolve_identity(
            scope_document_ids, request_config, "scope_document_ids"
        )
        if resolved_scope is None:
            resolved_scope = restored_state.get("scope_document_ids")
        if resolved_scope is not None:
            resolved_scope = list(resolved_scope)

        result = self._base_result(
            user_query=userQuery,
            user_context=context_text,
            user_instructions=instructions,
            request_config=request_config,
            thread_id=str(resolved_thread_id),
            session_id=resolved_session_id,
            job_id=resolved_job_id,
            scope_document_ids=resolved_scope,
        )
        max_rounds = self._max_turns(request_config)
        result["max_num_turns"] = max_rounds
        messages: list[dict[str, Any]] = copy.deepcopy(restored_state.get("messages", []))
        questions: list[str] = copy.deepcopy(restored_state.get("questions", []))
        answers: list[str] = copy.deepcopy(restored_state.get("answers", []))
        traces: list[dict[str, Any]] = copy.deepcopy(
            restored_state.get("turn_traces", restored_state.get("turns", []))
        )
        tool_calling: list[dict[str, Any]] = copy.deepcopy(
            restored_state.get("tool_calling", restored_state.get("tool_calling_by_turn", []))
        )
        rounds: list[dict[str, Any]] = copy.deepcopy(restored_state.get("rounds", []))
        gaps: list[str] = [str(item) for item in restored_state.get("gaps", []) or []]
        convergence_telemetry: list[dict[str, Any]] = copy.deepcopy(
            restored_state.get("convergence_telemetry", [])
        )
        documents: list[Any] = copy.deepcopy(restored_state.get("responseContext", []))
        report = str(restored_state.get("report", "") or "")
        final_summary = str(restored_state.get("final_summary", "") or "")
        seen_documents: set[str] = {
            key for key in (_document_key(document) for document in documents) if key is not None
        }
        stop_reason: str | None = None
        registry = CapabilityRegistry(
            [
                Capability(
                    name="retrieve_evidence",
                    description="Run one document-scoped EvidenceAgent subtask.",
                    invoke=evidence_callback,
                ),
                Capability(
                    name="evaluate_sufficiency",
                    description="Evaluate accumulated evidence and return remaining gaps.",
                    invoke=self._evaluate_sufficiency,
                ),
            ]
        )

        try:
            while len(rounds) < max_rounds and stop_reason is None:
                round_number = len(rounds) + 1
                subquestions, generation_stop = self._generate_subquestions(
                    user_query=userQuery,
                    user_context=context_text,
                    user_instructions=instructions,
                    report=report,
                    gaps=gaps,
                    previous_questions=questions,
                    first_round=round_number == 1 and not questions,
                )
                if not subquestions:
                    stop_reason = generation_stop or "empty_follow_up"
                    break
                phase = "first_question" if round_number == 1 else "follow_up"
                self._emit_event(
                    event_sink,
                    phase=phase,
                    state={**result, "questions": questions, "rounds": rounds},
                    questions=subquestions,
                    round=round_number,
                )

                research_context = self.build_research_context(report, gaps)
                branch_user_context: dict[str, Any] = {}
                if context_text:
                    branch_user_context["text"] = context_text
                if instructions:
                    branch_user_context["instructions"] = instructions
                branch_contexts = [
                    {
                        "query": question,
                        "conversation_turns": normalise_turns(list(messages)),
                        "user_context": branch_user_context,
                        "research_context": research_context,
                        "scope_document_ids": list(resolved_scope or []),
                    }
                    for question in subquestions
                ]
                branch_values = self._run_coroutine(
                    self._parallel_evidence(
                        callback=registry.get("retrieve_evidence").invoke,
                        questions=subquestions,
                        user_instructions=instructions,
                        request_config=request_config,
                        session_id=resolved_session_id,
                        job_id=resolved_job_id,
                        scope_document_ids=resolved_scope,
                        thread_id=str(resolved_thread_id),
                        contexts=branch_contexts,
                    )
                )
                round_branches: list[dict[str, Any]] = []
                for branch_index, (question, branch_value) in enumerate(
                    zip(subquestions, branch_values), 1
                ):
                    branch_error: str | None = None
                    if isinstance(branch_value, BaseException):
                        branch_error = f"{type(branch_value).__name__}: {branch_value}"
                        full_result: dict[str, Any] = {
                            "status": "error",
                            "error": branch_error,
                            "response": "",
                            "responseContext": [],
                        }
                    elif isinstance(branch_value, Mapping):
                        full_result = dict(branch_value)
                        if str(full_result.get("status", "success")).lower() == "error":
                            branch_error = str(full_result.get("error") or "EvidenceAgent failed")
                    else:
                        full_result = {"response": branch_value, "responseContext": []}
                    answer = "" if branch_error else _coerce_text(full_result.get("response", ""))
                    turn_documents = [] if branch_error else list(
                        full_result.get("responseContext", []) or []
                    )
                    local_to_global = self._accumulate_documents(
                        documents, seen_documents, turn_documents
                    )
                    answer = self._remap_citations(answer, local_to_global)
                    branch_tool_status = _tool_calling_status(full_result)
                    questions.append(question)
                    answers.append(answer)
                    assistant_text = (
                        answer
                        if not branch_error
                        else f"Evidence retrieval failed for this branch: {branch_error}"
                    )
                    messages.extend(
                        [
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": assistant_text},
                        ]
                    )
                    tool_calling.append(branch_tool_status)
                    trace = {
                        "turn": len(questions),
                        "round": round_number,
                        "branch": branch_index,
                        "question": question,
                        "answer": answer,
                        "messages": list(messages),
                        "evidence_result": full_result,
                        "responseContext": turn_documents,
                        "citation_index_map": local_to_global,
                        "tool_calling": branch_tool_status,
                        "error": branch_error,
                    }
                    traces.append(trace)
                    branch_summary = {
                        "branch": branch_index,
                        "question": question,
                        "status": "error" if branch_error else "success",
                        "error": branch_error,
                        "document_count": len(turn_documents),
                        "tool_call_count": branch_tool_status.get("call_count", 0),
                        "citation_index_map": local_to_global,
                    }
                    round_branches.append(branch_summary)
                    self._emit_event(
                        event_sink,
                        phase="evidence_agent",
                        state={
                            **self._state_event_snapshot(
                                result=result,
                                messages=messages,
                                questions=questions,
                                answers=answers,
                                traces=traces,
                                documents=documents,
                                report=report,
                            ),
                            "rounds": rounds,
                        },
                        round=round_number,
                        branch=branch_index,
                        question=question,
                        evidence_result=full_result,
                    )

                round_record: dict[str, Any] = {
                    "round": round_number,
                    "subquestions": list(subquestions),
                    "branches": round_branches,
                    "accumulated_document_count": len(documents),
                }
                rounds.append(round_record)
                self._emit_event(
                    event_sink,
                    phase="parallel_evidence_done",
                    state={
                        **self._state_event_snapshot(
                            result=result,
                            messages=messages,
                            questions=questions,
                            answers=answers,
                            traces=traces,
                            documents=documents,
                            report=report,
                        ),
                        "rounds": rounds,
                    },
                    round=round_number,
                    branches=round_branches,
                    accumulated_document_count=len(documents),
                )

                if report:
                    report = self._complete(
                        ANSWER_REFINING_PROMPT,
                        ANSWER_REFINING_USER_PROMPT.format(
                            userQuery=userQuery,
                            userContext=context_text,
                            conversation=_conversation_text(messages),
                            existingReport=report,
                        ),
                        "answer_refiner",
                    )
                    report_phase = "refiner"
                else:
                    report = self._complete(
                        LEGAL_REPORT_WRITER_PROMPT,
                        LEGAL_REPORT_USER_PROMPT.format(
                            userQuery=userQuery,
                            userContext=context_text,
                            conversation=_conversation_text(messages),
                        ),
                        "report_generator",
                    )
                    report_phase = "report"
                self._emit_event(
                    event_sink,
                    phase=report_phase,
                    state={
                        **self._state_event_snapshot(
                            result=result,
                            messages=messages,
                            questions=questions,
                            answers=answers,
                            traces=traces,
                            documents=documents,
                            report=report,
                        ),
                        "rounds": rounds,
                    },
                    report=report,
                    round=round_number,
                )

                convergence = registry.get("evaluate_sufficiency").invoke(
                    user_query=userQuery,
                    report=report,
                    accumulated_document_count=len(documents),
                )
                gaps = list(convergence.get("gaps") or [])
                convergence_row = {
                    "round": round_number,
                    "sufficient": bool(convergence.get("sufficient")),
                    "gaps": gaps,
                    "error": convergence.get("error"),
                    "accumulated_document_count": len(documents),
                }
                convergence_telemetry.append(convergence_row)
                round_record.update(
                    {
                        "sufficient": convergence_row["sufficient"],
                        "gaps": gaps,
                        "report": report,
                    }
                )
                if convergence_row["sufficient"]:
                    stop_reason = "sufficient"
                elif len(rounds) >= max_rounds:
                    stop_reason = "max_turns"

            if stop_reason is None:
                stop_reason = "max_turns"
            report, conclusion, final_summary = self._synthesis(
                user_query=userQuery,
                user_context=context_text,
                user_instructions=instructions,
                messages=messages,
                questions=questions,
                report=report,
                event_sink=event_sink,
                event_state={
                    **self._state_event_snapshot(
                        result=result,
                        messages=messages,
                        questions=questions,
                        answers=answers,
                        traces=traces,
                        documents=documents,
                        report=report,
                    ),
                    "rounds": rounds,
                    "gaps": gaps,
                },
            )
            result.update(
                {
                    "report": report,
                    "conclusion": conclusion,
                    "interrogation": final_summary or report,
                    "messages": messages,
                    "questions": questions,
                    "answers": answers,
                    "turn_traces": traces,
                    "turns": traces,
                    "rounds": rounds,
                    "gaps": gaps,
                    "convergence_telemetry": convergence_telemetry,
                    "research_context": self.build_research_context(report, gaps),
                    "tool_calling": tool_calling,
                    "tool_calling_by_turn": tool_calling,
                    "responseContext": documents,
                    "chunks": [_serialise_chunk(document) for document in documents],
                    "citation_map": {
                        index: _citation_id(document)
                        for index, document in enumerate(documents, 1)
                    },
                    "stop_reason": stop_reason,
                    "final_summary": final_summary,
                    "max_num_turns": max_rounds,
                    "turn_count": len(questions),
                    "round_count": len(rounds),
                    "loop": {
                        "workflow": "research_supervisor_loop",
                        "max_num_turns": max_rounds,
                        "turn_count": len(questions),
                        "round_count": len(rounds),
                        "stop_reason": stop_reason,
                    },
                    "tool_calling_enabled": any(
                        item.get("enabled") for item in tool_calling
                    ),
                    "tool_calling_used": any(item.get("used") for item in tool_calling),
                }
            )
            self._emit_event(event_sink, phase="complete", state=result, status="success")
            return result
        except Exception as exc:
            logger.exception("ResearchAgent supervisor failed")
            result.update(
                {
                    "status": "error",
                    "error": str(exc),
                    "report": report,
                    "messages": messages,
                    "questions": questions,
                    "answers": answers,
                    "turn_traces": traces,
                    "turns": traces,
                    "rounds": rounds,
                    "gaps": gaps,
                    "convergence_telemetry": convergence_telemetry,
                    "tool_calling": tool_calling,
                    "tool_calling_by_turn": tool_calling,
                    "responseContext": documents,
                    "chunks": [_serialise_chunk(document) for document in documents],
                    "citation_map": {
                        index: _citation_id(document)
                        for index, document in enumerate(documents, 1)
                    },
                    "stop_reason": "error",
                    "round_count": len(rounds),
                    "turn_count": len(questions),
                }
            )
            self._emit_event(event_sink, phase="error", state=result, error=str(exc))
            return result


__all__ = ["ResearchAgent"]
