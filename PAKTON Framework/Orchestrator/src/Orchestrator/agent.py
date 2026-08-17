"""Document and query facade using the PAKTON plain-Python pipeline."""

from __future__ import annotations

import asyncio
import inspect
import queue
import threading
import uuid
from collections.abc import AsyncIterable, Iterable, Mapping
from typing import Any, AsyncGenerator, Optional

from Orchestrator.utils import logger


_LOOP_METHOD_NAMES = (
    "run_loop",
    "shared_loop",
    "loop",
    "process_query",
    "ainvoke",
    "invoke",
    "run",
    "execute",
    "research",
)


class Orchestrator:
    """Facade for indexing and querying.

    ``loop_service``/``loop_callback`` are deliberately small integration
    points for the shared ResearchAgent loop.  A service can be a callable or
    an object exposing one of ``run_loop``, ``shared_loop``, ``loop``,
    ``process_query``, ``invoke``, ``ainvoke``, ``run``, ``execute`` or
    ``research``.  The selected callable receives, when its signature
    permits, ``query``, ``thread_id``, ``session_id`` and ``config``.  It may
    be synchronous or asynchronous.

    The callback is only used for an explicitly requested workflow, or when a
    callback was injected (injection itself is an explicit opt-in).  Without
    one, the historical EvidenceAgent single-pass path remains unchanged.
    """

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        loop_service: Any = None,
        loop_callback: Any = None,
    ):
        self.config = dict(config or {})
        self.loop_service = loop_service
        self.loop_callback = loop_callback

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

    async def process_query(
        self,
        query: str,
        thread_id: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Process one query, optionally through the shared loop.

        ``thread_id`` identifies the conversation presented to the caller;
        ``session_id`` is read only from ``config`` and is passed separately to
        EvidenceAgent/the loop.  In particular, a generated thread ID is never
        used as a database/session scope.
        """
        thread_id = thread_id or str(uuid.uuid4())
        options = {**self.config, **dict(config or {})}
        session_id = options.get("session_id")
        initial_state = options.get("initial_state")
        try:
            result, loop_used, fallback_reason, _ = await self._run_query(
                query=query,
                thread_id=thread_id,
                session_id=session_id,
                options=options,
                initial_state=initial_state,
            )
            return self._build_response(
                thread_id=thread_id,
                result=result,
                loop_requested=self._loop_requested(options),
                loop_used=loop_used,
                fallback_reason=fallback_reason,
            )
        except Exception as exc:
            logger.exception("Query failed")
            return {
                "thread_id": thread_id,
                "response": {"messages": [{"role": "assistant", "content": str(exc)}]},
                "status": "error",
                "error": str(exc),
                "loop_enabled": self._loop_requested(options),
                "loop_used": False,
            }

    async def process_query_stream(
        self,
        query: str,
        thread_id: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield the final result, or each item returned by a loop stream.

        The API SSE adapter can continue consuming the historical
        ``{"thread_id", "chunk"}`` shape.  A loop callback may return an async
        or synchronous iterable to expose intermediate steps.  Items are
        consumed lazily so SSE clients receive each loop step as it arrives.
        """
        thread_id = thread_id or str(uuid.uuid4())
        options = {**self.config, **dict(config or {})}
        session_id = options.get("session_id")
        initial_state = options.get("initial_state")
        try:
            loop_requested = self._loop_requested(options)
            loop_target = self._resolve_loop_target(options) if loop_requested else None
            if loop_requested and loop_target is not None:
                if not inspect.iscoroutinefunction(loop_target) and self._supports_event_sink(loop_target):
                    event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

                    def run_with_events():
                        try:
                            final = self._invoke_loop(
                                loop_target,
                                query,
                                thread_id,
                                session_id,
                                options,
                                event_callback=lambda event: event_queue.put(("event", event)),
                                initial_state=initial_state,
                            )
                            if inspect.isawaitable(final):
                                final = asyncio.run(final)
                            event_queue.put(("result", final))
                        except Exception as exc:
                            event_queue.put(("error", exc))
                        finally:
                            event_queue.put(("done", None))

                    worker = threading.Thread(target=run_with_events, daemon=True)
                    worker.start()
                    while True:
                        kind, value = await asyncio.to_thread(event_queue.get)
                        if kind == "event":
                            yield self._build_stream_item(
                                thread_id=thread_id,
                                result={"event": value, "status": "success"},
                                loop_requested=True,
                                loop_used=True,
                                fallback_reason=None,
                            )
                        elif kind == "result":
                            yield self._build_stream_item(
                                thread_id=thread_id,
                                result=value,
                                loop_requested=True,
                                loop_used=True,
                                fallback_reason=None,
                            )
                        elif kind == "error":
                            raise value
                        elif kind == "done":
                            return
                raw_result = await self._invoke_loop_async(
                    loop_target, query, thread_id, session_id, options,
                    initial_state=initial_state,
                )
                if isinstance(raw_result, AsyncIterable) or hasattr(raw_result, "__aiter__"):
                    async for item in raw_result:
                        yield self._build_stream_item(
                            thread_id=thread_id,
                            result=item,
                            loop_requested=True,
                            loop_used=True,
                            fallback_reason=None,
                        )
                    return
                if isinstance(raw_result, Iterable) and not isinstance(
                    raw_result, (str, bytes, bytearray, Mapping)
                ):
                    async for item in self._iterate_sync(raw_result):
                        yield self._build_stream_item(
                            thread_id=thread_id,
                            result=item,
                            loop_requested=True,
                            loop_used=True,
                            fallback_reason=None,
                        )
                    return
                yield self._build_stream_item(
                    thread_id=thread_id,
                    result=raw_result,
                    loop_requested=True,
                    loop_used=True,
                    fallback_reason=None,
                )
                return

            result, loop_used, fallback_reason, _ = await self._run_query(
                query=query,
                thread_id=thread_id,
                session_id=session_id,
                options=options,
                initial_state=initial_state,
            )
            yield self._build_stream_item(
                thread_id=thread_id,
                result=result,
                loop_requested=loop_requested,
                loop_used=loop_used,
                fallback_reason=fallback_reason,
            )
        except Exception as exc:
            logger.exception("Streaming query failed")
            yield self._build_stream_item(
                thread_id=thread_id,
                result={
                    "response": {"messages": [{"role": "assistant", "content": str(exc)}]},
                    "status": "error",
                    "error": str(exc),
                },
                loop_requested=self._loop_requested(options),
                loop_used=False,
                fallback_reason=None,
            )

    async def get_conversation_content(self, thread_id: str):
        return []

    async def _run_query(
        self,
        *,
        query: str,
        thread_id: str,
        session_id: Optional[str],
        options: dict[str, Any],
        initial_state: Any = None,
    ) -> tuple[Any, bool, Optional[str], Optional[list[Any]]]:
        """Run the loop when available, otherwise use the old EvidenceAgent path."""
        loop_requested = self._loop_requested(options)
        loop_target = self._resolve_loop_target(options) if loop_requested else None
        if loop_requested and loop_target is not None:
            raw_result = await self._invoke_loop_async(
                loop_target, query, thread_id, session_id, options,
                initial_state=initial_state,
            )
            stream_items = await self._collect_stream(raw_result)
            if stream_items is not None:
                raw_result = stream_items[-1] if stream_items else {}
            return raw_result, True, None, stream_items

        # Keep this call compatible with the historical single-pass behavior.
        def search_once():
            from EvidenceAgent import EvidenceAgent

            return EvidenceAgent({}).search(query, config=options, session_id=session_id)

        result = await asyncio.to_thread(search_once)
        result = await self._await_if_needed(result)
        fallback_reason = "loop_callback_unavailable" if loop_requested else None
        return result, False, fallback_reason, None

    def _loop_requested(self, options: Mapping[str, Any]) -> bool:
        """Resolve the loop opt-in without making ordinary queries use it."""
        loop_enabled = options.get("loop_enabled")
        if loop_enabled is not None:
            return bool(loop_enabled)

        workflow = options.get("workflow")
        if isinstance(workflow, Mapping):
            if "loop_enabled" in workflow:
                return bool(workflow["loop_enabled"])
            if "enabled" in workflow:
                return bool(workflow["enabled"])
        if isinstance(workflow, str) and workflow.strip().lower() in {
            "false",
            "none",
            "single_pass",
            "single-pass",
            "research",
            "default",
        }:
            return False
        if workflow:
            return True

        # Passing a callback/service is itself an explicit opt-in.  This keeps
        # dependency injection ergonomic while preserving old callers that do
        # not provide either a callback or a loop request.
        return self._configured_loop_target(options) is not None

    def _configured_loop_target(self, options: Mapping[str, Any]) -> Any:
        for values in (options, self.config):
            for key in ("loop_callback", "loop_service", "shared_loop", "loop"):
                candidate = values.get(key)
                target = self._select_loop_method(candidate)
                if target is not None:
                    return target
        for candidate in (self.loop_callback, self.loop_service):
            target = self._select_loop_method(candidate)
            if target is not None:
                return target
        return None

    def _resolve_loop_target(self, options: Mapping[str, Any]) -> Any:
        configured = self._configured_loop_target(options)
        if configured is not None:
            return configured

        # API callers can request the workflow without constructing a service.
        # Build one shared pure-Python ResearchAgent -> EvidenceAgent loop when the
        # request carries a real Session scope.  A generated thread ID is never
        # substituted for the database session.
        return self._build_default_loop_target(options)

    def _build_default_loop_target(self, options: Mapping[str, Any]) -> Any:
        session_id = options.get("session_id")
        if not session_id:
            return None
        try:
            from ResearchAgent import ResearchAgent
            from EvidenceAgent import EvidenceAgent

            scope = options.get("scope_document_ids")
            scope = list(scope) if scope is not None else None
            mode = options.get("mode", "hybrid")
            top_k = int(options.get("top_k", 10))
            evidence_agent_config = dict(options.get("evidence_agent_config") or {})
            research_agent_config = dict(options.get("research_agent_config") or {})
            evidence_agent = EvidenceAgent(config=evidence_agent_config)
            research_agent = ResearchAgent(config=research_agent_config)

            def callback(question, **kwargs):
                turn_config = dict(options)
                turn_config.update(
                    {
                        "mode": mode,
                        "top_k": top_k,
                        "return_chunks": True,
                        "scope_document_ids": list(scope or []),
                        "defer_citations": True,
                    }
                )
                return evidence_agent.search(
                    query=str(question),
                    instructions=str(kwargs.get("instructions") or options.get("instructions", "")),
                    config=turn_config,
                    session_id=session_id,
                    context=kwargs.get("context"),
                )

            def run_loop(query, thread_id=None, **kwargs):
                loop_config = dict(options)
                loop_config.update(kwargs.get("config") or {})
                return research_agent.research(
                    str(query),
                    str(loop_config.get("userContext", loop_config.get("user_context", "")) or ""),
                    str(loop_config.get("userInstructions", loop_config.get("instructions", "")) or ""),
                    loop_config,
                    evidence_callback=callback,
                    session_id=session_id,
                    scope_document_ids=scope,
                    thread_id=thread_id,
                    event_callback=kwargs.get("event_callback") or kwargs.get("event_sink"),
                    initial_state=kwargs.get("initial_state"),
                )

            return run_loop
        except Exception:
            logger.debug("No default ResearchAgent loop service available", exc_info=True)
            return None


    @staticmethod
    def _supports_event_sink(target: Any) -> bool:
        try:
            parameters = inspect.signature(target).parameters.values()
        except (TypeError, ValueError):
            return False
        names = {parameter.name for parameter in parameters}
        return bool(names.intersection({"event_callback", "event_sink"})) or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        )

    @staticmethod
    def _select_loop_method(service: Any) -> Any:
        if callable(service):
            return service
        if service is None:
            return None
        for name in _LOOP_METHOD_NAMES:
            method = getattr(service, name, None)
            if callable(method):
                return method
        return None

    @staticmethod
    def _invoke_loop(
        target: Any,
        query: str,
        thread_id: str,
        session_id: Optional[str],
        options: dict[str, Any],
        *,
        event_callback: Any = None,
        initial_state: Any = None,
    ) -> Any:
        """Invoke loop implementations with a small signature-compatible adapter."""
        payload = {
            "query": query,
            "thread_id": thread_id,
            "session_id": session_id,
            "config": options,
            "workflow": options.get("workflow"),
            "loop_enabled": bool(options.get("loop_enabled", True)),
            "event_callback": event_callback,
            "event_sink": event_callback,
            "initial_state": initial_state,
        }
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return target(query=query, thread_id=thread_id, session_id=session_id, config=options, initial_state=initial_state)

        aliases = {
            "query": query,
            "userQuery": query,
            "user_query": query,
            "question": query,
            "thread_id": thread_id,
            "threadId": thread_id,
            "session_id": session_id,
            "sessionId": session_id,
            "config": options,
            "options": options,
            "settings": options,
            "workflow": options.get("workflow"),
            "loop_enabled": bool(options.get("loop_enabled", True)),
            "event_callback": event_callback,
            "event_sink": event_callback,
            "initial_state": initial_state,
            "instructions": options.get("instructions", ""),
            "userInstructions": options.get("instructions", ""),
        }
        accepts_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        filtered_kwargs = {
            name: aliases[name]
            for name, parameter in signature.parameters.items()
            if name in aliases
            and parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        if accepts_var_kwargs:
            filtered_kwargs = payload

        candidates = [
            ((), filtered_kwargs),
            ((query,), {key: value for key, value in filtered_kwargs.items() if key not in {"query", "userQuery", "user_query", "question"}}),
            ((query, thread_id, session_id, options), {}),
            ((query,), {}),
        ]
        for args, kwargs in candidates:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                continue
            return target(*args, **kwargs)
        raise TypeError("Loop callback must accept query and optional thread/session/config arguments")

    @classmethod
    async def _invoke_loop_async(
        cls,
        target: Any,
        query: str,
        thread_id: str,
        session_id: Optional[str],
        options: dict[str, Any],
        *,
        initial_state: Any = None,
    ) -> Any:
        """Invoke sync loop services off the event loop and await their results."""
        is_async = inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(
            getattr(target, "__call__", None)
        )
        if is_async:
            return await cls._await_if_needed(
                cls._invoke_loop(
                    target, query, thread_id, session_id, options,
                    initial_state=initial_state,
                )
            )
        result = await asyncio.to_thread(
                cls._invoke_loop,
                target, query, thread_id, session_id, options,
                initial_state=initial_state,
            )

        return await cls._await_if_needed(result)

    @staticmethod
    async def _iterate_sync(iterable: Iterable[Any]):
        """Consume a synchronous iterable without blocking the event loop."""
        iterator = iter(iterable)
        sentinel = object()
        while True:
            item = await asyncio.to_thread(next, iterator, sentinel)
            if item is sentinel:
                return
            yield await Orchestrator._await_if_needed(item)

    @classmethod
    def _build_stream_item(
        cls,
        *,
        thread_id: str,
        result: Any,
        loop_requested: bool,
        loop_used: bool,
        fallback_reason: Optional[str],
    ) -> dict[str, Any]:
        """Keep the legacy chunk while exposing the complete response metadata."""
        # Loop stream adapters may already emit the historical envelope.  Do
        # not wrap its chunk in a synthetic response; preserve it verbatim while
        # normalising status/error/result for the SSE consumer.
        if isinstance(result, Mapping) and "chunk" in result:
            normalized = cls._normalize_result(result)
            nested_result = result.get("result")
            if not isinstance(nested_result, Mapping):
                nested_result = normalized
            item = {
                "thread_id": result.get("thread_id") or thread_id,
                "chunk": result.get("chunk"),
                "status": str(result.get("status", normalized.get("status", "success"))).lower(),
                "error": result.get("error") or normalized.get("error"),
                "result": dict(nested_result),
            }
            for key in ("event", "phase", "turn", "payload", "state_snapshot"):
                if result.get(key) is not None:
                    item[key] = result[key]
            return item

        response = cls._build_response(
            thread_id=thread_id,
            result=result,
            loop_requested=loop_requested,
            loop_used=loop_used,
            fallback_reason=fallback_reason,
        )
        item = {
            "thread_id": thread_id,
            "chunk": response["response"],
            "status": response["status"],
            "error": response["error"],
            "result": response["result"],
        }
        if isinstance(result, Mapping):
            event = result.get("event")
            if isinstance(event, Mapping):
                for key in ("event_id", "sequence", "phase", "turn", "payload", "state_snapshot"):
                    if event.get(key) is not None:
                        item[key] = event[key]
                item["event"] = dict(event)
            for key in ("phase", "turn", "payload", "state_snapshot"):
                if result.get(key) is not None:
                    item[key] = result[key]
        return item

    @staticmethod
    async def _await_if_needed(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    @classmethod
    async def _collect_stream(cls, value: Any) -> Optional[list[Any]]:
        if isinstance(value, AsyncIterable) or hasattr(value, "__aiter__"):
            items = []
            async for item in value:
                items.append(await cls._await_if_needed(item))
            return items
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Mapping)):
            items = []
            async for item in cls._iterate_sync(value):
                items.append(item)
            return items
        return None

    @classmethod
    def _build_response(
        cls,
        *,
        thread_id: str,
        result: Any,
        loop_requested: bool,
        loop_used: bool,
        fallback_reason: Optional[str],
    ) -> dict[str, Any]:
        normalized = cls._normalize_result(result)
        response = normalized.get("response")
        if response in (None, "") and normalized.get("conclusion") not in (None, ""):
            response = normalized.get("conclusion")
        if isinstance(response, Mapping):
            response_payload = dict(response)
            messages = response_payload.get("messages")
            if not isinstance(messages, list):
                response_payload["messages"] = [{"role": "assistant", "content": cls._response_content(normalized)}]
        else:
            response_payload = {
                "messages": [{"role": "assistant", "content": cls._response_content(normalized)}]
            }
        return {
            "thread_id": thread_id,
            "response": response_payload,
            "result": normalized,
            "status": normalized.get("status", "success"),
            "error": normalized.get("error"),
            "loop_enabled": loop_requested,
            "loop_used": loop_used,
            "loop_fallback_reason": fallback_reason,
        }

    @classmethod
    def _normalize_result(cls, result: Any) -> dict[str, Any]:
        if isinstance(result, Mapping):
            return dict(result)
        if result is None:
            return {"response": ""}
        return {"response": str(result)}

    @classmethod
    def _response_content(cls, result: Mapping[str, Any]) -> str:
        response = result.get("response")
        if isinstance(response, Mapping):
            messages = response.get("messages")
            if isinstance(messages, list) and messages:
                return cls._message_content(messages[-1])
            for key in ("content", "answer", "output", "text"):
                if response.get(key) is not None:
                    return str(response[key])
        elif response is not None:
            return str(response)

        messages = result.get("messages")
        if isinstance(messages, list) and messages:
            return cls._message_content(messages[-1])
        for key in ("answer", "output", "conclusion", "report", "content"):
            if result.get(key) is not None:
                return str(result[key])
        return ""

    @staticmethod
    def _message_content(message: Any) -> str:
        if isinstance(message, Mapping):
            return str(message.get("content", ""))
        return str(getattr(message, "content", message))
