from __future__ import annotations

import asyncio
import sys
import threading
import time
from types import SimpleNamespace

from Orchestrator.agent import Orchestrator


def test_process_query_keeps_evidence_agent_fallback_and_session_scope(monkeypatch):
    calls = {}

    class FakeEvidenceAgent:
        def __init__(self, config):
            calls["init_config"] = config

        def search(self, query, config, session_id):
            calls.update(query=query, config=config, session_id=session_id)
            return {"response": "single pass"}

    monkeypatch.setitem(sys.modules, "EvidenceAgent", SimpleNamespace(EvidenceAgent=FakeEvidenceAgent))

    result = asyncio.run(
        Orchestrator().process_query(
            "question",
            thread_id="thread-1",
            config={"session_id": "session-1"},
        )
    )

    assert result["thread_id"] == "thread-1"
    assert result["response"]["messages"] == [{"role": "assistant", "content": "single pass"}]
    assert result["loop_used"] is False
    assert calls["session_id"] == "session-1"
    assert calls["session_id"] != result["thread_id"]


def test_process_query_uses_injected_loop_callback(monkeypatch):
    calls = {}

    async def loop_callback(query, thread_id, session_id, config):
        calls.update(query=query, thread_id=thread_id, session_id=session_id, config=config)
        return {"answer": "loop result", "step": "complete"}

    def evidence_agent_must_not_run(*args, **kwargs):
        raise AssertionError("single-pass EvidenceAgent should not run when loop is injected")

    monkeypatch.setitem(sys.modules, "EvidenceAgent", SimpleNamespace(EvidenceAgent=evidence_agent_must_not_run))

    result = asyncio.run(
        Orchestrator(loop_callback=loop_callback).process_query(
            "question",
            thread_id="thread-2",
            config={"loop_enabled": True, "session_id": "session-2"},
        )
    )

    assert result["thread_id"] == "thread-2"
    assert result["response"]["messages"] == [{"role": "assistant", "content": "loop result"}]
    assert result["loop_enabled"] is True
    assert result["loop_used"] is True
    assert calls == {
        "query": "question",
        "thread_id": "thread-2",
        "session_id": "session-2",
        "config": {"loop_enabled": True, "session_id": "session-2"},
    }


def test_streaming_loop_callback_preserves_thread_and_yields_steps():
    async def loop_callback(query, thread_id, session_id, config):
        assert thread_id == "thread-3"
        assert session_id == "session-3"

        async def steps():
            yield {"messages": [{"role": "assistant", "content": "first"}]}
            yield {"messages": [{"role": "assistant", "content": "last"}]}

        return steps()

    async def collect_chunks():
        return [
            chunk
            async for chunk in Orchestrator(loop_callback=loop_callback).process_query_stream(
                "question",
                thread_id="thread-3",
                config={"workflow": "research_agent", "session_id": "session-3"},
            )
        ]

    chunks = asyncio.run(collect_chunks())

    assert [chunk["thread_id"] for chunk in chunks] == ["thread-3", "thread-3"]
    assert [chunk["chunk"]["messages"][-1]["content"] for chunk in chunks] == ["first", "last"]


def test_sync_loop_runs_off_event_loop_and_awaits_returned_awaitable():
    calls = {}
    event_loop_thread = threading.get_ident()

    async def finish():
        calls["await_thread"] = threading.get_ident()
        return {"response": "loop result"}

    def loop_callback(query, thread_id, session_id, config):
        calls["invoke_thread"] = threading.get_ident()
        time.sleep(0.05)
        return finish()

    async def run_query():
        query_task = asyncio.create_task(
            Orchestrator(loop_callback=loop_callback).process_query(
                "question",
                thread_id="thread-threaded",
                config={"loop_enabled": True},
            )
        )
        await asyncio.sleep(0.01)
        event_loop_progressed = not query_task.done()
        result = await query_task
        return event_loop_progressed, result

    event_loop_progressed, result = asyncio.run(run_query())

    assert event_loop_progressed is True
    assert result["response"]["messages"] == [{"role": "assistant", "content": "loop result"}]
    assert calls["invoke_thread"] != event_loop_thread
    assert calls["await_thread"] == event_loop_thread


def test_sync_evidence_agent_fallback_runs_off_event_loop(monkeypatch):
    calls = {}
    event_loop_thread = threading.get_ident()

    class FakeEvidenceAgent:
        def __init__(self, config):
            pass

        def search(self, query, config, session_id):
            calls["search_thread"] = threading.get_ident()
            time.sleep(0.05)
            return {"response": "fallback result"}

    monkeypatch.setitem(sys.modules, "EvidenceAgent", SimpleNamespace(EvidenceAgent=FakeEvidenceAgent))

    async def run_query():
        query_task = asyncio.create_task(
            Orchestrator().process_query(
                "question",
                thread_id="thread-fallback",
                config={"session_id": "session-fallback"},
            )
        )
        await asyncio.sleep(0.01)
        event_loop_progressed = not query_task.done()
        result = await query_task
        return event_loop_progressed, result

    event_loop_progressed, result = asyncio.run(run_query())

    assert event_loop_progressed is True
    assert result["response"]["messages"] == [
        {"role": "assistant", "content": "fallback result"}
    ]
    assert calls["search_thread"] != event_loop_thread


def test_stream_items_preserve_status_error_and_result_metadata():
    async def loop_callback(query, thread_id, session_id, config):
        async def steps():
            yield {
                "response": {"messages": [{"role": "assistant", "content": "ok"}]},
                "status": "success",
            }
            yield {
                "response": {"messages": [{"role": "assistant", "content": "failed"}]},
                "status": "error",
                "error": "step failed",
            }

        return steps()

    async def collect_chunks():
        return [
            item
            async for item in Orchestrator(loop_callback=loop_callback).process_query_stream(
                "question",
                thread_id="thread-errors",
                config={"loop_enabled": True},
            )
        ]

    chunks = asyncio.run(collect_chunks())

    assert [item["thread_id"] for item in chunks] == ["thread-errors", "thread-errors"]
    assert [item["status"] for item in chunks] == ["success", "error"]
    assert chunks[0]["error"] is None
    assert chunks[1]["error"] == "step failed"
    assert chunks[1]["result"]["status"] == "error"
    assert chunks[1]["chunk"]["messages"][-1]["content"] == "failed"


def test_pre_enveloped_stream_item_preserves_chunk_and_thread_id():
    item = Orchestrator._build_stream_item(
        thread_id="fallback-thread",
        result={
            "thread_id": "stream-thread",
            "chunk": "partial answer",
            "status": "error",
            "error": "stream failed",
            "result": {"status": "error", "error": "stream failed"},
        },
        loop_requested=True,
        loop_used=True,
        fallback_reason=None,
    )

    assert item == {
        "thread_id": "stream-thread",
        "chunk": "partial answer",
        "status": "error",
        "error": "stream failed",
        "result": {"status": "error", "error": "stream failed"},
    }
