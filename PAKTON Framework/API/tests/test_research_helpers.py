"""Pure helper coverage for the ResearchJob-backed ResearchAgent task."""

import pytest

try:
    from API.tasks import _dedupe_documents, _research_agent_tool_status
    from EvidenceAgent.types import Document
except (ImportError, ModuleNotFoundError, OSError) as exc:
    pytest.skip(f"API task dependencies unavailable: {exc}", allow_module_level=True)


def test_research_agent_tool_status_aggregates_turns_and_counts():
    status = _research_agent_tool_status(
        [
            {
                "tool_calling_enabled": True,
                "tool_calling_used": True,
            },
            {
                "tool_calling_enabled": True,
                "tool_calling_used": False,
                "tool_calling_fallback_reason": "planner unavailable",
            },
            {"tool_calling_enabled": False},
        ]
    )

    assert status["enabled"] is True
    assert status["used"] is True
    assert status["fallback"] is True
    assert status["enabled_count"] == 2
    assert status["used_count"] == 1
    assert status["fallback_count"] == 1
    assert status["fallback_reason"] == "planner unavailable"
    assert [item["turn"] for item in status["per_turn"]] == [1, 2, 3]


def test_research_agent_evidence_dedupe_keeps_first_order():
    first = Document("first", {"chunk_id": "chunk-1", "document_id": "doc-1"})
    duplicate = Document("changed text", {"chunk_id": "chunk-1", "document_id": "doc-1"})
    second = {"page_content": "second", "metadata": {"document_id": "doc-2"}}

    documents = _dedupe_documents([first, duplicate, second], Document)

    assert [document.page_content for document in documents] == ["first", "second"]
