"""Reserved structured context contract for EvidenceAgent calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(slots=True)
class EvidenceContext:
    """Context envelope accepted by EvidenceAgent.

    Consumed by EvidenceAgent.context.prepare_context into purpose-specific
    prompt fragments. ``conversation_turns`` is normalised to user/assistant
    turns only at consumption time; ``user_context`` may carry structured keys
    (instructions / text / background / references) and the legacy ``{"text":
    ...}`` shape remains supported. ``scope_document_ids`` is informational
    here; the authoritative retrieval scope is always the frozen job scope.
    """

    query: str = ""
    conversation_turns: list[dict[str, Any]] = field(default_factory=list)
    user_context: dict[str, Any] = field(default_factory=dict)
    research_context: dict[str, Any] = field(default_factory=dict)
    scope_document_ids: list[str] = field(default_factory=list)

    @classmethod
    def coerce(cls, value: "EvidenceContext | Mapping[str, Any] | None") -> "EvidenceContext":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("context must be an EvidenceContext, mapping, or None")
        return cls(
            query=str(value.get("query") or ""),
            conversation_turns=list(value.get("conversation_turns") or []),
            user_context=dict(value.get("user_context") or {}),
            research_context=dict(value.get("research_context") or {}),
            scope_document_ids=[str(item) for item in value.get("scope_document_ids") or []],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "conversation_turns": list(self.conversation_turns),
            "user_context": dict(self.user_context),
            "research_context": dict(self.research_context),
            "scope_document_ids": list(self.scope_document_ids),
        }
