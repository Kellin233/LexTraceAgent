"""Context normalisation, budgeting and prompt-fragment preparation.

EvidenceContext is the reserved input contract; this module turns it into
purpose-specific prompt fragments (planning vs answer) with deterministic
truncation precedence and budgets, and records structured telemetry about the
transformation so budgets can be tuned.

Design notes:
- Role isolation: conversation turns are normalised to ``user``/``assistant``
  only; tool/system/internal traces are never part of the conversation model.
- Indicator/content separation: user and research context are "indicator
  layer" content that may guide planning and generation; retrieval input and
  document blocks ("content layer") never flow into these fragments.
- Precedence for truncation is research_context > user_context > conversation
  tail, each with an independent budget enforced server-side.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from EvidenceAgent.types import EvidenceContext

TRUNCATION_MARKER = "\n[context truncated: only the most relevant/recent content is kept]"

_ALLOWED_TURN_ROLES = {"user", "assistant"}
_USER_CONTEXT_KEYS = ("instructions", "text", "background", "references")
_RESEARCH_CONTEXT_KEYS = ("gaps", "report", "summary", "conclusion")

DEFAULT_CONTEXT_BUDGETS = {
    "research_context_chars": 2000,
    "user_context_chars": 2000,
    "conversation_max_turns": 6,
    "conversation_turn_chars": 4000,
    "conversation_total_chars": 12000,
}


def _clamp_int(value: Any, default: int, *, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= minimum else default


def normalise_turns(
    items: Any,
    *,
    max_turns: int | None = None,
    turn_chars: int | None = None,
) -> list[dict[str, str]]:
    """Keep only clean user/assistant turns with bounded content.

    Defensive by design: non-list input, unknown roles, missing content and
    empty strings are dropped; content is coerced to a string and truncated per
    turn. The most recent ``max_turns`` turns are preserved.
    """
    if not isinstance(items, (list, tuple)):
        return []
    turns: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in _ALLOWED_TURN_ROLES:
            continue
        content = item.get("content")
        if not isinstance(content, str):
            try:
                content = str(content)
            except Exception:
                continue
        content = content.strip()
        if not content:
            continue
        if turn_chars is not None and turn_chars > 0 and len(content) > turn_chars:
            content = content[:turn_chars].rstrip() + TRUNCATION_MARKER
        turns.append({"role": role, "content": content})
    if max_turns is not None and max_turns > 0 and len(turns) > max_turns:
        turns = turns[-max_turns:]
    return turns


def conversation_text(turns: list[dict[str, str]]) -> str:
    """Render normalised turns as a labelled transcript."""
    return "\n".join(
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
        for turn in turns
    )


def user_context_parts(user_context: Any) -> dict[str, str]:
    """Flatten the structured user_context envelope into non-empty parts."""
    if not isinstance(user_context, Mapping):
        return {}
    parts: dict[str, str] = {}
    for key in _USER_CONTEXT_KEYS:
        value = user_context.get(key)
        if isinstance(value, str) and value.strip():
            parts[key] = value.strip()
    return parts


def research_context_text(research_context: Any) -> str:
    """Serialise the research_context envelope, preferring structured keys."""
    if research_context is None:
        return ""
    if isinstance(research_context, str):
        return research_context.strip()
    if not isinstance(research_context, Mapping):
        return str(research_context).strip()
    sections: list[str] = []
    for key in _RESEARCH_CONTEXT_KEYS:
        value = research_context.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():
            sections.append(f"{key.capitalize()}:\n{value.strip()}")
        elif isinstance(value, (list, tuple)) and value:
            items = [str(item).strip() for item in value if str(item).strip()]
            if items:
                sections.append(f"{key.capitalize()}:\n- " + "\n- ".join(items))
    if sections:
        return "\n\n".join(sections)
    return ""


def truncate_text(text: str, budget: int) -> tuple[str, bool]:
    """Return (maybe-truncated text, truncated flag)."""
    if not text:
        return "", False
    if budget <= 0 or len(text) <= budget:
        return text, False
    return text[:budget].rstrip() + TRUNCATION_MARKER, True


@dataclass(slots=True)
class PreparedContext:
    """Purpose-specific prompt fragments plus transformation telemetry."""

    planning_fragment: str = ""
    answer_fragment: str = ""
    telemetry: dict[str, Any] = field(default_factory=dict)


def prepare_context(
    ctx: EvidenceContext | None,
    *,
    enabled: bool = True,
    budgets: Mapping[str, Any] | None = None,
) -> PreparedContext:
    """Build planning/answer fragments from the context envelope.

    Truncation precedence: research_context and user_context are each cut to
    their own budgets first; the conversation is then retained as the most
    recent N turns, bounded by a total character budget trimmed from the front.
    Values that fail to parse as non-negative integers fall back to the
    defaults. With an empty or disabled context the result is empty and the
    existing behavior is preserved.
    """
    resolved = dict(DEFAULT_CONTEXT_BUDGETS)
    if budgets:
        for key, default in resolved.items():
            resolved[key] = _clamp_int(budgets.get(key), default)
    telemetry: dict[str, Any] = {
        "enabled": bool(enabled),
        "input": {
            "conversation_turns": 0,
            "research_context_chars": 0,
            "user_context_chars": 0,
        },
        "truncated": {
            "research_context": False,
            "user_context": False,
            "conversation": False,
        },
        "fragments": {"planning_chars": 0, "answer_chars": 0},
    }
    if not enabled or ctx is None:
        return PreparedContext(telemetry=telemetry)

    turns = normalise_turns(
        ctx.conversation_turns,
        max_turns=resolved["conversation_max_turns"],
        turn_chars=resolved["conversation_turn_chars"],
    )
    conversation_truncated = False
    total_chars = sum(len(turn["content"]) for turn in turns)
    total_budget = resolved["conversation_total_chars"]
    if total_budget > 0 and total_chars > total_budget:
        kept: list[dict[str, str]] = []
        used = 0
        for turn in reversed(turns):
            turn_len = len(turn["content"])
            if used + turn_len > total_budget:
                remaining = total_budget - used
                if remaining > 0:
                    kept.append(
                        {
                            **turn,
                            "content": turn["content"][:remaining].rstrip()
                            + TRUNCATION_MARKER,
                        }
                    )
                conversation_truncated = True
                break
            kept.append(turn)
            used += turn_len
        turns = list(reversed(kept))
    conv_text = conversation_text(turns)

    raw_research = research_context_text(ctx.research_context)
    rc_text, rc_truncated = truncate_text(
        raw_research, resolved["research_context_chars"]
    )
    parts = user_context_parts(ctx.user_context)
    raw_user = "\n\n".join(f"{key.capitalize()}:\n{value}" for key, value in parts.items())
    uc_text, uc_truncated = truncate_text(raw_user, resolved["user_context_chars"])

    telemetry["input"]["conversation_turns"] = len(turns)
    telemetry["input"]["research_context_chars"] = len(raw_research)
    telemetry["input"]["user_context_chars"] = len(raw_user)
    telemetry["truncated"]["research_context"] = rc_truncated
    telemetry["truncated"]["user_context"] = uc_truncated
    telemetry["truncated"]["conversation"] = conversation_truncated

    planning_sections: list[str] = []
    if rc_text:
        planning_sections.append(f"Research gaps:\n{rc_text}")
    if conv_text:
        planning_sections.append(f"Conversation:\n{conv_text}")
    planning_fragment = "\n\n".join(planning_sections)

    # Generation fragment carries user context and the research summary; the
    # conversation tail stays in the planning fragment to avoid duplication
    # when both are injected into the same model-visible message.
    answer_sections: list[str] = []
    if parts:
        answer_sections.append(
            "User context:\n"
            + "\n".join(f"{key.capitalize()}: {value}" for key, value in parts.items())
        )
    if rc_text:
        answer_sections.append(f"Research summary:\n{rc_text}")
    answer_fragment = "\n\n".join(answer_sections)

    telemetry["fragments"]["planning_chars"] = len(planning_fragment)
    telemetry["fragments"]["answer_chars"] = len(answer_fragment)

    return PreparedContext(
        planning_fragment=planning_fragment,
        answer_fragment=answer_fragment,
        telemetry=telemetry,
    )


__all__ = [
    "TRUNCATION_MARKER",
    "DEFAULT_CONTEXT_BUDGETS",
    "PreparedContext",
    "conversation_text",
    "normalise_turns",
    "prepare_context",
    "research_context_text",
    "truncate_text",
    "user_context_parts",
]