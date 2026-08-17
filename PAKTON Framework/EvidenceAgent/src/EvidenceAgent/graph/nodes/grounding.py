"""Semantic grounding verification for EvidenceAgent (mandatory, fail-closed).

EvidenceAgent produces draft answers inside its bounded retrieval loop. Citation
materialization later proves that a ``[n]`` marker points at a real, in-scope
document, but it cannot prove that a claim is actually supported by that
document. This module closes that gap: EvidenceAgent self-verifies each draft
against the server-held final context before returning it.

Contract:
- ``run_grounding_phase`` is mandatory and server-enforced; the model cannot
  skip it (a skipped/malformed check is treated as a repair, and budget
  exhaustion raises :class:`GroundingVerificationError`).
- The verifier is a capability EvidenceAgent itself calls; there is **no**
  separate external verifier/backstop.
- Budgets (checks and repairs) are independent of the retrieval ``max_calls``
  and clamped to hard caps; request input cannot raise them.
"""

from __future__ import annotations

import json
from typing import Any

from EvidenceAgent.types import Document

GROUNDING_HARD_CHECK_CAP = 3
GROUNDING_HARD_REPAIR_CAP = 2
GROUNDING_DEFAULT_CHECKS = 2
GROUNDING_DEFAULT_REPAIRS = 1

# Region markers used by the verifier prompt output to keep JSON compact.
_DOC_LIMIT_CHARS = 2000
_MAX_FINDINGS = 20


class GroundingVerificationError(RuntimeError):
    """Raised when a draft cannot be verified as grounded within budget."""


def verify_tool_definition() -> dict[str, Any]:
    """Model-visible tool schema for the self-check capability.

    Only the candidate answer is model-controlled; everything else (query,
    response mode, final context, budgets) is server-bound.
    """
    return {
        "type": "function",
        "function": {
            "name": "verify_grounding",
            "description": (
                "Check whether the candidate answer is fully supported by the supplied "
                "evidence before it is final. Pass only claims directly supported by a "
                "cited document."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_answer": {
                        "type": "string",
                        "description": "The draft answer to verify.",
                        "minLength": 1,
                    }
                },
                "required": ["candidate_answer"],
                "additionalProperties": False,
            },
        },
    }


def render_evidence(documents: list[Document]) -> str:
    """Render the server-held final context with stable chunk identities."""
    blocks: list[str] = []
    for index, document in enumerate(documents, 1):
        metadata = document.metadata or {}
        identity = str(
            metadata.get("chunk_id")
            or metadata.get("document_id")
            or f"untracked-{index}"
        )
        text = str(document.page_content or "")[:_DOC_LIMIT_CHARS]
        title = metadata.get("title") or metadata.get("source") or "document"
        blocks.append(f"[[chunk:{identity}]] ({title}):\n{text}")
    return "\n\n---\n\n".join(blocks)


def parse_grounding_verdict(raw: str, *, known_ids: set[str]) -> dict[str, Any]:
    """Strictly parse and validate a verifier verdict.

    Returns a normalized verdict dict. Any malformed, inconsistent or unknown
    output is treated as ``repair`` (never an implicit ``pass``); ``known_ids``
    are the evidence identities that may appear in findings.
    """
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {
            "verdict": "repair",
            "unsupported_claims": [],
            "citation_errors": [],
            "repair_instructions": (
                "The verifier output could not be parsed. Rewrite the draft so every "
                "material claim is explicitly supported by the supplied evidence."
            ),
            "parse_error": "invalid_json",
        }
    if not isinstance(parsed, dict):
        return {
            "verdict": "repair",
            "unsupported_claims": [],
            "citation_errors": [],
            "repair_instructions": "Verifier must return a JSON object.",
            "parse_error": "not_object",
        }
    verdict = parsed.get("verdict")
    claims = parsed.get("unsupported_claims")
    citation_errors = parsed.get("citation_errors")
    if verdict not in {"pass", "repair"}:
        verdict = "repair"
    if not isinstance(claims, list):
        claims = []
    if not isinstance(citation_errors, list):
        citation_errors = []

    def _ids_ok(ids: Any) -> bool:
        if not isinstance(ids, list):
            return False
        return all(str(item) in known_ids for item in ids)

    claims = [
        {
            "claim": str(item.get("claim") or "")[:500],
            "reason": str(item.get("reason") or "")[:500],
            "evidence_ids": [str(x) for x in (item.get("evidence_ids") or []) if str(x)],
        }
        for item in claims
        if isinstance(item, dict) and str(item.get("claim") or "").strip()
        and _ids_ok(item.get("evidence_ids"))
    ][:_MAX_FINDINGS]
    citation_errors = [
        {
            "evidence_id": str(item.get("evidence_id") or ""),
            "reason": str(item.get("reason") or "")[:500],
        }
        for item in citation_errors
        if isinstance(item, dict) and str(item.get("evidence_id") or "") in known_ids
    ][:_MAX_FINDINGS]

    if verdict == "pass" and (claims or citation_errors):
        # Inconsistent: pass must come with no findings. Treat as repair.
        return {
            "verdict": "repair",
            "unsupported_claims": claims,
            "citation_errors": citation_errors,
            "repair_instructions": str(parsed.get("repair_instructions") or ""),
            "parse_error": "pass_with_findings",
        }

    return {
        "verdict": verdict,
        "unsupported_claims": claims,
        "citation_errors": citation_errors,
        "repair_instructions": str(parsed.get("repair_instructions") or ""),
        "parse_error": None,
    }


def _verifier_prompt(*, query: str, response_mode: str, draft: str, evidence: str) -> list[dict[str, str]]:
    if response_mode == "contractnli_classification":
        system = (
            "You are a ContractNLI grounding verifier. Verify that the supplied "
            "classification label is supported by the contract context, preserving "
            "quantifiers, negation, modality, exceptions and conditions. Return JSON only."
        )
        user = (
            f"Hypothesis/context:\n{query}\n\nContract context:\n{evidence}\n\n"
            f"Draft classification line:\n{draft}\n\n"
            'Return JSON: {"verdict": "pass"|"repair", "unsupported_claims": [] or [{"claim": "...", '
            '"reason": "...", "evidence_ids": [...]}], "repair_instructions": ""}. '
            'verdict "repair" if the label is unsupported; do not invent evidence.'
        )
    else:
        system = (
            "You are a legal grounding verifier. Decide whether every material factual and "
            "legal claim in a draft answer is strictly supported by the supplied evidence, and "
            "whether each citation supports its adjacent claim. Return JSON only."
        )
        user = (
            f"Original question:\n{query}\n\nEvidence:\n{evidence}\n\nDraft answer:\n{draft}\n\n"
            'Return JSON: {"verdict": "pass"|"repair", "unsupported_claims": [] or [{"claim": "...", '
            '"reason": "...", "evidence_ids": [...]}], "citation_errors": [] or [{"evidence_id": "...", '
            '"reason": "..."}], "repair_instructions": ""}. '
            'verdict "pass" only if every material claim is supported and every citation '
            "semantically supports its adjacent claim. Keep evidence_ids inside the supplied evidence."
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _repair_prompt(
    *,
    query: str,
    response_mode: str,
    draft: str,
    evidence: str,
    findings: dict[str, Any],
) -> list[dict[str, str]]:
    findings_json = json.dumps(findings, ensure_ascii=False)
    if response_mode == "contractnli_classification":
        instruction = (
            "Rewrite the classification so it reflects only what the contract context supports, "
            "preserving the required final output format exactly."
        )
    else:
        instruction = (
            "Rewrite the draft so every material claim is strictly supported by the evidence. "
            "Remove unsupported content and keep the stable [[chunk:...]] citation markers. "
            "Return only the revised answer text."
        )
    return [
        {
            "role": "system",
            "content": "You repair a draft so it is fully grounded in the supplied evidence.",
        },
        {
            "role": "user",
            "content": (
                f"Original question:\n{query}\n\nEvidence:\n{evidence}\n\n"
                f"Current draft:\n{draft}\n\nVerifier findings:\n{findings_json}\n\n"
                f"{instruction}"
            ),
        },
    ]


def _verify_once(*, model, query, response_mode, draft, evidence, known_ids) -> dict[str, Any]:
    messages = _verifier_prompt(query=query, response_mode=response_mode, draft=draft, evidence=evidence)
    try:
        raw = str(
            model.complete(
                messages,
                response_format={"type": "json_object"},
            )
            or ""
        ).strip()
    except Exception as exc:
        return parse_grounding_verdict(
            "{}",
            known_ids=known_ids,
        ) | {"parse_error": f"verifier_call_error:{type(exc).__name__}"}
    return parse_grounding_verdict(raw, known_ids=known_ids)


def _repair_once(*, model, query, response_mode, draft, evidence, findings) -> str:
    messages = _repair_prompt(
        query=query, response_mode=response_mode, draft=draft, evidence=evidence, findings=findings
    )
    try:
        return str(model.complete(messages) or "").strip()
    except Exception as exc:
        raise GroundingVerificationError(
            f"grounding repair failed: {type(exc).__name__}: {exc}"
        ) from exc


def _clamp(value: Any, default: int, hard_cap: int, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, hard_cap))


def run_grounding_phase(
    *,
    draft: str,
    query: str,
    response_mode: str,
    documents: list[Document],
    model,
    max_checks: int = GROUNDING_DEFAULT_CHECKS,
    max_repairs: int = GROUNDING_DEFAULT_REPAIRS,
    enabled: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Mandatory verify -> repair loop. Returns (final_answer, telemetry).

    Raises :class:`GroundingVerificationError` when no grounded draft is reached
    within budget, or when the model cannot be used (fail-closed).
    """
    telemetry: dict[str, Any] = {
        "enabled": bool(enabled),
        "check_count": 0,
        "repair_count": 0,
        "stop_reason": None,
        "trace": [],
    }
    if not enabled or not draft:
        telemetry["stop_reason"] = "skipped" if not draft else "disabled"
        return draft, telemetry

    checks = _clamp(max_checks, GROUNDING_DEFAULT_CHECKS, GROUNDING_HARD_CHECK_CAP, minimum=1)
    repairs = _clamp(max_repairs, GROUNDING_DEFAULT_REPAIRS, GROUNDING_HARD_REPAIR_CAP, minimum=0)
    evidence = render_evidence(documents)
    known_ids = {
        str(
            (doc.metadata or {}).get("chunk_id")
            or (doc.metadata or {}).get("document_id")
            or f"untracked-{index}"
        )
        for index, doc in enumerate(documents, 1)
    }
    current = draft

    for _ in range(checks):
        verdict = _verify_once(
            model=model,
            query=query,
            response_mode=response_mode,
            draft=current,
            evidence=evidence,
            known_ids=known_ids,
        )
        telemetry["check_count"] += 1
        telemetry["trace"].append(
            {
                "check": telemetry["check_count"],
                "verdict": verdict["verdict"],
                "claims": len(verdict.get("unsupported_claims") or []),
                "citation_errors": len(verdict.get("citation_errors") or []),
                "parse_error": verdict.get("parse_error"),
            }
        )
        if verdict["verdict"] == "pass":
            telemetry["stop_reason"] = "pass"
            telemetry["verified"] = True
            return current, telemetry

        if telemetry["repair_count"] >= repairs:
            telemetry["stop_reason"] = "budget"
            telemetry["verified"] = False
            raise GroundingVerificationError(
                "grounding verification did not pass within budget "
                f"({checks} checks, {repairs} repairs)"
            )
        current = _repair_once(
            model=model,
            query=query,
            response_mode=response_mode,
            draft=current,
            evidence=evidence,
            findings={
                "unsupported_claims": verdict.get("unsupported_claims") or [],
                "citation_errors": verdict.get("citation_errors") or [],
                "repair_instructions": verdict.get("repair_instructions") or "",
            },
        )
        telemetry["repair_count"] += 1

    telemetry["stop_reason"] = "budget"
    telemetry["verified"] = False
    raise GroundingVerificationError(
        f"grounding verification did not pass within budget ({checks} checks)"
    )


__all__ = [
    "GROUNDING_HARD_CHECK_CAP",
    "GROUNDING_HARD_REPAIR_CAP",
    "GROUNDING_DEFAULT_CHECKS",
    "GROUNDING_DEFAULT_REPAIRS",
    "GroundingVerificationError",
    "parse_grounding_verdict",
    "render_evidence",
    "run_grounding_phase",
    "verify_tool_definition",
]
