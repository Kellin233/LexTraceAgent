"""Shared test fixtures for the EvidenceAgent suite.

Semantic grounding verification is mandatory in production, but most existing
loop tests drive the retrieval loop with a fake model that is not a JSON
verifier. This autouse fixture disables the grounding phase for those tests;
dedicated grounding tests re-enable the real phase explicitly.
"""

from __future__ import annotations

import pytest

import EvidenceAgent.agent as agent_mod


def _grounding_disabled(*, draft, **kwargs):
    return draft, {"enabled": False, "stop_reason": "disabled"}


@pytest.fixture(autouse=True)
def _disable_grounding_by_default(monkeypatch):
    monkeypatch.setattr(agent_mod, "run_grounding_phase", _grounding_disabled)
