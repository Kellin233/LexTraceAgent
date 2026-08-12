"""Read the canonical source used by direct/full-document research."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def read_direct_source(stored_document: Any) -> tuple[str, str]:
    """Return the persisted source text and its hash for one document."""
    artifact = (
        Path(stored_document.parsed_artifact_key)
        if stored_document.parsed_artifact_key
        else None
    )
    parsed = json.loads(artifact.read_text(encoding="utf-8")) if artifact and artifact.exists() else {}
    source = str(parsed.get("source_text") or parsed.get("complete_source_text") or "")
    if not source and stored_document.extension == "txt":
        source = Path(stored_document.storage_key).read_text(encoding="utf-8")
    if not source:
        raise ValueError(f"No parsed source text for document {stored_document.document_id}")
    return source, hashlib.sha256(source.encode("utf-8")).hexdigest()


__all__ = ["read_direct_source"]
