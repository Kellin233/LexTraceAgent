"""Small document value object used by the PAKTON runtime."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """Text plus source metadata; deliberately not tied to an agent framework."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)

