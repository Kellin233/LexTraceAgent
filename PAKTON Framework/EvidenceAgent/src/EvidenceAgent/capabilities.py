"""Small framework-neutral capability registry used as the future skill seam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    description: str
    invoke: Callable[..., Any]


class CapabilityRegistry:
    def __init__(self, capabilities: Iterable[Capability] = ()):
        self._items: dict[str, Capability] = {}
        for capability in capabilities:
            self.register(capability)

    def register(self, capability: Capability) -> None:
        if not capability.name or capability.name in self._items:
            raise ValueError(f"duplicate or empty capability name: {capability.name!r}")
        self._items[capability.name] = capability

    def get(self, name: str) -> Capability:
        try:
            return self._items[name]
        except KeyError as exc:
            raise ValueError(f"unknown capability: {name}") from exc

    def names(self) -> list[str]:
        return list(self._items)

    def values(self) -> list[Capability]:
        return list(self._items.values())


__all__ = ["Capability", "CapabilityRegistry"]
