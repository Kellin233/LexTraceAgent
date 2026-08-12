from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from Researcher.types import Document


class BaseRetriever(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def retrieve(self, query: str, **kwargs: Any) -> list[Document]: ...

