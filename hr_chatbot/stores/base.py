from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..chunking import Child, Parent


@dataclass
class ChildHit:
    id: str
    parent_id: str
    source: str
    section: str
    text: str
    score: float


@dataclass
class ParentDoc:
    id: str
    source: str
    section: str
    text: str
    score: float = 0.0


class Store(ABC):
    """Two indexes: children (searched, with embeddings) and parents (fetched by id)."""

    @abstractmethod
    def create_indices(self, dim: int, recreate: bool = False) -> None: ...

    @abstractmethod
    def index_parents(self, parents: list[Parent]) -> None: ...

    @abstractmethod
    def index_children(self, children: list[Child], vectors: list[list[float]]) -> None: ...

    @abstractmethod
    def bm25_search(self, query: str, k: int) -> list[ChildHit]: ...

    @abstractmethod
    def vector_search(self, vector: list[float], k: int) -> list[ChildHit]: ...

    @abstractmethod
    def get_parents(self, ids: list[str]) -> dict[str, ParentDoc]: ...

    @abstractmethod
    def counts(self) -> dict[str, int]: ...
