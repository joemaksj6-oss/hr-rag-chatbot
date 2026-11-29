"""Hybrid retrieval: BM25 + vector search on child chunks -> RRF -> expand to parent chunks."""

from __future__ import annotations

from dataclasses import dataclass, field

from .fusion import reciprocal_rank_fusion
from .stores import ChildHit, ParentDoc, Store


@dataclass
class Retrieval:
    question: str
    parents: list[ParentDoc] = field(default_factory=list)   # what the LLM will read
    fused_children: list[tuple[ChildHit, float]] = field(default_factory=list)
    bm25: list[ChildHit] = field(default_factory=list)
    vector: list[ChildHit] = field(default_factory=list)


class HybridParentRetriever:
    def __init__(self, store: Store, embedder, bm25_k: int = 20, vector_k: int = 20, rrf_k: int = 60,
                 top_children: int = 6, max_parents: int = 3):
        self.store, self.embedder = store, embedder
        self.bm25_k, self.vector_k, self.rrf_k = bm25_k, vector_k, rrf_k
        self.top_children, self.max_parents = top_children, max_parents

    def retrieve(self, question: str) -> Retrieval:
        question = question.strip()
        if not question:
            return Retrieval(question)

        bm25 = self.store.bm25_search(question, self.bm25_k)
        vector = self.store.vector_search(self.embedder.embed_query(question), self.vector_k)

        by_id = {h.id: h for h in bm25}
        by_id.update({h.id: h for h in vector})
        fused = reciprocal_rank_fusion([[h.id for h in bm25], [h.id for h in vector]], self.rrf_k)
        fused_children = [(by_id[i], score) for i, score in fused[: self.top_children]]

        # Parent retriever: best-ranked child decides the order; each parent appears once.
        parent_ids: list[str] = []
        parent_score: dict[str, float] = {}
        for child, score in fused_children:
            if child.parent_id not in parent_score:
                parent_score[child.parent_id] = score
                parent_ids.append(child.parent_id)
        parent_ids = parent_ids[: self.max_parents]
        fetched = self.store.get_parents(parent_ids)
        parents = []
        for pid in parent_ids:
            if pid in fetched:
                doc = fetched[pid]
                doc.score = parent_score[pid]
                parents.append(doc)
        return Retrieval(question, parents, fused_children, bm25, vector)
