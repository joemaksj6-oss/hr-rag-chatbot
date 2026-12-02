"""In-memory store: BM25 + cosine search with the same interface as OpenSearch.

For the no-Docker demo and for tests. Not meant for large corpora.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from ..chunking import Child, Parent
from .base import ChildHit, ParentDoc, Store

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "be", "do", "does",
    "i", "me", "my", "we", "you", "your", "it", "this", "that", "can", "how", "what", "when", "where",
    "which", "who", "many", "much", "any", "if", "with", "at", "by", "from", "as", "about", "there", "have",
}


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class MemoryStore(Store):
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._reset()

    def _reset(self) -> None:
        self.parents: dict[str, ParentDoc] = {}
        self.children: list[Child] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)
        self._tf: list[Counter] = []
        self._len: list[int] = []
        self._idf: dict[str, float] = {}

    def create_indices(self, dim: int, recreate: bool = False) -> None:
        if recreate:
            self._reset()

    def index_parents(self, parents: list[Parent]) -> None:
        for p in parents:
            self.parents[p.id] = ParentDoc(p.id, p.source, p.section, p.text)

    def index_children(self, children: list[Child], vectors: list[list[float]]) -> None:
        # Re-uploading a document must replace its old chunks, not add copies.
        new_ids = {c.id for c in children}
        keep = [i for i, c in enumerate(self.children) if c.id not in new_ids]
        if len(keep) != len(self.children):
            self.children = [self.children[i] for i in keep]
            self.matrix = self.matrix[keep] if keep else np.zeros((0, 0), dtype=np.float32)
            self._tf = [self._tf[i] for i in keep]
            self._len = [self._len[i] for i in keep]
        self.children.extend(children)
        new = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(new, axis=1, keepdims=True)
        new = new / np.where(norms == 0, 1, norms)
        self.matrix = new if self.matrix.size == 0 else np.vstack([self.matrix, new])
        # Section path is indexed with extra weight, like the OpenSearch section^2 field.
        for c in children:
            tokens = tokenize(c.section) * 2 + tokenize(c.text)
            self._tf.append(Counter(tokens))
            self._len.append(len(tokens))
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self._tf)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def _hit(self, i: int, score: float) -> ChildHit:
        c = self.children[i]
        return ChildHit(c.id, c.parent_id, c.source, c.section, c.text, float(score))

    def bm25_search(self, query: str, k: int) -> list[ChildHit]:
        terms = set(tokenize(query))
        if not terms or not self._tf:
            return []
        avg = sum(self._len) / len(self._len)
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    denom = freq + self.k1 * (1 - self.b + self.b * self._len[i] / avg)
                    score += self._idf[term] * freq * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [self._hit(i, s) for s, i in scored[:k]]

    def vector_search(self, vector: list[float], k: int) -> list[ChildHit]:
        if self.matrix.size == 0:
            return []
        q = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(q)
        if norm == 0:
            return []
        sims = self.matrix @ (q / norm)
        order = np.argsort(-sims)[:k]
        return [self._hit(int(i), sims[i]) for i in order if sims[i] > 0]

    def get_parents(self, ids: list[str]) -> dict[str, ParentDoc]:
        return {i: self.parents[i] for i in ids if i in self.parents}

    def counts(self) -> dict[str, int]:
        return {"parents": len(self.parents), "children": len(self.children)}
