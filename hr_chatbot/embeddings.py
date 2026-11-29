"""Embedding models.

* OllamaEmbedder  - Nomic Embed (nomic-embed-text, 768 dimensions) served by a local Ollama.
* HashEmbedder    - deterministic word-hash vectors. Offline demo and tests only: it matches words,
                    not meaning, so it has none of Nomic's semantic power.
"""

from __future__ import annotations

import hashlib
import math

import requests


class EmbeddingError(RuntimeError):
    pass


class OllamaEmbedder:
    # Nomic Embed is trained with task prefixes; leaving them out noticeably hurts quality.
    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(self, url: str = "http://localhost:11434", model: str = "nomic-embed-text",
                 dim: int = 768, batch_size: int = 32, session: requests.Session | None = None):
        self.url, self.model, self.dim, self.batch_size = url.rstrip("/"), model, dim, batch_size
        self.session = session or requests.Session()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.session.post(
                f"{self.url}/api/embed", json={"model": self.model, "input": texts}, timeout=120
            )
        except requests.ConnectionError as exc:
            raise EmbeddingError(
                f"Can't reach Ollama at {self.url}. Start it and run: ollama pull {self.model}"
            ) from exc
        if response.status_code == 404:
            raise EmbeddingError(f"Ollama doesn't have the model '{self.model}'. Run: ollama pull {self.model}")
        if not response.ok:
            raise EmbeddingError(f"Ollama embedding failed ({response.status_code}): {response.text[:200]}")
        vectors = response.json().get("embeddings", [])
        if len(vectors) != len(texts):
            raise EmbeddingError("Ollama returned a different number of embeddings than requested.")
        if vectors and len(vectors[0]) != self.dim:
            raise EmbeddingError(
                f"Model '{self.model}' returned {len(vectors[0])} dimensions but EMBED_DIM is {self.dim}."
            )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.DOC_PREFIX + t for t in texts[start:start + self.batch_size]]
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.QUERY_PREFIX + text])[0]


class HashEmbedder:
    def __init__(self, dim: int = 768):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        from .stores.memory_store import tokenize  # same stopword/stem rules as the in-memory BM25

        vec = [0.0] * self.dim
        for word in tokenize(text):
            digest = hashlib.md5(word.encode()).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
