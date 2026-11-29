import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hr_chatbot.chunking import chunk_documents  # noqa: E402
from hr_chatbot.config import Config  # noqa: E402
from hr_chatbot.embeddings import HashEmbedder  # noqa: E402
from hr_chatbot.loader import load_documents  # noqa: E402
from hr_chatbot.retriever import HybridParentRetriever  # noqa: E402
from hr_chatbot.stores import MemoryStore  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


class FakeResponse:
    def __init__(self, status=200, payload=None, lines=None, text=""):
        self.status_code = status
        self.ok = status < 400
        self._payload = payload if payload is not None else {}
        self._lines = lines or []
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)


class FakeSession:
    """Records every request and replies from a queue (or a default)."""

    def __init__(self, responses=None, default=None):
        self.calls = []
        self.responses = list(responses or [])
        self.default = default or FakeResponse()
        self.auth = None

    def _next(self):
        return self.responses.pop(0) if self.responses else self.default

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self._next()

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)


@pytest.fixture(scope="session")
def cfg():
    return Config()


@pytest.fixture(scope="session")
def chunks():
    return chunk_documents(load_documents(DATA))


@pytest.fixture(scope="session")
def indexed(cfg, chunks):
    """Sample policy indexed into the in-memory store with the offline hash embedder."""
    parents, children = chunks
    embedder = HashEmbedder(cfg.embed_dim)
    store = MemoryStore()
    store.create_indices(cfg.embed_dim)
    store.index_parents(parents)
    store.index_children(children, embedder.embed_documents([c.embed_text for c in children]))
    return store, embedder


@pytest.fixture(scope="session")
def retriever(indexed):
    store, embedder = indexed
    return HybridParentRetriever(store, embedder)
