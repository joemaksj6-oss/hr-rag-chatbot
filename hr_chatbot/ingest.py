"""Ingestion: load -> extract -> parent/child chunk -> embed children -> index both."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .chunking import chunk_documents
from .config import Config
from .loader import load_documents
from .stores import Store


@dataclass
class IngestReport:
    documents: int
    parents: int
    children: int


def ingest(path: str, store: Store, embedder, cfg: Config, recreate: bool = False,
           progress: Callable[[str], None] | None = None) -> IngestReport:
    say = progress or (lambda _msg: None)
    say(f"Loading documents from {path}")
    documents = load_documents(path)
    say(f"Loaded {len(documents)} document(s); chunking")
    parents, children = chunk_documents(
        documents, parent_max_words=cfg.parent_max_words,
        child_words=cfg.child_words, child_overlap=cfg.child_overlap,
    )
    if not children:
        raise ValueError("No text found in the documents (scanned PDFs need OCR first).")
    say(f"{len(parents)} parent chunks, {len(children)} child chunks; embedding children")
    vectors = embedder.embed_documents([c.embed_text for c in children])
    store.create_indices(cfg.embed_dim, recreate=recreate)
    say("Indexing parents and children")
    store.index_parents(parents)
    store.index_children(children, vectors)
    return IngestReport(len(documents), len(parents), len(children))
