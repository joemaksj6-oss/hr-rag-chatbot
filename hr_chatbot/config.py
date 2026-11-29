"""All settings come from environment variables (or a .env file in the project root)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    """Tiny .env reader so no extra package is needed. Real environment variables win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Config:
    # Backends
    backend: str = "opensearch"          # "opensearch" or "memory" (offline demo, no Docker)
    embedder: str = "ollama"             # "ollama" (Nomic) or "hash" (offline demo only)
    llm_provider: str = "groq"           # "groq" or "ollama"

    # OpenSearch
    opensearch_url: str = "http://localhost:9200"
    opensearch_user: str = ""
    opensearch_password: str = ""
    index_prefix: str = "hr_policy"

    # Embeddings (Nomic Embed via Ollama, 768 dimensions)
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768

    # LLM
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    ollama_llm_model: str = "llama3.2"

    # Chunking
    parent_max_words: int = 400
    child_words: int = 50
    child_overlap: int = 12

    # Retrieval
    bm25_k: int = 20
    vector_k: int = 20
    rrf_k: int = 60
    top_children: int = 6
    max_parents: int = 3

    docs_path: str = "data"

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        e = os.environ.get
        return cls(
            backend=e("BACKEND", cls.backend).lower(),
            embedder=e("EMBEDDER", cls.embedder).lower(),
            llm_provider=e("LLM_PROVIDER", cls.llm_provider).lower(),
            opensearch_url=e("OPENSEARCH_URL", cls.opensearch_url),
            opensearch_user=e("OPENSEARCH_USER", ""),
            opensearch_password=e("OPENSEARCH_PASSWORD", ""),
            index_prefix=e("INDEX_PREFIX", cls.index_prefix),
            ollama_url=e("OLLAMA_URL", cls.ollama_url),
            embed_model=e("EMBED_MODEL", cls.embed_model),
            embed_dim=int(e("EMBED_DIM", cls.embed_dim)),
            groq_api_key=e("GROQ_API_KEY", ""),
            groq_model=e("GROQ_MODEL", cls.groq_model),
            ollama_llm_model=e("OLLAMA_LLM_MODEL", cls.ollama_llm_model),
            parent_max_words=int(e("PARENT_MAX_WORDS", cls.parent_max_words)),
            child_words=int(e("CHILD_WORDS", cls.child_words)),
            child_overlap=int(e("CHILD_OVERLAP", cls.child_overlap)),
            bm25_k=int(e("BM25_K", cls.bm25_k)),
            vector_k=int(e("VECTOR_K", cls.vector_k)),
            rrf_k=int(e("RRF_K", cls.rrf_k)),
            top_children=int(e("TOP_CHILDREN", cls.top_children)),
            max_parents=int(e("MAX_PARENTS", cls.max_parents)),
            docs_path=e("DOCS_PATH", cls.docs_path),
        )
