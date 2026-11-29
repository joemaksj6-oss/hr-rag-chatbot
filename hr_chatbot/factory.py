"""Build the store, embedder, LLM and chatbot from a Config."""

from __future__ import annotations

from .config import Config
from .embeddings import HashEmbedder, OllamaEmbedder
from .llm import GroqClient, OllamaClient
from .pipeline import HRChatbot
from .retriever import HybridParentRetriever
from .stores import MemoryStore, OpenSearchStore, Store


def make_store(cfg: Config) -> Store:
    if cfg.backend == "memory":
        return MemoryStore()
    if cfg.backend == "opensearch":
        return OpenSearchStore(cfg.opensearch_url, cfg.index_prefix, cfg.opensearch_user, cfg.opensearch_password)
    raise ValueError(f"BACKEND must be 'opensearch' or 'memory', got '{cfg.backend}'")


def make_embedder(cfg: Config):
    if cfg.embedder == "hash":
        return HashEmbedder(cfg.embed_dim)
    if cfg.embedder == "ollama":
        return OllamaEmbedder(cfg.ollama_url, cfg.embed_model, cfg.embed_dim)
    raise ValueError(f"EMBEDDER must be 'ollama' or 'hash', got '{cfg.embedder}'")


def make_llm(cfg: Config):
    if cfg.llm_provider == "ollama":
        return OllamaClient(cfg.ollama_llm_model, cfg.ollama_url)
    if cfg.llm_provider == "groq":
        return GroqClient(cfg.groq_api_key, cfg.groq_model)
    raise ValueError(f"LLM_PROVIDER must be 'groq' or 'ollama', got '{cfg.llm_provider}'")


def make_chatbot(cfg: Config, store: Store, embedder, llm) -> HRChatbot:
    retriever = HybridParentRetriever(
        store, embedder, cfg.bm25_k, cfg.vector_k, cfg.rrf_k, cfg.top_children, cfg.max_parents
    )
    return HRChatbot(retriever, llm)
