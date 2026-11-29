"""Streamlit chat UI for the HR policy assistant.   Run:  streamlit run app.py"""

import tempfile
from pathlib import Path

import streamlit as st

from hr_chatbot.config import Config
from hr_chatbot.embeddings import EmbeddingError
from hr_chatbot.factory import make_chatbot, make_embedder, make_llm, make_store
from hr_chatbot.ingest import ingest
from hr_chatbot.llm import GroqClient, LLMError
from hr_chatbot.loader import SUPPORTED
from hr_chatbot.stores.opensearch_store import OpenSearchError

st.set_page_config(page_title="HR Policy Assistant", page_icon="📄", layout="wide")

EXAMPLES = [
    "How many sick leave days do I get?",
    "What is the notice period if I resign?",
    "Can I work from another country?",
    "What is the hotel limit for business travel?",
    "How long is maternity leave?",
]


@st.cache_resource
def get_backend(backend: str, embedder: str):
    """Store and embedder live for the whole Streamlit session (the memory store needs this)."""
    cfg = Config.from_env()
    cfg.backend, cfg.embedder = backend, embedder
    return make_store(cfg), make_embedder(cfg)


cfg = Config.from_env()
store, embedder = get_backend(cfg.backend, cfg.embedder)

# ---- sidebar --------------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.caption(f"Vector store: **{cfg.backend}**  \nEmbeddings: **{cfg.embedder}** ({cfg.embed_model}, {cfg.embed_dim}d)")

    if cfg.llm_provider == "groq":
        models = st.session_state.get("groq_models")
        if st.button("List my Groq models"):
            try:
                st.session_state["groq_models"] = models = GroqClient(cfg.groq_api_key).list_models()
            except Exception as exc:  # network or key problems; show, don't crash
                st.error(f"Couldn't list models: {exc}")
        if models:
            default = models.index(cfg.groq_model) if cfg.groq_model in models else 0
            cfg.groq_model = st.selectbox("Groq model", models, index=default)
        else:
            cfg.groq_model = st.text_input("Groq model", cfg.groq_model)
        if not cfg.groq_api_key:
            st.warning("GROQ_API_KEY is not set. You'll see retrieved policy text instead of written answers.")
    else:
        st.caption(f"LLM: **Ollama** ({cfg.ollama_llm_model})")

    st.divider()
    st.subheader("Documents")
    try:
        if cfg.backend == "memory" and store.counts()["children"] == 0 and Path(cfg.docs_path).exists():
            with st.spinner("Indexing the sample policy in memory..."):
                ingest(cfg.docs_path, store, embedder, cfg)
        counts = store.counts()
        st.metric("Parent chunks", counts["parents"])
        st.metric("Child chunks", counts["children"])
        if counts["children"] == 0:
            st.info("Index is empty. Run `python ingest.py` or upload documents below.")
    except (OpenSearchError, EmbeddingError, FileNotFoundError, ValueError) as exc:
        st.error(str(exc))

    uploads = st.file_uploader("Add HR documents", type=[s.lstrip(".") for s in sorted(SUPPORTED)],
                               accept_multiple_files=True)
    if uploads and st.button("Add to index"):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for f in uploads:
                    (Path(tmp) / Path(f.name).name).write_bytes(f.getvalue())
                with st.spinner("Chunking, embedding and indexing..."):
                    report = ingest(tmp, store, embedder, cfg)
            st.success(f"Added {report.documents} file(s): {report.parents} parents, {report.children} children.")
            st.rerun()
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    if st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()

bot = make_chatbot(cfg, store, embedder, make_llm(cfg))

# ---- chat -----------------------------------------------------------------------------------
st.title("HR Policy Assistant")
st.caption("Answers come only from your HR policy documents, with the source sections shown.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []


def show_sources(info: dict) -> None:
    if info.get("sources"):
        with st.expander(f"Sources ({len(info['sources'])})"):
            for s in info["sources"]:
                st.markdown(f"**[{s['n']}] {s['source']} > {s['section']}**")
                st.write(s["text"])
    if info.get("debug"):
        with st.expander("How these were found (BM25 + vector + RRF)"):
            d = info["debug"]
            c1, c2, c3 = st.columns(3)
            c1.markdown("**BM25 (keywords)**")
            c1.write(d["bm25"] or ["no match"])
            c2.markdown("**Vector (meaning)**")
            c2.write(d["vector"] or ["no match"])
            c3.markdown("**After RRF fusion**")
            c3.write(d["fused"] or ["no match"])


for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("info", {}))

if not st.session_state["messages"]:
    st.write("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, use_container_width=True):
            st.session_state["pending"] = example
            st.rerun()

prompt = st.chat_input("Ask about leave, notice period, travel, benefits...") or st.session_state.pop("pending", None)

if prompt:
    history = list(st.session_state["messages"])
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the policy..."):
                retrieval = bot.retrieve(prompt)
            answer = st.write_stream(bot.stream_answer(prompt, retrieval, history))
            info = {
                "sources": [{"n": i, "source": p.source, "section": p.section, "text": p.text}
                            for i, p in enumerate(retrieval.parents, 1)],
                "debug": {
                    "bm25": [f"{h.section}" for h in retrieval.bm25[:5]],
                    "vector": [f"{h.section}" for h in retrieval.vector[:5]],
                    "fused": [f"{h.section}  ({score:.4f})" for h, score in retrieval.fused_children[:5]],
                },
            }
            show_sources(info)
            st.session_state["messages"].append({"role": "assistant", "content": answer, "info": info})
        except (OpenSearchError, EmbeddingError, LLMError) as exc:
            st.error(str(exc))
