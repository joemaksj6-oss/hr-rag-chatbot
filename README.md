# HR Policy Chatbot (hybrid RAG)

Employees ask HR policy questions in plain language and get a short, cited answer. Built to this architecture:

```
HR DOCUMENTS (DOCX / PDF)
        |  loader.py            python-docx / pypdf, headings kept
        v
TEXT EXTRACTION
        |  chunking.py          parent = whole policy section, child = small sentence window
        +-----------------------+
        v                       v
  PARENT CHUNKS           CHILD CHUNKS
        |                       |  embeddings.py   Nomic Embed (nomic-embed-text, 768d) via Ollama
        v                       v
 OPENSEARCH PARENT INDEX   OPENSEARCH CHILD INDEX  (text + knn_vector, HNSW, cosine)
        |                       |
        |        EMPLOYEE QUESTION
        |           +-----------+-----------+
        |           v                       v
        |      BM25 SEARCH            VECTOR SEARCH      (child index)
        |           +-----------+-----------+
        |                       v
        |            RECIPROCAL RANK FUSION (RRF)        fusion.py
        |                       v
        +------------ PARENT RETRIEVER ------------------ retriever.py
                                |
                          PARENT TEXT
                                v
                  LLAMA (Groq API or local Ollama)       llm.py
                                v
                           STREAMLIT                      app.py
```

Why parent-child: small child chunks match a question precisely, but the LLM should read the whole section (rules, exceptions, amounts). So you search children and answer from their parents.

## Setup

You need Python 3.10+, Docker, and Ollama.

```bash
# 1. Install Python packages
pip install -r requirements.txt

# 2. Start OpenSearch (single node, port 9200)
docker compose up -d

# 3. Get the Nomic embedding model (Ollama must be running)
ollama pull nomic-embed-text

# 4. Configure
cp .env.example .env          # Windows: copy .env.example .env
#   then edit .env and set GROQ_API_KEY=...  (free key at console.groq.com)

# 5. Index the documents in ./data (a sample DOCX is included)
python ingest.py --recreate

# 6. Start the chatbot
streamlit run app.py
```

Open http://localhost:8501. Replace the sample with your own `.docx` / `.pdf` files in `data/` and run `python ingest.py --recreate` again, or upload files from the app's sidebar.

### Try it without Docker or Ollama
```bash
BACKEND=memory EMBEDDER=hash streamlit run app.py     # Windows: set BACKEND=memory & set EMBEDDER=hash & streamlit run app.py
```
This uses an in-memory index and word-hash vectors. It shows the full flow, but the "vector" side is only word matching, so use it as a demo and not for quality checks.

## Which model? (important)

Groq has retired Llama 3.2 (the 1B and 3B preview models were shut down in April 2025), so it is not available through the Groq API. Groq's docs also list a shutdown date of 16 Aug 2026 for `llama-3.1-8b-instant`, while its models page still lists it, so check what your account can use:

- In the app sidebar click **List my Groq models** and pick one (for example a Llama 3.x or gpt-oss model), or set `GROQ_MODEL` in `.env`.
- To keep Llama 3.2 exactly as in the diagram, run it locally: `ollama pull llama3.2` and set `LLM_PROVIDER=ollama`.

## Project layout

| File | Role |
|---|---|
| `hr_chatbot/loader.py` | DOCX (headings, bullets, tables), PDF (numbered/ALL-CAPS headings detected), MD, TXT |
| `hr_chatbot/chunking.py` | Parent-child chunking, sentence-aware, `Rs.` safe |
| `hr_chatbot/embeddings.py` | Nomic via Ollama with the required `search_document:` / `search_query:` prefixes |
| `hr_chatbot/stores/opensearch_store.py` | Parent and child indexes, k-NN mapping, BM25, vector search, `_mget` |
| `hr_chatbot/stores/memory_store.py` | Same interface in memory, for demos and tests |
| `hr_chatbot/fusion.py` | Reciprocal Rank Fusion |
| `hr_chatbot/retriever.py` | BM25 + vector -> RRF -> unique parents |
| `hr_chatbot/llm.py` | Groq and Ollama streaming clients |
| `hr_chatbot/pipeline.py` | Prompt (answer only from excerpts, cite `[n]`) and fallbacks |
| `app.py` | Streamlit chat, sources, and a panel showing BM25 vs vector vs fused results |
| `ingest.py` | Command-line indexing |

Tuning lives in `.env.example` (chunk sizes, `TOP_CHILDREN`, `MAX_PARENTS`, `RRF_K`).

## Tests

```bash
python -m pytest -q
```
45 tests run offline: chunking, DOCX loading, RRF, retrieval of the right parent section, the exact HTTP requests sent to OpenSearch, Ollama and Groq (with fake responses), streaming, error messages, and the no-API-key fallback.

## What has not been run for real

The tests above use fake HTTP responses. The OpenSearch, Ollama/Nomic, Groq and Streamlit parts have not been run against live services, so expect to fix small things on first run (for example an OpenSearch version difference). If something fails, the error messages say what to check; send me the text and I'll fix it.

## Notes

- Answers can be wrong if the policy documents are wrong or out of date. Keep them current and tell employees to confirm important decisions with HR.
- OpenSearch security is switched off in `docker-compose.yml` for local use. Don't expose port 9200 publicly.
- Re-uploading a changed file under the same name can leave old child chunks behind; use `python ingest.py --recreate` for a clean rebuild.
