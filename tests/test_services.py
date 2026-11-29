"""Request-shape tests for OpenSearch, Ollama and Groq using fake HTTP sessions (no servers needed)."""

import json

import pytest
import requests

from conftest import FakeResponse, FakeSession
from hr_chatbot.chunking import Child, Parent
from hr_chatbot.embeddings import EmbeddingError, OllamaEmbedder
from hr_chatbot.llm import GroqClient, LLMError, OllamaClient
from hr_chatbot.pipeline import HRChatbot, NOT_FOUND, build_messages
from hr_chatbot.retriever import Retrieval
from hr_chatbot.stores import OpenSearchStore, ParentDoc
from hr_chatbot.stores.opensearch_store import OpenSearchError


# ---------------- OpenSearch ----------------
def test_create_indices_defines_knn_vector_768_and_parent_index():
    session = FakeSession(responses=[FakeResponse(404), FakeResponse(), FakeResponse(404), FakeResponse()])
    OpenSearchStore(session=session).create_indices(768)
    methods = [(m, u.rsplit("/", 1)[-1]) for m, u, _ in session.calls]
    assert methods == [("HEAD", "hr_policy_parents"), ("PUT", "hr_policy_parents"),
                       ("HEAD", "hr_policy_children"), ("PUT", "hr_policy_children")]
    children_body = session.calls[3][2]["json"]
    assert children_body["settings"]["index"]["knn"] is True
    emb = children_body["mappings"]["properties"]["embedding"]
    assert emb["type"] == "knn_vector" and emb["dimension"] == 768
    assert emb["method"]["name"] == "hnsw" and emb["method"]["space_type"] == "cosinesimil"


def test_recreate_deletes_both_indexes_first():
    session = FakeSession(default=FakeResponse(404))
    session.responses = [FakeResponse(200), FakeResponse(200)] + [FakeResponse(404), FakeResponse(200)] * 2
    OpenSearchStore(session=session).create_indices(768, recreate=True)
    assert [m for m, _, _ in session.calls[:2]] == ["DELETE", "DELETE"]


def test_bulk_indexing_sends_ndjson_with_ids_and_embeddings():
    session = FakeSession(default=FakeResponse(200, {"errors": False, "items": []}))
    store = OpenSearchStore(session=session)
    store.index_children([Child("d-p001-c0001", "d-p001", "d.md", "Leave > Sick", "12 days.")], [[0.1] * 768])
    method, url, kw = session.calls[0]
    assert method == "POST" and url.endswith("/_bulk")
    assert kw["headers"]["Content-Type"] == "application/x-ndjson"
    action, source, trailing = kw["data"].decode().split("\n")
    assert json.loads(action) == {"index": {"_index": "hr_policy_children", "_id": "d-p001-c0001"}}
    doc = json.loads(source)
    assert doc["parent_id"] == "d-p001" and len(doc["embedding"]) == 768
    assert trailing == ""
    assert session.calls[1][1].endswith("/hr_policy_children/_refresh")


def test_bulk_errors_are_reported():
    bad = FakeResponse(200, {"errors": True, "items": [{"index": {"error": {"type": "mapper_parsing_exception"}}}]})
    with pytest.raises(OpenSearchError, match="mapper_parsing_exception"):
        OpenSearchStore(session=FakeSession(default=bad)).index_parents([Parent("p", "s", "sec", "text")])


def _search_response():
    return FakeResponse(200, {"hits": {"hits": [
        {"_id": "c1", "_score": 3.2, "_source": {"parent_id": "p1", "source": "d.md", "section": "Sick", "text": "12 days"}}
    ]}})


def test_bm25_query_shape():
    session = FakeSession(default=_search_response())
    hits = OpenSearchStore(session=session).bm25_search("sick leave", 20)
    body = session.calls[0][2]["json"]
    assert body["query"]["multi_match"]["query"] == "sick leave"
    assert "section^2" in body["query"]["multi_match"]["fields"]
    assert body["size"] == 20 and body["_source"]["excludes"] == ["embedding"]
    assert hits[0].parent_id == "p1" and hits[0].score == 3.2


def test_vector_query_shape():
    session = FakeSession(default=_search_response())
    OpenSearchStore(session=session).vector_search([0.5] * 768, 10)
    body = session.calls[0][2]["json"]
    assert body["query"]["knn"]["embedding"]["k"] == 10
    assert len(body["query"]["knn"]["embedding"]["vector"]) == 768


def test_get_parents_uses_mget_and_skips_missing():
    resp = FakeResponse(200, {"docs": [
        {"_id": "p1", "found": True, "_source": {"source": "d.md", "section": "Sick", "text": "full text"}},
        {"_id": "p2", "found": False},
    ]})
    session = FakeSession(default=resp)
    found = OpenSearchStore(session=session).get_parents(["p1", "p2"])
    assert session.calls[0][1].endswith("/hr_policy_parents/_mget")
    assert list(found) == ["p1"] and found["p1"].text == "full text"


def test_connection_error_has_friendly_message():
    class Down:
        auth = None

        def request(self, *a, **k):
            raise requests.ConnectionError()

    with pytest.raises(OpenSearchError, match="docker compose up"):
        OpenSearchStore(session=Down()).bm25_search("x", 5)


# ---------------- Ollama embeddings ----------------
def test_nomic_prefixes_batching_and_dimensions():
    vec = [0.1] * 768
    session = FakeSession(default=FakeResponse(200, {"embeddings": [vec, vec]}))
    emb = OllamaEmbedder(session=session, batch_size=2)
    assert len(emb.embed_documents(["a", "b", "c", "d"])) == 4
    assert len(session.calls) == 2                                     # 4 docs in batches of 2
    assert session.calls[0][2]["json"]["input"] == ["search_document: a", "search_document: b"]
    session.default = FakeResponse(200, {"embeddings": [vec]})
    emb.embed_query("sick leave?")
    assert session.calls[-1][2]["json"]["input"] == ["search_query: sick leave?"]
    assert session.calls[-1][1].endswith("/api/embed")


def test_wrong_dimension_is_caught():
    session = FakeSession(default=FakeResponse(200, {"embeddings": [[0.1] * 384]}))
    with pytest.raises(EmbeddingError, match="384 dimensions"):
        OllamaEmbedder(session=session).embed_query("x")


def test_missing_embedding_model_message():
    with pytest.raises(EmbeddingError, match="ollama pull nomic-embed-text"):
        OllamaEmbedder(session=FakeSession(default=FakeResponse(404))).embed_query("x")


# ---------------- Groq / Ollama LLM ----------------
def _sse(*tokens):
    lines = [f'data: {json.dumps({"choices": [{"delta": {"content": t}}]})}' for t in tokens]
    return ["", *lines[:1], "", *lines[1:], "", "data: [DONE]"]


def test_groq_streams_tokens_and_sends_expected_request():
    session = FakeSession(default=FakeResponse(200, lines=_sse("The notice ", "period is 60 days.")))
    client = GroqClient("key123", "llama-3.1-8b-instant", session=session)
    out = "".join(client.stream([{"role": "user", "content": "hi"}]))
    assert out == "The notice period is 60 days."
    method, url, kw = session.calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert kw["headers"]["Authorization"] == "Bearer key123"
    assert kw["json"]["stream"] is True and kw["json"]["model"] == "llama-3.1-8b-instant"


@pytest.mark.parametrize("status,needle", [(401, "API key"), (429, "rate limit"), (404, "can't use model")])
def test_groq_errors_are_readable(status, needle):
    session = FakeSession(default=FakeResponse(status, {"error": {"message": "decommissioned"}}))
    with pytest.raises(LLMError, match=needle):
        list(GroqClient("k", session=session).stream([]))


def test_groq_requires_key():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        list(GroqClient("").stream([]))


def test_groq_model_listing_filters_non_chat_models():
    data = {"data": [{"id": "llama-3.3-70b-versatile"}, {"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-20b"}]}
    models = GroqClient("k", session=FakeSession(default=FakeResponse(200, data))).list_models()
    assert models == ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"]


def test_ollama_llm_streams_ndjson():
    lines = [json.dumps({"message": {"content": "Hello "}, "done": False}),
             json.dumps({"message": {"content": "there"}, "done": False}),
             json.dumps({"message": {"content": ""}, "done": True})]
    session = FakeSession(default=FakeResponse(200, lines=lines))
    assert "".join(OllamaClient(session=session).stream([])) == "Hello there"
    assert session.calls[0][2]["json"]["model"] == "llama3.2"


# ---------------- Pipeline ----------------
class StubRetriever:
    def __init__(self, parents):
        self.parents = parents

    def retrieve(self, q):
        return Retrieval(q, self.parents)


PARENT = ParentDoc("p1", "hr_policy.md", "8.2 Notice Period", "The notice period is 60 days.")


def test_prompt_contains_numbered_context_question_and_recent_history():
    history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
    messages = build_messages("How long?", Retrieval("How long?", [PARENT]), history)
    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"]
    assert len(messages) == 1 + 4 + 1                                   # system + last 4 turns + question
    assert "[1] (hr_policy.md > 8.2 Notice Period)" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Employee question: How long?")


def test_no_key_falls_back_to_showing_policy_sections():
    bot = HRChatbot(StubRetriever([PARENT]), GroqClient(""))
    answer, _ = bot.ask("notice period?")
    assert "No LLM key" in answer and "The notice period is 60 days." in answer


def test_nothing_retrieved_returns_not_found_without_calling_llm():
    session = FakeSession()
    bot = HRChatbot(StubRetriever([]), GroqClient("k", session=session))
    answer, _ = bot.ask("weather?")
    assert answer == NOT_FOUND and session.calls == []


def test_end_to_end_with_stub_llm_streams_answer():
    session = FakeSession(default=FakeResponse(200, lines=_sse("60 days ", "[1]")))
    bot = HRChatbot(StubRetriever([PARENT]), GroqClient("k", session=session))
    answer, retrieval = bot.ask("notice period?")
    assert answer == "60 days [1]" and retrieval.parents == [PARENT]
