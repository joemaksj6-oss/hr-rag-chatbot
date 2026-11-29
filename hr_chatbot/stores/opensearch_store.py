"""OpenSearch store: a parent index (fetched by id) and a child index (BM25 + k-NN vector search).

Talks to OpenSearch's REST API with `requests`, so no OpenSearch client library is needed.
"""

from __future__ import annotations

import json

import requests

from ..chunking import Child, Parent
from .base import ChildHit, ParentDoc, Store


class OpenSearchError(RuntimeError):
    pass


class OpenSearchStore(Store):
    def __init__(self, url: str = "http://localhost:9200", prefix: str = "hr_policy",
                 user: str = "", password: str = "", session: requests.Session | None = None):
        self.url = url.rstrip("/")
        self.parents_index = f"{prefix}_parents"
        self.children_index = f"{prefix}_children"
        self.session = session or requests.Session()
        if user:
            self.session.auth = (user, password)

    # ---- low-level -------------------------------------------------------------------------
    def _call(self, method: str, path: str, ok_statuses: tuple[int, ...] = (), **kwargs):
        try:
            response = self.session.request(method, f"{self.url}{path}", timeout=60, **kwargs)
        except requests.ConnectionError as exc:
            raise OpenSearchError(
                f"Can't reach OpenSearch at {self.url}. Start it with: docker compose up -d"
            ) from exc
        if not response.ok and response.status_code not in ok_statuses:
            raise OpenSearchError(f"OpenSearch {method} {path} failed ({response.status_code}): {response.text[:300]}")
        return response

    def ping(self) -> bool:
        try:
            self._call("GET", "/")
            return True
        except OpenSearchError:
            return False

    # ---- index management ------------------------------------------------------------------
    def create_indices(self, dim: int, recreate: bool = False) -> None:
        if recreate:
            for name in (self.parents_index, self.children_index):
                self._call("DELETE", f"/{name}", ok_statuses=(404,))
        parents_body = {
            "mappings": {
                "properties": {
                    "source": {"type": "keyword"},
                    "section": {"type": "text"},
                    "text": {"type": "text", "analyzer": "english"},
                }
            }
        }
        children_body = {
            "settings": {"index": {"knn": True}},
            "mappings": {
                "properties": {
                    "parent_id": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "section": {"type": "text", "analyzer": "english"},
                    "text": {"type": "text", "analyzer": "english"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dim,
                        "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"},
                    },
                }
            },
        }
        for name, body in ((self.parents_index, parents_body), (self.children_index, children_body)):
            exists = self._call("HEAD", f"/{name}", ok_statuses=(404,)).status_code == 200
            if not exists:
                self._call("PUT", f"/{name}", json=body)

    def _bulk(self, index: str, docs: list[tuple[str, dict]]) -> None:
        for start in range(0, len(docs), 200):
            lines = []
            for doc_id, source in docs[start:start + 200]:
                lines.append(json.dumps({"index": {"_index": index, "_id": doc_id}}))
                lines.append(json.dumps(source))
            payload = "\n".join(lines) + "\n"
            response = self._call("POST", "/_bulk", data=payload.encode("utf-8"),
                                  headers={"Content-Type": "application/x-ndjson"})
            if response.json().get("errors"):
                failed = [i for i in response.json().get("items", []) if i.get("index", {}).get("error")]
                raise OpenSearchError(f"Bulk indexing had errors, first: {failed[0] if failed else 'unknown'}")
        self._call("POST", f"/{index}/_refresh")

    def index_parents(self, parents: list[Parent]) -> None:
        self._bulk(self.parents_index, [
            (p.id, {"source": p.source, "section": p.section, "text": p.text}) for p in parents
        ])

    def index_children(self, children: list[Child], vectors: list[list[float]]) -> None:
        self._bulk(self.children_index, [
            (c.id, {"parent_id": c.parent_id, "source": c.source, "section": c.section,
                    "text": c.text, "embedding": v})
            for c, v in zip(children, vectors)
        ])

    # ---- search ----------------------------------------------------------------------------
    @staticmethod
    def _to_hits(response) -> list[ChildHit]:
        hits = []
        for h in response.json().get("hits", {}).get("hits", []):
            s = h["_source"]
            hits.append(ChildHit(h["_id"], s["parent_id"], s["source"], s["section"], s["text"], h["_score"]))
        return hits

    def bm25_search(self, query: str, k: int) -> list[ChildHit]:
        body = {
            "size": k,
            "_source": {"excludes": ["embedding"]},
            "query": {"multi_match": {"query": query, "fields": ["section^2", "text"]}},
        }
        return self._to_hits(self._call("POST", f"/{self.children_index}/_search", json=body))

    def vector_search(self, vector: list[float], k: int) -> list[ChildHit]:
        body = {
            "size": k,
            "_source": {"excludes": ["embedding"]},
            "query": {"knn": {"embedding": {"vector": vector, "k": k}}},
        }
        return self._to_hits(self._call("POST", f"/{self.children_index}/_search", json=body))

    def get_parents(self, ids: list[str]) -> dict[str, ParentDoc]:
        if not ids:
            return {}
        response = self._call("POST", f"/{self.parents_index}/_mget", json={"ids": ids})
        found = {}
        for doc in response.json().get("docs", []):
            if doc.get("found"):
                s = doc["_source"]
                found[doc["_id"]] = ParentDoc(doc["_id"], s["source"], s["section"], s["text"])
        return found

    def counts(self) -> dict[str, int]:
        out = {}
        for key, index in (("parents", self.parents_index), ("children", self.children_index)):
            response = self._call("GET", f"/{index}/_count", ok_statuses=(404,))
            out[key] = response.json().get("count", 0) if response.ok else 0
        return out
