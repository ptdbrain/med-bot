"""Shared builders that use the real schemas with fixed timestamps, plus in-process fakes for index tests."""

from __future__ import annotations

import math
import re
import threading
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from app.config import Settings
from app.schemas.document import Chunk, ChunkMetadata, Document, SearchResult
from app.utils.hashing import stable_hash

FIXED_TIMESTAMP = "2026-01-01T00:00:00+00:00"


def index_settings(root: Path, **overrides) -> Settings:
    """Isolated settings under `root` (memory store, lexical embeddings unless overridden)."""
    settings = Settings(
        data_dir=root,
        index_path=root / "indexes" / "vector_store.json",
        dense_index_path=root / "indexes" / "dense_vectors.db",
        metadata_db_path=root / "indexes" / "metadata.db",
    )
    return replace(settings, **overrides)


def publish_chunks(store, document: Document, chunks: list[Chunk], parents=None) -> int:
    """Seed a metadata store with one published revision of `document` (no vectors are written)."""
    key = document.metadata.setdefault("source_key", f"test:{document.doc_id}")
    store.stage_revision(document, chunks, parents)
    store.mark_revision(document.doc_id, "ready")
    return store.publish_revision(key, document.doc_id, store.active_revision(key))


class SimulatedCrash(BaseException):
    """Stands in for a killed process: `except Exception` cleanup code does not run."""


class HashEmbedding:
    """Deterministic bag-of-words embedding (hashed buckets); `fingerprint` names the fake model."""

    def __init__(self, dimension: int = 16, name: str = "hash-a") -> None:
        self.dimension = dimension
        self.fingerprint = f"test-hash:{name}"
        self.document_calls = 0
        self.fail_on_call: int | None = None

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"\w+", text.lower()):
            vector[int(stable_hash(token)[:8], 16) % self.dimension] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        if self.fail_on_call is not None and self.document_calls == self.fail_on_call:
            raise RuntimeError("injected embedding failure")
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self.payload = payload or {}
        self.text = str(self.payload)

    def json(self) -> dict:
        return self.payload


class FakeQdrant:
    """In-process stand-in for the Qdrant HTTP API subset that `QdrantVectorStore` uses.

    `fail(method, path, body) -> bool` injects an HTTP 500 for matching requests.
    """

    def __init__(self) -> None:
        self.collections: dict[str, dict] = {}
        self.fail = None
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def get(self, url: str, **kwargs):
        return self._request("GET", url, kwargs)

    def put(self, url: str, **kwargs):
        return self._request("PUT", url, kwargs)

    def post(self, url: str, **kwargs):
        return self._request("POST", url, kwargs)

    def delete(self, url: str, **kwargs):
        return self._request("DELETE", url, kwargs)

    def points(self, collection: str) -> dict:
        return self.collections[collection]["points"]

    def _request(self, method: str, url: str, kwargs: dict) -> _Response:
        with self._lock:  # one request at a time, like a server handling each request atomically
            return self._handle(method, url, kwargs)

    def _handle(self, method: str, url: str, kwargs: dict) -> _Response:
        parts = urlparse(url).path.strip("/").split("/")
        body = kwargs.get("json") or {}
        self.calls.append((method, "/".join(parts[2:])))
        if self.fail is not None and self.fail(method, "/".join(parts[2:]), body):
            return _Response(500, {"status": "injected failure"})
        wait = (kwargs.get("params") or {}).get("wait")
        if wait is not None and wait not in {"true", "false"}:
            # Real Qdrant rejects `wait=True` (a Python bool is sent as "True").
            return _Response(400, {"status": {"error": "provided string was not `true` or `false`"}})
        name = parts[1]
        action = "/".join(parts[2:])
        collection = self.collections.get(name)
        if action == "":
            if method == "GET":
                return _Response(200 if collection else 404, {"result": {}})
            if method == "PUT":
                self.collections[name] = {"size": body["vectors"]["size"], "points": {}}
                return _Response(200, {"result": True})
            if method == "DELETE":
                self.collections.pop(name, None)
                return _Response(200, {"result": True})
        if collection is None:
            return _Response(404, {"status": "missing collection"})
        points = collection["points"]
        if method == "PUT" and action == "index":
            collection.setdefault("payload_indexes", {})[body["field_name"]] = body["field_schema"]
            return _Response(200, {"result": {"status": "acknowledged"}})
        if method == "PUT" and action == "points":
            for point in body["points"]:
                if len(point["vector"]) != collection["size"]:
                    return _Response(400, {"status": "wrong vector size"})
                points[point["id"]] = (point["vector"], point["payload"])
            return _Response(200, {"result": {"status": "completed"}})
        if method == "POST" and action == "points":
            found = [{"id": key, "payload": points[key][1]} for key in body["ids"] if key in points]
            return _Response(200, {"result": found})
        if method == "POST" and action == "points/delete":
            for key in body["points"]:
                points.pop(key, None)
            return _Response(200, {"result": {"status": "completed"}})
        if method == "POST" and action == "points/count":
            return _Response(200, {"result": {"count": len(points)}})
        if method == "POST" and action == "points/scroll":
            keys = sorted(points)
            start = keys.index(body["offset"]) if body.get("offset") in points else 0
            page = keys[start : start + body.get("limit", 10)]
            following = keys[start + len(page)] if start + len(page) < len(keys) else None
            rows = [{"id": key, "payload": points[key][1]} for key in page]
            return _Response(200, {"result": {"points": rows, "next_page_offset": following}})
        if method == "POST" and action == "points/search":
            query = body["vector"]
            scored = []
            for key, (vector, payload) in points.items():
                norm = math.sqrt(sum(v * v for v in vector)) * math.sqrt(sum(v * v for v in query))
                score = sum(a * b for a, b in zip(vector, query, strict=True)) / norm if norm else 0.0
                if score >= body.get("score_threshold", 0.0):
                    scored.append({"id": key, "score": score, "payload": payload})
            scored.sort(key=lambda item: (-item["score"], item["id"]))
            return _Response(200, {"result": scored[: body["limit"]]})
        return _Response(400, {"status": f"unsupported {method} {action}"})


def make_document(
    text: str,
    *,
    doc_id: str = "doc-test",
    title: str = "Test document",
    source_type: str = "md",
    metadata: dict | None = None,
) -> Document:
    return Document(
        doc_id=doc_id,
        title=title,
        source_path=f"data/raw/{doc_id}.{source_type}",
        source_type=source_type,
        text=text,
        metadata={"created_at": FIXED_TIMESTAMP, **(metadata or {})},
    )


def make_result(chunk_id: str, text: str, signals: dict[str, float] | None = None, score: float = 1.0) -> SearchResult:
    metadata = ChunkMetadata(
        doc_id="doc-test",
        source_path="data/raw/doc-test.md",
        source_type="md",
        title="Test document",
        created_at=FIXED_TIMESTAMP,
        hash=chunk_id,
    )
    return SearchResult(
        chunk=Chunk(chunk_id=chunk_id, text=text, metadata=metadata), score=score, signals=dict(signals or {})
    )


class WordCounter:
    """One token per whitespace-separated word; offsets are exact."""

    name, revision = "test-words", "1"

    def count(self, text: str) -> int:
        return len(self.offsets(text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
