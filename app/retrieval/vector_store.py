from __future__ import annotations

import json
import math
import re
import unicodedata
import uuid
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Protocol
from urllib.parse import quote

import requests

from app.embeddings.base import EmbeddingProvider
from app.ingestion.index_text import index_text
from app.schemas.document import Chunk, SearchResult
from app.utils.file_utils import ensure_directory

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


class VectorStore(Protocol):
    def add_chunks(self, chunks: list[Chunk]) -> None: ...

    def delete_chunks(self, chunk_ids: list[str]) -> None: ...

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]: ...


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return without_marks.replace("đ", "d")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))


def chunk_search_text(chunk: Chunk) -> str:
    return index_text(chunk)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def cosine_score(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right.get(token, 0) for token in left)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemoryVectorStore:
    """Local lexical vector fallback for offline demo and tests.

    The class intentionally keeps the interface narrow so a Qdrant-backed
    implementation can replace it without changing RAG orchestration.
    """

    def __init__(self, persist_path: Path | None = None) -> None:
        self.persist_path = persist_path
        self._chunks: list[Chunk] = []
        self._vectors: dict[str, Counter[str]] = {}
        self._lock = RLock()
        self._loaded_signature: tuple[int, int] | None = None
        if persist_path and persist_path.exists():
            self.load()

    @property
    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    @property
    def count(self) -> int:
        return len(self._chunks)

    def existing_chunk_ids(self, chunk_ids: Iterable[str] | None = None) -> set[str]:
        with self._lock:
            self.refresh()
            present = {chunk.chunk_id for chunk in self._chunks}
        return present if chunk_ids is None else present & set(chunk_ids)

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._vectors.clear()
            if self.persist_path and self.persist_path.exists():
                self.persist_path.unlink()
            self._loaded_signature = None

    def add_chunks(self, chunks: list[Chunk]) -> None:
        with self._lock:
            self.refresh()
            positions = {chunk.chunk_id: index for index, chunk in enumerate(self._chunks)}
            for chunk in chunks:
                position = positions.get(chunk.chunk_id)
                if position is None:
                    positions[chunk.chunk_id] = len(self._chunks)
                    self._chunks.append(chunk)
                else:
                    self._chunks[position] = chunk
                self._vectors[chunk.chunk_id] = Counter(tokenize(chunk_search_text(chunk)))
            self.save()

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            self.refresh()
            deleted = set(chunk_ids)
            self._chunks = [chunk for chunk in self._chunks if chunk.chunk_id not in deleted]
            for chunk_id in deleted:
                self._vectors.pop(chunk_id, None)
            self.save()

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchResult]:
        query_vector = Counter(tokenize(query))
        with self._lock:
            chunks = list(self._chunks)
            vectors = self._vectors
        scored: list[SearchResult] = []
        for chunk in chunks:
            score = cosine_score(query_vector, vectors.get(chunk.chunk_id, Counter()))
            if score > min_score:
                scored.append(SearchResult(chunk=chunk, score=round(score, 6)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def refresh(self) -> None:
        """Reload when another instance changed the file since this one last read or wrote it."""
        with self._lock:
            if self.persist_path and self.persist_path.exists() and self._signature() != self._loaded_signature:
                self.load()

    def _signature(self) -> tuple[int, int] | None:
        try:
            status = self.persist_path.stat() if self.persist_path else None
        except OSError:
            return None
        return (status.st_mtime_ns, status.st_size) if status else None

    def save(self) -> None:
        if not self.persist_path:
            return
        with self._lock:
            ensure_directory(self.persist_path.parent)
            payload = [chunk.to_dict() for chunk in self._chunks]
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.persist_path.parent, delete=False) as staged:
                staged_path = Path(staged.name)
                json.dump(payload, staged, ensure_ascii=False, indent=2)
            try:
                staged_path.replace(self.persist_path)
            finally:
                staged_path.unlink(missing_ok=True)
            self._loaded_signature = self._signature()

    def load(self) -> None:
        if not self.persist_path or not self.persist_path.exists():
            return
        with self._lock:
            signature = self._signature()
            payload = json.loads(self.persist_path.read_text(encoding="utf-8"))
            chunks = [Chunk.from_dict(item) for item in payload]
            self._vectors = {chunk.chunk_id: Counter(tokenize(chunk_search_text(chunk))) for chunk in chunks}
            self._chunks = chunks
            self._loaded_signature = signature


PAYLOAD_INDEX_FIELDS = ("chunk.metadata.doc_id", "chunk.chunk_id")


class QdrantVectorStore:
    def __init__(
        self,
        url: str,
        collection: str,
        embedding_provider: EmbeddingProvider,
        vector_size: int,
        session=None,
        timeout_seconds: int = 30,
        write_batch_size: int = 64,
    ) -> None:
        if write_batch_size <= 0:
            raise ValueError("write_batch_size must be positive")
        self.url = url.rstrip("/")
        self.collection = collection
        self.embedding_provider = embedding_provider
        self.vector_size = vector_size
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.write_batch_size = write_batch_size
        self._ensure_collection()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for start in range(0, len(chunks), self.write_batch_size):
            self._upsert(chunks[start : start + self.write_batch_size])

    def _upsert(self, chunks: list[Chunk]) -> None:
        vectors = self.embedding_provider.embed_documents([chunk_search_text(chunk) for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding provider trả về số vector không khớp số chunk.")
        points = [
            {
                "id": _point_id(chunk.chunk_id),
                "vector": vector,
                "payload": {"chunk": chunk.to_dict()},
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        response = self.session.put(
            f"{self._collection_url()}/points",
            params={"wait": "true"},
            json={"points": points},
            timeout=self.timeout_seconds,
        )
        self._require_success(response, "upsert chunks")

    @property
    def count(self) -> int:
        response = self.session.post(
            f"{self._collection_url()}/points/count", json={"exact": True}, timeout=self.timeout_seconds
        )
        self._require_success(response, "count points")
        return int(response.json()["result"]["count"])

    def existing_chunk_ids(self, chunk_ids: Iterable[str] | None = None) -> set[str]:
        """IDs present in the collection: the requested ones (point lookup) or all of them (scroll)."""
        if chunk_ids is None:
            return self._scroll_ids()
        wanted = list(dict.fromkeys(chunk_ids))
        present: set[str] = set()
        for start in range(0, len(wanted), 256):
            batch = wanted[start : start + 256]
            response = self.session.post(
                f"{self._collection_url()}/points",
                json={"ids": [_point_id(chunk_id) for chunk_id in batch], "with_payload": True, "with_vector": False},
                timeout=self.timeout_seconds,
            )
            self._require_success(response, "retrieve points")
            for point in response.json().get("result", []):
                chunk_id = point.get("payload", {}).get("chunk", {}).get("chunk_id")
                if chunk_id is not None:
                    present.add(str(chunk_id))
        return present

    def _scroll_ids(self) -> set[str]:
        ids: set[str] = set()
        offset = None
        while True:
            body: dict = {"limit": 256, "with_payload": True, "with_vector": False}
            if offset is not None:
                body["offset"] = offset
            response = self.session.post(
                f"{self._collection_url()}/points/scroll", json=body, timeout=self.timeout_seconds
            )
            self._require_success(response, "scroll points")
            result = response.json()["result"]
            for point in result.get("points", []):
                chunk_id = point.get("payload", {}).get("chunk", {}).get("chunk_id")
                if chunk_id is not None:
                    ids.add(str(chunk_id))
            offset = result.get("next_page_offset")
            if offset is None:
                return ids

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchResult]:
        vector = self.embedding_provider.embed_query(query)
        response = self.session.post(
            f"{self._collection_url()}/points/search",
            json={
                "vector": vector,
                "limit": top_k,
                "with_payload": True,
                "score_threshold": min_score,
            },
            timeout=self.timeout_seconds,
        )
        self._require_success(response, "search")
        results: list[SearchResult] = []
        for item in response.json().get("result", []):
            chunk_data = item.get("payload", {}).get("chunk")
            if not chunk_data:
                continue
            results.append(
                SearchResult(
                    chunk=Chunk.from_dict(chunk_data),
                    score=float(item.get("score", 0.0)),
                    signals={
                        "semantic_score": float(item.get("score", 0.0)),
                    },
                )
            )
        return results

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        point_ids = [_point_id(chunk_id) for chunk_id in chunk_ids]
        response = self.session.post(
            f"{self._collection_url()}/points/delete",
            params={"wait": "true"},  # Qdrant rejects "True" (requests sends a bool that way)
            json={"points": point_ids},
            timeout=self.timeout_seconds,
        )
        self._require_success(response, "delete chunks")

    def clear(self) -> None:
        response = self.session.delete(
            self._collection_url(),
            timeout=self.timeout_seconds,
        )
        if response.status_code not in {200, 404}:
            self._require_success(response, "delete collection")
        self._ensure_collection()

    def _collection_url(self) -> str:
        collection = quote(self.collection, safe="")
        return f"{self.url}/collections/{collection}"

    def _ensure_collection(self) -> None:
        response = self.session.get(
            self._collection_url(),
            timeout=self.timeout_seconds,
        )
        if response.status_code == 200:
            return
        if response.status_code != 404:
            self._require_success(response, "check collection")
        response = self.session.put(
            self._collection_url(),
            json={
                "vectors": {
                    "size": self.vector_size,
                    "distance": "Cosine",
                }
            },
            timeout=self.timeout_seconds,
        )
        self._require_success(response, "create collection")
        # Keyword payload indexes so filters by revision (`doc_id`) or chunk stay fast as the collection grows.
        for field_name in PAYLOAD_INDEX_FIELDS:
            response = self.session.put(
                f"{self._collection_url()}/index",
                params={"wait": "true"},
                json={"field_name": field_name, "field_schema": "keyword"},
                timeout=self.timeout_seconds,
            )
            self._require_success(response, f"create payload index {field_name}")

    def _require_success(self, response, operation: str) -> None:
        if 200 <= response.status_code < 300:
            return
        raise RuntimeError(f"Qdrant {operation} thất bại tại {self.url}: HTTP {response.status_code} {response.text}")
