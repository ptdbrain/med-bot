from __future__ import annotations

import math
from collections import Counter

from app.retrieval.query_normalizer import sparse_tokens
from app.retrieval.vector_store import chunk_search_text
from app.schemas.document import Chunk, SearchResult


class BM25Store:
    """Okapi BM25 with statistics built once and inverted postings.

    Term frequencies, document lengths, document frequencies and the average length are kept up to date as chunks
    are added, so a search only scores the documents that contain a query term. Terms come from
    `query_normalizer.sparse_tokens` (folded words plus entity tokens) for documents and queries alike.
    `ActiveBM25Store` builds one store per published corpus epoch.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._reset()

    def _reset(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._order: dict[str, int] = {}
        self._frequencies: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._postings: dict[str, list[str]] = {}
        self._total_length = 0

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                continue
            tokens = sparse_tokens(chunk_search_text(chunk))
            frequencies = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._order[chunk.chunk_id] = len(self._order)
            self._frequencies[chunk.chunk_id] = frequencies
            self._lengths[chunk.chunk_id] = len(tokens)
            self._total_length += len(tokens)
            for term in frequencies:
                self._postings.setdefault(term, []).append(chunk.chunk_id)

    def replace_chunks(self, chunks: list[Chunk]) -> None:
        self._reset()
        self.add_chunks(chunks)

    def _candidates(self, terms: set[str]) -> set[str]:
        return {chunk_id for term in terms for chunk_id in self._postings.get(term, ())}

    def scored_documents(self, query: str) -> int:
        """How many documents a search for `query` scores (only those containing a query term)."""
        return len(self._candidates(set(sparse_tokens(query))))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        terms = set(sparse_tokens(query))
        if not terms or not self._chunks or top_k <= 0:
            return []
        total = len(self._chunks)
        average = self._total_length / total or 1.0
        idf = {
            term: math.log(1 + (total - len(self._postings[term]) + 0.5) / (len(self._postings[term]) + 0.5))
            for term in terms
            if term in self._postings
        }
        scored: list[SearchResult] = []
        for chunk_id in sorted(self._candidates(terms), key=self._order.__getitem__):
            frequencies = self._frequencies[chunk_id]
            normalization = self.k1 * (1 - self.b + self.b * self._lengths[chunk_id] / average)
            score = 0.0
            for term, weight in idf.items():
                frequency = frequencies.get(term, 0)
                if frequency:
                    score += weight * frequency * (self.k1 + 1) / (frequency + normalization)
            if score > 0:
                scored.append(SearchResult(chunk=self._chunks[chunk_id], score=round(score, 6)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
