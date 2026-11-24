"""Serve only chunks of the active revisions in the query's pinned snapshot.

Vector stores keep points of retained and abandoned revisions; every candidate is checked against the snapshot
(one epoch per query), and the search widens until top-k active hits are found or the store is exhausted.
"""

from __future__ import annotations

from threading import Lock

from app.retrieval import access_scope
from app.retrieval.bm25_store import BM25Store
from app.retrieval.metadata_store import IndexSnapshot, SQLiteMetadataStore
from app.retrieval.vector_store import VectorStore
from app.schemas.document import SearchResult


class ActiveVectorStore:
    def __init__(
        self,
        store: VectorStore,
        metadata: SQLiteMetadataStore,
        generation: int | None = None,
        *,
        require_scope: bool = False,
    ) -> None:
        self.store = store
        self.metadata = metadata
        self.generation = generation
        # With authentication on, a search without a request scope sees public documents only (fail closed).
        self.require_scope = require_scope
        self._refreshed_epoch: int | None = None

    def __getattr__(self, name):
        return getattr(self.store, name)

    def add_chunks(self, chunks):
        self.store.add_chunks(chunks)

    def delete_chunks(self, chunk_ids):
        self.store.delete_chunks(chunk_ids)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchResult]:
        if top_k <= 0:
            return []
        with self.metadata.reader() as snapshot:
            self._check_generation(snapshot)
            self._refresh(snapshot.epoch)
            return self._search(snapshot, query, top_k, min_score)

    def _check_generation(self, snapshot: IndexSnapshot) -> None:
        if self.generation is not None and snapshot.generation not in {None, self.generation}:
            raise RuntimeError(
                f"Index generation {snapshot.generation} was activated while this service reads generation "
                f"{self.generation}; restart the service with the settings of the new generation."
            )

    def _refresh(self, epoch: int) -> None:
        # Another writer instance may have changed a file-backed store; reload once per epoch, not per query.
        refresh = getattr(self.store, "refresh", None)
        if refresh is not None and self._refreshed_epoch != epoch:
            refresh()
            self._refreshed_epoch = epoch

    def _search(self, snapshot: IndexSnapshot, query: str, top_k: int, min_score: float) -> list[SearchResult]:
        active = snapshot.chunks
        if not active:
            return []
        visible = access_scope.visible_revisions(self.metadata, required=self.require_scope)
        if visible is not None:  # the access filter runs before top-k: the search widens past hidden chunks
            active = {chunk_id: chunk for chunk_id, chunk in active.items() if chunk.metadata.doc_id in visible}
            if not active:
                return []
        limit = top_k
        previous_ids: set[str] = set()
        while True:
            candidates = self.store.search(query, top_k=limit, min_score=min_score)
            results = [
                SearchResult(active[result.chunk.chunk_id], result.score, dict(result.signals))
                for result in candidates
                if result.chunk.chunk_id in active
            ]
            if len(results) >= top_k or len(candidates) < limit:
                return results[:top_k]
            ids = {result.chunk.chunk_id for result in candidates}
            if ids == previous_ids:
                return results[:top_k]
            previous_ids = ids
            limit *= 2


class ActiveBM25Store(BM25Store):
    """BM25 over the pinned snapshot; the index is rebuilt only when the epoch changes."""

    def __init__(self, metadata: SQLiteMetadataStore, *, require_scope: bool = False) -> None:
        super().__init__()
        self.metadata = metadata
        self.require_scope = require_scope
        self._lock = Lock()
        self._indexes: dict[int, BM25Store] = {}

    def add_chunks(self, chunks) -> None:  # the snapshot is the source; kept for the BM25Store interface
        return None

    def replace_chunks(self, chunks) -> None:
        with self._lock:
            self._indexes.clear()

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        with self.metadata.reader() as snapshot:
            index = self._index_for(snapshot)
            visible = access_scope.visible_revisions(self.metadata, required=self.require_scope)
            if visible is None:
                return index.search(query, top_k)
            # Hidden documents are skipped before the cut; term statistics still cover the whole active corpus.
            limit = max(top_k, 1)
            while True:
                found = index.search(query, limit)
                kept = [result for result in found if result.chunk.metadata.doc_id in visible]
                if len(kept) >= top_k or len(found) < limit:
                    return kept[:top_k]
                limit *= 2

    def _index_for(self, snapshot: IndexSnapshot) -> BM25Store:
        with self._lock:
            index = self._indexes.get(snapshot.epoch)
            if index is None:
                index = BM25Store(self.k1, self.b)
                index.add_chunks(list(snapshot.ordered))
                # Keep the two newest epochs: queries pinned just before a publish still find theirs.
                self._indexes = {epoch: built for epoch, built in self._indexes.items() if epoch >= snapshot.epoch - 1}
                self._indexes[snapshot.epoch] = index
            return index
