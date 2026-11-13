"""Publish document revisions without a transaction across SQLite and the vector store.

Order: stage (raw file + immutable rows) -> index (vector upserts in batches) -> verify (every chunk ID present,
digest) -> publish (compare-and-swap of the document pointer and the corpus epoch, one SQLite transaction) ->
activate the raw file -> deferred garbage collection. A failure or crash before the pointer moves leaves the
previous revision as it was; the abandoned revision is purged by garbage collection or at the next start.
Revisions never share vector points (their chunk IDs derive from the revision ID).
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.ingestion.index_text import index_text
from app.ingestion.raw_lifecycle import activate_raw_files
from app.retrieval.index_lifecycle import cleanup_vectors
from app.retrieval.metadata_store import NEVER_PUBLISHED, PublishConflict, SQLiteMetadataStore
from app.retrieval.vector_store import VectorStore
from app.schemas.document import Chunk, Document, ParentSection
from app.utils.file_utils import ensure_directory
from app.utils.hashing import stable_hash

__all__ = [
    "IndexPublisher",
    "IngestCancelled",
    "PublishConflict",
    "PublishHooks",
    "PublishResult",
    "RecoveryReport",
    "vector_digest",
]

logger = logging.getLogger(__name__)


class IngestCancelled(Exception):
    """Raised by a checkpoint when the user cancelled; the staged revision is abandoned like a failure."""


@dataclass(frozen=True)
class PublishHooks:
    """Progress and cancellation points for a long ingest (used by ingest jobs).

    `checkpoint()` runs after staging, after every vector batch and right before publishing, and raises
    `IngestCancelled` to stop; `before_publish()` runs once publishing can no longer be cancelled.
    """

    progress: Callable[[int, int], None] | None = None
    checkpoint: Callable[[], None] | None = None
    before_publish: Callable[[], None] | None = None


_NO_HOOKS = PublishHooks()


@dataclass(frozen=True)
class PublishResult:
    revision_id: str
    document_key: str
    status: str  # published | unchanged | rolled_back
    previous_revision_id: str | None
    epoch: int
    chunk_count: int


@dataclass
class RecoveryReport:
    purged_revisions: list[str] = field(default_factory=list)
    vector_deletions_pending: int = 0
    raw_activations_pending: int = 0
    orphan_raw_removed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _call(callback, *args) -> None:
    if callback is not None:
        callback(*args)


def vector_digest(chunks: list[Chunk]) -> str:
    """Identifies exactly which texts were embedded under which IDs."""
    return stable_hash("\n".join(f"{chunk.chunk_id}\t{stable_hash(index_text(chunk))}" for chunk in chunks))


class IndexPublisher:
    def __init__(
        self,
        metadata: SQLiteMetadataStore,
        vector_store: VectorStore,
        *,
        raw_root: Path,
        retention: int = 1,
        batch_size: int = 64,
    ) -> None:
        if retention < 0 or batch_size <= 0:
            raise ValueError("retention must be >= 0 and batch_size positive")
        self.metadata = metadata
        self.vector_store = vector_store
        self.raw_root = raw_root
        self.retention = retention
        self.batch_size = batch_size

    # --- one ingest ---------------------------------------------------------------------------------------

    def ingest(
        self,
        document: Document,
        chunks: list[Chunk],
        parents: list[ParentSection] | None = None,
        *,
        raw_content: bytes | None = None,
        hooks: PublishHooks | None = None,
    ) -> PublishResult:
        hooks = hooks or _NO_HOOKS
        document_key = document.metadata["source_key"]
        revision_id = document.doc_id
        with self.metadata.write_lock:
            previous = self.metadata.active_revision(document_key)
            if previous == revision_id:
                # Same content and settings: nothing to publish; only re-add vectors the store lost.
                self._repair(revision_id)
                epoch = self.metadata.active_epoch(document_key) or 0
                return PublishResult(revision_id, document_key, "unchanged", None, epoch, len(chunks))
            existing = self.metadata.get_revision(revision_id)
            reuse = (
                existing is not None
                and existing["state"] == "superseded"
                and self.metadata.revision_chunk_ids(revision_id) == [chunk.chunk_id for chunk in chunks]
            )
            try:
                if reuse:
                    self._repair(revision_id)
                else:
                    self.stage(document, chunks, parents, raw_content=raw_content)
                    _call(hooks.checkpoint)
                    self.index(revision_id, hooks=hooks)
                self.verify(revision_id)
                _call(hooks.checkpoint)
                _call(hooks.before_publish)
                epoch = self.publish(document_key, revision_id, expected_previous=previous)
            except Exception as exc:
                if not reuse:
                    self._abandon(revision_id, exc)
                raise
            self.collect_garbage()
            return PublishResult(revision_id, document_key, "published", previous, epoch, len(chunks))

    def stage(
        self,
        document: Document,
        chunks: list[Chunk],
        parents: list[ParentSection] | None = None,
        report: dict | None = None,
        *,
        raw_content: bytes | None = None,
    ) -> str:
        revision_id = document.doc_id
        if report is not None:
            document.metadata["chunking"] = report
        raw_path = None
        if raw_content is not None:
            raw_path = self._write_raw(revision_id, Path(document.source_path).name, raw_content)
        self.metadata.stage_revision(document, chunks, parents, raw_path=raw_path)
        return revision_id

    def index(self, revision_id: str, *, skip_existing: bool = False, hooks: PublishHooks | None = None) -> int:
        hooks = hooks or _NO_HOOKS
        chunks = self.metadata.revision_chunks(revision_id)
        if skip_existing:
            present = self._present([chunk.chunk_id for chunk in chunks])
            if present is not None:
                chunks = [chunk for chunk in chunks if chunk.chunk_id not in present]
        _call(hooks.progress, 0, len(chunks))
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            self.vector_store.add_chunks(batch)
            _call(hooks.progress, start + len(batch), len(chunks))
            if start + len(batch) < len(chunks):
                _call(hooks.checkpoint)
        return len(chunks)

    def verify(self, revision_id: str) -> None:
        chunks = self.metadata.revision_chunks(revision_id)
        ids = [chunk.chunk_id for chunk in chunks]
        present = self._present(ids)
        if present is not None:
            missing = set(ids) - present
            if missing:
                raise RuntimeError(
                    f"The vector store holds {len(ids) - len(missing)} of {len(ids)} vectors for revision "
                    f"{revision_id}; it was not published."
                )
        detail = "verified" if present is not None else "vector store cannot list IDs; count not verified"
        self.metadata.mark_revision(
            revision_id, "ready", vector_digest=vector_digest(chunks), detail=detail, only_from={"staged", "failed"}
        )

    def publish(self, document_key: str, revision_id: str, expected_previous: str | None) -> int:
        """Move the pointer (compare-and-swap), then place the raw file recorded in the same commit."""
        generation = getattr(self.vector_store, "generation", None)
        epoch = self.metadata.publish_revision(document_key, revision_id, expected_previous, generation=generation)
        activate_raw_files(self.metadata)
        return epoch

    # --- rollback, delete, garbage collection, recovery -----------------------------------------------------

    def rollback(self, target: str, to_revision: str | None = None) -> PublishResult:
        """Re-publish a retained revision (default: the newest) of the document `target` (doc_id or key)."""
        with self.metadata.write_lock:
            document_key = self.metadata.document_key_for(target)
            if document_key is None:
                raise ValueError(f"No active document matches '{target}'.")
            current = self.metadata.active_revision(document_key)
            retained = self.metadata.retained_revisions(document_key)
            revision_id = to_revision or (retained[0] if retained else None)
            if revision_id is None or revision_id not in retained:
                raise ValueError(
                    f"Document {document_key} has no retained revision '{to_revision or ''}' to roll back to."
                )
            self._repair(revision_id)
            self.verify(revision_id)
            epoch = self.publish(document_key, revision_id, expected_previous=current)
            self.collect_garbage()
            count = len(self.metadata.revision_chunk_ids(revision_id))
            return PublishResult(revision_id, document_key, "rolled_back", current, epoch, count)

    def delete(self, doc_id: str) -> bool:
        with self.metadata.write_lock:
            if self.metadata.tombstone(doc_id) is None:
                return False
            self.collect_garbage()
            return True

    def collect_garbage(self) -> list[str]:
        """Purge revisions no reader can see; vectors and raw files follow (retried later on failure)."""
        with self.metadata.write_lock:
            floor = self.metadata.pinned_floor()
            victims = [
                candidate["revision_id"]
                for candidate in self.metadata.collectable_revisions(self.retention)
                if candidate["deactivated_epoch"] is None or floor is None or floor >= candidate["deactivated_epoch"]
            ]
            if victims:
                self.metadata.purge_revisions(victims)
            cleanup_vectors(self.metadata, self.vector_store)
            self._cleanup_raw()
            return victims

    def recover(self) -> RecoveryReport:
        """Finish or undo what an interrupted ingest left behind (run at startup)."""
        with self.metadata.write_lock:
            for revision_id, state in self.metadata.revision_states().items():
                if state in {"staged", "ready"}:
                    self.metadata.mark_revision(revision_id, "failed", detail="interrupted before publication")
            activate_raw_files(self.metadata)
            purged = self.collect_garbage()
            orphans = self._remove_orphan_raw()
            return RecoveryReport(
                purged,
                len(self.metadata.pending_vector_deletions()),
                len(self.metadata.pending_raw_activations()),
                orphans,
            )

    # --- helpers ------------------------------------------------------------------------------------------

    def _abandon(self, revision_id: str, error: Exception) -> None:
        try:
            self.metadata.mark_revision(
                revision_id, "failed", detail=f"{type(error).__name__}: {error}"[:500], only_from=NEVER_PUBLISHED
            )
            self.collect_garbage()
        except Exception:
            # The original error matters more; recovery retries the cleanup at the next start.
            logger.warning("Cleanup of failed revision %s deferred", revision_id, exc_info=True)

    def _present(self, chunk_ids: list[str]) -> set[str] | None:
        lister = getattr(self.vector_store, "existing_chunk_ids", None)
        if not callable(lister):
            return None
        try:
            return set(lister(chunk_ids)) & set(chunk_ids)
        except TypeError:
            return set(lister()) & set(chunk_ids)

    def _repair(self, revision_id: str) -> None:
        if self._present(self.metadata.revision_chunk_ids(revision_id)) is not None:
            self.index(revision_id, skip_existing=True)

    def _write_raw(self, revision_id: str, name: str, content: bytes) -> str:
        directory = ensure_directory(self.raw_root / revision_id)
        target = directory / (name if name not in {"", ".", ".."} else "raw")
        with NamedTemporaryFile(dir=directory, delete=False) as staged:
            staged.write(content)
        Path(staged.name).replace(target)
        return str(target.resolve())

    def _cleanup_raw(self) -> None:
        root = self.raw_root.resolve()
        for path in self.metadata.pending_raw_cleanup():
            candidate = Path(path)
            if candidate.resolve().is_relative_to(root) and candidate.resolve() != root:
                shutil.rmtree(candidate, ignore_errors=True)
            if not candidate.exists():
                self.metadata.acknowledge_raw_cleanup(path)

    def _remove_orphan_raw(self) -> list[str]:
        if not self.raw_root.is_dir():
            return []
        known = set(self.metadata.revision_states())
        removed = []
        for directory in self.raw_root.iterdir():
            if directory.is_dir() and directory.name not in known:
                shutil.rmtree(directory, ignore_errors=True)
                removed.append(directory.name)
        return removed
