"""SQLite source of truth: immutable document revisions and one pointer per document to its active revision.

Writers (one process per index, `write_lock`) stage a revision, write its vectors, then move the pointer and
increase the corpus epoch in one transaction. Readers pin an epoch with `reader()` and read one snapshot of the
active chunks, so a query never mixes revisions, and garbage collection never removes a revision that a running
query may still read. Schema and v1 migration: `index_schema.py`.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from typing import Protocol

from app.ingestion.section_text import merge_section_chunks
from app.retrieval.index_manifest import IndexManifest
from app.retrieval.index_schema import (
    SCHEMA_VERSION,
    apply_v1_migration,
    backup_database,
    create_schema,
    plan_v1_migration,
    schema_version,
    utc_now,
)
from app.schemas.document import Chunk, ChunkMetadata, Document, ParentSection, SearchResult
from app.utils.file_utils import ensure_directory
from app.utils.hashing import short_hash

NEVER_PUBLISHED = frozenset({"staged", "ready", "failed"})


class PublishConflict(RuntimeError):
    """Another writer moved the document's pointer after this revision was prepared; nothing was changed."""


class IndexMigrationRequired(RuntimeError):
    """The database uses the v1 schema; it is only migrated on request, after a backup copy."""


@dataclass(frozen=True)
class IndexSnapshot:
    epoch: int
    generation: int | None
    chunks: dict[str, Chunk]
    ordered: tuple[Chunk, ...]


@dataclass(frozen=True)
class Generation:
    number: int
    manifest: IndexManifest
    state: str
    assumed: bool


class _Pins:
    """Epochs pinned by running readers in this process; `None` while a reader is still reading its epoch."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._epochs: dict[int, int | None] = {}
        self._next = 0

    def add(self) -> int:
        with self._lock:
            self._next += 1
            self._epochs[self._next] = None
            return self._next

    def set(self, token: int, epoch: int) -> None:
        with self._lock:
            self._epochs[token] = epoch

    def remove(self, token: int) -> None:
        with self._lock:
            self._epochs.pop(token, None)

    def floor(self) -> int | None:
        with self._lock:
            if not self._epochs:
                return None
            epochs = list(self._epochs.values())
        return -1 if any(epoch is None for epoch in epochs) else min(epochs)


_WRITE_LOCKS: dict[str, RLock] = {}
_PINS: dict[str, _Pins] = {}
_PINNED: ContextVar[tuple[str, IndexSnapshot] | None] = ContextVar("pinned_index_snapshot", default=None)


class MetadataStore(Protocol):
    """What the service, pipeline and publisher need; SQLite is the first implementation."""

    write_lock: RLock

    def reader(self): ...
    def list_chunks(self) -> list[Chunk]: ...
    def list_documents(self) -> list[dict]: ...
    def get_document(self, doc_id: str) -> dict | None: ...
    def count_chunks(self) -> int: ...
    def expand_parent_results(self, child_results: list[SearchResult], top_k: int = 5) -> list[SearchResult]: ...
    def active_revision(self, document_key: str) -> str | None: ...
    def get_revision(self, revision_id: str) -> dict | None: ...
    def revision_chunks(self, revision_id: str) -> list[Chunk]: ...
    def stage_revision(self, document: Document, chunks: list[Chunk], parents=None, *, raw_path=None) -> None: ...
    def mark_revision(self, revision_id: str, state: str, **fields) -> None: ...
    def publish_revision(self, document_key: str, revision_id: str, expected_previous: str | None) -> int: ...
    def tombstone(self, revision_id: str) -> int | None: ...
    def collectable_revisions(self, retention: int) -> list[dict]: ...
    def purge_revisions(self, revision_ids: list[str]) -> None: ...


def _chunk(chunk_id: str, text: str, metadata_json: str) -> Chunk:
    return Chunk(chunk_id=str(chunk_id), text=str(text), metadata=ChunkMetadata(**json.loads(metadata_json)))


class SQLiteMetadataStore:
    def __init__(self, db_path: Path, *, migrate: bool = False) -> None:
        """`migrate=True` converts a v1 database (after a backup copy); otherwise a v1 database is refused."""
        self.db_path = db_path
        ensure_directory(db_path.parent)
        self._key = str(db_path.resolve())
        self.write_lock = _WRITE_LOCKS.setdefault(self._key, RLock())
        self._pins = _PINS.setdefault(self._key, _Pins())
        self._snapshot: IndexSnapshot | None = None
        self.migration_report: dict | None = None
        with self.write_lock:
            self._init_db(migrate)

    # --- connections ----------------------------------------------------------------------------------

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self, mode: str = "IMMEDIATE") -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            connection.execute(f"BEGIN {mode}")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def _init_db(self, migrate: bool) -> None:
        with self._connect() as connection:
            version = schema_version(connection)
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"{self.db_path} uses index schema {version}; this code supports {SCHEMA_VERSION}.")
        if version == 1 and not migrate:
            raise IndexMigrationRequired(
                f"{self.db_path} uses the v1 index schema. Preview the conversion with "
                "`python -m scripts.migrate_index migrate --dry-run`, then run `python -m scripts.migrate_index "
                "migrate` (it keeps a backup copy). Existing vectors are reused."
            )
        backup = backup_database(self.db_path) if version == 1 else None
        with self._transaction() as connection:
            if schema_version(connection) == 1:  # re-checked under the write lock of the database
                plan = plan_v1_migration(connection)
                apply_v1_migration(connection, plan)
                self.migration_report = {**plan, "backup": str(backup)}
            else:
                create_schema(connection)

    @staticmethod
    def _epoch(connection: sqlite3.Connection) -> int:
        return int(connection.execute("SELECT value FROM index_state WHERE key = 'epoch'").fetchone()[0])

    def _next_epoch(self, connection: sqlite3.Connection) -> int:
        epoch = self._epoch(connection) + 1
        connection.execute("UPDATE index_state SET value = ? WHERE key = 'epoch'", (str(epoch),))
        return epoch

    @staticmethod
    def _journal(
        connection: sqlite3.Connection,
        document_key: str | None,
        revision_id: str | None,
        stage: str,
        status: str = "ok",
        detail: str | None = None,
    ) -> None:
        connection.execute(
            "INSERT INTO ingest_journal(at, document_key, revision_id, stage, status, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (utc_now(), document_key, revision_id, stage, status, detail),
        )

    def journal(self, document_key, revision_id, stage: str, status: str = "ok", detail: str | None = None) -> None:
        with self._transaction() as connection:
            self._journal(connection, document_key, revision_id, stage, status, detail)

    def journal_entries(self, limit: int = 50) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT at, document_key, revision_id, stage, status, detail FROM ingest_journal "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        keys = ("at", "document_key", "revision_id", "stage", "status", "detail")
        return [dict(zip(keys, row, strict=True)) for row in rows]

    # --- readers ----------------------------------------------------------------------------------------

    def epoch(self) -> int:
        with self._connect() as connection:
            return self._epoch(connection)

    def _load_snapshot(self) -> IndexSnapshot:
        with self._transaction("DEFERRED") as connection:
            epoch = self._epoch(connection)
            cached = self._snapshot
            if cached is not None and cached.epoch == epoch:
                return cached
            generation = connection.execute(
                "SELECT generation FROM index_generations WHERE state = 'active'"
            ).fetchone()
            rows = connection.execute("""
                SELECT c.chunk_id, c.text, c.metadata_json
                FROM active_documents a JOIN revision_chunks c ON c.revision_id = a.revision_id
                ORDER BY a.epoch, a.revision_id, c.ordinal
                """).fetchall()
        ordered = tuple(_chunk(*row) for row in rows)
        snapshot = IndexSnapshot(
            epoch, int(generation[0]) if generation else None, {c.chunk_id: c for c in ordered}, ordered
        )
        self._snapshot = snapshot
        return snapshot

    @contextmanager
    def reader(self) -> Iterator[IndexSnapshot]:
        """Pin one epoch for a whole query; nested calls share the outer snapshot."""
        pinned = _PINNED.get()
        if pinned is not None and pinned[0] == self._key:
            yield pinned[1]
            return
        token = self._pins.add()
        try:
            snapshot = self._load_snapshot()
            self._pins.set(token, snapshot.epoch)
            context = _PINNED.set((self._key, snapshot))
            try:
                yield snapshot
            finally:
                _PINNED.reset(context)
        finally:
            self._pins.remove(token)

    def current_snapshot(self) -> IndexSnapshot:
        pinned = _PINNED.get()
        if pinned is not None and pinned[0] == self._key:
            return pinned[1]
        return self._load_snapshot()

    def pinned_floor(self) -> int | None:
        """Lowest epoch a running reader may still use (-1: a reader is starting), or None without readers."""
        return self._pins.floor()

    def list_chunks(self) -> list[Chunk]:
        return list(self.current_snapshot().ordered)

    def count_chunks(self) -> int:
        return len(self.current_snapshot().chunks)

    _DOCUMENT_COLUMNS = """
        r.revision_id, r.title, r.source_path, r.source_type, r.metadata_json, r.chunk_count, a.document_key,
        a.published_at
    """

    @staticmethod
    def _document_row(row: tuple) -> dict:
        return {
            "doc_id": str(row[0]),
            "title": str(row[1]),
            "source_path": str(row[2]),
            "source_type": str(row[3]),
            "metadata": json.loads(row[4]),
            "chunks_count": int(row[5]),
            "document_key": str(row[6]),
            "revision_id": str(row[0]),
            "published_at": str(row[7]),
        }

    def list_documents(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(f"""
                SELECT {self._DOCUMENT_COLUMNS}
                FROM active_documents a JOIN revisions r ON r.revision_id = a.revision_id
                ORDER BY a.epoch DESC, a.document_key
                """).fetchall()
        access = self.document_groups()
        return [self._with_groups(self._document_row(row), access) for row in rows]

    # --- access groups (absent = public; see app/retrieval/access_scope.py) -----------------------------

    @staticmethod
    def _with_groups(document: dict, access: dict[str, frozenset[str]]) -> dict:
        return {**document, "groups": sorted(access.get(document["document_key"], ()))}

    def document_groups(self) -> dict[str, frozenset[str]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT document_key, groups_json FROM document_access").fetchall()
        return {str(key): frozenset(json.loads(groups)) for key, groups in rows}

    def set_document_groups(self, document_key: str, groups) -> list[str]:
        """Restrict a document to these groups; an empty list makes it public again. Survives new revisions."""
        from app.retrieval.access_scope import normalize_groups

        names = normalize_groups(groups)
        with self._transaction() as connection:
            if names:
                connection.execute(
                    "INSERT INTO document_access(document_key, groups_json, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(document_key) DO UPDATE SET groups_json = excluded.groups_json, "
                    "updated_at = excluded.updated_at",
                    (document_key, json.dumps(names), utc_now()),
                )
            else:
                connection.execute("DELETE FROM document_access WHERE document_key = ?", (document_key,))
        return names

    def visible_revisions(self, groups: frozenset[str]) -> frozenset[str]:
        """Active revision IDs readable with these groups: public documents plus those sharing a group."""
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT a.revision_id, d.groups_json
                FROM active_documents a LEFT JOIN document_access d ON d.document_key = a.document_key
                """).fetchall()
        return frozenset(
            str(revision) for revision, restricted in rows if restricted is None or set(json.loads(restricted)) & groups
        )

    def get_document(self, doc_id: str) -> dict | None:
        """The active document whose current revision is `doc_id`."""
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT {self._DOCUMENT_COLUMNS}
                FROM active_documents a JOIN revisions r ON r.revision_id = a.revision_id
                WHERE a.revision_id = ?
                """,
                (doc_id,),
            ).fetchone()
        return self._with_groups(self._document_row(row), self.document_groups()) if row else None

    def list_parent_sections(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT p.parent_id, p.revision_id, p.title, p.section_title, p.page_number, p.text, p.metadata_json
                FROM active_documents a JOIN revision_parents p ON p.revision_id = a.revision_id
                ORDER BY a.epoch, p.revision_id, p.ordinal
                """).fetchall()
        return [
            {
                "parent_id": str(row[0]),
                "doc_id": str(row[1]),
                "title": str(row[2]),
                "section_title": row[3],
                "page_number": row[4],
                "text": str(row[5]),
                "metadata": json.loads(row[6]),
            }
            for row in rows
        ]

    def expand_parent_results(self, child_results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        """Parents come from each child's own revision, so a snapshot never pairs a new parent with an old child."""
        snapshot = self.current_snapshot()
        expanded: list[SearchResult] = []
        seen: set[str] = set()
        for child_result in child_results:
            child = child_result.chunk
            metadata = child.metadata
            parent_key = metadata.parent_id or f"{metadata.doc_id}:{metadata.section_title or '__document__'}"
            if parent_key in seen:
                continue
            seen.add(parent_key)
            parent_chunk = self._get_parent_section(metadata.doc_id, metadata.parent_id, child)
            if parent_chunk is None:
                siblings = [
                    chunk
                    for chunk in snapshot.ordered
                    if (
                        chunk.metadata.parent_id == metadata.parent_id
                        if metadata.parent_id
                        else chunk.metadata.doc_id == metadata.doc_id
                        and chunk.metadata.section_title == metadata.section_title
                    )
                ] or [child]
                parent_chunk = Chunk(
                    chunk_id=f"parent-{short_hash(parent_key)}",
                    text=merge_section_chunks(siblings),
                    metadata=ChunkMetadata(**{**metadata.to_dict(), "parent_id": parent_key}),
                )
            parent_chunk.metadata.extra = {
                **parent_chunk.metadata.extra,
                "matched_child_text": child.text,
                "matched_child_id": child.chunk_id,
                "is_parent": True,
            }
            expanded.append(
                SearchResult(chunk=parent_chunk, score=child_result.score, signals=dict(child_result.signals))
            )
            if len(expanded) >= top_k:
                break
        return expanded

    def _get_parent_section(self, revision_id: str, parent_id: str | None, child: Chunk) -> Chunk | None:
        if not parent_id:
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT text, metadata_json FROM revision_parents WHERE revision_id = ? AND parent_id = ?",
                (revision_id, parent_id),
            ).fetchone()
        if row is None:
            return None
        try:
            metadata = ChunkMetadata(**json.loads(row[1]))
        except (TypeError, json.JSONDecodeError):
            metadata = ChunkMetadata(**{**child.metadata.to_dict(), "extra": {}})
        return Chunk(chunk_id=parent_id, text=str(row[0]), metadata=metadata)

    # --- revisions (writer side; never reads a pinned snapshot) ------------------------------------------

    def active_revision(self, document_key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT revision_id FROM active_documents WHERE document_key = ?", (document_key,)
            ).fetchone()
        return str(row[0]) if row else None

    def active_epoch(self, document_key: str) -> int | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT epoch FROM active_documents WHERE document_key = ?", (document_key,)
            ).fetchone()
        return int(row[0]) if row else None

    def document_key_for(self, target: str) -> str | None:
        """The document whose active revision is `target`, or `target` itself when it is a document key."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT document_key FROM active_documents WHERE revision_id = ? OR document_key = ?", (target, target)
            ).fetchone()
        return str(row[0]) if row else None

    def get_revision(self, revision_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT revision_id, document_key, title, source_path, source_type, state, raw_path, chunk_count,
                    vector_digest, created_at, published_at, activated_epoch, deactivated_epoch, index_fingerprint
                FROM revisions WHERE revision_id = ?
                """,
                (revision_id,),
            ).fetchone()
        if row is None:
            return None
        keys = (
            "revision_id",
            "document_key",
            "title",
            "source_path",
            "source_type",
            "state",
            "raw_path",
            "chunk_count",
            "vector_digest",
            "created_at",
            "published_at",
            "activated_epoch",
            "deactivated_epoch",
            "index_fingerprint",
        )
        return dict(zip(keys, row, strict=True))

    def revision_states(self) -> dict[str, str]:
        with self._connect() as connection:
            return {str(row[0]): str(row[1]) for row in connection.execute("SELECT revision_id, state FROM revisions")}

    def revision_chunk_ids(self, revision_id: str) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_id FROM revision_chunks WHERE revision_id = ? ORDER BY ordinal", (revision_id,)
            ).fetchall()
        return [str(row[0]) for row in rows]

    chunk_ids_for_document = revision_chunk_ids

    def revision_chunks(self, revision_id: str) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_id, text, metadata_json FROM revision_chunks WHERE revision_id = ? ORDER BY ordinal",
                (revision_id,),
            ).fetchall()
        return [_chunk(*row) for row in rows]

    def known_chunk_ids(self) -> set[str]:
        """Chunk IDs of every stored revision; vectors outside this set are garbage."""
        with self._connect() as connection:
            return {str(row[0]) for row in connection.execute("SELECT chunk_id FROM revision_chunks")}

    def generation_chunks(self) -> list[Chunk]:
        """Chunks an index generation must hold: active and retained (rollback) revisions."""
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT c.chunk_id, c.text, c.metadata_json FROM revision_chunks c
                JOIN revisions r ON r.revision_id = c.revision_id
                WHERE r.state IN ('published', 'superseded')
                ORDER BY r.created_at, c.revision_id, c.ordinal
                """).fetchall()
        return [_chunk(*row) for row in rows]

    def retained_revisions(self, document_key: str) -> list[str]:
        """Superseded revisions kept for rollback, newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT revision_id FROM revisions WHERE document_key = ? AND state = 'superseded'
                ORDER BY deactivated_epoch DESC
                """,
                (document_key,),
            ).fetchall()
        return [str(row[0]) for row in rows]

    def stage_revision(
        self,
        document: Document,
        chunks: list[Chunk],
        parents: list[ParentSection] | None = None,
        *,
        raw_path: str | None = None,
    ) -> None:
        """Store a new immutable revision (`staged`). Its rows are invisible until `publish_revision`."""
        document_key = document.metadata["source_key"]
        revision_id = document.doc_id
        parent_rows = self._original_parent_rows(parents) if parents is not None else self._parent_rows(chunks)
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT document_key FROM revisions WHERE revision_id = ?", (revision_id,)
            ).fetchone()
            if existing is not None and existing[0] != document_key:
                raise ValueError("Revision ID belongs to a different document; nothing was staged.")
            active = connection.execute(
                "SELECT 1 FROM active_documents WHERE revision_id = ?", (revision_id,)
            ).fetchone()
            if active:
                raise ValueError(f"Revision {revision_id} is active and cannot be staged again.")
            self._delete_revision_rows(connection, revision_id)
            connection.execute(
                """
                INSERT INTO revisions(revision_id, document_key, title, source_path, source_type, metadata_json, state,
                    index_fingerprint, raw_path, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'staged', ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    document_key,
                    document.title,
                    document.source_path,
                    document.source_type,
                    json.dumps(document.metadata, ensure_ascii=False),
                    document.metadata.get("index_fingerprint"),
                    raw_path,
                    len(chunks),
                    utc_now(),
                ),
            )
            connection.executemany(
                "INSERT INTO revision_chunks(revision_id, chunk_id, ordinal, text, metadata_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        revision_id,
                        chunk.chunk_id,
                        ordinal,
                        chunk.text,
                        json.dumps(chunk.metadata.to_dict(), ensure_ascii=False),
                    )
                    for ordinal, chunk in enumerate(chunks)
                ],
            )
            connection.executemany(
                """
                INSERT INTO revision_parents(revision_id, parent_id, ordinal, title, section_title, page_number, text,
                    metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(revision_id, *row[:1], ordinal, *row[1:]) for ordinal, row in enumerate(parent_rows)],
            )
            self._journal(connection, document_key, revision_id, "stage", "ok", f"{len(chunks)} chunks")

    def mark_revision(
        self,
        revision_id: str,
        state: str,
        *,
        vector_digest: str | None = None,
        detail: str | None = None,
        only_from: frozenset[str] | set[str] | None = None,
    ) -> None:
        """Change a never-published revision's state (`only_from` guards the transition) and record a digest."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT state, document_key FROM revisions WHERE revision_id = ?", (revision_id,)
            ).fetchone()
            if row is None:
                return
            new_state = state if only_from is None or row[0] in only_from else row[0]
            connection.execute(
                "UPDATE revisions SET state = ?, vector_digest = COALESCE(?, vector_digest) WHERE revision_id = ?",
                (new_state, vector_digest, revision_id),
            )
            self._journal(connection, row[1], revision_id, state, "ok" if state != "failed" else "error", detail)

    def publish_revision(
        self, document_key: str, revision_id: str, expected_previous: str | None, *, generation: int | None = None
    ) -> int:
        """Compare-and-swap the document pointer; returns the new corpus epoch.

        With `generation`, the publish also fails when another index generation became active meanwhile (its
        vectors were written to the old generation).
        """
        with self._transaction() as connection:
            if generation is not None:
                active = connection.execute(
                    "SELECT generation FROM index_generations WHERE state = 'active'"
                ).fetchone()
                if active is not None and int(active[0]) != generation:
                    raise PublishConflict(
                        f"Index generation {active[0]} became active; revision {revision_id} was written to "
                        f"generation {generation} and was not published. Restart the service."
                    )
            row = connection.execute(
                "SELECT revision_id FROM active_documents WHERE document_key = ?", (document_key,)
            ).fetchone()
            current = str(row[0]) if row else None
            if current != expected_previous:
                raise PublishConflict(
                    f"Document {document_key} now points to {current}, not {expected_previous}; "
                    f"revision {revision_id} was not published."
                )
            revision = connection.execute(
                "SELECT state, document_key, raw_path, source_path FROM revisions WHERE revision_id = ?",
                (revision_id,),
            ).fetchone()
            if revision is None or revision[1] != document_key or revision[0] not in {"ready", "superseded"}:
                state = revision[0] if revision else "missing"
                raise ValueError(f"Revision {revision_id} cannot be published from state '{state}'.")
            epoch = self._next_epoch(connection)
            now = utc_now()
            if current is not None:
                connection.execute(
                    "UPDATE revisions SET state = 'superseded', deactivated_epoch = ? WHERE revision_id = ?",
                    (epoch, current),
                )
                connection.execute("UPDATE url_sources SET doc_id = ? WHERE doc_id = ?", (revision_id, current))
            connection.execute(
                "INSERT OR REPLACE INTO active_documents(document_key, revision_id, published_at, epoch) "
                "VALUES (?, ?, ?, ?)",
                (document_key, revision_id, now, epoch),
            )
            connection.execute(
                "UPDATE revisions SET state = 'published', published_at = ?, activated_epoch = ?, "
                "deactivated_epoch = NULL WHERE revision_id = ?",
                (now, epoch, revision_id),
            )
            raw_path, source_path = revision[2], revision[3]
            if raw_path and source_path:
                # Durable in the same commit: the raw file follows the pointer even after a crash.
                connection.execute(
                    "INSERT OR REPLACE INTO raw_activations(staged_path, target_path, doc_id) VALUES (?, ?, ?)",
                    (raw_path, str(Path(source_path).resolve()), revision_id),
                )
            self._journal(
                connection,
                document_key,
                revision_id,
                "publish",
                "ok",
                json.dumps({"epoch": epoch, "previous": current}),
            )
        return epoch

    def tombstone(self, revision_id: str) -> int | None:
        """Remove the active document whose revision is `revision_id`; its rows stay until garbage collection."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT document_key FROM active_documents WHERE revision_id = ?", (revision_id,)
            ).fetchone()
            if row is None:
                return None
            epoch = self._next_epoch(connection)
            connection.execute("DELETE FROM active_documents WHERE revision_id = ?", (revision_id,))
            connection.execute(
                "UPDATE revisions SET state = 'deleted', deactivated_epoch = ? WHERE revision_id = ?",
                (epoch, revision_id),
            )
            connection.execute("DELETE FROM url_sources WHERE doc_id = ?", (revision_id,))
            self._journal(connection, row[0], revision_id, "delete", "ok", json.dumps({"epoch": epoch}))
        return epoch

    def collectable_revisions(self, retention: int) -> list[dict]:
        """Never-published, deleted and superseded-beyond-retention revisions (readers' pins are checked later)."""
        with self._connect() as connection:
            active_keys = {str(row[0]) for row in connection.execute("SELECT document_key FROM active_documents")}
            rows = connection.execute("""
                SELECT revision_id, document_key, state, deactivated_epoch FROM revisions
                WHERE revision_id NOT IN (SELECT revision_id FROM active_documents)
                ORDER BY document_key, deactivated_epoch DESC
                """).fetchall()
        kept: dict[str, int] = {}
        collectable = []
        for revision_id, document_key, state, deactivated_epoch in rows:
            if state == "superseded" and document_key in active_keys and kept.get(document_key, 0) < retention:
                kept[document_key] = kept.get(document_key, 0) + 1
                continue
            if state == "published":
                continue
            collectable.append({"revision_id": revision_id, "state": state, "deactivated_epoch": deactivated_epoch})
        return collectable

    def purge_revisions(self, revision_ids: list[str]) -> None:
        """Delete inactive revisions' rows; their vector IDs and raw directories are queued for cleanup."""
        with self._transaction() as connection:
            for revision_id in revision_ids:
                if connection.execute(
                    "SELECT 1 FROM active_documents WHERE revision_id = ?", (revision_id,)
                ).fetchone():
                    continue
                row = connection.execute(
                    "SELECT document_key, raw_path FROM revisions WHERE revision_id = ?", (revision_id,)
                ).fetchone()
                connection.execute(
                    "INSERT OR IGNORE INTO vector_cleanup(chunk_id) SELECT chunk_id FROM revision_chunks "
                    "WHERE revision_id = ?",
                    (revision_id,),
                )
                if row is not None and row[1]:
                    connection.execute(
                        "INSERT OR IGNORE INTO raw_cleanup(path) VALUES (?)", (str(Path(row[1]).parent),)
                    )
                connection.execute("DELETE FROM raw_activations WHERE doc_id = ?", (revision_id,))
                self._delete_revision_rows(connection, revision_id)
                self._journal(connection, row[0] if row else None, revision_id, "gc", "ok")

    @staticmethod
    def _delete_revision_rows(connection: sqlite3.Connection, revision_id: str) -> None:
        connection.execute("DELETE FROM revision_parents WHERE revision_id = ?", (revision_id,))
        connection.execute("DELETE FROM revision_chunks WHERE revision_id = ?", (revision_id,))
        connection.execute("DELETE FROM revisions WHERE revision_id = ?", (revision_id,))

    @staticmethod
    def _original_parent_rows(parents: list[ParentSection]) -> list[tuple]:
        return [
            (
                parent.parent_id,
                parent.metadata.title,
                parent.metadata.section_title,
                parent.metadata.page_number,
                parent.text,
                json.dumps(parent.metadata.to_dict(), ensure_ascii=False),
            )
            for parent in parents
        ]

    @staticmethod
    def _parent_rows(chunks: list[Chunk]) -> list[tuple]:
        """Character chunker: a parent is rebuilt from its chunks' offsets."""
        grouped: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            if chunk.metadata.parent_id:
                grouped.setdefault(chunk.metadata.parent_id, []).append(chunk)
        return [
            (
                parent_id,
                section[0].metadata.title,
                section[0].metadata.section_title,
                section[0].metadata.page_number,
                merge_section_chunks(section),
                json.dumps(section[0].metadata.to_dict(), ensure_ascii=False),
            )
            for parent_id, section in grouped.items()
        ]

    # --- deferred cleanup queues ------------------------------------------------------------------------

    def pending_vector_deletions(self) -> list[str]:
        with self._connect() as connection:
            return [row[0] for row in connection.execute("SELECT chunk_id FROM vector_cleanup ORDER BY chunk_id")]

    def queue_vector_deletions(self, chunk_ids: list[str]) -> None:
        with self._transaction() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO vector_cleanup(chunk_id) VALUES (?)", [(key,) for key in chunk_ids]
            )

    def acknowledge_vector_deletions(self, chunk_ids: list[str]) -> None:
        with self._transaction() as connection:
            connection.executemany("DELETE FROM vector_cleanup WHERE chunk_id = ?", [(key,) for key in chunk_ids])

    def pending_raw_activations(self) -> list[dict]:
        with self._connect() as connection:
            return [
                {"staged_path": row[0], "target_path": row[1], "doc_id": row[2]}
                for row in connection.execute(
                    "SELECT staged_path, target_path, doc_id FROM raw_activations ORDER BY rowid"
                )
            ]

    def acknowledge_raw_activation(self, staged_path: str) -> None:
        with self._transaction() as connection:
            connection.execute("DELETE FROM raw_activations WHERE staged_path = ?", (staged_path,))

    def pending_raw_cleanup(self) -> list[str]:
        with self._connect() as connection:
            return [str(row[0]) for row in connection.execute("SELECT path FROM raw_cleanup ORDER BY path")]

    def acknowledge_raw_cleanup(self, path: str) -> None:
        with self._transaction() as connection:
            connection.execute("DELETE FROM raw_cleanup WHERE path = ?", (path,))

    def raw_paths(self) -> set[str]:
        with self._connect() as connection:
            return {
                str(row[0]) for row in connection.execute("SELECT raw_path FROM revisions WHERE raw_path IS NOT NULL")
            }

    # --- URL sources ------------------------------------------------------------------------------------

    def get_url_source(self, url: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT url, content_hash, doc_id, updated_at FROM url_sources WHERE url = ?", (url,)
            ).fetchone()
        if row is None:
            return None
        return {"url": str(row[0]), "content_hash": str(row[1]), "doc_id": str(row[2]), "updated_at": str(row[3])}

    def upsert_url_source(self, url: str, content_hash: str, doc_id: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO url_sources(url, content_hash, doc_id, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(url) DO UPDATE SET
                    content_hash = excluded.content_hash, doc_id = excluded.doc_id, updated_at = CURRENT_TIMESTAMP
                """,
                (url, content_hash, doc_id),
            )

    # --- index generations ------------------------------------------------------------------------------

    @staticmethod
    def _generation(row: tuple) -> Generation:
        return Generation(int(row[0]), IndexManifest.from_dict(json.loads(row[1])), str(row[2]), bool(row[3]))

    def generations(self) -> list[Generation]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT generation, manifest_json, state, assumed FROM index_generations ORDER BY generation"
            ).fetchall()
        return [self._generation(row) for row in rows]

    def active_generation(self) -> Generation | None:
        return next((generation for generation in self.generations() if generation.state == "active"), None)

    def building_generation(self) -> Generation | None:
        building = [generation for generation in self.generations() if generation.state == "building"]
        return building[-1] if building else None

    def ensure_generation(self, manifest: IndexManifest) -> Generation:
        """The active generation, or generation 1 for this manifest (`assumed` when revisions already exist)."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT generation, manifest_json, state, assumed FROM index_generations WHERE state = 'active'"
            ).fetchone()
            if row is not None:
                return self._generation(row)
            assumed = connection.execute("SELECT 1 FROM revisions LIMIT 1").fetchone() is not None
            number = int(connection.execute("SELECT COALESCE(MAX(generation), 0) FROM index_generations").fetchone()[0])
            number += 1
            now = utc_now()
            connection.execute(
                "INSERT INTO index_generations(generation, manifest_json, state, assumed, created_at, activated_at) "
                "VALUES (?, ?, 'active', ?, ?, ?)",
                (number, json.dumps(manifest.to_dict()), int(assumed), now, now),
            )
            self._journal(
                connection, None, None, "generation", "ok", json.dumps({"generation": number, "assumed": assumed})
            )
        return Generation(number, manifest, "active", assumed)

    def create_generation(self, manifest: IndexManifest) -> Generation:
        with self._transaction() as connection:
            number = int(connection.execute("SELECT COALESCE(MAX(generation), 1) FROM index_generations").fetchone()[0])
            number += 1
            connection.execute(
                "INSERT INTO index_generations(generation, manifest_json, state, created_at) VALUES (?, ?, 'building', ?)",
                (number, json.dumps(manifest.to_dict()), utc_now()),
            )
            self._journal(connection, None, None, "generation", "ok", json.dumps({"building": number}))
        return Generation(number, manifest, "building", False)

    def mark_generation(self, number: int, state: str) -> None:
        with self._transaction() as connection:
            connection.execute("UPDATE index_generations SET state = ? WHERE generation = ?", (state, number))

    def activate_generation(self, number: int, missing=None) -> int:
        """Make a built generation active. `missing(chunk_ids) -> set` runs inside the transaction, so no
        revision can be published between the check and the switch."""
        with self._transaction() as connection:
            row = connection.execute("SELECT state FROM index_generations WHERE generation = ?", (number,)).fetchone()
            if row is None or row[0] != "building":
                raise ValueError(f"Generation {number} is not a built generation ({row[0] if row else 'missing'}).")
            if missing is not None:
                needed = [str(chunk_id) for (chunk_id,) in connection.execute("""
                        SELECT c.chunk_id FROM revision_chunks c JOIN revisions r ON r.revision_id = c.revision_id
                        WHERE r.state IN ('published', 'superseded')
                        """)]
                absent = missing(needed)
                if absent:
                    raise ValueError(
                        f"Generation {number} is missing {len(absent)} of {len(needed)} vectors; run "
                        "`python -m scripts.migrate_index rebuild --resume` first."
                    )
            connection.execute("UPDATE index_generations SET state = 'retired' WHERE state = 'active'")
            connection.execute(
                "UPDATE index_generations SET state = 'active', activated_at = ? WHERE generation = ?",
                (utc_now(), number),
            )
            epoch = self._next_epoch(connection)
            self._journal(connection, None, None, "generation", "ok", json.dumps({"active": number, "epoch": epoch}))
        return epoch
