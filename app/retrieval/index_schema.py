"""SQLite schema v2 for versioned documents, and the migration from the v1 (one row per document) schema.

v1 kept `documents`, `chunks` and `parent_sections` tables and replaced rows in place. v2 keeps immutable
revisions and a pointer per logical document; the three v1 names become read-only views of the active data so
ad-hoc queries and older tools keep working.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from app.ingestion.identity import source_key

SCHEMA_VERSION = 2

TABLES = """
CREATE TABLE IF NOT EXISTS index_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS revisions (
    revision_id TEXT PRIMARY KEY,
    document_key TEXT NOT NULL,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_type TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    state TEXT NOT NULL,
    index_fingerprint TEXT,
    raw_path TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    vector_digest TEXT,
    created_at TEXT NOT NULL,
    published_at TEXT,
    activated_epoch INTEGER,
    deactivated_epoch INTEGER
);
CREATE INDEX IF NOT EXISTS revisions_by_document ON revisions(document_key);
CREATE TABLE IF NOT EXISTS revision_chunks (
    revision_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (revision_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS revision_chunks_by_chunk ON revision_chunks(chunk_id);
CREATE TABLE IF NOT EXISTS revision_parents (
    revision_id TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    title TEXT NOT NULL,
    section_title TEXT,
    page_number INTEGER,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (revision_id, parent_id)
);
CREATE TABLE IF NOT EXISTS active_documents (
    document_key TEXT PRIMARY KEY,
    revision_id TEXT NOT NULL UNIQUE,
    published_at TEXT NOT NULL,
    epoch INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS index_generations (
    generation INTEGER PRIMARY KEY,
    manifest_json TEXT NOT NULL,
    state TEXT NOT NULL,
    assumed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    activated_at TEXT
);
CREATE TABLE IF NOT EXISTS ingest_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    document_key TEXT,
    revision_id TEXT,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS url_sources (
    url TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS vector_cleanup (chunk_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS raw_activations (
    staged_path TEXT PRIMARY KEY,
    target_path TEXT NOT NULL,
    doc_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS raw_cleanup (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS document_access (
    document_key TEXT PRIMARY KEY,
    groups_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

VIEWS = """
CREATE VIEW IF NOT EXISTS documents AS
    SELECT r.revision_id AS doc_id, r.title, r.source_path, r.source_type, r.metadata_json, a.document_key
    FROM active_documents a JOIN revisions r ON r.revision_id = a.revision_id;
CREATE VIEW IF NOT EXISTS chunks AS
    SELECT c.chunk_id, c.revision_id AS doc_id, c.text, c.metadata_json
    FROM active_documents a JOIN revision_chunks c ON c.revision_id = a.revision_id;
CREATE VIEW IF NOT EXISTS parent_sections AS
    SELECT p.parent_id, p.revision_id AS doc_id, p.title, p.section_title, p.page_number, p.text, p.metadata_json
    FROM active_documents a JOIN revision_parents p ON p.revision_id = a.revision_id;
"""

LEGACY_TABLES = ("documents", "chunks", "parent_sections")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def object_types(connection: sqlite3.Connection) -> dict[str, str]:
    return {name: kind for name, kind in connection.execute("SELECT name, type FROM sqlite_master")}


def schema_version(connection: sqlite3.Connection) -> int:
    """2 for this schema, 1 for the old one, 0 for an empty database."""
    objects = object_types(connection)
    if objects.get("index_state") == "table":
        row = connection.execute("SELECT value FROM index_state WHERE key = 'schema_version'").fetchone()
        if row is not None:
            return int(row[0])
    if any(objects.get(name) == "table" for name in LEGACY_TABLES):
        return 1
    return 0


def create_schema(connection: sqlite3.Connection) -> None:
    # One statement at a time: `executescript` would commit the caller's transaction first.
    for statement in (TABLES + VIEWS).split(";"):
        if statement.strip():
            connection.execute(statement)
    connection.execute("INSERT OR IGNORE INTO index_state(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
    connection.execute("INSERT OR IGNORE INTO index_state(key, value) VALUES ('epoch', '0')")


def backup_database(path: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = path.with_name(f"{path.name}.v1-backup-{stamp}")
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    return target


def plan_v1_migration(connection: sqlite3.Connection) -> dict:
    """Read-only: how v1 rows map to v2 revisions. Documents sharing a source are never merged."""
    objects = object_types(connection)

    def rows(sql: str, table: str) -> list[tuple]:
        return connection.execute(sql).fetchall() if objects.get(table) == "table" else []

    documents = rows(
        "SELECT doc_id, title, source_path, source_type, metadata_json FROM documents ORDER BY rowid", "documents"
    )
    chunk_counts: dict[str, int] = {}
    for (doc_id,) in rows("SELECT doc_id FROM chunks", "chunks"):
        chunk_counts[doc_id] = chunk_counts.get(doc_id, 0) + 1
    parents = rows("SELECT doc_id FROM parent_sections", "parent_sections")

    by_key: dict[str, list[str]] = {}
    entries = []
    known = set()
    for doc_id, title, source_path, source_type, metadata_json in documents:
        metadata = _json(metadata_json)
        key = metadata.get("source_key") or source_key(source_path, source_type, metadata)
        by_key.setdefault(key, []).append(doc_id)
        known.add(doc_id)
        entries.append(
            {
                "doc_id": doc_id,
                "revision_id": doc_id,
                "document_key": key,
                "title": title,
                "source_path": source_path,
                "source_type": source_type,
                "chunks": chunk_counts.get(doc_id, 0),
            }
        )
    # The newest upload keeps the source key; older ones with the same source stay separate documents.
    conflicts = []
    for key, doc_ids in by_key.items():
        if len(doc_ids) > 1:
            conflicts.append({"document_key": key, "doc_ids": doc_ids, "kept_key": doc_ids[-1]})
            for entry in entries:
                if entry["document_key"] == key and entry["doc_id"] != doc_ids[-1]:
                    entry["document_key"] = f"{key}#legacy-{entry['doc_id']}"
    orphans = sorted(doc_id for doc_id in chunk_counts if doc_id not in known)
    for doc_id in orphans:
        entries.append(
            {
                "doc_id": doc_id,
                "revision_id": doc_id,
                "document_key": f"legacy-orphan:{doc_id}",
                "title": doc_id,
                "source_path": "",
                "source_type": "unknown",
                "chunks": chunk_counts[doc_id],
            }
        )
    return {
        "schema_version": 1,
        "documents": len(documents),
        "chunks": sum(chunk_counts.values()),
        "parents": len(parents),
        "orphan_chunk_documents": orphans,
        "mapping": entries,
        "conflicts": conflicts,
    }


def apply_v1_migration(connection: sqlite3.Connection, plan: dict) -> None:
    """Runs inside the caller's transaction; vector point IDs (chunk IDs) are reused unchanged."""
    now = utc_now()
    objects = object_types(connection)
    for name in LEGACY_TABLES:
        if objects.get(name) == "table":
            connection.execute(f"ALTER TABLE {name} RENAME TO legacy_{name}")
    create_schema(connection)
    legacy = object_types(connection)
    metadata_by_doc = {}
    if legacy.get("legacy_documents") == "table":
        metadata_by_doc = {
            doc_id: metadata_json
            for doc_id, metadata_json in connection.execute("SELECT doc_id, metadata_json FROM legacy_documents")
        }
    for entry in plan["mapping"]:
        doc_id = entry["doc_id"]
        metadata = _json(metadata_by_doc.get(doc_id, "{}"))
        metadata.setdefault("source_key", entry["document_key"].split("#legacy-")[0])
        connection.execute(
            """
            INSERT INTO revisions(revision_id, document_key, title, source_path, source_type, metadata_json, state,
                index_fingerprint, chunk_count, created_at, published_at, activated_epoch)
            VALUES (?, ?, ?, ?, ?, ?, 'published', 'legacy-v1', ?, ?, ?, 1)
            """,
            (
                doc_id,
                entry["document_key"],
                entry["title"],
                entry["source_path"],
                entry["source_type"],
                json.dumps(metadata, ensure_ascii=False),
                entry["chunks"],
                now,
                now,
            ),
        )
        connection.execute(
            "INSERT INTO active_documents(document_key, revision_id, published_at, epoch) VALUES (?, ?, ?, 1)",
            (entry["document_key"], doc_id, now),
        )
    if legacy.get("legacy_chunks") == "table":
        connection.execute("""
            INSERT INTO revision_chunks(revision_id, chunk_id, ordinal, text, metadata_json)
            SELECT doc_id, chunk_id, rowid, text, metadata_json FROM legacy_chunks
            """)
    if legacy.get("legacy_parent_sections") == "table":
        connection.execute("""
            INSERT INTO revision_parents(revision_id, parent_id, ordinal, title, section_title, page_number, text,
                metadata_json)
            SELECT doc_id, parent_id, rowid, title, section_title, page_number, text, metadata_json
            FROM legacy_parent_sections WHERE doc_id IN (SELECT revision_id FROM revisions)
            """)
    for name in LEGACY_TABLES:
        connection.execute(f"DROP TABLE IF EXISTS legacy_{name}")
    connection.execute("UPDATE index_state SET value = '1' WHERE key = 'epoch'")
    connection.execute(
        "INSERT INTO ingest_journal(at, stage, status, detail) VALUES (?, 'migrate', 'ok', ?)",
        (now, json.dumps({key: plan[key] for key in ("documents", "chunks", "parents", "conflicts")})),
    )


def _json(value: str | None) -> dict:
    try:
        loaded = json.loads(value or "{}")
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}
