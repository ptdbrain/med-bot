"""Versioned ingest: staging, compare-and-swap publication, failure injection, recovery, rollback and GC."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import closing
from unittest.mock import patch

import pytest

from app.rag.service import RAGService
from app.retrieval.publication import IndexPublisher, PublishConflict
from app.retrieval.vector_store import QdrantVectorStore
from app.schemas.document import Chunk, ChunkMetadata
from tests.rag_helpers import FakeQdrant, HashEmbedding, SimulatedCrash, index_settings

LIVE_QDRANT = os.getenv("QDRANT_LIVE") == "1"
LIVE_COLLECTIONS: list[str] = []
OLD = b"# Enzymes\n\nAlphaenzyme is the old marker. It explains substrate binding."
NEW = b"# Part one\n\nBetaenzyme is the new marker, first part.\n\n# Part two\n\nBetaenzyme second part of the marker."
STORE_KINDS = ["memory", "dense", "qdrant"]


@pytest.fixture(autouse=True)
def _drop_live_collections():
    yield
    while LIVE_COLLECTIONS:
        import requests

        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        requests.delete(f"{url}/collections/{LIVE_COLLECTIONS.pop()}", timeout=10)


class Harness:
    """Starts (and restarts) services over one data directory and one vector backend.

    The "qdrant" kind uses an in-process fake, or a real server (unique collection) with QDRANT_LIVE=1.
    """

    def __init__(self, root, kind: str, **overrides) -> None:
        self.kind = kind
        self.embedding = HashEmbedding(16, "hash-a")
        self.qdrant = FakeQdrant()
        extra = {"vector_store_provider": "sqlite-dense", "embedding_dimension": 16} if kind == "dense" else {}
        if kind == "qdrant":
            extra = {"vector_store_provider": "qdrant", "embedding_dimension": 16}
        self.settings = index_settings(root, **{**extra, **overrides})
        self.collection = f"medtutor_test_{uuid.uuid4().hex[:8]}"
        if kind == "qdrant" and LIVE_QDRANT:
            LIVE_COLLECTIONS.append(self.collection)

    def start(self) -> RAGService:
        if self.kind == "memory":
            return RAGService(self.settings)
        if self.kind == "dense":
            return RAGService(self.settings, embedding_provider=self.embedding)
        if LIVE_QDRANT:
            url = os.getenv("QDRANT_URL", "http://localhost:6333")
            store = QdrantVectorStore(url, self.collection, self.embedding, 16, write_batch_size=1)
        else:
            store = QdrantVectorStore(
                "http://qdrant.test:6333", self.collection, self.embedding, 16, session=self.qdrant, write_batch_size=1
            )
        return RAGService(self.settings, embedding_provider=self.embedding, vector_store=store)


def store_ids(service: RAGService) -> set[str]:
    return service.vector_store.store.existing_chunk_ids()


def known_ids(service: RAGService) -> set[str]:
    return service.metadata_store.known_chunk_ids()


def revisions_found(service: RAGService, query: str, mode: str = "hybrid") -> set[str]:
    return {result.chunk.metadata.doc_id for result in service.retrieve(query, rag_mode=mode, top_k=5)}


def hits(service: RAGService, query: str, mode: str = "hybrid") -> set[str]:
    """Revisions whose returned text contains the term (dense search also returns unrelated nearest neighbours)."""
    return {
        result.chunk.metadata.doc_id
        for result in service.retrieve(query, rag_mode=mode, top_k=5)
        if query.lower() in result.chunk.text.lower()
    }


def assert_only_old_visible(service: RAGService, root, old) -> None:
    assert [doc["doc_id"] for doc in service.list_documents()] == [old.doc_id]
    for mode in ("naive", "hybrid", "parent_child"):
        assert hits(service, "Alphaenzyme", mode) == {old.doc_id}
        assert hits(service, "Betaenzyme", mode) == set()
    assert (root / "raw" / "notes.md").read_bytes() == OLD


def assert_consistent(service: RAGService) -> None:
    assert store_ids(service) == known_ids(service)
    assert service.metadata_store.pending_vector_deletions() == []
    assert service.metadata_store.pending_raw_activations() == []
    assert not {"staged", "ready", "failed"} & set(service.metadata_store.revision_states().values())


def fail_second_add(service: RAGService):
    store = service.vector_store.store
    original = store.add_chunks
    calls = {"count": 0}

    def flaky(chunks):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("injected failure on the second batch")
        return original(chunks)

    return patch.object(store, "add_chunks", side_effect=flaky)


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_publish_switches_revision_and_rollback_restores_previous(tmp_path, kind):
    service = Harness(tmp_path, kind).start()
    old = service.ingest_file("notes.md", OLD)
    new = service.ingest_file("notes.md", NEW)

    assert new.status == "published"
    assert new.previous_revision_id == old.doc_id
    assert new.document_key == old.document_key
    assert hits(service, "Betaenzyme") == {new.doc_id}
    assert hits(service, "Alphaenzyme") == set()
    assert service.metadata_store.revision_states()[old.doc_id] == "superseded"

    rolled = service.rollback_document(new.doc_id)

    assert rolled.revision_id == old.doc_id
    assert_only_old_visible(service, tmp_path, old)
    assert service.metadata_store.revision_states()[new.doc_id] == "superseded"
    assert_consistent(service)


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_embedding_failure_keeps_previous_revision(tmp_path, kind):
    harness = Harness(tmp_path, kind)
    service = harness.start()
    old = service.ingest_file("notes.md", OLD)

    with (
        patch.object(service.vector_store.store, "add_chunks", side_effect=RuntimeError("embedding offline")),
        pytest.raises(RuntimeError, match="embedding offline"),
    ):
        service.ingest_file("notes.md", NEW)

    assert_only_old_visible(service, tmp_path, old)
    assert_consistent(service)


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_second_batch_failure_keeps_previous_revision_and_retry_does_not_duplicate(tmp_path, kind):
    harness = Harness(tmp_path, kind, dense_write_batch_size=1)
    service = harness.start()
    old = service.ingest_file("notes.md", OLD)

    with fail_second_add(service), pytest.raises(RuntimeError, match="second batch"):
        service.ingest_file("notes.md", NEW)

    assert_only_old_visible(service, tmp_path, old)
    assert_consistent(service)
    retried = service.ingest_file("notes.md", NEW)
    again = service.ingest_file("notes.md", NEW)

    assert again.status == "unchanged"
    assert again.doc_id == retried.doc_id
    assert hits(service, "Betaenzyme") == {retried.doc_id}
    assert_consistent(service)
    assert len(store_ids(service)) == len(service.metadata_store.revision_chunk_ids(old.doc_id)) + retried.chunks_added


@pytest.mark.skipif(LIVE_QDRANT, reason="injects HTTP failures into the in-process fake")
def test_qdrant_http_failure_on_second_upsert_keeps_previous_revision(tmp_path):
    harness = Harness(tmp_path, "qdrant", dense_write_batch_size=1)
    service = harness.start()
    old = service.ingest_file("notes.md", OLD)
    upserts = {"count": 0}

    def second_upsert(method, path, body):
        if method == "PUT" and path == "points":
            upserts["count"] += 1
            return upserts["count"] == 2
        return False

    harness.qdrant.fail = second_upsert
    with pytest.raises(RuntimeError, match="Qdrant upsert"):
        service.ingest_file("notes.md", NEW)
    harness.qdrant.fail = None

    assert_only_old_visible(service, tmp_path, old)
    assert_consistent(service)


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_metadata_commit_failure_keeps_previous_revision(tmp_path, kind):
    service = Harness(tmp_path, kind).start()
    old = service.ingest_file("notes.md", OLD)

    with (
        patch.object(service.metadata_store, "publish_revision", side_effect=sqlite3.OperationalError("disk I/O")),
        pytest.raises(sqlite3.OperationalError),
    ):
        service.ingest_file("notes.md", NEW)

    assert_only_old_visible(service, tmp_path, old)
    assert_consistent(service)


@pytest.mark.parametrize("kind", STORE_KINDS)
@pytest.mark.parametrize("stage", ["index", "verify", "publish", "collect_garbage"])
def test_crash_at_each_stage_recovers_on_restart(tmp_path, kind, stage):
    harness = Harness(tmp_path, kind)
    service = harness.start()
    old = service.ingest_file("notes.md", OLD)

    with patch.object(IndexPublisher, stage, side_effect=SimulatedCrash(stage)), pytest.raises(SimulatedCrash):
        service.ingest_file("notes.md", NEW)

    restarted = harness.start()
    if stage == "collect_garbage":
        [active] = restarted.list_documents()
        assert hits(restarted, "Betaenzyme") == {active["doc_id"]}
        assert (tmp_path / "raw" / "notes.md").read_bytes() == NEW
    else:
        assert_only_old_visible(restarted, tmp_path, old)
    assert_consistent(restarted)
    revision_dirs = {path.name for path in (tmp_path / "raw" / ".revisions").iterdir()}
    assert revision_dirs <= set(restarted.metadata_store.revision_states())

    retried = restarted.ingest_file("notes.md", NEW)
    assert hits(restarted, "Betaenzyme") == {retried.doc_id}
    assert_consistent(restarted)


def test_compare_and_swap_loser_cannot_remove_the_winner(tmp_path):
    service = RAGService(index_settings(tmp_path, index_revision_retention=0))
    base = service.ingest_file("notes.md", OLD)
    publisher = service.pipeline.publisher
    first = service.pipeline.prepare_file("notes.md", b"Gammaenzyme belongs to the winning revision.")
    second = service.pipeline.prepare_file("notes.md", b"Deltaenzyme belongs to the losing revision.")
    for prepared in (first, second):
        revision = publisher.stage(prepared.document, prepared.chunks, prepared.parents, raw_content=prepared.raw)
        publisher.index(revision)
        publisher.verify(revision)

    publisher.publish(base.document_key, first.document.doc_id, expected_previous=base.doc_id)
    with pytest.raises(PublishConflict):
        publisher.publish(base.document_key, second.document.doc_id, expected_previous=base.doc_id)
    publisher.collect_garbage()

    assert [doc["doc_id"] for doc in service.list_documents()] == [first.document.doc_id]
    assert hits(service, "Gammaenzyme") == {first.document.doc_id}
    assert hits(service, "Deltaenzyme") == set()
    assert set(service.metadata_store.revision_chunk_ids(first.document.doc_id)) <= store_ids(service)
    assert second.document.doc_id not in service.metadata_store.revision_states()
    assert (tmp_path / "raw" / "notes.md").read_bytes() == b"Gammaenzyme belongs to the winning revision."
    assert_consistent(service)


def _revision_text(index: int) -> bytes:
    return (
        f"# Notes\n\nSharedterm appears in every revision. Marker{index} identifies revision {index}.\n\n"
        f"# More\n\nSharedterm again in the second section of revision {index}."
    ).encode()


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_concurrent_readers_never_see_mixed_or_stale_revisions(tmp_path, kind):
    service = Harness(tmp_path, kind).start()
    service.ingest_file("notes.md", _revision_text(0))
    stop = threading.Event()
    problems: list[object] = []
    queries = {"count": 0}

    def reader() -> None:
        while not stop.is_set():
            try:
                for mode in ("naive", "hybrid", "parent_child"):
                    revisions = revisions_found(service, "Sharedterm", mode)
                    queries["count"] += 1
                    if len(revisions) != 1:
                        problems.append(("mixed or empty", mode, revisions))
            except Exception as exc:  # noqa: BLE001 - any error in a reader thread must fail the test
                problems.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        for index in range(1, 7):
            published = service.ingest_file("notes.md", _revision_text(index))
            assert hits(service, "Sharedterm") == {published.doc_id}
            assert hits(service, f"Marker{index}") == {published.doc_id}
    finally:
        stop.set()
        for thread in threads:
            thread.join()

    assert problems == []
    assert queries["count"] > 0
    assert_consistent(service)


def test_pinned_reader_keeps_its_revision_and_parents_until_released(tmp_path):
    service = RAGService(index_settings(tmp_path, index_revision_retention=0))
    old = service.ingest_file("notes.md", _revision_text(1))

    with service.metadata_store.reader():
        children = service.hybrid_rag.retrieve("Sharedterm", top_k=2)
        writer = threading.Thread(target=service.ingest_file, args=("notes.md", _revision_text(2)))
        writer.start()
        writer.join()
        parents = service.metadata_store.expand_parent_results(children, top_k=2)
        pinned_ids = {chunk.metadata.doc_id for chunk in service.metadata_store.list_chunks()}
        assert old.doc_id in service.metadata_store.revision_states()

    assert pinned_ids == {old.doc_id}
    assert parents and all("revision 1" in parent.chunk.text for parent in parents)
    assert hits(service, "Sharedterm") != {old.doc_id}
    service.pipeline.publisher.collect_garbage()
    assert old.doc_id not in service.metadata_store.revision_states()
    assert_consistent(service)


def test_retention_keeps_configured_previous_revisions(tmp_path):
    service = RAGService(index_settings(tmp_path, index_revision_retention=1))
    first = service.ingest_file("notes.md", _revision_text(1))
    second = service.ingest_file("notes.md", _revision_text(2))
    third = service.ingest_file("notes.md", _revision_text(3))

    states = service.metadata_store.revision_states()
    assert states == {second.doc_id: "superseded", third.doc_id: "published"}
    assert first.doc_id not in {path.name for path in (tmp_path / "raw" / ".revisions").iterdir()}
    assert_consistent(service)

    assert service.rollback_document(third.document_key).revision_id == second.doc_id
    assert hits(service, "Marker2") == {second.doc_id}
    assert (tmp_path / "raw" / "notes.md").read_bytes() == _revision_text(2)
    assert service.rollback_document(second.doc_id).revision_id == third.doc_id
    assert hits(service, "Marker3") == {third.doc_id}


def test_rollback_without_a_retained_revision_fails_clearly(tmp_path):
    service = RAGService(index_settings(tmp_path))
    only = service.ingest_file("notes.md", OLD)

    with pytest.raises(ValueError, match="no retained revision"):
        service.rollback_document(only.doc_id)
    assert hits(service, "Alphaenzyme") == {only.doc_id}


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_delete_tombstones_then_purges_vectors_rows_and_raw(tmp_path, kind):
    harness = Harness(tmp_path, kind)
    service = harness.start()
    gone = service.ingest_file("notes.md", OLD)
    service.ingest_file("notes.md", NEW)
    kept = service.ingest_file("other.md", b"Kappaenzyme stays indexed.")
    [current] = [doc for doc in service.list_documents() if doc["document_key"] == gone.document_key]

    assert service.delete_document(current["doc_id"])
    assert not service.delete_document(current["doc_id"])

    assert [doc["doc_id"] for doc in service.list_documents()] == [kept.doc_id]
    assert hits(service, "Betaenzyme") == set() and hits(service, "Alphaenzyme") == set()
    assert not (tmp_path / "raw" / "notes.md").exists()
    assert set(service.metadata_store.revision_states()) == {kept.doc_id}
    assert_consistent(service)
    restarted = harness.start()
    assert hits(restarted, "Kappaenzyme") == {kept.doc_id}
    assert_consistent(restarted)


def test_deleting_a_superseded_revision_id_is_not_found(tmp_path):
    service = RAGService(index_settings(tmp_path))
    old = service.ingest_file("notes.md", OLD)
    new = service.ingest_file("notes.md", NEW)

    assert not service.delete_document(old.doc_id)
    assert [doc["doc_id"] for doc in service.list_documents()] == [new.doc_id]


def test_check_index_reports_retained_vectors_separately(tmp_path):
    from scripts.check_index import inspect_index

    settings = index_settings(tmp_path)
    service = RAGService(settings)
    old = service.ingest_file("notes.md", OLD)
    service.ingest_file("notes.md", NEW)
    service.ingest_file("other.md", b"Kappaenzyme stays indexed.")

    report = inspect_index(settings.metadata_db_path, settings.dense_index_path, settings.index_path, "memory")

    assert report["passed"], report
    assert report["metadata_chunks"] == report["active_vectors"] == service.metadata_store.count_chunks()
    assert report["retained_vectors"] == len(service.metadata_store.revision_chunk_ids(old.doc_id))
    service.vector_store.store.delete_chunks(sorted(service.metadata_store.revision_chunk_ids(old.doc_id)))
    service.vector_store.store.add_chunks([_legacy_chunk("md-ghost", "Ghost vector.", "ghost.md")])
    broken = inspect_index(settings.metadata_db_path, settings.dense_index_path, settings.index_path, "memory")
    assert broken["orphan_vectors"] == ["md-ghost-chunk-0"] and not broken["passed"]


def test_unchanged_reingest_repairs_missing_vectors_without_new_revision(tmp_path):
    service = RAGService(index_settings(tmp_path))
    first = service.ingest_file("notes.md", NEW)
    service.vector_store.store.delete_chunks(sorted(store_ids(service))[:1])

    again = service.ingest_file("notes.md", NEW)

    assert again.status == "unchanged"
    assert again.doc_id == first.doc_id
    assert again.epoch == first.epoch
    assert_consistent(service)


def test_ingest_result_and_document_rows_carry_revision_fields(tmp_path):
    service = RAGService(index_settings(tmp_path))
    result = service.ingest_file("notes.md", OLD)
    [row] = service.list_documents()

    assert result.revision_id == result.doc_id
    assert result.previous_revision_id is None
    assert result.epoch >= 1
    assert row["document_key"] == result.document_key
    assert row["revision_id"] == result.doc_id
    assert row["published_at"]


# --- schema v1 -> v2 migration ---------------------------------------------------------------------------


def _legacy_chunk(doc_id: str, text: str, source_path: str, index: int = 0) -> Chunk:
    metadata = ChunkMetadata(
        doc_id=doc_id,
        source_path=source_path,
        source_type="md",
        title="Legacy notes",
        created_at="2026-01-01T00:00:00+00:00",
        hash=f"{doc_id}-{index}",
        section_title="Legacy",
        parent_id=f"parent-{doc_id}",
    )
    return Chunk(chunk_id=f"{doc_id}-chunk-{index}", text=text, metadata=metadata)


def make_v1_index(root) -> list[Chunk]:
    """A metadata.db written by the previous schema plus the memory vector file that matches it."""
    from app.retrieval.vector_store import InMemoryVectorStore

    indexes = root / "indexes"
    indexes.mkdir(parents=True)
    notes = str(root / "raw" / "notes.md")
    shared = str(root / "raw" / "shared.md")
    rows = [
        ("md-legacy1", notes, "Lambdaenzyme legacy marker for notes."),
        ("md-legacy2", shared, "Muenzyme legacy marker uploaded first."),
        ("md-legacy3", shared, "Nuenzyme legacy marker uploaded second."),
    ]
    chunks = [_legacy_chunk(doc_id, text, path) for doc_id, path, text in rows]
    with closing(sqlite3.connect(indexes / "metadata.db")) as connection:
        connection.executescript("""
            CREATE TABLE documents (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, source_path TEXT NOT NULL,
                source_type TEXT NOT NULL, metadata_json TEXT NOT NULL);
            CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, text TEXT NOT NULL,
                metadata_json TEXT NOT NULL);
            CREATE TABLE parent_sections (parent_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, title TEXT NOT NULL,
                section_title TEXT, page_number INTEGER, text TEXT NOT NULL, metadata_json TEXT NOT NULL);
            CREATE TABLE url_sources (url TEXT PRIMARY KEY, content_hash TEXT NOT NULL, doc_id TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE vector_cleanup (chunk_id TEXT PRIMARY KEY);
            CREATE TABLE raw_activations (staged_path TEXT PRIMARY KEY, target_path TEXT NOT NULL,
                doc_id TEXT NOT NULL);
            """)
        for chunk in chunks:
            metadata = chunk.metadata
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (metadata.doc_id, metadata.title, metadata.source_path, "md", json.dumps({"created_at": "x"})),
            )
            connection.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                (chunk.chunk_id, metadata.doc_id, chunk.text, json.dumps(metadata.to_dict())),
            )
            connection.execute(
                "INSERT INTO parent_sections VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    metadata.parent_id,
                    metadata.doc_id,
                    metadata.title,
                    "Legacy",
                    None,
                    chunk.text,
                    json.dumps(metadata.to_dict()),
                ),
            )
        connection.commit()
    InMemoryVectorStore(indexes / "vector_store.json").add_chunks(chunks)
    return chunks


def test_v1_index_is_refused_until_migrated_with_backup(tmp_path):
    from app.retrieval.metadata_store import IndexMigrationRequired

    make_v1_index(tmp_path)
    database = tmp_path / "indexes" / "metadata.db"
    before = database.read_bytes()

    with pytest.raises(IndexMigrationRequired, match="migrate_index migrate"):
        RAGService(index_settings(tmp_path))

    assert database.read_bytes() == before
    assert not list((tmp_path / "indexes").glob("metadata.db.v1-backup-*"))


def test_v1_index_is_migrated_with_backup_reusing_vectors_and_keeping_conflicts(tmp_path):
    from scripts.migrate_index import migrate_database

    make_v1_index(tmp_path)
    database = tmp_path / "indexes" / "metadata.db"
    vectors_before = (tmp_path / "indexes" / "vector_store.json").read_bytes()

    report = migrate_database(database)

    backups = list((tmp_path / "indexes").glob("metadata.db.v1-backup-*"))
    assert len(backups) == 1 and report["backup"] == str(backups[0])
    assert report["conflicts"] and report["documents"] == 3
    with closing(sqlite3.connect(backups[0])) as connection:
        assert connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 3
    service = RAGService(index_settings(tmp_path))
    rows = {row["doc_id"]: row for row in service.list_documents()}
    assert set(rows) == {"md-legacy1", "md-legacy2", "md-legacy3"}
    assert len({row["document_key"] for row in rows.values()}) == 3
    assert sum("#legacy-" in row["document_key"] for row in rows.values()) == 1
    assert hits(service, "Lambdaenzyme") == {"md-legacy1"}
    assert hits(service, "Nuenzyme", "parent_child") == {"md-legacy3"}
    assert (tmp_path / "indexes" / "vector_store.json").read_bytes() == vectors_before

    assert migrate_database(database)["migrated"] is False
    assert len(list((tmp_path / "indexes").glob("metadata.db.v1-backup-*"))) == 1

    replaced = service.ingest_file("notes.md", b"Xienzyme replaces the legacy notes.")
    keys = {row["document_key"] for row in service.list_documents()}
    assert len(keys) == 3
    assert replaced.previous_revision_id == "md-legacy1"
    assert hits(service, "Lambdaenzyme") == set()
    assert_consistent(service)


def test_migrate_dry_run_reports_mapping_without_writing(tmp_path):
    from scripts.migrate_index import plan_migration

    make_v1_index(tmp_path)
    database = tmp_path / "indexes" / "metadata.db"
    before = database.read_bytes()

    plan = plan_migration(database)

    assert plan["schema_version"] == 1
    assert plan["documents"] == 3 and plan["chunks"] == 3 and plan["parents"] == 3
    assert {row["revision_id"] for row in plan["mapping"]} == {"md-legacy1", "md-legacy2", "md-legacy3"}
    [conflict] = plan["conflicts"]
    assert set(conflict["doc_ids"]) == {"md-legacy2", "md-legacy3"}
    assert database.read_bytes() == before
    assert not list((tmp_path / "indexes").glob("metadata.db.v1-backup-*"))


# --- generations (embedding change) --------------------------------------------------------------------


def test_rebuild_then_activate_switches_generation_and_resume_skips_existing(tmp_path):
    from app.retrieval.index_manifest import IndexCompatibilityError
    from scripts.migrate_index import activate_generation, rebuild_generation

    settings = index_settings(tmp_path, vector_store_provider="sqlite-dense", embedding_dimension=16)
    service = RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a"))
    service.ingest_file("notes.md", NEW)
    service.ingest_file("other.md", b"Kappaenzyme in another document.")
    total = len(service.metadata_store.known_chunk_ids())

    failing = HashEmbedding(16, "hash-b")
    failing.fail_on_call = 2
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        rebuild_generation(settings, failing, batch_size=1)
    resumed_model = HashEmbedding(16, "hash-b")
    report = rebuild_generation(settings, resumed_model, batch_size=1, resume=True)

    assert report["generation"] == 2
    assert report["missing"] == 0 and report["vectors"] == total
    assert resumed_model.document_calls == total - 1
    assert (tmp_path / "indexes" / "dense_vectors.g2.db").exists()
    with pytest.raises(IndexCompatibilityError):
        RAGService(settings, embedding_provider=HashEmbedding(16, "hash-b"))

    service.ingest_file("late.md", b"Omegaenzyme arrived after the rebuild.")
    with pytest.raises(ValueError, match="missing"):
        activate_generation(settings, 2, HashEmbedding(16, "hash-b"))
    rebuild_generation(settings, HashEmbedding(16, "hash-b"), batch_size=4, resume=True)
    activate_generation(settings, 2, HashEmbedding(16, "hash-b"))

    switched = RAGService(settings, embedding_provider=HashEmbedding(16, "hash-b"))
    assert hits(switched, "Omegaenzyme")
    assert hits(switched, "Kappaenzyme")
    with pytest.raises(IndexCompatibilityError):
        RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a"))


def test_resume_refuses_a_building_generation_with_another_manifest(tmp_path):
    from scripts.migrate_index import rebuild_generation

    settings = index_settings(tmp_path, vector_store_provider="sqlite-dense", embedding_dimension=16)
    RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a")).ingest_file("notes.md", NEW)
    failing = HashEmbedding(16, "hash-b")
    failing.fail_on_call = 1
    with pytest.raises(RuntimeError):
        rebuild_generation(settings, failing, batch_size=1)

    with pytest.raises(ValueError, match="manifest"):
        rebuild_generation(settings, HashEmbedding(16, "hash-c"), batch_size=1, resume=True)


# --- live Qdrant (opt-in) -------------------------------------------------------------------------------


@pytest.mark.skipif(os.getenv("QDRANT_LIVE") != "1", reason="set QDRANT_LIVE=1 with a running Qdrant (QDRANT_URL)")
def test_live_qdrant_failure_recovery_rollback_and_delete(tmp_path):
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection = f"medtutor_test_{uuid.uuid4().hex[:8]}"
    embedding = HashEmbedding(16, "hash-a")
    settings = index_settings(
        tmp_path, vector_store_provider="qdrant", embedding_dimension=16, dense_write_batch_size=1
    )

    def start() -> RAGService:
        store = QdrantVectorStore(url, collection, embedding, 16, write_batch_size=1)
        return RAGService(settings, embedding_provider=embedding, vector_store=store)

    service = start()
    try:
        old = service.ingest_file("notes.md", OLD)
        with fail_second_add(service), pytest.raises(RuntimeError, match="second batch"):
            service.ingest_file("notes.md", NEW)
        assert_only_old_visible(service, tmp_path, old)
        assert_consistent(service)
        with (
            patch.object(IndexPublisher, "verify", side_effect=SimulatedCrash("verify")),
            pytest.raises(SimulatedCrash),
        ):
            service.ingest_file("notes.md", NEW)
        service = start()
        assert_only_old_visible(service, tmp_path, old)
        assert_consistent(service)
        new = service.ingest_file("notes.md", NEW)
        assert hits(service, "Betaenzyme") == {new.doc_id}
        assert service.rollback_document(new.doc_id).revision_id == old.doc_id
        assert service.delete_document(old.doc_id)
        assert hits(service, "Alphaenzyme") == set()
        assert_consistent(service)
    finally:
        service.vector_store.store.session.delete(f"{url}/collections/{collection}", timeout=10)
