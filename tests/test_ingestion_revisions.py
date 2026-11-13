from dataclasses import replace
from unittest.mock import patch

import pytest

from app.config import Settings
from app.rag.service import RAGService
from app.retrieval.vector_store import InMemoryVectorStore


def settings(root):
    return Settings(data_dir=root, index_path=root / "vectors.json", metadata_db_path=root / "metadata.db")


def test_changed_file_replaces_previous_active_revision_and_raw_file(tmp_path):
    service = RAGService(settings(tmp_path))
    old = service.ingest_file("notes.md", b"# Reference\n\nAlphaenzyme is the old marker.")
    new = service.ingest_file("notes.md", b"# Reference\n\nBetaenzyme is the new marker.")
    assert old.doc_id != new.doc_id  # revision IDs remain compatible
    assert [doc["doc_id"] for doc in service.list_documents()] == [new.doc_id]
    assert not service.retrieve("Alphaenzyme", rag_mode="hybrid")
    assert not service.retrieve("Alphaenzyme", rag_mode="naive")
    assert service.retrieve("Betaenzyme", rag_mode="hybrid")
    assert (tmp_path / "raw" / "notes.md").read_bytes().endswith(b"new marker.")
    metadata = service.list_documents()[0]["metadata"]
    assert metadata["source_key"]
    assert metadata["content_revision"]


def test_partial_vector_write_keeps_old_revision_and_raw_upload(tmp_path):
    store = InMemoryVectorStore()
    service = RAGService(settings(tmp_path), vector_store=store)
    old = service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    original_add = store.add_chunks

    def partial_write(chunks):
        original_add(chunks[:1])
        raise RuntimeError("injected partial write")

    with (
        patch.object(store, "add_chunks", side_effect=partial_write),
        pytest.raises(RuntimeError, match="partial write"),
    ):
        service.ingest_file("notes.md", b"Betaenzyme new marker.")
    assert [doc["doc_id"] for doc in service.list_documents()] == [old.doc_id]
    assert not service.retrieve("Betaenzyme", rag_mode="naive")
    assert (tmp_path / "raw" / "notes.md").read_bytes() == b"Alphaenzyme old marker."
    assert service.retrieve("Alphaenzyme", rag_mode="hybrid")


def test_metadata_failure_does_not_activate_new_vectors(tmp_path):
    service = RAGService(settings(tmp_path))
    old = service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    with (
        patch.object(service.metadata_store, "publish_revision", side_effect=RuntimeError("db failure")),
        pytest.raises(RuntimeError, match="db failure"),
    ):
        service.ingest_file("notes.md", b"Betaenzyme new marker.")
    assert service.list_documents()[0]["doc_id"] == old.doc_id
    assert not service.retrieve("Betaenzyme", rag_mode="naive")
    assert service.retrieve("Alphaenzyme", rag_mode="naive")


def test_stale_vectors_are_hidden_and_cleanup_retries_after_restart(tmp_path):
    # No retained revision, so the old revision's vectors are deleted right after the publish.
    config = replace(settings(tmp_path), index_revision_retention=0)
    service = RAGService(config)
    old = service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    with patch.object(service.vector_store, "delete_chunks", side_effect=RuntimeError("offline deletion")):
        new = service.ingest_file("notes.md", b"Betaenzyme new marker.")
    assert service.list_documents()[0]["doc_id"] == new.doc_id
    assert not service.retrieve("Alphaenzyme", rag_mode="naive")
    restarted = RAGService(config)
    assert all(c.metadata.doc_id != old.doc_id for c in restarted.vector_store.chunks)
    assert restarted.metadata_store.pending_vector_deletions() == []


def test_legacy_source_without_identity_is_replaced(tmp_path):
    import json
    import sqlite3
    from contextlib import closing

    from scripts.migrate_index import migrate_database

    # A v1 database row written before documents had a source key.
    database = tmp_path / "metadata.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute(
            "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, title TEXT, source_path TEXT, source_type TEXT, "
            "metadata_json TEXT)"
        )
        connection.execute(
            "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, text TEXT, metadata_json TEXT)"
        )
        metadata = {
            "doc_id": "md-old",
            "source_path": str(tmp_path / "raw" / "notes.md"),
            "source_type": "md",
            "title": "notes",
            "created_at": "2026-01-01T00:00:00+00:00",
            "hash": "h",
        }
        connection.execute(
            "INSERT INTO documents VALUES ('md-old', 'notes', ?, 'md', '{}')", (metadata["source_path"],)
        )
        connection.execute(
            "INSERT INTO chunks VALUES ('md-old-1', 'md-old', 'Alphaenzyme old marker.', ?)", (json.dumps(metadata),)
        )
        connection.commit()
    migrate_database(database)

    service = RAGService(settings(tmp_path))
    result = service.ingest_file("notes.md", b"Betaenzyme new marker.")
    assert result.previous_revision_id == "md-old"
    assert len(service.list_documents()) == 1
    assert not service.retrieve("Alphaenzyme", rag_mode="hybrid")


def test_distinct_sources_do_not_replace_each_other(tmp_path):
    service = RAGService(settings(tmp_path))
    service.ingest_file("one.md", b"Alphaenzyme old marker.")
    service.ingest_file("two.md", b"Alphaenzyme old marker.")
    service.ingest_file("one.md", b"Betaenzyme new marker.")
    assert len(service.list_documents()) == 2
    assert service.retrieve("Alphaenzyme", rag_mode="hybrid")


def test_other_service_refreshes_sparse_index_after_source_update(tmp_path):
    config = settings(tmp_path)
    writer = RAGService(config)
    writer.ingest_file("notes.md", b"Alphaenzyme old marker.")
    reader = RAGService(config)
    writer.ingest_file("notes.md", b"Betaenzyme new marker.")
    assert not reader.retrieve("Alphaenzyme", rag_mode="hybrid")
    assert reader.retrieve("Betaenzyme", rag_mode="hybrid")
    assert reader.retrieve("Betaenzyme", rag_mode="naive")


def test_crash_prepared_chunks_are_hidden_then_cleaned_at_startup(tmp_path):
    service = RAGService(settings(tmp_path))
    service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    active = service.metadata_store.list_chunks()[0]
    from dataclasses import replace

    orphan = replace(active, chunk_id="uncommitted", text="Betaenzyme prepared content.")
    service.metadata_store.queue_vector_deletions([orphan.chunk_id])
    service.vector_store.add_chunks([orphan])
    assert not service.retrieve("Betaenzyme", rag_mode="naive")
    restarted = RAGService(settings(tmp_path))
    assert "uncommitted" not in {chunk.chunk_id for chunk in restarted.vector_store.chunks}


def test_empty_revision_preserves_last_good_document(tmp_path):
    service = RAGService(settings(tmp_path))
    first = service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    with pytest.raises(ValueError, match="no indexable text"):
        service.ingest_file("notes.md", b"   \n\n")
    assert service.list_documents()[0]["doc_id"] == first.doc_id
    assert (tmp_path / "raw" / "notes.md").read_bytes() == b"Alphaenzyme old marker."


def test_failed_image_revision_preserves_raw_bytes(tmp_path):
    service = RAGService(settings(tmp_path))
    service.ingest_image("lesson.png", b"old educational image")
    with (
        patch.object(service.vector_store, "add_chunks", side_effect=RuntimeError("image write failure")),
        pytest.raises(RuntimeError),
    ):
        service.ingest_image("lesson.png", b"new educational image")
    assert (tmp_path / "raw/images/lesson.png").read_bytes() == b"old educational image"


def test_url_and_same_named_upload_have_independent_source_and_raw_paths(tmp_path):
    from app.utils.hashing import short_hash

    service = RAGService(settings(tmp_path))
    url = "https://example.org/lesson"
    content = b"<h1>Educational reference</h1><p>Alphaenzyme marker.</p>"
    remote = service.ingest_url(url, content)
    uploaded = service.ingest_file(f"url-{short_hash(url)}.html", content)
    assert remote.doc_id != uploaded.doc_id
    assert len(service.list_documents()) == 2
    assert remote.source_path != uploaded.source_path
    service.delete_document(uploaded.doc_id)
    from pathlib import Path

    assert Path(remote.source_path).is_file()
    assert service.retrieve("Alphaenzyme", rag_mode="hybrid")


def test_caller_document_ids_are_replaced_by_revision_ids(tmp_path):
    from app.schemas.document import Document

    service = RAGService(settings(tmp_path))
    one = service.pipeline.ingest_document(Document("fixed", "one", "one.md", "md", "Alphaenzyme marker."))
    two = service.pipeline.ingest_document(Document("fixed", "two", "two.md", "md", "Betaenzyme marker."))

    # The revision ID derives from the source, so two sources can never overwrite each other.
    assert "fixed" not in {one.doc_id, two.doc_id}
    assert one.doc_id != two.doc_id and one.document_key != two.document_key
    assert len(service.list_documents()) == 2
    assert service.retrieve("Alphaenzyme", rag_mode="hybrid")
    assert service.retrieve("Betaenzyme", rag_mode="hybrid")


def test_raw_activation_failure_is_durable_and_recovers_on_restart(tmp_path):
    from pathlib import Path

    service = RAGService(settings(tmp_path))
    service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    original_replace = Path.replace

    def fail_raw(source, target):
        if Path(target) == tmp_path / "raw/notes.md":
            raise OSError("injected raw activation failure")
        return original_replace(source, target)

    with patch.object(Path, "replace", fail_raw):
        new = service.ingest_file("notes.md", b"Betaenzyme new marker.")
    # The index commit is durable, and the staged raw revision must be recoverable.
    assert service.list_documents()[0]["doc_id"] == new.doc_id
    assert service.metadata_store.pending_raw_activations()
    restarted = RAGService(settings(tmp_path))
    assert (tmp_path / "raw/notes.md").read_bytes() == b"Betaenzyme new marker."
    assert restarted.metadata_store.pending_raw_activations() == []
