from __future__ import annotations

from dataclasses import replace

import pytest

from app.config import Settings
from app.ingestion.chunker import TextChunker
from app.ingestion.token_chunker import TokenChunker
from app.ingestion.tokenization import LexicalTokenCounter
from app.rag.service import RAGService
from app.retrieval.index_manifest import (
    SCHEMA_VERSION,
    IndexCompatibilityError,
    IndexManifest,
    build_manifest,
    chunker_fingerprint,
    generation_settings,
    manifest_notes,
    require_compatible,
)
from tests.rag_helpers import HashEmbedding, index_settings


def test_different_model_with_same_dimension_is_incompatible():
    old = IndexManifest("2", "model-A", "chunk-v2", "extract-v2", 1024)
    new = IndexManifest("2", "model-B", "chunk-v2", "extract-v2", 1024)
    with pytest.raises(ValueError, match="embedding"):
        require_compatible(old, new)


def test_dimension_and_schema_changes_are_incompatible():
    base = IndexManifest("2", "model-A", "chunk-v2", "extract-v2", 1024)
    with pytest.raises(IndexCompatibilityError, match="dimension"):
        require_compatible(base, replace(base, vector_dimension=768))
    with pytest.raises(IndexCompatibilityError, match="schema"):
        require_compatible(base, replace(base, schema_version="3"))


def test_chunker_and_extraction_changes_are_advisory():
    base = IndexManifest("2", "model-A", "chunk-v2", "extract-v2", 1024)
    changed = replace(base, chunker_fingerprint="chunk-v3", extraction_fingerprint="extract-v3")

    require_compatible(base, changed)

    notes = manifest_notes(base, changed)
    assert any("chunk" in note for note in notes)
    assert any("extraction" in note for note in notes)
    assert manifest_notes(base, base) == []


def test_manifest_round_trips_and_names_the_embedding(tmp_path):
    settings = index_settings(tmp_path, embedding_dimension=16)
    manifest = build_manifest(settings, HashEmbedding(16, "hash-a"))

    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.embedding_fingerprint == "test-hash:hash-a"
    assert manifest.vector_dimension == 16
    assert IndexManifest.from_dict(manifest.to_dict()) == manifest
    lexical = build_manifest(settings, None)
    assert lexical.vector_dimension == 0
    assert lexical.embedding_fingerprint != manifest.embedding_fingerprint


def test_chunker_fingerprint_changes_with_sizes_and_counter():
    counter = LexicalTokenCounter()
    small = chunker_fingerprint(TokenChunker(counter, target_tokens=200, overlap_tokens=20, min_tokens=50))
    large = chunker_fingerprint(TokenChunker(counter, target_tokens=400, overlap_tokens=20, min_tokens=50))
    chars = chunker_fingerprint(TextChunker(chunk_size=300, chunk_overlap=40))

    assert small != large
    assert chars != small
    assert small == chunker_fingerprint(TokenChunker(counter, target_tokens=200, overlap_tokens=20, min_tokens=50))
    assert "lexical" in small


def test_generation_one_keeps_paths_and_later_generations_get_their_own(tmp_path):
    settings = index_settings(tmp_path)

    assert generation_settings(settings, 1) == settings
    second = generation_settings(settings, 2)
    assert second.qdrant_collection == "medtutor_chunks__g2"
    assert second.dense_index_path.name == "dense_vectors.g2.db"
    assert second.index_path.name == "vector_store.g2.json"
    assert second.metadata_db_path == settings.metadata_db_path


def test_service_refuses_an_index_built_with_another_embedding(tmp_path):
    settings = index_settings(tmp_path, vector_store_provider="sqlite-dense", embedding_dimension=16)
    first = RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a"))
    first.ingest_file("notes.md", b"# Enzymes\n\nAlphaenzyme marker text.")

    with pytest.raises(IndexCompatibilityError, match="migrate_index rebuild"):
        RAGService(settings, embedding_provider=HashEmbedding(16, "hash-b"))

    reopened = RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a"))
    assert reopened.retrieve("Alphaenzyme", rag_mode="naive")


def test_changing_chunk_settings_starts_a_new_revision_but_same_settings_do_not(tmp_path):
    settings = index_settings(tmp_path)
    content = ("# Enzymes\n\n" + "Enzyme activity depends on substrate concentration. " * 30).encode()
    service = RAGService(settings)
    first = service.ingest_file("enzymes.md", content)
    again = service.ingest_file("enzymes.md", content)

    service.pipeline.chunker = TokenChunker(LexicalTokenCounter(), target_tokens=60, overlap_tokens=10, min_tokens=20)
    rechunked = service.ingest_file("enzymes.md", content)

    assert again.doc_id == first.doc_id
    assert again.status == "unchanged"
    assert rechunked.doc_id != first.doc_id
    assert rechunked.document_key == first.document_key
    assert [doc["doc_id"] for doc in service.list_documents()] == [rechunked.doc_id]


def test_doctor_reports_incompatible_index_without_writing(tmp_path):
    from app.runtime.doctor import check_index_manifest

    settings = index_settings(tmp_path, vector_store_provider="sqlite-dense", embedding_dimension=16)
    RAGService(settings, embedding_provider=HashEmbedding(16, "hash-a")).ingest_file("a.md", b"Alphaenzyme marker.")
    before = settings.metadata_db_path.read_bytes()

    same = check_index_manifest(settings, HashEmbedding(16, "hash-a"))
    other = check_index_manifest(settings, HashEmbedding(16, "hash-b"))

    assert same.status == "ok"
    assert other.status == "error"
    assert "embedding" in other.message
    assert settings.metadata_db_path.read_bytes() == before


def test_doctor_reports_missing_index_as_not_checked(tmp_path):
    from app.runtime.doctor import check_index_manifest

    check = check_index_manifest(Settings(metadata_db_path=tmp_path / "none.db"), None)

    assert check.status == "not_checked"
