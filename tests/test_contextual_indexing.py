from app.config import Settings, get_settings
from app.ingestion.chunker import TextChunker
from app.rag.service import RAGService
from app.retrieval.vector_store import chunk_search_text


def test_context_enriches_later_chunks_without_changing_citation_text(tmp_path):
    plain = RAGService(
        Settings(
            data_dir=tmp_path / "plain", index_path=tmp_path / "plain/v.json", metadata_db_path=tmp_path / "plain/m.db"
        )
    )
    contextual = RAGService(
        Settings(
            data_dir=tmp_path / "ctx",
            index_path=tmp_path / "ctx/v.json",
            metadata_db_path=tmp_path / "ctx/m.db",
            contextual_indexing=True,
        )
    )
    content = (
        "# Overview\n\nCofactor is the subject of this section. "
        + "Supporting discussion explains the mechanism. " * 12
    ).encode()
    for service in (plain, contextual):
        service.pipeline.chunker = TextChunker(chunk_size=110, chunk_overlap=10, min_chunk_size=20)
        service.ingest_file("book.md", content)
    original = plain.metadata_store.list_chunks()
    enriched = contextual.metadata_store.list_chunks()
    assert [c.text for c in original] == [c.text for c in enriched]
    later = enriched[-1]
    assert "Cofactor" not in later.text
    assert "Cofactor" in chunk_search_text(later)
    assert len(contextual.retrieve("Cofactor", top_k=100)) > len(plain.retrieve("Cofactor", top_k=100))
    assert "retrieval_context" not in original[-1].metadata.extra


def test_parent_expansion_removes_overlap_and_caps_around_matched_child(tmp_path):
    service = RAGService(
        Settings(
            data_dir=tmp_path,
            index_path=tmp_path / "v.json",
            metadata_db_path=tmp_path / "m.db",
            parent_context_max_tokens=25,
        )
    )
    service.pipeline.chunker = TextChunker(chunk_size=110, chunk_overlap=25, min_chunk_size=20)
    content = (
        "# Reference\n\n"
        + "Beginning content has introductory notes. " * 12
        + "Zetacofactor is the distinct learning term. "
        + "Final supporting facts. " * 4
    )
    service.ingest_file("book.md", content.encode())
    parent = service.metadata_store.list_parent_sections()[0]["text"]
    assert parent.count("Zetacofactor") == 1
    assert len(parent) <= len(content)
    results = service.retrieve("Zetacofactor", rag_mode="parent_child", top_k=5)
    from app.ingestion.tokenization import LexicalTokenCounter

    assert sum(LexicalTokenCounter().count(r.chunk.text) for r in results) <= 25
    assert any("Zetacofactor" in r.chunk.text for r in results)


def test_foundation_settings_read_environment(monkeypatch):
    monkeypatch.setenv("CONTEXTUAL_INDEXING", "true")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "80")
    monkeypatch.setenv("PARENT_CONTEXT_MAX_TOKENS", "250")
    assert get_settings().contextual_indexing is True
    assert get_settings().chunk_max_tokens == 80
    assert get_settings().parent_context_max_tokens == 250


def test_foundation_budget_configuration_rejects_invalid_limits():
    import pytest

    for overrides in ({"chunk_max_tokens": 0}, {"parent_context_max_tokens": 0}, {"chunk_tokenizer": "unknown"}):
        with pytest.raises(ValueError):
            Settings(**overrides)
