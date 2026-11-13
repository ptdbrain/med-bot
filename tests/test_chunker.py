from app.ingestion.chunker import TextChunker
from app.schemas.document import Document


def test_chunker_preserves_heading_and_required_metadata():
    document = Document(
        doc_id="doc-hypertension",
        title="Tang huyet ap",
        source_path="data/sample/hypertension.md",
        source_type="md",
        text="# Tang huyet ap\n\nTang huyet ap la yeu to nguy co tim mach.\n\n## Dieu tri\n\nCan hoc theo guideline.",
        metadata={"created_at": "2026-05-19T00:00:00Z"},
    )

    chunks = TextChunker(chunk_size=80, chunk_overlap=10).chunk(document)

    assert chunks
    assert chunks[0].metadata.doc_id == "doc-hypertension"
    assert chunks[0].metadata.source_type == "md"
    assert chunks[0].metadata.section_title == "Tang huyet ap"
    assert chunks[0].metadata.hash


def test_chunker_prefers_sentence_boundaries_and_tracks_positions():
    document = Document(
        doc_id="doc-enzymes",
        title="Enzymes",
        source_path="data/raw/enzymes.md",
        source_type="md",
        text=(
            "# Enzyme kinetics\n\n"
            "Enzymes lower activation energy. "
            "Substrate concentration affects reaction velocity. "
            "Temperature and pH also influence enzyme activity. "
            "Regulation keeps metabolic pathways coordinated."
        ),
        metadata={"created_at": "2026-07-31T00:00:00Z"},
    )

    chunks = TextChunker(
        chunk_size=95,
        chunk_overlap=25,
        min_chunk_size=30,
    ).chunk(document)

    assert len(chunks) >= 2
    assert all(chunk.text.endswith((".", "!", "?")) for chunk in chunks[:-1])
    assert [chunk.metadata.extra["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata.extra["char_start"] < chunk.metadata.extra["char_end"] for chunk in chunks)


def test_chunker_absorbs_small_tail_instead_of_creating_tiny_chunk():
    text = (
        "First sentence contains enough useful context for retrieval. "
        "Second sentence adds supporting evidence. "
        "Short tail."
    )
    document = Document(
        doc_id="doc-tail",
        title="Tail handling",
        source_path="data/raw/tail.txt",
        source_type="txt",
        text=text,
    )

    chunks = TextChunker(
        chunk_size=105,
        chunk_overlap=15,
        min_chunk_size=35,
    ).chunk(document)

    assert chunks[-1].text.endswith("Short tail.")
    assert len(chunks[-1].text) >= 35


def test_chunk_unit_selects_token_chunker_by_default_and_chars_as_rollback(tmp_path):
    from app.config import Settings
    from app.ingestion.token_chunker import TokenChunker
    from app.rag.service import RAGService

    def service(**overrides):
        return RAGService(
            Settings(
                data_dir=tmp_path / str(len(overrides)),
                index_path=tmp_path / str(len(overrides)) / "v.json",
                metadata_db_path=tmp_path / str(len(overrides)) / "m.db",
                **overrides,
            )
        )

    tokens = service().pipeline.chunker
    legacy = service(chunk_unit="chars", chunk_size=300).pipeline.chunker

    assert isinstance(tokens, TokenChunker)
    assert (tokens.target_tokens, tokens.overlap_tokens, tokens.min_tokens, tokens.max_tokens) == (500, 80, 100, 640)
    assert isinstance(legacy, TextChunker) and legacy.chunk_size == 300
    result = service(chunk_unit="chars", chunk_size=300, chunk_overlap=40).ingest_file("a.md", b"# A\n\nNatri.")
    assert result.chunking is None


def test_token_settings_are_separate_from_character_settings(monkeypatch):
    import pytest

    from app.config import Settings, get_settings

    monkeypatch.setenv("CHUNK_SIZE", "900")
    monkeypatch.setenv("CHUNK_UNIT", "tokens")
    monkeypatch.setenv("CHUNK_TOKEN_TARGET", "400")
    monkeypatch.setenv("CHUNK_TOKEN_OVERLAP", "60")
    monkeypatch.setenv("CHUNK_TOKEN_MIN", "80")
    monkeypatch.setenv("CHUNK_TOKEN_MAX", "512")
    monkeypatch.setenv("CHUNK_TOKENIZER", "embedding")
    settings = get_settings()

    assert (settings.chunk_unit, settings.chunk_size, settings.chunk_tokenizer) == ("tokens", 900, "embedding")
    assert (settings.chunk_token_target, settings.chunk_token_overlap) == (400, 60)
    assert (settings.chunk_token_min, settings.chunk_token_max) == (80, 512)
    for overrides in (
        {"chunk_unit": "words"},
        {"chunk_token_min": 0},
        {"chunk_token_target": 700},
        {"chunk_token_overlap": 500},
        {"chunk_tokenizer": "words"},
    ):
        with pytest.raises(ValueError):
            Settings(**overrides)


def test_local_profile_counts_tokens_with_the_embedding_tokenizer(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("RAG_PROFILE", "local")
    monkeypatch.delenv("CHUNK_TOKENIZER", raising=False)

    assert get_settings().chunk_tokenizer == "embedding"
