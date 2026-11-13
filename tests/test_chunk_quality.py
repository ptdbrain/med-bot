from fastapi.testclient import TestClient

from app.config import Settings
from app.ingestion.chunk_quality import assess_chunks
from app.ingestion.token_chunker import TokenChunker
from app.ingestion.tokenization import LexicalTokenCounter
from app.main import create_app
from app.rag.service import RAGService
from app.retrieval.vector_store import chunk_search_text
from tests.rag_helpers import WordCounter, make_document

LONG_SECTION = "Mất nước kéo dài gây rối loạn điện giải ở người bệnh. " * 120
DOCUMENT = "# Định nghĩa\n\nHạ natri máu là natri dưới 135 mmol/L.\n\n# Nguyên nhân\n\n" + LONG_SECTION.strip()


def _settings(tmp_path, **overrides) -> Settings:
    return Settings(
        data_dir=tmp_path,
        index_path=tmp_path / "indexes" / "vector_store.json",
        metadata_db_path=tmp_path / "indexes" / "metadata.db",
        **overrides,
    )


def test_report_counts_tokens_duplicates_and_ocr_provenance():
    pages = [{"page_number": n, "methods": ["ocr"], "metrics": {"ocr_confidence": c}} for n, c in ((1, 0.4), (2, 0.9))]
    document = make_document(
        "<!-- page:1 -->\nNatri máu bình thường là 135-145 mmol/L.\n<!-- page:2 -->\nNatri máu bình thường là 135-145 mmol/L."
        "\n<!-- page:3 -->\nKali máu cần theo dõi hằng ngày.",
        source_type="pdf",
        metadata={"extraction": {"pages": pages}},
    )

    report = (
        TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=0, min_tokens=5, max_tokens=24)
        .chunk_document(document)
        .report
    )

    assert report.chunks == 2
    assert report.duplicates_merged == 1
    assert report.ocr_chunks == 1  # the page-2 copy was merged into the page-1 chunk
    assert report.low_confidence_ocr_chunks == 1
    assert report.token_max <= 24 and report.indexed_token_max <= 24
    assert report.over_max_tokens == 0
    assert report.token_counter == "test-words" and report.chunker_version == "token-v1"
    assert report.budget == {"target_tokens": 20, "overlap_tokens": 0, "min_tokens": 5, "max_tokens": 24}


def test_percentiles_and_limit_counts_use_chunk_metadata():
    chunks = TokenChunker(LexicalTokenCounter(), target_tokens=10, overlap_tokens=0, min_tokens=5, max_tokens=12).chunk(
        make_document(" ".join(f"Câu số {index} ngắn." for index in range(1, 21)), title="T")
    )
    counts = sorted(chunk.metadata.extra["token_count"] for chunk in chunks)

    report = assess_chunks(chunks, min_tokens=9, max_tokens=10)

    assert report.token_p50 == counts[(len(counts) + 1) // 2 - 1]
    assert report.token_max == counts[-1]
    assert report.below_min_tokens == sum(count < 9 for count in counts)
    assert report.over_max_tokens == sum(c.metadata.extra["indexed_token_count"] > 10 for c in chunks)


def test_pipeline_stores_original_parents_and_the_report(tmp_path):
    service = RAGService(_settings(tmp_path))

    result = service.ingest_file("dien-giai.md", DOCUMENT.encode())

    assert result.chunking["chunks"] == result.chunks_added
    assert result.chunking["chunker_version"] == "token-v1"
    assert result.chunking["over_max_tokens"] == 0
    parents = {parent["section_title"]: parent["text"] for parent in service.metadata_store.list_parent_sections()}
    assert parents["Định nghĩa"] == "Định nghĩa\n\nHạ natri máu là natri dưới 135 mmol/L."
    assert parents["Nguyên nhân"] == "Nguyên nhân\n\n" + LONG_SECTION.strip()
    [stored] = service.metadata_store.list_documents()
    assert stored["metadata"]["chunking"]["chunks"] == result.chunks_added
    assert all("chunking" not in chunk.metadata.extra for chunk in service.metadata_store.list_chunks())


def test_short_definition_is_kept_and_retrievable(tmp_path):
    service = RAGService(_settings(tmp_path))
    service.ingest_file("dien-giai.md", DOCUMENT.encode())

    results = service.retrieve("Hạ natri máu là gì?", top_k=3)

    assert "Hạ natri máu là natri dưới 135 mmol/L." in results[0].chunk.text
    assert results[0].chunk.metadata.extra["short_semantic_unit"] is True


def test_contextual_lead_is_trimmed_to_fit_the_indexed_budget(tmp_path):
    settings = _settings(
        tmp_path,
        contextual_indexing=True,
        chunk_token_target=40,
        chunk_token_overlap=0,
        chunk_token_min=10,
        chunk_token_max=48,
    )
    service = RAGService(settings)
    service.ingest_file("dien-giai.md", DOCUMENT.encode())

    chunks = service.metadata_store.list_chunks()
    counter = LexicalTokenCounter()
    assert any(chunk.metadata.extra.get("retrieval_context_truncated") for chunk in chunks)
    for chunk in chunks:
        assert chunk.metadata.extra["indexed_token_count"] == counter.count(chunk_search_text(chunk)) <= 48


def test_ingest_api_returns_the_chunk_report(tmp_path):
    client = TestClient(create_app(_settings(tmp_path)))

    response = client.post("/ingest/file", files={"file": ("dien-giai.md", DOCUMENT.encode(), "text/markdown")})

    assert response.status_code == 200
    assert response.json()["chunking"]["chunks"] == response.json()["chunks_added"]
