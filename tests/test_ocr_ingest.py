from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, resolve_profile
from app.main import create_app
from app.rag.service import RAGService
from tests.pdf_fixtures import build_pdf, scan_page, text_page
from tests.test_pdf_extraction import FakeOCR


def _settings(root: Path, **overrides) -> Settings:
    return Settings(
        data_dir=root,
        index_path=root / "indexes" / "vectors.json",
        metadata_db_path=root / "indexes" / "metadata.db",
        ocr_pdf_dpi=72,
        **overrides,
    )


def test_scanned_pdf_becomes_searchable_with_page_citations(tmp_path):
    ocr = FakeOCR(lines=[("Dấu hiệu FAST gồm méo miệng, yếu tay và nói khó.", (0.1, 0.1, 0.9, 0.15))])
    service = RAGService(_settings(tmp_path), ocr_provider=ocr)

    result = service.ingest_file("stroke-scan.pdf", build_pdf([text_page("Stroke lecture notes."), scan_page()]))
    chat = service.chat("Dấu hiệu FAST gồm những gì?", rag_mode="hybrid", top_k=3)

    assert result.extraction["scan_pages"] == 1
    assert result.extraction["ocr_pages"] == 1
    assert chat.sources
    assert chat.sources[0]["page_number"] == 2
    assert chat.sources[0]["source_type"] == "pdf"


def test_chunks_carry_page_provenance_not_the_whole_report(tmp_path):
    service = RAGService(_settings(tmp_path), ocr_provider=FakeOCR(confidence=0.42))

    service.ingest_file("scan.pdf", build_pdf([scan_page()]))
    chunk = service.metadata_store.list_chunks()[0]

    assert "extraction" not in chunk.metadata.extra
    assert chunk.metadata.extra["extraction_method"] == "ocr"
    assert chunk.metadata.extra["ocr_confidence"] == pytest.approx(0.42)
    document = service.list_documents()[0]
    assert document["metadata"]["extraction"]["summary"]["review_pages"] == 1


def test_demo_mock_ocr_is_not_applied_to_pdfs(tmp_path):
    service = RAGService(_settings(tmp_path, ocr_provider="mock"))

    with pytest.raises(ValueError, match="ocr_unavailable"):
        service.ingest_file("scan.pdf", build_pdf([scan_page()]))
    assert service.list_documents() == []


def test_ingest_api_returns_extraction_summary(tmp_path):
    client = TestClient(create_app(_settings(tmp_path, ocr_provider="none")))

    response = client.post(
        "/ingest/file",
        files={"file": ("notes.pdf", build_pdf([text_page("Hemoglobin carries oxygen.")]), "application/pdf")},
    )
    failed = client.post("/ingest/file", files={"file": ("scan.pdf", build_pdf([scan_page()]), "application/pdf")})

    assert response.status_code == 200
    assert response.json()["extraction"]["text_pages"] == 1
    assert failed.status_code == 400
    assert "ocr_unavailable" in failed.json()["detail"]


def test_profiles_select_ocr_and_caption_providers(monkeypatch):
    for name in ("OCR_PROVIDER", "IMAGE_CAPTION_PROVIDER", "OCR_LANGUAGES"):
        monkeypatch.delenv(name, raising=False)
    demo = resolve_profile("demo")
    local = resolve_profile("local")

    assert (demo.ocr_provider, demo.image_caption_provider) == ("mock", "mock")
    assert (local.ocr_provider, local.image_caption_provider) == ("tesseract", "none")
    assert local.ocr_languages == ("vi", "en")

    monkeypatch.setenv("OCR_PROVIDER", "paddle")
    monkeypatch.setenv("OCR_LANGUAGES", "vi")
    overridden = resolve_profile("local")
    assert overridden.ocr_provider == "paddle"
    assert overridden.ocr_languages == ("vi",)


def test_invalid_ocr_settings_are_rejected():
    with pytest.raises(ValueError):
        Settings(ocr_pdf_dpi=0)
    with pytest.raises(ValueError):
        Settings(ocr_min_confidence=1.5)
