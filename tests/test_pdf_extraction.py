from __future__ import annotations

import struct
import zlib
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from app.ingestion.errors import ExtractionError
from app.ingestion.identity import identify_document
from app.ingestion.pdf_loader import PdfExtractionOptions, PdfLoader
from app.ingestion.pdf_renderer import encode_png_gray
from app.schemas.document import Document
from app.schemas.extraction import OCRResult, TextBlock
from app.utils.hashing import stable_hash
from tests.pdf_fixtures import PdfImage, PdfPageSpec, PdfText, build_pdf, scan_page, text_page


class FakeOCR:
    name = "fake-ocr"
    revision = "fake-1"
    languages = ("vi", "en")

    def __init__(self, lines=None, *, confidence=0.95, fail_pages=()):
        self.lines = lines or [("Huyết áp tâm thu 140 mmHg", (0.1, 0.1, 0.8, 0.15))]
        self.confidence = confidence
        self.fail_pages = set(fail_pages)
        self.calls: list[tuple[int, int, int]] = []

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", image[16:24])
        self.calls.append((page_number, width, height))
        if page_number in self.fail_pages:
            raise RuntimeError("engine crashed")
        blocks = tuple(
            TextBlock(
                block_id=f"p{page_number}-o{index}",
                page_number=page_number,
                kind="paragraph",
                text=text,
                bbox=bbox,
                method="ocr",
                confidence=self.confidence,
            )
            for index, (text, bbox) in enumerate(self.lines)
        )
        return OCRResult(blocks=blocks, confidence=self.confidence)


def _load(content: bytes, ocr=None, **options) -> Document:
    return PdfLoader(ocr=ocr, options=PdfExtractionOptions(**options)).load(Path("data/raw/notes.pdf"), content)


def _pages(document: Document) -> list[dict]:
    return document.metadata["extraction"]["pages"]


def test_text_pdf_never_calls_ocr_and_legacy_layout_keeps_old_text():
    content = build_pdf([text_page("Hypertension notes for students.", "Blood pressure above 140/90 mmHg.")])
    ocr = FakeOCR()

    legacy_document = _load(content, ocr, layout="legacy")
    document = _load(content, ocr)

    legacy = "\n".join(
        f"\n\n<!-- page:{index} -->\n{page.extract_text() or ''}"
        for index, page in enumerate(PdfReader(BytesIO(content)).pages, start=1)
    )
    assert ocr.calls == []
    assert legacy_document.text == legacy
    assert legacy_document.metadata["extraction"]["layout"] == "legacy"
    # A short line ending a sentence closes the paragraph.
    assert document.text == "\n\n<!-- page:1 -->\nHypertension notes for students.\n\nBlood pressure above 140/90 mmHg."
    assert document.metadata["extraction"]["layout"] == "blocks"
    assert document.metadata["page_count"] == 1
    assert _pages(document)[0]["classification"] == "text"
    assert _pages(document)[0]["methods"] == ["text"]
    assert document.metadata["extraction"]["fingerprint"] is None


def test_scanned_pages_are_rendered_and_ocrd_once_each():
    ocr = FakeOCR()

    document = _load(build_pdf([scan_page(), scan_page()]), ocr, dpi=72)

    assert [call[0] for call in ocr.calls] == [1, 2]
    assert ocr.calls[0][1:] == (612, 792)
    assert "<!-- page:2 -->\nHuyết áp tâm thu 140 mmHg" in document.text
    assert [page["classification"] for page in _pages(document)] == ["scan", "scan"]
    assert _pages(document)[0]["methods"] == ["ocr"]
    assert _pages(document)[0]["metrics"]["ocr_confidence"] == pytest.approx(0.95)
    summary = document.metadata["extraction"]["summary"]
    assert summary["ocr_pages"] == 2 and summary["failed_pages"] == []


def test_mixed_page_keeps_native_text_and_drops_duplicate_ocr_lines():
    page = PdfPageSpec(texts=[PdfText(72, 740, "Lecture title")], images=[PdfImage(50, 50, 500, 600)])
    ocr = FakeOCR(
        lines=[
            ("Lecture title", (0.11, 0.045, 0.23, 0.07)),
            ("Biểu đồ huyết áp theo tuổi", (0.2, 0.4, 0.7, 0.45)),
        ]
    )

    document = _load(build_pdf([page]), ocr, dpi=72)

    assert len(ocr.calls) == 1
    # Native and OCR text stay in separate blocks, in reading order.
    assert document.text.endswith("<!-- page:1 -->\nLecture title\n\nBiểu đồ huyết áp theo tuổi")
    assert _pages(document)[0]["classification"] == "mixed"
    assert _pages(document)[0]["methods"] == ["text", "ocr"]
    assert _pages(document)[0]["metrics"]["ocr_lines_dropped"] == 1


def test_blank_pages_are_not_ocrd_and_all_blank_document_fails():
    ocr = FakeOCR()
    document = _load(build_pdf([text_page("Stroke FAST signs for learners."), PdfPageSpec()]), ocr)

    assert ocr.calls == []
    assert _pages(document)[1]["classification"] == "blank"
    assert _pages(document)[1]["status"] == "blank"

    with pytest.raises(ExtractionError) as error:
        _load(build_pdf([PdfPageSpec()]), ocr)
    assert error.value.code == "no_usable_text"


def test_scan_without_ocr_provider_fails_with_page_numbers():
    with pytest.raises(ExtractionError) as error:
        _load(build_pdf([scan_page(), scan_page()]), None)

    assert error.value.code == "no_usable_text"
    assert "1, 2" in str(error.value)
    assert "ocr_unavailable" in str(error.value)


def test_mixed_page_without_ocr_keeps_native_text_for_review():
    page = PdfPageSpec(texts=[PdfText(72, 740, "Lecture title")], images=[PdfImage(50, 50, 500, 600)])

    document = _load(build_pdf([page]), None)

    assert document.text.endswith("Lecture title")
    assert _pages(document)[0]["status"] == "review"
    assert _pages(document)[0]["warnings"] == ["ocr_unavailable"]


def test_ocr_failure_on_one_page_keeps_other_pages():
    ocr = FakeOCR(fail_pages={2})

    document = _load(build_pdf([text_page("Hemoglobin carries oxygen in blood."), scan_page()]), ocr, dpi=72)

    assert "Hemoglobin" in document.text
    assert _pages(document)[1]["status"] == "failed"
    assert _pages(document)[1]["warnings"] == ["ocr_failed"]
    assert document.metadata["extraction"]["summary"]["failed_pages"] == [2]


def test_low_confidence_ocr_is_flagged_for_review():
    document = _load(build_pdf([scan_page()]), FakeOCR(confidence=0.3), dpi=72, min_ocr_confidence=0.6)

    assert _pages(document)[0]["status"] == "review"
    assert "low_ocr_confidence" in _pages(document)[0]["warnings"]


def test_render_is_downscaled_to_pixel_budget():
    ocr = FakeOCR()

    document = _load(build_pdf([scan_page()]), ocr, dpi=300, max_pixels=200_000)

    _, width, height = ocr.calls[0]
    assert width * height <= 200_000
    assert "page_downscaled" in _pages(document)[0]["warnings"]
    assert _pages(document)[0]["status"] == "usable"


def test_encrypted_corrupt_and_oversized_pdfs_raise_coded_errors():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    encrypted = BytesIO()
    writer.write(encrypted)

    cases = [
        (encrypted.getvalue(), {}, "pdf_encrypted"),
        (b"%PDF-1.4 definitely not a pdf", {}, "pdf_corrupt"),
        (
            build_pdf([text_page("One page here."), text_page("Two pages here.")]),
            {"max_pages": 1},
            "pdf_too_many_pages",
        ),
    ]
    for content, options, code in cases:
        with pytest.raises(ExtractionError) as error:
            _load(content, FakeOCR(), **options)
        assert error.value.code == code


def test_ocr_fingerprint_changes_content_revision_only_when_ocr_used():
    plain = Document("d1", "t", "data/raw/a.pdf", "pdf", "same text", {"extraction": {"fingerprint": None}})
    first = Document("d2", "t", "data/raw/a.pdf", "pdf", "same text", {"extraction": {"fingerprint": "ocr-a"}})
    second = Document("d3", "t", "data/raw/a.pdf", "pdf", "same text", {"extraction": {"fingerprint": "ocr-b"}})
    for document in (plain, first, second):
        identify_document(document)

    assert plain.metadata["content_revision"] == stable_hash("same text")
    assert first.metadata["content_revision"] != plain.metadata["content_revision"]
    assert first.metadata["content_revision"] != second.metadata["content_revision"]


def test_loader_fingerprint_tracks_ocr_configuration():
    content = build_pdf([scan_page()])
    a = _load(content, FakeOCR(), dpi=72)
    b = _load(content, FakeOCR(), dpi=96)

    assert a.metadata["extraction"]["fingerprint"]
    assert a.metadata["extraction"]["fingerprint"] != b.metadata["extraction"]["fingerprint"]
    assert a.metadata["extraction"]["ocr_provider"] == "fake-ocr"


def test_png_encoder_handles_row_padding():
    width, height, stride = 3, 2, 4
    buffer = bytes([1, 2, 3, 99, 4, 5, 6, 99])

    png = encode_png_gray(buffer, width, height, stride)

    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">II", png[16:24]) == (3, 2)
    idat_start = png.index(b"IDAT") + 4
    length = struct.unpack(">I", png[idat_start - 8 : idat_start - 4])[0]
    assert zlib.decompress(png[idat_start : idat_start + length]) == b"\x00\x01\x02\x03\x00\x04\x05\x06"


def test_text_pdf_still_loads_when_pdfium_cannot_open_it(monkeypatch):
    from app.ingestion import pdf_loader

    def refuse(content):
        raise ExtractionError("pdf_corrupt", "pdfium refused")

    monkeypatch.setattr(pdf_loader, "PdfiumDocument", refuse)
    document = _load(build_pdf([text_page("Insulin lowers blood glucose."), scan_page()]), FakeOCR())

    assert "Insulin" in document.text
    assert _pages(document)[1]["warnings"] == ["renderer_unavailable"]


def test_mixed_page_dedup_falls_back_to_text_when_no_native_boxes(monkeypatch):
    from app.ingestion.pdf_renderer import PdfiumDocument

    monkeypatch.setattr(PdfiumDocument, "_text_boxes", staticmethod(lambda page, bitmap: ()))
    page = PdfPageSpec(texts=[PdfText(72, 740, "Lecture title")], images=[PdfImage(50, 50, 500, 600)])
    ocr = FakeOCR(lines=[("Lecture title", (0.11, 0.045, 0.23, 0.07)), ("Biểu đồ", (0.2, 0.4, 0.7, 0.45))])

    document = _load(build_pdf([page]), ocr, dpi=72)

    assert document.text.endswith("<!-- page:1 -->\nLecture title\n\nBiểu đồ")
