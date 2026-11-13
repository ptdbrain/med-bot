import json
import unicodedata

import pytest

from app.schemas.extraction import ExtractionReport, OCRResult, PageExtraction, SuppressedText, TextBlock


def test_text_block_normalizes_unicode_to_nfc():
    decomposed = unicodedata.normalize("NFD", "Huyết áp")
    block = TextBlock(block_id="p1-b0", page_number=1, kind="paragraph", text=decomposed)

    assert block.text == "Huyết áp"
    assert unicodedata.is_normalized("NFC", block.text)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page_number": 0},
        {"bbox": (0.1, 0.2, 1.2, 0.5)},
        {"bbox": (0.6, 0.2, 0.4, 0.5)},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"kind": "figure"},
        {"method": "guess"},
    ],
)
def test_text_block_rejects_invalid_values(kwargs):
    values = {"block_id": "b", "page_number": 1, "kind": "paragraph", "text": "x"} | kwargs
    with pytest.raises(ValueError):
        TextBlock(**values)


def test_confidence_none_is_distinct_from_zero():
    unknown = TextBlock(block_id="a", page_number=1, kind="paragraph", text="x", method="ocr")
    zero = TextBlock(block_id="b", page_number=1, kind="paragraph", text="x", method="ocr", confidence=0.0)

    assert unknown.confidence is None
    assert zero.confidence == 0.0


def test_page_extraction_validates_classification_and_status():
    with pytest.raises(ValueError):
        PageExtraction(page_number=1, classification="photo", blocks=(), status="usable")
    with pytest.raises(ValueError):
        PageExtraction(page_number=1, classification="text", blocks=(), status="fine")


def test_page_text_joins_blocks_in_order():
    page = PageExtraction(
        page_number=2,
        classification="mixed",
        blocks=(
            TextBlock(block_id="p2-b0", page_number=2, kind="paragraph", text="Native line"),
            TextBlock(block_id="p2-o0", page_number=2, kind="paragraph", text="OCR line", method="ocr"),
        ),
        status="usable",
    )

    assert page.text == "Native line\nOCR line"


def test_ocr_confidence_is_character_weighted_and_ignores_unknown():
    result = OCRResult(
        blocks=(
            TextBlock(block_id="a", page_number=1, kind="paragraph", text="aaaaaaaa", method="ocr", confidence=1.0),
            TextBlock(block_id="b", page_number=1, kind="paragraph", text="bb", method="ocr", confidence=0.5),
            TextBlock(block_id="c", page_number=1, kind="paragraph", text="unknown", method="ocr"),
        )
    )

    assert result.weighted_confidence() == pytest.approx((8 * 1.0 + 2 * 0.5) / 10)
    assert OCRResult(blocks=()).weighted_confidence() is None


def test_report_summary_and_compact_serialization():
    ocr_block = TextBlock(block_id="p2-o0", page_number=2, kind="paragraph", text="Scan", method="ocr", confidence=0.4)
    report = ExtractionReport(
        pages=(
            PageExtraction(
                page_number=1,
                classification="text",
                blocks=(TextBlock(block_id="p1-b0", page_number=1, kind="paragraph", text="Native"),),
                status="usable",
                metrics={"chars": 6.0},
            ),
            PageExtraction(
                page_number=2,
                classification="scan",
                blocks=(ocr_block,),
                status="review",
                warnings=("low_ocr_confidence",),
                metrics={"ocr_confidence": 0.4},
            ),
            PageExtraction(page_number=3, classification="blank", blocks=(), status="blank"),
            PageExtraction(
                page_number=4, classification="scan", blocks=(), status="failed", warnings=("ocr_unavailable",)
            ),
        ),
        ocr_provider="tesseract",
        fingerprint="abc",
    )

    summary = report.summary()
    assert summary == {
        "pages": 4,
        "text_pages": 1,
        "scan_pages": 2,
        "mixed_pages": 0,
        "blank_pages": 1,
        "ocr_pages": 1,
        "review_pages": 1,
        "failed_pages": [4],
        "warnings": 2,
        "ocr_provider": "tesseract",
        "suppressed_lines": 0,
        "tables": 0,
        "headings": 0,
    }
    payload = report.to_dict()
    json.dumps(payload)  # persisted in SQLite metadata
    assert payload["pages"][1]["warnings"] == ["low_ocr_confidence"]
    assert payload["pages"][1]["block_count"] == 1
    assert payload["pages"][1]["methods"] == ["ocr"]
    assert "Scan" not in json.dumps(payload["pages"])  # text is not duplicated into metadata
    assert report.usable_pages == (1, 2)


def test_heading_level_suppressed_lines_and_page_label_serialize():
    heading = TextBlock(block_id="p1-b0", page_number=1, kind="heading", text="Natri", level=2)
    page = PageExtraction(
        page_number=1,
        classification="text",
        blocks=(heading, TextBlock(block_id="p1-b1", page_number=1, kind="table", text="| a | b |")),
        status="usable",
        suppressed=(SuppressedText("Trang 3", "footer"),),
        page_label="iii",
    )
    report = ExtractionReport(pages=(page,), layout="blocks")

    record = report.to_dict()["pages"][0]
    assert record["suppressed"] == [{"text": "Trang 3", "reason": "footer"}]
    assert record["page_label"] == "iii"
    assert record["block_kinds"] == {"heading": 1, "table": 1}
    assert report.to_dict()["layout"] == "blocks"
    assert report.summary()["suppressed_lines"] == 1 and report.summary()["tables"] == 1
    with pytest.raises(ValueError):
        TextBlock(block_id="x", page_number=1, kind="paragraph", text="t", level=1)
    with pytest.raises(ValueError):
        TextBlock(block_id="x", page_number=1, kind="heading", text="t", level=7)
