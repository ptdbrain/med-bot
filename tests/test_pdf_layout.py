from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from app.ingestion.chunker import TextChunker
from app.ingestion.pdf_loader import PdfExtractionOptions, PdfLoader
from app.schemas.document import Document
from tests.pdf_fixtures import PdfPageSpec, PdfText, build_pdf

pytest.importorskip("pypdfium2")

LEFT = [
    "Hypertension is diagnosed when systolic",
    "pressure stays at or above 140 mmHg on",
    "repeated visits and needs regular review",
    "with the treating doctor at the clinic.",
]
RIGHT = [
    "Normal serum sodium is about 135 to 145",
    "mmol/L and hyponatremia below 135 mmol/L",
    "may cause confusion, nausea and fatigue",
    "so learners should check the reference.",
]


def _load(content: bytes, **options) -> Document:
    return PdfLoader(options=PdfExtractionOptions(**options)).load(Path("data/raw/layout.pdf"), content)


def _pages(document: Document) -> list[dict]:
    return document.metadata["extraction"]["pages"]


def _two_column_page() -> PdfPageSpec:
    texts = [PdfText(72, 720, "Chapter 1. Circulation and electrolytes", size=18)]
    # The content stream interleaves the columns line by line, as some generators do.
    for index, (left, right) in enumerate(zip(LEFT, RIGHT)):
        y = 680 - 14 * index
        texts += [PdfText(72, y, left, size=10), PdfText(320, y, right, size=10)]
    return PdfPageSpec(texts=texts)


def test_two_column_page_is_read_column_by_column():
    document = _load(build_pdf([_two_column_page()]))

    assert document.text == (
        "\n\n<!-- page:1 -->\n# Chapter 1. Circulation and electrolytes\n\n" + " ".join(LEFT) + "\n\n" + " ".join(RIGHT)
    )
    assert _pages(document)[0]["metrics"]["column_splits"] == 1
    assert _pages(document)[0]["block_kinds"] == {"heading": 1, "paragraph": 2}


def _page_with_furniture(number: int) -> PdfPageSpec:
    return PdfPageSpec(
        texts=[
            PdfText(72, 770, "MedTutor lecture notes", size=8),
            PdfText(72, 700, f"Body text that is unique to page {number}.", size=11),
            PdfText(72, 684, "Information is for learning purposes only.", size=11),
            PdfText(290, 30, f"Page {number}", size=8),
        ]
    )


def test_running_header_and_footer_are_removed_and_audited():
    document = _load(build_pdf([_page_with_furniture(number) for number in range(1, 4)]))

    assert "MedTutor lecture notes" not in document.text
    assert "Page 2" not in document.text
    assert document.text.count("Information is for learning purposes only.") == 3
    assert _pages(document)[1]["suppressed"] == [
        {"text": "MedTutor lecture notes", "reason": "header"},
        {"text": "Page 2", "reason": "footer"},
    ]
    assert document.metadata["extraction"]["summary"]["suppressed_lines"] == 6


def test_furniture_is_kept_when_fewer_than_three_pages_repeat_it():
    document = _load(build_pdf([_page_with_furniture(number) for number in range(1, 3)]))

    assert "MedTutor lecture notes" in document.text
    assert "suppressed" not in _pages(document)[0]


def _table_rows(rows, top):
    return [
        PdfText(x, top - 16 * index, cell, size=10)
        for index, cells in enumerate(rows)
        for x, cell in zip((72, 250, 400), cells)
    ]


def test_table_continuing_on_next_page_repeats_its_header_row():
    first = PdfPageSpec(
        texts=[PdfText(72, 720, "Table 1. Reference ranges", size=10)]
        + _table_rows(
            [("Test", "Range", "Unit"), ("Sodium", "135-145", "mmol/L"), ("Potassium", "3.5-5.0", "mmol/L")], 700
        )
    )
    second = PdfPageSpec(
        texts=_table_rows(
            [("Glucose", "3.9-5.5", "mmol/L"), ("Urea", "2.5-7.5", "mmol/L"), ("Calcium", "2.2-2.6", "mmol/L")], 740
        )
    )

    document = _load(build_pdf([first, second]))

    assert "Table 1. Reference ranges\n\n| Test | Range | Unit |\n| --- | --- | --- |\n| Sodium |" in document.text
    assert document.text.endswith(
        "<!-- page:2 -->\n| Test | Range | Unit |\n| --- | --- | --- |\n"
        "| Glucose | 3.9-5.5 | mmol/L |\n| Urea | 2.5-7.5 | mmol/L |\n| Calcium | 2.2-2.6 | mmol/L |"
    )
    assert _pages(document)[1]["metrics"]["table_continued_from_page"] == 1
    assert document.metadata["extraction"]["summary"]["tables"] == 2


def test_subscript_bold_heading_and_hyphen_evidence():
    page = PdfPageSpec(
        texts=[
            PdfText(72, 720, "Warning signs", size=11, bold=True),
            PdfText(72, 700, "Oxygen saturation SpO", size=11),
            PdfText(186.3, 697, "2", size=7),
            PdfText(72, 686, "below 92 percent needs urgent care and patients with uncontrolled hyper-", size=11),
            PdfText(72, 672, "tension need review. Hypertension is common.", size=11),
        ]
    )

    document = _load(build_pdf([page]))

    assert "### Warning signs" in document.text
    assert "SpO2 below 92 percent" in document.text
    assert "uncontrolled hypertension need review." in document.text


def test_page_labels_are_recorded_for_citations():
    writer = PdfWriter(clone_from=PdfReader(BytesIO(build_pdf([_page_with_furniture(1), _page_with_furniture(2)]))))
    writer.set_page_label(0, 1, style="/r")
    output = BytesIO()
    writer.write(output)

    document = _load(output.getvalue())
    chunks = TextChunker(chunk_size=400, chunk_overlap=40).chunk(document)

    assert [page.get("page_label") for page in _pages(document)] == ["i", "ii"]
    assert {chunk.metadata.page_number: chunk.metadata.extra.get("page_label") for chunk in chunks} == {1: "i", 2: "ii"}
