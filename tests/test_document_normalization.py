import unicodedata

from app.ingestion.layout import Line
from app.ingestion.normalizer import (
    MarginPolicy,
    clean_text,
    document_vocabulary,
    find_repeated_margins,
    normalize_block,
)


def test_normalization_preserves_medical_tokens():
    text = "Không dùng. Na+ 135.5 mmol/L; beta-blocker; IL-6; 5 mg."

    assert normalize_block(text, kind="paragraph") == text
    assert normalize_block(text, kind="paragraph", wrapped=True) == text


def test_clean_text_fixes_characters_without_changing_symbols():
    decomposed = unicodedata.normalize("NFD", "Tăng huyết áp")
    raw = f"{decomposed}\u00a0140\u202fmmHg \ufb01brin\u00ad ok\u200b  m² µg\x07\tend"

    cleaned = clean_text(raw)

    assert cleaned == "Tăng huyết áp 140 mmHg fibrin ok m² µg end"
    assert unicodedata.is_normalized("NFC", cleaned)


def test_wrapped_lines_join_only_when_marked_wrapped():
    text = "Tăng huyết áp là\ntình trạng huyết áp cao."

    assert normalize_block(text, kind="paragraph", wrapped=True) == "Tăng huyết áp là tình trạng huyết áp cao."
    assert normalize_block(text, kind="paragraph") == text


def test_line_end_hyphen_needs_document_evidence():
    wrapped = "The patient had uncontrolled hyper-\ntension today."
    evidence = document_vocabulary(["Hypertension needs follow-up."])

    assert normalize_block(wrapped, kind="paragraph", wrapped=True, vocabulary=evidence) == (
        "The patient had uncontrolled hypertension today."
    )
    assert (
        normalize_block(wrapped, kind="paragraph", wrapped=True) == "The patient had uncontrolled hyper-tension today."
    )
    compound = document_vocabulary(["beta-blocker", "betablocker"])
    assert normalize_block("dùng beta-\nblocker", kind="paragraph", wrapped=True, vocabulary=compound) == (
        "dùng beta-blocker"
    )
    assert normalize_block("tăng IL-\n6 máu", kind="paragraph", wrapped=True, vocabulary=evidence) == "tăng IL-6 máu"


def test_lists_keep_one_item_per_line_with_markdown_bullets():
    text = "• Đau ngực kéo\ndài trên 20 phút\n▪ Khó thở\n+ Yếu tay\n1. Gọi cấp cứu\na) Ghi giờ khởi phát"

    assert normalize_block(text, kind="list", wrapped=True) == (
        "- Đau ngực kéo dài trên 20 phút\n- Khó thở\n- Yếu tay\n1. Gọi cấp cứu\na) Ghi giờ khởi phát"
    )


def test_ocr_bullet_misreads_become_one_markdown_bullet():
    assert normalize_block("» - Đau ngực\n➢ Khó thở", kind="list", wrapped=True) == "- Đau ngực\n- Khó thở"


def test_tables_are_not_flattened():
    table = "| Xét nghiệm | Giá trị |\n| --- | --- |\n| Natri | 135-145 mmol/L |"

    assert normalize_block(table, kind="table", wrapped=True) == table


def test_heading_lines_are_joined():
    assert normalize_block("Chương 1. Rối loạn\nđiện giải", kind="heading", wrapped=True) == (
        "Chương 1. Rối loạn điện giải"
    )


def _page(number: int, *, header: str | None = "Bài giảng Nội khoa", body: list[str] | None = None) -> list[Line]:
    lines = []
    if header:
        lines.append(Line(header, (0.1, 0.03, 0.6, 0.05), font_size=9))
    for index, text in enumerate(body or [f"Nội dung riêng của trang {number}.", "Thông tin chỉ phục vụ học tập."]):
        top = 0.2 + 0.05 * index
        lines.append(Line(text, (0.1, top, 0.9, top + 0.02), font_size=11))
    lines.append(Line(f"Trang {number}", (0.45, 0.95, 0.55, 0.97), font_size=9))
    return lines


def test_repeated_margin_lines_are_suppressed_but_repeated_body_text_is_kept():
    pages = {number: _page(number) for number in range(1, 5)}

    suppressed = find_repeated_margins(pages)

    for number in range(1, 5):
        assert suppressed[number] == {0: "header", 3: "footer"}


def test_margin_rule_needs_three_pages_and_sixty_percent():
    two_pages = {number: _page(number) for number in range(1, 3)}
    assert find_repeated_margins(two_pages) == {}

    # Header on 2 of 5 pages (40%) stays; footer on all 5 pages goes.
    pages = {number: _page(number, header="Bài giảng Nội khoa" if number <= 2 else None) for number in range(1, 6)}
    suppressed = find_repeated_margins(pages)
    assert all(reason == "footer" for page in suppressed.values() for reason in page.values())
    assert len(suppressed) == 5


def test_large_repeated_top_line_is_not_treated_as_header():
    pages = {}
    for number in range(1, 5):
        lines = _page(number, header=None)
        lines.insert(0, Line(f"Chương {number}. Điện giải", (0.1, 0.05, 0.8, 0.09), font_size=18))
        pages[number] = lines

    suppressed = find_repeated_margins(pages)

    assert all(0 not in page for page in suppressed.values())


def test_unpositioned_pages_use_first_and_last_lines():
    pages = {
        number: [
            Line("Bài giảng Nội khoa"),
            Line(f"Nội dung trang {number} về natri."),
            Line("Thông tin chỉ phục vụ học tập."),
            Line(f"Ý chính thứ {number}."),
            Line(f"- {number} -"),
        ]
        for number in range(1, 5)
    }

    suppressed = find_repeated_margins(pages, policy=MarginPolicy())

    assert suppressed[1] == {0: "header", 4: "footer"}


def test_html_and_docx_text_is_cleaned_without_losing_structure():
    from io import BytesIO
    from pathlib import Path

    from docx import Document as DocxDocument

    from app.ingestion.docx_loader import DocxLoader
    from app.ingestion.html_loader import HtmlLoader

    html = HtmlLoader().load(
        Path("notes.html"),
        "<h2>Natri\u00a0máu</h2><p>Na+ 135\u202f mmol/L, \ufb01brin\u00ad, m²</p><ul><li>Không dùng</li></ul>".encode(),
    )
    assert html.text == "## Natri máu\n\nNa+ 135 mmol/L, fibrin, m²\n\n- Không dùng"

    source = DocxDocument()
    source.add_heading("Bài giảng natri", 0)  # level 0 is the "Title" style
    source.add_paragraph("Na+\u00a0135 mmol/L\u200b; IL-6")
    output = BytesIO()
    source.save(output)
    docx = DocxLoader().load(Path("notes.docx"), output.getvalue())
    assert docx.text == "# Bài giảng natri\n\nNa+ 135 mmol/L; IL-6"
