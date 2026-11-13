from io import BytesIO
from pathlib import Path

from app.ingestion.chunker import TextChunker
from app.ingestion.docx_loader import DocxLoader
from app.ingestion.html_loader import HtmlLoader
from app.schemas.document import Document


def test_html_preserves_structure_and_ignores_hidden_content():
    document = HtmlLoader().load(
        Path("notes.html"),
        b"<nav>menu</nav><script>bad</script><h1>Topic</h1><p>Hello <b>world</b>.</p><div hidden>secret</div><ul><li>First</li></ul><table><tr><th>Name</th><th>Value</th></tr><tr><td>A</td><td>2</td></tr></table>",
    )
    assert "# Topic" in document.text
    assert "Hello world." in document.text
    assert "- First" in document.text
    assert "| Name | Value |" in document.text
    assert "| A | 2 |" in document.text
    assert all(word not in document.text for word in ["menu", "bad", "secret"])


def test_docx_keeps_table_in_document_order():
    from docx import Document as DocxDocument

    source = DocxDocument()
    source.add_heading("Topic", 1)
    source.add_paragraph("First", style="List Bullet")
    table = source.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "A"
    table.cell(1, 1).text = "2"
    source.add_paragraph("After")
    output = BytesIO()
    source.save(output)
    text = DocxLoader().load(Path("notes.docx"), output.getvalue()).text
    assert "# Topic" in text and "- First" in text
    assert text.index("| Name | Value |") < text.index("After")


def test_token_budget_exact_offsets_and_repeated_headings():
    from app.ingestion.tokenization import LexicalTokenCounter

    text = "# Same\n\n" + ("Việt, thuốc! " * 40) + "\n# Same\n\nOther text."
    document = Document(doc_id="d", title="D", source_path="d.md", source_type="md", text=text)
    chunker = TextChunker(chunk_size=100, chunk_overlap=15, max_tokens=8)
    chunks = chunker.chunk(document)
    sections = chunker._split_sections(text)
    assert len({c.metadata.parent_id for c in chunks}) == 2
    for chunk in chunks:
        extra = chunk.metadata.extra
        original = sections[extra["section_index"]][2]
        assert original[extra["char_start"] : extra["char_end"]] == chunk.text
        assert LexicalTokenCounter().count(chunk.text) <= 8
        assert extra["token_count"] <= 8
    first = [c for c in chunks if c.metadata.extra["section_index"] == 0]
    covered = set()
    for chunk in first:
        covered.update(range(chunk.metadata.extra["char_start"], chunk.metadata.extra["char_end"]))
    assert all(i in covered for i, char in enumerate(sections[0][2]) if not char.isspace())


def test_oversized_table_row_custom_counter_and_page_numbers():
    class CharacterCounter:
        name = "characters"

        def count(self, text):
            return len(text)

    text = "<!-- page:1 -->\n| Key | Value |\n| --- | --- |\n| A | " + "é" * 100 + " |\n<!-- page:2 -->\nDone."
    document = Document(doc_id="p", title="P", source_path="p.pdf", source_type="pdf", text=text)
    chunker = TextChunker(chunk_size=60, chunk_overlap=5, max_tokens=20, token_counter=CharacterCounter())
    chunks = chunker.chunk(document)
    assert {chunk.metadata.page_number for chunk in chunks} == {1, 2}
    assert all(len(chunk.text) <= 20 for chunk in chunks)
    for index, (_, _, section) in enumerate(chunker._split_sections(text)):
        covered = set()
        for chunk in chunks:
            extra = chunk.metadata.extra
            if extra["section_index"] == index:
                assert section[extra["char_start"] : extra["char_end"]] == chunk.text
                covered.update(range(extra["char_start"], extra["char_end"]))
        assert all(i in covered for i, char in enumerate(section) if not char.isspace())


def test_short_section_stays_whole_and_token_factory_is_explicit():
    import pytest

    from app.ingestion.tokenization import create_token_counter

    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    assert chunker._window(" First. Second. ") == [("First. Second.", 1, 15)]
    assert create_token_counter("lexical").count("Việt, thuốc!") == 4
    assert create_token_counter("tiktoken", "cl100k_base").name == "tiktoken:cl100k_base"
    with pytest.raises(ValueError):
        create_token_counter("unknown")


def test_table_that_fits_budget_keeps_header_and_rows_together():
    table = "| Name | Value |\n| --- | --- |\n| A | 2 |"
    text = "Introduction words. " * 3 + "\n\n" + table + "\n\nAfter."
    chunks = TextChunker(chunk_size=85, chunk_overlap=0, min_chunk_size=10)._window(text)
    assert any(table in part for part, _, _ in chunks)


def test_html_nested_blocks_inside_table_cells_keep_word_boundaries():
    document = HtmlLoader().load(
        Path("table.html"), b"<table><tr><th>Items</th></tr><tr><td><p>Alpha</p><p>Beta</p></td></tr></table>"
    )
    assert "Alpha Beta" in document.text
    assert "AlphaBeta" not in document.text
