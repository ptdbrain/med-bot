from __future__ import annotations

from io import BytesIO
from pathlib import Path

from app.ingestion.base import DocumentLoader
from app.ingestion.normalizer import clean_text
from app.schemas.document import Document


class DocxLoader(DocumentLoader):
    source_type = "docx"

    def load(self, path: Path, content: bytes) -> Document:
        try:
            from docx import Document as DocxDocument
            from docx.table import Table
        except ImportError as exc:
            raise RuntimeError("Install python-docx to ingest DOCX files.") from exc

        document = DocxDocument(BytesIO(content))
        parts: list[str] = []
        # iter_inner_content preserves paragraph/table order using the public API.
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                rows = [
                    [clean_text(cell.text).replace("\n", " ").replace("|", "\\|").strip() for cell in row.cells]
                    for row in block.rows
                ]
                for index, cells in enumerate(rows):
                    parts.append("| " + " | ".join(cells) + " |")
                    if index == 0:
                        parts.append("| " + " | ".join("---" for _ in cells) + " |")
                parts.append("")
                continue
            # Manual line breaks inside a DOCX paragraph are intentional, so they are kept.
            text = clean_text(block.text).strip()
            if not text:
                continue
            style = block.style.name if block.style is not None else ""
            if style == "Title":
                text = "# " + text.replace("\n", " ")
            elif style.startswith("Heading ") and style[8:].isdigit():
                text = "#" * min(6, int(style[8:])) + " " + text.replace("\n", " ")
            elif style.startswith("List"):
                text = "- " + text
            parts.extend([text, ""])
        return self._document(path, "\n".join(parts).strip())
