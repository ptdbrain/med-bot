from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from app.ingestion.base import DocumentLoader
from app.ingestion.normalizer import clean_text
from app.schemas.document import Document


class _TextExtractor(HTMLParser):
    """Render semantic blocks without executing HTML or including page furniture."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.ignored: list[str] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.table_first = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        style = re.sub(r"\s+", "", attributes.get("style") or "").lower()
        hidden = (
            tag in {"script", "style", "nav", "header", "footer", "noscript", "template"}
            or "hidden" in attributes
            or attributes.get("aria-hidden") == "true"
            or "display:none" in style
            or "visibility:hidden" in style
        )
        if self.ignored or hidden:
            if tag not in {
                "br",
                "hr",
                "img",
                "input",
                "meta",
                "link",
                "wbr",
                "source",
                "area",
                "embed",
                "col",
                "base",
                "param",
                "track",
            }:
                self.ignored.append(tag)
            return
        if self.cell is not None and tag in {"p", "div", "li", "ul", "ol", "section", "article", "blockquote"}:
            self.cell.append(" ")
            return
        if tag == "table":
            self.table_first = True
            self.parts.append("\n\n")
        elif tag == "tr":
            self.row = []
        elif tag in {"td", "th"}:
            self.cell = []
        elif re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"p", "div", "section", "article", "ul", "ol", "blockquote"}:
            self.parts.append("\n\n")
        elif tag == "br":
            (self.cell if self.cell is not None else self.parts).append(" " if self.cell is not None else "\n")

    def handle_endtag(self, tag: str) -> None:
        if self.ignored:
            if tag in self.ignored:
                index = len(self.ignored) - 1 - self.ignored[::-1].index(tag)
                del self.ignored[index:]
            return
        if self.cell is not None and tag in {"p", "div", "li", "ul", "ol", "section", "article", "blockquote"}:
            self.cell.append(" ")
            return
        if tag in {"td", "th"} and self.cell is not None:
            if self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()).replace("|", "\\|"))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.parts.append("| " + " | ".join(self.row) + " |\n")
            if self.table_first:
                self.parts.append("| " + " | ".join("---" for _ in self.row) + " |\n")
                self.table_first = False
            self.row = None
        elif tag in {"p", "div", "section", "article", "table"} or re.fullmatch(r"h[1-6]", tag):
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self.ignored:
            (self.cell if self.cell is not None else self.parts).append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        # clean_text: NFC, NBSP/zero-width/soft hyphen and ligatures; the Markdown structure is unchanged.
        text = clean_text("".join(self.parts))
        return re.sub(r"\n{3,}", "\n\n", text).strip()


class HtmlLoader(DocumentLoader):
    source_type = "html"

    def load(self, path: Path, content: bytes) -> Document:
        parser = _TextExtractor()
        parser.feed(content.decode("utf-8", errors="replace"))
        parser.close()
        return self._document(path, parser.text())
