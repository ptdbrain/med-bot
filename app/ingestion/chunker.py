from __future__ import annotations

import re
from datetime import UTC, datetime

from app.ingestion.tokenization import LexicalTokenCounter, TokenCounter
from app.schemas.document import Chunk, ChunkMetadata, Document
from app.utils.hashing import short_hash, stable_hash

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")
PAGE_MARKER_PATTERN = re.compile(r"<!--\s*page:(\d+)\s*-->")
# The extraction and chunking reports stay on the document; chunks get only their page's provenance.
CHUNK_EXCLUDED_METADATA = {"created_at", "image_path", "extraction", "chunking"}


def page_provenance(extraction: object) -> dict[int, dict]:
    if not isinstance(extraction, dict):
        return {}
    provenance: dict[int, dict] = {}
    for page in extraction.get("pages", []):
        methods = page.get("methods") or []
        record: dict = {"extraction_method": "+".join(methods) if methods else "none"}
        confidence = (page.get("metrics") or {}).get("ocr_confidence")
        if confidence is not None:
            record["ocr_confidence"] = confidence
        if page.get("page_label"):
            # Printed label ("iv", "A-3"); page_number stays the 1-based PDF page index.
            record["page_label"] = page["page_label"]
        provenance[int(page["page_number"])] = record
    return provenance


BOUNDARY_PATTERN = re.compile(r"(?:\n\s*\n|(?<=[.!?])[\]\"')]*\s+|\n)")


class TextChunker:
    def __init__(
        self,
        chunk_size: int = 900,
        chunk_overlap: int = 120,
        min_chunk_size: int | None = None,
        max_tokens: int | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if min_chunk_size is None:
            min_chunk_size = min(180, max(1, chunk_size // 4))
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if min_chunk_size <= 0 or min_chunk_size > chunk_size:
            raise ValueError("min_chunk_size must be between 1 and chunk_size")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.token_counter = token_counter or LexicalTokenCounter()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, document: Document) -> list[Chunk]:
        sections = self._split_sections(document.text)
        chunks: list[Chunk] = []
        created_at = document.metadata.get("created_at") or datetime.now(UTC).isoformat()
        provenance = page_provenance(document.metadata.get("extraction"))

        for section_index, (section_title, page_number, text) in enumerate(sections):
            parent_key = f"{document.doc_id}:{section_title or '__document__'}:{page_number or 0}:{section_index}"
            parent_id = f"parent-{short_hash(parent_key)}"
            for chunk_index, (part, char_start, char_end) in enumerate(self._window(text)):
                cleaned = part.strip()
                if not cleaned:
                    continue
                chunk_hash = stable_hash(
                    f"{document.doc_id}:{section_title}:{page_number}:{section_index}:{char_start}:{cleaned}"
                )
                chunk_id = f"{document.doc_id}-{short_hash(chunk_hash)}"
                metadata = ChunkMetadata(
                    doc_id=document.doc_id,
                    source_path=document.source_path,
                    source_type=document.source_type,
                    title=document.title,
                    page_number=page_number,
                    section_title=section_title,
                    created_at=created_at,
                    hash=chunk_hash,
                    image_path=document.metadata.get("image_path"),
                    parent_id=parent_id,
                    extra={
                        **{k: v for k, v in document.metadata.items() if k not in CHUNK_EXCLUDED_METADATA},
                        **provenance.get(page_number or 1, {}),
                        "chunk_index": chunk_index,
                        "section_index": section_index,
                        "token_count": self.token_counter.count(cleaned),
                        "token_counter": getattr(self.token_counter, "name", type(self.token_counter).__name__),
                        "char_start": char_start,
                        "char_end": char_end,
                    },
                )
                chunks.append(Chunk(chunk_id=chunk_id, text=cleaned, metadata=metadata))
        return chunks

    def _split_sections(self, text: str) -> list[tuple[str | None, int | None, str]]:
        current_heading: str | None = None
        current_page: int | None = None
        buffer: list[str] = []
        sections: list[tuple[str | None, int | None, str]] = []

        def flush() -> None:
            if buffer:
                sections.append((current_heading, current_page, "\n".join(buffer).strip()))
                buffer.clear()

        for line in text.splitlines():
            page_match = PAGE_MARKER_PATTERN.search(line)
            if page_match:
                flush()
                current_page = int(page_match.group(1))
                continue

            heading_match = HEADING_PATTERN.match(line.strip())
            if heading_match:
                flush()
                current_heading = heading_match.group(2).strip()
                buffer.append(current_heading)
            else:
                buffer.append(line)
        flush()
        if not sections and text.strip():
            sections.append((current_heading, current_page, text.strip()))
        return sections

    def _window(self, text: str) -> list[tuple[str, int, int]]:

        if len(text) <= self.chunk_size and (
            self.max_tokens is None or self.token_counter.count(text.strip()) <= self.max_tokens
        ):
            left = len(text) - len(text.lstrip())
            right = len(text.rstrip())
            return [(text[left:right], left, right)] if right > left else []

        # Keep a complete Markdown table together when it fits either budget.
        # Oversized tables remain contiguous slices, without fabricated header offsets.
        tables = [
            (match.start(), match.end())
            for match in re.finditer(r"(?m)^\|[^\n]*(?:\n\|[^\n]*)+", text)
            if len(match.group()) <= self.chunk_size
            and (self.max_tokens is None or self.token_counter.count(match.group()) <= self.max_tokens)
        ]
        boundaries = [
            match.end()
            for match in BOUNDARY_PATTERN.finditer(text)
            if not any(left < match.end() < right for left, right in tables)
        ]
        boundaries = sorted(set(boundaries + [left for left, _ in tables]))
        parts: list[tuple[str, int, int]] = []
        start = 0
        while start < len(text):
            hard_end = min(len(text), start + self.chunk_size)
            if self.max_tokens is not None:
                # Scan backwards: tokenizer counts need not be monotonic for prefixes.
                while hard_end > start and self.token_counter.count(text[start:hard_end].strip()) > self.max_tokens:
                    hard_end -= 1
                if hard_end == start:
                    raise ValueError("Token budget cannot fit a single character")
            for table_start, table_end in tables:
                if start <= table_start < hard_end < table_end:
                    hard_end = table_start
                    break
            lower_bound = start + min(
                self.min_chunk_size,
                max(1, self.chunk_size // 2),
            )
            candidates = [boundary for boundary in boundaries if lower_bound <= boundary <= hard_end]
            end = candidates[-1] if candidates else hard_end
            overlap_target = max(start + 1, end - self.chunk_overlap)
            aligned_starts = [boundary for boundary in boundaries if overlap_target <= boundary < end]
            next_start = aligned_starts[0] if aligned_starts else overlap_target
            if self.max_tokens is None and 0 < len(text) - next_start < self.min_chunk_size:
                end = len(text)

            raw = text[start:end]
            left = len(raw) - len(raw.lstrip())
            right = len(raw.rstrip())
            if right > left:
                parts.append((raw[left:right], start + left, start + right))
            if end >= len(text):
                break
            if next_start <= start:
                next_start = end
            start = next_start
        return parts
