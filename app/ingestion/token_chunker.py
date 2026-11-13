"""Structure-aware chunking in tokens of a named tokenizer.

Sections (a heading or a page marker starts one) are split into blocks (heading, paragraph, list, table) and
blocks into pieces (sentence, list item, table row, table header). Pieces are packed into chunks up to a target
size; the hard maximum applies to the indexed text (title + section title + body + special tokens). Every chunk
is built from slices of `Document.text` and records them as `source_spans`; parents keep the original section
text. Design: docs/superpowers/specs/2026-11-12-token-chunking-design.md.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.ingestion.chunk_quality import ChunkQualityReport, assess_chunks
from app.ingestion.chunker import CHUNK_EXCLUDED_METADATA, HEADING_PATTERN, PAGE_MARKER_PATTERN, page_provenance
from app.ingestion.layout import TABLE_CAPTION_PATTERN
from app.ingestion.normalizer import BULLET_PATTERN, NUMBERED_PATTERN
from app.ingestion.tokenization import OffsetTokenCounter
from app.schemas.document import Chunk, ChunkMetadata, Document, ParentSection
from app.utils.hashing import short_hash, stable_hash

CHUNKER_VERSION = "token-v1"
OFFSET_SPACE = "document_text"
# The title/section prefix may use at most this share of the hard maximum before it is cut.
PREFIX_SHARE_DIVISOR = 4
TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?$")
SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(\s+)")
# The whitespace-delimited token before a period: "TS", "e.g", "mmol/L", "3.5".
LAST_TOKEN = re.compile(r"(\S+)$")
# Letters joined by periods ("e.g", "U.S", "v.v") are abbreviations; "3.5" or "mmol/L" are not.
DOTTED_LETTERS = re.compile(r"^[^\W\d_](?:\.[^\W\d_])+$")
OPENERS = "\"'“‘(["
# Lower-case abbreviations that end with a period but not a sentence (Vietnamese and English titles/references).
# Not "ca" (a Vietnamese word: "3 ca. Bệnh nhân...") and not "etc" (usually ends a sentence).
ABBREVIATIONS = frozenset(
    {"ts", "ths", "bs", "bsck", "pgs", "gs", "tp", "tt", "ks", "ds", "cn", "dr", "mr", "mrs", "ms", "prof"}
    | {"vs", "fig", "tab", "no", "vol", "ed", "al", "approx", "cf", "st", "tr"}
)
OVERLAP_KINDS = frozenset({"sentence", "item"})


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in SENTENCE_END.finditer(text, start, end):
        following = match.end()
        if following >= end:
            break
        upcoming = text[following]
        if upcoming in OPENERS and following + 1 < end:
            upcoming = text[following + 1]
        if not (upcoming.isupper() or upcoming.isdigit()):
            continue
        token = LAST_TOKEN.search(text, max(cursor, match.start() - 32), match.start())
        if token and _abbreviation(token.group(1).lstrip(OPENERS)):
            continue
        spans.append((cursor, match.start(1)))
        cursor = following
    if cursor < end:
        spans.append((cursor, end))
    return spans


def _abbreviation(token: str) -> bool:
    if len(token) == 1:
        return token.isalpha()  # an initial such as "A." in "A. B. Cushing"
    return token.lower() in ABBREVIATIONS or bool(DOTTED_LETTERS.match(token))


def split_sentences(text: str) -> list[str]:
    """Sentences of one paragraph; decimals (`135.5`) and abbreviations (`TS.`, `e.g.`) do not end one."""
    end = len(text.rstrip())
    start = len(text) - len(text.lstrip())
    return [text[left:right] for left, right in _sentence_spans(text, start, end)]


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    tokens: int
    kind: str  # sentence | item | row | header | heading | window
    block_kind: str


@dataclass
class _Block:
    kind: str
    pieces: list[_Piece]
    header: tuple[int, int] | None = None
    header_tokens: int = 0

    @property
    def tokens(self) -> int:
        return sum(piece.tokens for piece in self.pieces)


@dataclass
class _Draft:
    pieces: list[_Piece] = field(default_factory=list)
    overlap: int = 0  # leading pieces repeated from the previous chunk
    header: tuple[int, int] | None = None  # repeated table caption/header span
    header_tokens: int = 0

    @property
    def tokens(self) -> int:
        return self.header_tokens + sum(piece.tokens for piece in self.pieces)

    @property
    def own_tokens(self) -> int:
        return sum(piece.tokens for piece in self.pieces[self.overlap :])

    def segments(self) -> list[tuple[int, int]]:
        body = (self.pieces[0].start, self.pieces[-1].end)
        return [self.header, body] if self.header else [body]


@dataclass(frozen=True)
class _Section:
    title: str | None
    page: int | None
    start: int
    end: int
    heading: bool  # the section text starts with its heading line


@dataclass(frozen=True)
class _Line:
    start: int
    end: int
    kind: str  # blank | heading | table | item | text
    indented: bool


@dataclass(frozen=True)
class _Budget:
    prefix: str
    prefix_tokens: int
    prefix_truncated: bool
    body_target: int
    body_max: int


@dataclass(frozen=True)
class ChunkingResult:
    chunks: list[Chunk]
    parents: list[ParentSection]
    report: ChunkQualityReport
    empty_dropped: int = 0


class TokenChunker:
    def __init__(
        self,
        counter: OffsetTokenCounter,
        target_tokens: int = 500,
        overlap_tokens: int = 80,
        min_tokens: int = 100,
        max_tokens: int = 640,
    ) -> None:
        if not 0 < min_tokens <= target_tokens <= max_tokens:
            raise ValueError("token budgets must satisfy 0 < min_tokens <= target_tokens <= max_tokens")
        if not 0 <= overlap_tokens < target_tokens:
            raise ValueError("overlap_tokens must be within [0, target_tokens)")
        self.counter = counter
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    @property
    def budget(self) -> dict[str, int]:
        return {
            "target_tokens": self.target_tokens,
            "overlap_tokens": self.overlap_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }

    def chunk(self, document: Document) -> list[Chunk]:
        return self.chunk_document(document).chunks

    def assess(self, chunks: list[Chunk], *, empty_dropped: int = 0) -> ChunkQualityReport:
        return assess_chunks(
            chunks,
            min_tokens=self.min_tokens,
            max_tokens=self.max_tokens,
            empty_dropped=empty_dropped,
            budget=self.budget,
        )

    def chunk_document(self, document: Document) -> ChunkingResult:
        text = document.text
        created_at = document.metadata.get("created_at") or datetime.now(UTC).isoformat()
        shared = {key: value for key, value in document.metadata.items() if key not in CHUNK_EXCLUDED_METADATA}
        provenance = page_provenance(document.metadata.get("extraction"))
        counter_name = getattr(self.counter, "name", type(self.counter).__name__)
        counter_revision = getattr(self.counter, "revision", "unknown")
        chunks: list[Chunk] = []
        parents: list[ParentSection] = []
        dropped = 0

        for section_index, section in enumerate(_sections(text)):
            parent_key = f"{document.doc_id}:{section.title or '__document__'}:{section.page or 0}:{section_index}"
            parent_id = f"parent-{short_hash(parent_key)}"
            budget = self._budget(document.title, section.title)
            drafts = self._fit(text, self._merge_tail(self._pack(text, section, budget), budget), budget)
            page_extra = {**shared, **provenance.get(section.page or 1, {})}
            section_chunks = 0
            for chunk_index, draft in enumerate(drafts):
                segments = draft.segments()
                body = "\n".join(text[start:end] for start, end in segments)
                if not any(character.isalnum() for character in body):
                    dropped += 1
                    continue
                chunk_hash = stable_hash(f"{document.doc_id}:{section_index}:{segments}:{body}")
                extra = {
                    **page_extra,
                    "chunk_index": chunk_index,
                    "section_index": section_index,
                    "token_count": self.counter.count(body),
                    "indexed_token_count": self._indexed_tokens(budget.prefix, body),
                    "token_counter": counter_name,
                    "token_counter_revision": counter_revision,
                    "chunker_version": CHUNKER_VERSION,
                    "overlap_tokens": sum(piece.tokens for piece in draft.pieces[: draft.overlap]),
                    "block_kinds": list(dict.fromkeys(piece.block_kind for piece in draft.pieces)),
                    "source_spans": [{"page_number": section.page, "start": s, "end": e} for s, e in segments],
                    "offset_space": OFFSET_SPACE,
                }
                if len(segments) == 1:
                    extra["char_start"], extra["char_end"] = segments[0]
                if draft.header:
                    extra["table_header_repeated"] = True
                if any(piece.kind == "window" for piece in draft.pieces):
                    extra["split_by_tokens"] = True
                if extra["token_count"] < self.min_tokens:
                    extra["short_semantic_unit"] = True
                if budget.prefix_truncated:
                    extra["index_prefix"] = budget.prefix
                    extra["index_prefix_truncated"] = True
                metadata = ChunkMetadata(
                    doc_id=document.doc_id,
                    source_path=document.source_path,
                    source_type=document.source_type,
                    title=document.title,
                    created_at=created_at,
                    hash=chunk_hash,
                    page_number=section.page,
                    section_title=section.title,
                    image_path=document.metadata.get("image_path"),
                    parent_id=parent_id,
                    extra=extra,
                )
                chunks.append(
                    Chunk(chunk_id=f"{document.doc_id}-{short_hash(chunk_hash)}", text=body, metadata=metadata)
                )
                section_chunks += 1
            if section_chunks:
                section_text = text[section.start : section.end]
                parents.append(
                    ParentSection(
                        parent_id=parent_id,
                        text=section_text,
                        metadata=ChunkMetadata(
                            doc_id=document.doc_id,
                            source_path=document.source_path,
                            source_type=document.source_type,
                            title=document.title,
                            created_at=created_at,
                            hash=stable_hash(section_text),
                            page_number=section.page,
                            section_title=section.title,
                            image_path=document.metadata.get("image_path"),
                            parent_id=parent_id,
                            extra={
                                **page_extra,
                                "section_index": section_index,
                                "char_start": section.start,
                                "char_end": section.end,
                                "offset_space": OFFSET_SPACE,
                                "chunker_version": CHUNKER_VERSION,
                            },
                        ),
                    )
                )

        kept = _merge_duplicates(chunks)
        return ChunkingResult(kept, parents, self.assess(kept, empty_dropped=dropped), dropped)

    # -- budget -----------------------------------------------------------------------------------------------

    def _special_tokens(self) -> int:
        return int(getattr(self.counter, "special_tokens", 0))

    def _indexed_tokens(self, prefix: str, body: str) -> int:
        return self.counter.count("\n".join(value for value in (prefix, body) if value)) + self._special_tokens()

    def _budget(self, title: str | None, section_title: str | None) -> _Budget:
        prefix = "\n".join(value for value in (title, section_title) if value)
        tokens = self.counter.count(prefix) if prefix else 0
        allowed = self.max_tokens // PREFIX_SHARE_DIVISOR
        truncated = tokens > allowed
        if truncated:
            offsets = self.counter.offsets(prefix)
            keep = allowed
            prefix = prefix[: offsets[keep - 1][1]] if keep > 0 else ""
            while prefix and self.counter.count(prefix) > allowed:
                keep -= 1
                prefix = prefix[: offsets[keep - 1][1]] if keep > 0 else ""
            tokens = self.counter.count(prefix) if prefix else 0
        reserved = tokens + self._special_tokens()
        body_max = self.max_tokens - reserved
        if body_max < 1:
            raise ValueError("The token budget leaves no room for chunk text.")
        body_target = max(1, min(body_max, self.target_tokens - reserved))
        return _Budget(prefix, tokens, truncated, body_target, body_max)

    # -- packing ----------------------------------------------------------------------------------------------

    def _pack(self, text: str, section: _Section, budget: _Budget) -> list[_Draft]:
        drafts: list[_Draft] = []
        current = _Draft()

        def close() -> _Draft:
            nonlocal current
            if current.pieces:
                drafts.append(current)
            current = _Draft()
            return current

        def open_after(block: _Block, piece: _Piece, needed: int) -> None:
            # A table continuing in a new chunk repeats its caption/header; other content gets sentence overlap.
            if piece.kind == "row" and block.header and block.header_tokens + needed <= budget.body_max:
                current.header, current.header_tokens = block.header, block.header_tokens
                return
            overlap = self._overlap(drafts[-1]) if drafts else []
            while overlap and sum(p.tokens for p in overlap) + needed > budget.body_max:
                overlap.pop(0)
            current.pieces.extend(overlap)
            current.overlap = len(overlap)

        def add(piece: _Piece, block: _Block) -> None:
            if piece.tokens > budget.body_max:
                for window in self._windows(text, piece, budget.body_max):
                    if current.pieces:
                        close()
                    current.pieces.append(window)
                return
            fits_target = current.tokens + piece.tokens <= budget.body_target
            grows_small = current.tokens < self.min_tokens and current.tokens + piece.tokens <= budget.body_max
            if not current.pieces or fits_target or grows_small:
                current.pieces.append(piece)
                return
            close()
            open_after(block, piece, piece.tokens)
            current.pieces.append(piece)

        for block in _blocks(text, section, self.counter):
            # A block larger than the target is always packed piece by piece, even into a small chunk.
            if current.tokens + block.tokens <= budget.body_target or (
                current.tokens < self.min_tokens
                and block.tokens <= budget.body_target
                and current.tokens + block.tokens <= budget.body_max
            ):
                current.pieces.extend(block.pieces)
                continue
            if current.pieces and current.tokens >= self.min_tokens and block.tokens <= budget.body_target:
                close()
                open_after(block, block.pieces[0], block.tokens)
                current.pieces.extend(block.pieces)
                continue
            for piece in block.pieces:
                add(piece, block)
        close()
        return drafts

    def _overlap(self, previous: _Draft) -> list[_Piece]:
        chosen: list[_Piece] = []
        total = 0
        # Never the whole previous chunk, so every chunk moves forward.
        for piece in reversed(previous.pieces[1:]):
            if piece.kind not in OVERLAP_KINDS or total + piece.tokens > self.overlap_tokens:
                break
            chosen.insert(0, piece)
            total += piece.tokens
        return chosen

    def _merge_tail(self, drafts: list[_Draft], budget: _Budget) -> list[_Draft]:
        if len(drafts) < 2:
            return drafts
        previous, last = drafts[-2], drafts[-1]
        own = last.pieces[last.overlap :]
        if last.own_tokens < self.min_tokens and previous.tokens + last.own_tokens <= budget.body_max:
            previous.pieces.extend(own)
            return drafts[:-1]
        return drafts

    def _windows(self, text: str, piece: _Piece, size: int) -> Iterator[_Piece]:
        """Cut one piece at token offsets; each window is verified with the counter and always advances."""
        offsets = [
            (piece.start + start, piece.start + end)
            for start, end in self.counter.offsets(text[piece.start : piece.end])
        ]
        if offsets:
            # Equal-sized windows, so the last one is not a tiny remainder.
            size = math.ceil(len(offsets) / math.ceil(len(offsets) / size))
        index, previous_end = 0, piece.start
        while index < len(offsets):
            stop = min(len(offsets), index + size)
            while True:
                start, end = max(offsets[index][0], previous_end), offsets[stop - 1][1]
                tokens = self.counter.count(text[start:end])
                if tokens <= size or stop - 1 == index:
                    break
                stop -= 1
            if end > start:
                yield _Piece(start, end, tokens, "window", piece.block_kind)
            index, previous_end = stop, max(previous_end, end)

    def _fit(self, text: str, drafts: list[_Draft], budget: _Budget) -> list[_Draft]:
        """Recount each chunk exactly; move pieces out of any chunk a non-additive tokenizer put over the limit."""
        fitted: list[_Draft] = []
        pending = list(drafts)
        while pending:
            draft = pending.pop(0)
            body = "\n".join(text[start:end] for start, end in draft.segments())
            excess = self._indexed_tokens(budget.prefix, body) - self.max_tokens
            if excess <= 0:
                fitted.append(draft)
            elif len(draft.pieces) - draft.overlap > 1:
                tail = draft.pieces.pop()
                following = pending[0] if pending else None
                own = following.pieces[following.overlap :] if following else []
                if following and not following.header and own and own[0].start >= tail.end:
                    # The moved piece starts the next chunk; that chunk's overlap was copied from this one.
                    following.pieces, following.overlap = [tail, *own], 0
                    pending.insert(0, draft)
                else:
                    pending[:0] = [draft, _Draft(pieces=[tail])]
            elif draft.overlap:
                draft.pieces.pop(0)
                draft.overlap -= 1
                pending.insert(0, draft)
            elif draft.header:
                draft.header, draft.header_tokens = None, 0
                pending.insert(0, draft)
            else:
                size = draft.pieces[0].tokens - excess
                if size < 1:
                    raise ValueError("The token budget cannot fit a single token of chunk text.")
                pending[:0] = [_Draft(pieces=[window]) for window in self._windows(text, draft.pieces[0], size)]
        return fitted


# -- parsing -----------------------------------------------------------------------------------------------------


def _line_spans(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    position = start
    while position < end:
        newline = text.find("\n", position, end)
        line_end = end if newline == -1 else newline
        yield position, line_end
        position = line_end + 1


def _sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    title: str | None = None
    page: int | None = None
    start = 0
    heading_start: int | None = None

    def flush(end: int) -> None:
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            sections.append(_Section(title, page, left, right, left == heading_start))

    for line_start, line_end in _line_spans(text, 0, len(text)):
        line = text[line_start:line_end]
        marker = PAGE_MARKER_PATTERN.search(line)
        if marker:
            flush(line_start)
            page = int(marker.group(1))
            start, heading_start = line_end, None
            continue
        stripped = line.strip()
        heading = HEADING_PATTERN.match(stripped)
        if heading:
            flush(line_start)
            title = heading.group(2).strip()
            start = line_start + (len(line) - len(line.lstrip())) + heading.start(2)
            heading_start = start
    flush(len(text))
    return sections


def _classify(text: str, section: _Section) -> list[_Line]:
    lines: list[_Line] = []
    for line_start, line_end in _line_spans(text, section.start, section.end):
        raw = text[line_start:line_end]
        stripped = raw.strip()
        start = line_start + len(raw) - len(raw.lstrip())
        end = line_start + len(raw.rstrip())
        if not stripped:
            kind = "blank"
        elif section.heading and line_start == section.start:
            kind = "heading"
        elif stripped.startswith("|") or " | " in stripped:
            kind = "table"  # Markdown rows, or `cell | cell` rows of a table the layout step was unsure about
        elif BULLET_PATTERN.match(stripped) or NUMBERED_PATTERN.match(stripped):
            kind = "item"
        else:
            kind = "text"
        lines.append(_Line(start, end, kind, start > line_start))
    return lines


def _blocks(text: str, section: _Section, counter) -> list[_Block]:
    def piece(start: int, end: int, kind: str, block_kind: str) -> _Piece:
        return _Piece(start, end, counter.count(text[start:end]), kind, block_kind)

    lines = _classify(text, section)
    blocks: list[_Block] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.kind == "blank":
            index += 1
        elif line.kind == "heading":
            blocks.append(_Block("heading", [piece(line.start, line.end, "heading", "heading")]))
            index += 1
        elif line.kind == "table":
            rows = []
            while index < len(lines) and lines[index].kind == "table":
                rows.append(lines[index])
                index += 1
            blocks.append(_table_block(text, rows, blocks, piece))
        elif line.kind == "item":
            items: list[_Piece] = []
            while index < len(lines) and lines[index].kind == "item":
                end = lines[index].end
                start = lines[index].start
                index += 1
                # Indented lines continue the item (wrapped Markdown list items).
                while index < len(lines) and lines[index].kind == "text" and lines[index].indented:
                    end = lines[index].end
                    index += 1
                items.append(piece(start, end, "item", "list"))
            blocks.append(_Block("list", items))
        else:
            start = line.start
            end = line.end
            index += 1
            while index < len(lines) and lines[index].kind == "text":
                end = lines[index].end
                index += 1
            sentences = [piece(s, e, "sentence", "paragraph") for s, e in _sentence_spans(text, start, end)]
            blocks.append(_Block("paragraph", sentences))
    return blocks


def _table_block(text: str, rows: list[_Line], blocks: list[_Block], piece) -> _Block:
    caption: tuple[int, int] | None = None
    previous = blocks[-1] if blocks else None
    if previous and previous.kind == "paragraph":
        line = text[previous.pieces[0].start : previous.pieces[-1].end]
        if "\n" not in line and TABLE_CAPTION_PATTERN.match(line):
            blocks.pop()  # "Bảng 1. ..." right above the table belongs to it and repeats with its header
            caption = (previous.pieces[0].start, previous.pieces[-1].end)
    has_header = len(rows) >= 2 and TABLE_SEPARATOR.match(text[rows[1].start : rows[1].end].strip())
    body_rows = rows[2:] if has_header else rows
    pieces: list[_Piece] = []
    if has_header or caption is not None:
        header_start = caption[0] if caption is not None else rows[0].start
        header_end = rows[1].end if has_header else caption[1]
        pieces.append(piece(header_start, header_end, "header", "table"))
    pieces.extend(piece(row.start, row.end, "row", "table") for row in body_rows)
    block = _Block("table", pieces)
    if pieces and pieces[0].kind == "header":
        block.header, block.header_tokens = (pieces[0].start, pieces[0].end), pieces[0].tokens
    return block


def _merge_duplicates(chunks: list[Chunk]) -> list[Chunk]:
    """Store identical chunk text once; later occurrences keep their page/section/spans for citations."""
    canonical: dict[str, Chunk] = {}
    kept: list[Chunk] = []
    for chunk in chunks:
        first = canonical.get(chunk.text)
        if first is None:
            canonical[chunk.text] = chunk
            kept.append(chunk)
            continue
        occurrence = {
            "page_number": chunk.metadata.page_number,
            "section_title": chunk.metadata.section_title,
            "parent_id": chunk.metadata.parent_id,
            "source_spans": chunk.metadata.extra["source_spans"],
        }
        if chunk.metadata.extra.get("page_label"):
            occurrence["page_label"] = chunk.metadata.extra["page_label"]
        first.metadata.extra.setdefault("source_occurrences", []).append(occurrence)
    return kept
