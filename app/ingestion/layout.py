"""Reading order and block structure from positioned lines (native PDF text or OCR lines).

Pure geometry: no PDF or OCR library is imported here. Boxes are normalized page coordinates
``(x0, y0, x1, y1)`` in ``[0, 1]`` with a top-left origin. Lines without a box keep their input order.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import count

from app.ingestion.normalizer import BULLETS, body_font_size, clean_text, is_list_item, normalize_block
from app.schemas.extraction import BBox, BlockKind, BlockMethod, TextBlock, weighted_confidence

CAPTION_PATTERN = re.compile(
    r"^(?:Bảng|Hình|Biểu đồ|Sơ đồ|Table|Figure|Fig\.)\s+\d+(?:\.\d+)*\s*[.:\-–—]", re.IGNORECASE
)
TABLE_CAPTION_PATTERN = re.compile(r"^(?:Bảng|Table)\s+\d", re.IGNORECASE)
MARKER_ONLY = re.compile(rf"^(?:\(?\d{{1,3}}[.)]|[a-zđ][.)]|[{BULLETS}])$", re.IGNORECASE)
TERMINAL = (".", "!", "?", ":", "…", "。")


@dataclass(frozen=True)
class Line:
    """One visual line (or line segment) of text."""

    text: str
    bbox: BBox | None = None
    method: BlockMethod = "text"
    confidence: float | None = None
    font_size: float | None = None
    bold: bool = False

    @classmethod
    def from_block(cls, block: TextBlock) -> Line:
        return cls(block.text, block.bbox, block.method, block.confidence)

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]


@dataclass(frozen=True)
class LayoutPolicy:
    min_gutter: float = 0.015  # narrowest vertical whitespace accepted as a column gutter (page width share)
    min_column_lines: int = 3
    spanning_share: float = 0.2  # share of items allowed to cross a gutter (titles, tables, captions)
    full_line_fill: float = 0.85
    text_like_share: float = 0.5
    title_ratio: float = 1.6  # font size vs body size for a level-1 heading
    heading_ratio: float = 1.25
    ocr_heading_ratio: float = 1.6  # line height vs median height when there is no font size
    heading_max_words: int = 15
    bold_heading_max_words: int = 12
    paragraph_gap: float = 0.9  # vertical gap (x median line height) that starts a new paragraph
    indent: float = 0.02  # first-line indent (page width share)
    short_line: float = 0.12  # a line ending this far before the column edge may end a paragraph
    min_table_rows: int = 3
    short_cell_chars: int = 30
    text_column_chars: int = 20
    max_row_gap: float = 2.5  # rows further apart than this (x median line height) end a table
    anchor_tolerance: float = 0.015  # cell edges within this page-width share count as the same column


DEFAULT_LAYOUT = LayoutPolicy()


@dataclass(frozen=True)
class LayoutResult:
    blocks: tuple[TextBlock, ...]
    warnings: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class _Table:
    rows: list[list[Line]]
    columns: list[tuple[float, float]]
    uncertain: bool
    bbox: BBox  # includes the caption, so the caption travels with the table in reading order
    caption: Line | None = None
    caption_above: bool = True

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def lines(self) -> list[Line]:
        return [segment for row in self.rows for segment in row]


@dataclass(frozen=True)
class _Region:
    """The column (leaf region) an item was read from; drives paragraph rules."""

    key: int
    left: float
    right: float


def _union(boxes: Sequence[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _center_y(item) -> float:
    return (item.y0 + item.y1) / 2


def _rows(items: Sequence) -> list[list]:
    """Group items whose vertical extents overlap into rows, top to bottom, each sorted left to right."""
    rows: list[list] = []
    bounds: list[tuple[float, float]] = []
    for item in sorted(items, key=lambda i: (_center_y(i), i.x0)):
        if rows:
            top, bottom = bounds[-1]
            overlap = min(bottom, item.y1) - max(top, item.y0)
            if overlap >= 0.5 * max(1e-6, min(item.height, bottom - top)):
                rows[-1].append(item)
                bounds[-1] = (min(top, item.y0), max(bottom, item.y1))
                continue
        rows.append([item])
        bounds.append((item.y0, item.y1))
    return [sorted(row, key=lambda i: i.x0) for row in rows]


def _row_top(row) -> float:
    return min(item.y0 for item in row)


def _row_bottom(row) -> float:
    return max(item.y1 for item in row)


def _intervals(segments: Sequence[Line], min_gap: float) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for segment in sorted(segments, key=lambda s: s.x0):
        if merged and segment.x0 <= merged[-1][1] + min_gap:
            merged[-1][1] = max(merged[-1][1], segment.x1)
        else:
            merged.append([segment.x0, segment.x1])
    return [(left, right) for left, right in merged]


def _overlapping_columns(segment: Line, columns: list[tuple[float, float]]) -> list[int]:
    hits = []
    for index, (left, right) in enumerate(columns):
        overlap = min(right, segment.x1) - max(left, segment.x0)
        if overlap > 0.25 * min(segment.width, right - left) or (segment.width == 0 and left <= segment.x0 <= right):
            hits.append(index)
    return hits


def _is_text_column(segments: list[Line], column: tuple[float, float], policy: LayoutPolicy) -> bool:
    if len(segments) < 3:
        return False
    width = max(1e-6, column[1] - column[0])
    full = sum(1 for s in segments if s.width >= policy.full_line_fill * width)
    chars = statistics.median(len(s.text) for s in segments)
    return full / len(segments) >= 0.6 and chars >= policy.text_column_chars


class _TableFinder:
    def __init__(self, lines: list[Line], policy: LayoutPolicy, line_height: float) -> None:
        self.lines = lines
        self.policy = policy
        self.h = line_height

    def find(self) -> tuple[list[Line], list[_Table]]:
        rows = _rows(self.lines)
        tables: list[_Table] = []
        used: set[int] = set()
        index = 0
        while index < len(rows):
            if len(rows[index]) < 2:
                index += 1
                continue
            end = self._run_end(rows, index)
            table = self._table(rows[index : end + 1])
            if table is None:
                index += 1
                continue
            tables.append(table)
            used.update(id(segment) for segment in table.lines)
            if table.caption is not None:
                used.add(id(table.caption))
            index = end + 1
        return [line for line in self.lines if id(line) not in used], tables

    def _run_end(self, rows: list[list[Line]], start: int) -> int:
        limit = self.policy.max_row_gap * self.h
        anchors: list[float] = []
        self._add_anchors(anchors, rows[start])
        prose = self._prose_row(rows[start])
        end = start
        while end + 1 < len(rows):
            following = rows[end + 1]
            gap = _row_top(following) - _row_bottom(rows[end])
            if gap > limit:
                break
            if len(following) >= 2:
                if self._prose_row(following) != prose or not self._aligned(anchors, following):
                    break  # e.g. two text columns directly above a table: a different kind of row
                self._add_anchors(anchors, following)
                end += 1
                continue
            after = rows[end + 2] if end + 2 < len(rows) else None
            if after is not None and len(after) >= 2 and _row_top(after) - _row_bottom(following) <= limit:
                end += 1  # an interrupting row inside the table (wrapped or merged cell)
                continue
            if gap <= 0.3 * self.h:
                end += 1  # trailing wrapped cell
                continue
            break
        return end

    def _prose_row(self, row: list[Line]) -> bool:
        """Every segment is a long run of text, as in side-by-side text columns."""
        return all(len(segment.text) >= self.policy.text_column_chars + 5 for segment in row)

    @staticmethod
    def _add_anchors(anchors: list[float], row: list[Line]) -> None:
        # Left, right and centre edges, so left-, right- and centre-aligned cells all line up.
        for segment in row:
            anchors.extend((segment.x0, segment.x1, (segment.x0 + segment.x1) / 2))

    def _aligned(self, anchors: list[float], row: list[Line]) -> bool:
        tolerance = self.policy.anchor_tolerance
        matched = sum(
            1
            for segment in row
            if any(
                abs(edge - anchor) <= tolerance
                for edge in (segment.x0, segment.x1, (segment.x0 + segment.x1) / 2)
                for anchor in anchors
            )
        )
        return matched > len(row) / 2

    def _caption_near(self, box: BBox) -> tuple[Line, bool] | None:
        """A "Bảng N"/"Table N" line just above (preferred) or below the table, overlapping it horizontally."""
        found = None
        for line in self.lines:
            if not TABLE_CAPTION_PATTERN.match(line.text.strip()):
                continue
            if min(box[2], line.x1) <= max(box[0], line.x0):
                continue
            if 0 <= box[1] - line.y1 <= self.policy.max_row_gap * self.h:
                return line, True
            if found is None and 0 <= line.y0 - box[3] <= self.policy.max_row_gap * self.h:
                found = (line, False)
        return found

    def _table(self, rows: list[list[Line]]) -> _Table | None:
        policy = self.policy
        multi = [row for row in rows if len(row) >= 2]
        if len(rows) < policy.min_table_rows or len(multi) < 2:
            return None
        if all(MARKER_ONLY.match(row[0].text.strip()) for row in multi):
            return None  # "1." / "•" split from its text by a wide gap is a list, not a table
        typical = statistics.mode(len(row) for row in multi)
        columns = _intervals([s for row in multi if len(row) == typical for s in row], min_gap=0.005)
        if len(columns) < 2:
            return None
        uncertain = False
        assigned: dict[int, list[Line]] = {index: [] for index in range(len(columns))}
        for row in rows:
            for segment in row:
                hits = _overlapping_columns(segment, columns)
                if len(hits) != 1:
                    uncertain = True
                for hit in hits[:1]:
                    assigned[hit].append(segment)
        box = _union([s.bbox for row in rows for s in row])
        caption = self._caption_near(box)
        if caption is None:
            if all(_is_text_column(assigned[i], columns[i], policy) for i in assigned):
                return None
            short = statistics.median(len(s.text) for row in rows for s in row) <= policy.short_cell_chars
            if len(columns) < 3 and not short:
                return None
        if caption is None:
            return _Table(rows=rows, columns=columns, uncertain=uncertain, bbox=box)
        line, above = caption
        return _Table(rows, columns, uncertain, _union([box, line.bbox]), caption=line, caption_above=above)


def _table_text(table: _Table, h: float) -> str:
    if table.uncertain:
        return "\n".join(" | ".join(clean_text(s.text) for s in row) for row in table.rows)
    gaps = [
        _row_top(b) - _row_bottom(a)
        for a, b in zip(table.rows, table.rows[1:])
        if len(a) == len(table.columns) and len(b) == len(table.columns)
    ]
    tight = 0.5 * statistics.median(gaps) if gaps else 0.3 * h
    grid: list[list[str]] = []
    previous = None
    for row in table.rows:
        cells = [""] * len(table.columns)
        for segment in row:
            column = _overlapping_columns(segment, table.columns)[0]
            cells[column] = f"{cells[column]} {clean_text(segment.text)}".strip()
        continuation = (
            grid
            and previous is not None
            and len(row) < len(table.columns)
            and _row_top(row) - _row_bottom(previous) <= tight
        )
        if continuation:
            grid[-1] = [f"{old} {new}".strip() for old, new in zip(grid[-1], cells)]
        else:
            grid.append(cells)
        previous = row

    def render(cells: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    lines = [render(grid[0]), "| " + " | ".join("---" for _ in table.columns) + " |"]
    lines.extend(render(cells) for cells in grid[1:])
    return "\n".join(lines)


class _Orderer:
    """Recursive column split (largest gutter, spanning items cut the page into bands), then rows."""

    def __init__(self, policy: LayoutPolicy, *, line_height: float = 0.02, structure: bool = True) -> None:
        self.policy = policy
        self.h = line_height
        # ``structure``: find tables inside each column and join same-row segments (off for order_blocks).
        self.structure = structure
        self.keys = count()
        self.splits = 0

    def order(self, items: list, depth: int = 0) -> list[tuple[object, _Region]]:
        if not items:
            return []
        split = self._split(items) if depth < 2 else None
        if split is None:
            return self._leaf(items)
        ordered: list[tuple[object, _Region]] = []
        for left, right, spanning in split:
            ordered += self.order(left, depth + 1)
            ordered += self.order(right, depth + 1)
            if spanning is not None:
                ordered.append((spanning, _Region(next(self.keys), spanning.x0, spanning.x1)))
        return ordered

    def _leaf(self, items: list) -> list[tuple[object, _Region]]:
        region = _Region(next(self.keys), min(i.x0 for i in items), max(i.x1 for i in items))
        if self.structure:
            # A table inside one column of a multi-column page is only visible once the column is isolated.
            lines = [item for item in items if isinstance(item, Line)]
            if len(lines) >= self.policy.min_table_rows:
                remaining, tables = _TableFinder(lines, self.policy, self.h).find()
                items = [item for item in items if not isinstance(item, Line)] + remaining + tables
        ordered = []
        for row in _rows(items):
            for item in _merge_row(row) if self.structure else row:
                ordered.append((item, region))
        return ordered

    def _split(self, items: list):
        policy = self.policy
        n = len(items)
        if n < 2 * policy.min_column_lines:
            return None
        x_min, x_max = min(i.x0 for i in items), max(i.x1 for i in items)
        span = x_max - x_min
        if span <= 0:
            return None
        bins = 200
        step = span / bins
        coverage = [0] * bins
        for item in items:
            first = max(0, min(bins - 1, int((item.x0 - x_min) / step)))
            last = max(0, min(bins - 1, int((item.x1 - x_min) / step - 1e-9)))
            for index in range(first, last + 1):
                coverage[index] += 1
        allowance = max(1, int(policy.spanning_share * n))
        best = None
        index = 0
        while index < bins:
            if coverage[index] > allowance:
                index += 1
                continue
            start = index
            while index < bins and coverage[index] <= allowance:
                index += 1
            g0, g1 = x_min + start * step, x_min + index * step
            if start == 0 or index >= bins or g1 - g0 < policy.min_gutter:
                continue
            left = [i for i in items if i.x1 <= g0 + step]
            right = [i for i in items if i.x0 >= g1 - step]
            sided = {id(i) for i in left} | {id(i) for i in right}
            crossing = [i for i in items if id(i) not in sided]
            if len(left) < policy.min_column_lines or len(right) < policy.min_column_lines:
                continue
            if len(crossing) > allowance:
                continue
            if not (self._text_like(left) or self._text_like(right)):
                continue
            score = (min(len(left), len(right)), g1 - g0)
            if best is None or score > best[0]:
                best = (score, left, right, crossing)
        if best is None:
            return None
        _, left, right, crossing = best
        self.splits += 1
        spanning = sorted(crossing, key=lambda i: i.y0)
        bands = []
        for band in range(len(spanning) + 1):
            low = _center_y(spanning[band - 1]) if band > 0 else float("-inf")
            high = _center_y(spanning[band]) if band < len(spanning) else float("inf")
            bands.append(
                (
                    [i for i in left if low <= _center_y(i) < high],
                    [i for i in right if low <= _center_y(i) < high],
                    spanning[band] if band < len(spanning) else None,
                )
            )
        return bands

    def _text_like(self, items: list) -> bool:
        lines = [i for i in items if isinstance(i, Line)]
        if len(lines) < self.policy.min_column_lines:
            return False
        width = max(i.x1 for i in lines) - min(i.x0 for i in lines)
        full = sum(1 for i in lines if i.width >= self.policy.full_line_fill * width)
        return full / len(lines) >= self.policy.text_like_share


def _merge_row(row: list) -> list:
    """Join text segments that share a visual row (left to right) when they come from the same source."""
    merged: list = []
    for item in row:
        previous = merged[-1] if merged else None
        if isinstance(item, Line) and isinstance(previous, Line) and previous.method == item.method:
            texts = [t for t in (previous.text.strip(), item.text.strip()) if t]
            merged[-1] = Line(
                " ".join(texts),
                _union([previous.bbox, item.bbox]),
                previous.method,
                weighted_confidence([_as_block(previous), _as_block(item)]),
                previous.font_size or item.font_size,
                previous.bold and item.bold,
            )
        else:
            merged.append(item)
    return merged


def _as_block(line: Line) -> TextBlock:
    return TextBlock("tmp", 1, "paragraph", line.text, method=line.method, confidence=line.confidence)


@dataclass
class _Draft:
    kind: BlockKind
    region: _Region
    method: BlockMethod
    lines: list[Line]
    level: int | None = None
    item_x0: float = 0.0  # x0 of the current list item's first line


class _BlockBuilder:
    def __init__(self, page_number: int, policy: LayoutPolicy, vocabulary, body_size, lines: Sequence[Line]):
        self.page_number = page_number
        self.policy = policy
        self.vocabulary = vocabulary
        self.body_size = body_size
        self.h = _median_height(lines)
        # Height-based headings compare lines without font sizes among themselves (OCR boxes are taller
        # than native text boxes) and need a few lines for a meaningful median.
        unsized = [line for line in lines if line.font_size is None]
        self.unsized_h = _median_height(unsized) if len(unsized) >= 3 else None
        chars = sum(len(line.text) for line in lines) or 1
        self.bold_share = sum(len(line.text) for line in lines if line.bold) / chars
        self.blocks: list[TextBlock] = []
        self.warnings: list[str] = []
        self.metrics: dict[str, float] = {}

    def _add(self, kind: BlockKind, text: str, lines: list[Line], *, level: int | None = None, method=None) -> None:
        if not text:
            return
        boxes = [line.bbox for line in lines if line.bbox is not None]
        confidence = weighted_confidence([_as_block(line) for line in lines])
        self.blocks.append(
            TextBlock(
                block_id=f"p{self.page_number}-b{len(self.blocks)}",
                page_number=self.page_number,
                kind=kind,
                text=text,
                bbox=_union(boxes) if boxes else None,
                method=method or lines[0].method,
                confidence=confidence,
                level=level,
            )
        )

    def flush(self, draft: _Draft | None, *, wrapped: bool) -> None:
        if draft is None:
            return
        text = normalize_block(
            "\n".join(line.text for line in draft.lines), kind=draft.kind, wrapped=wrapped, vocabulary=self.vocabulary
        )
        self._add(draft.kind, text, draft.lines, level=draft.level)
        if draft.kind == "heading":
            self.metrics["headings"] = self.metrics.get("headings", 0.0) + 1

    def table(self, table: _Table) -> None:
        if table.uncertain and "table_structure_uncertain" not in self.warnings:
            self.warnings.append("table_structure_uncertain")
        self.metrics["tables"] = self.metrics.get("tables", 0.0) + 1
        if table.uncertain:
            self.metrics["tables_uncertain"] = self.metrics.get("tables_uncertain", 0.0) + 1
        methods = {segment.method for segment in table.lines}
        caption = table.caption
        if caption is not None and table.caption_above:
            self._add("caption", normalize_block(caption.text, kind="caption"), [caption])
        self._add("table", _table_text(table, self.h), table.lines, method="ocr" if "ocr" in methods else "text")
        if caption is not None and not table.caption_above:
            self._add("caption", normalize_block(caption.text, kind="caption"), [caption])

    def classify(self, line: Line) -> tuple[BlockKind, int | None]:
        text = line.text.strip()
        if CAPTION_PATTERN.match(text):
            return "caption", None
        if is_list_item(text):
            return "list", None
        words = len(text.split())
        if not any(c.isalpha() for c in text) or words > self.policy.heading_max_words or text.endswith((",", ";")):
            return "paragraph", None
        if line.font_size and self.body_size:
            ratio = line.font_size / self.body_size
            if ratio >= self.policy.title_ratio:
                return "heading", 1
            if ratio >= self.policy.heading_ratio:
                return "heading", 2
            if (
                line.bold
                and self.bold_share < 0.5
                and words <= self.policy.bold_heading_max_words
                and not text.endswith(".")
            ):
                return "heading", 3
        elif (
            line.font_size is None and self.unsized_h and line.height >= self.policy.ocr_heading_ratio * self.unsized_h
        ):
            return "heading", 2
        return "paragraph", None

    def continues(self, draft: _Draft, previous: Line, line: Line, kind: BlockKind, level, region) -> bool:
        policy = self.policy
        if line.method != draft.method:
            return False
        gap = line.y0 - previous.y1
        same_region = region.key == draft.region.key
        if kind == "heading" or draft.kind == "heading":
            return kind == draft.kind and level == draft.level and same_region and gap <= policy.paragraph_gap * self.h
        if kind == "caption" or kind == "list" and draft.kind != "list":
            return False
        if draft.kind == "caption":
            return same_region and gap <= 0.5 * self.h and not previous.text.rstrip().endswith(TERMINAL)
        if draft.kind == "list":
            if not same_region or gap > policy.paragraph_gap * self.h:
                return False
            if kind == "list":
                return True
            return line.x0 > draft.item_x0 + policy.indent / 2
        if not same_region:
            # A paragraph may continue at the top of the next column.
            text = line.text.lstrip()
            return not previous.text.rstrip().endswith(TERMINAL) and text[:1].islower()
        if gap > policy.paragraph_gap * self.h:
            return False
        if line.x0 - region.left > policy.indent and line.x0 > previous.x0 + policy.indent / 2:
            return False  # first-line indent
        short = previous.x1 < region.right - policy.short_line * (region.right - region.left)
        if short and previous.text.rstrip().endswith(TERMINAL):
            return False
        # A clear font size change starts a new block.
        return not (
            line.font_size and previous.font_size and abs(line.font_size - previous.font_size) > 0.15 * line.font_size
        )

    def build(self, ordered: list[tuple[object, _Region]]) -> None:
        draft: _Draft | None = None
        previous: Line | None = None
        for item, region in ordered:
            if isinstance(item, _Table):
                self.flush(draft, wrapped=True)
                draft, previous = None, None
                self.table(item)
                continue
            line: Line = item
            kind, level = self.classify(line)
            if (
                draft is not None
                and previous is not None
                and self.continues(draft, previous, line, kind, level, region)
            ):
                draft.lines.append(line)
                if kind == "list":
                    draft.item_x0 = line.x0
            else:
                self.flush(draft, wrapped=True)
                draft = _Draft(kind=kind, region=region, method=line.method, lines=[line], level=level, item_x0=line.x0)
            previous = line
        self.flush(draft, wrapped=True)


def _median_height(lines: Sequence[Line]) -> float:
    heights = [line.height for line in lines if line.bbox is not None and line.height > 0]
    return statistics.median(heights) if heights else 0.02


def _unpositioned(lines: Sequence[Line], builder: _BlockBuilder) -> None:
    draft: list[Line] = []
    draft_kind: BlockKind | None = None
    for line in lines:
        kind: BlockKind = "list" if is_list_item(line.text.strip()) else "paragraph"
        if kind != draft_kind or (draft and line.method != draft[0].method):
            if draft:
                builder.flush(_Draft(draft_kind, _Region(-1, 0, 1), draft[0].method, draft), wrapped=False)
            draft, draft_kind = [], kind
        draft.append(line)
    if draft:
        builder.flush(_Draft(draft_kind, _Region(-1, 0, 1), draft[0].method, draft), wrapped=False)


def analyze_lines(
    lines: Sequence[Line],
    *,
    page_number: int,
    vocabulary: frozenset[str] = frozenset(),
    body_size: float | None = None,
    policy: LayoutPolicy = DEFAULT_LAYOUT,
) -> LayoutResult:
    """Order lines, recover tables/headings/lists/captions/paragraphs and normalize each block."""
    lines = [line for line in lines if line.text.strip()]
    positioned = [line for line in lines if line.bbox is not None]
    unpositioned = [line for line in lines if line.bbox is None]
    builder = _BlockBuilder(page_number, policy, vocabulary, body_size or body_font_size(positioned), positioned)
    height = builder.h
    if positioned:
        # Full-width tables first, so a two-column split cannot cut them apart.
        remaining, tables = _TableFinder(positioned, policy, height).find()
        orderer = _Orderer(policy, line_height=height)
        builder.build(orderer.order([*remaining, *tables]))
        if orderer.splits:
            builder.metrics["column_splits"] = float(orderer.splits)
    if unpositioned:
        _unpositioned(unpositioned, builder)
    return LayoutResult(tuple(builder.blocks), tuple(builder.warnings), builder.metrics)


def order_blocks(blocks: Sequence[TextBlock], policy: LayoutPolicy = DEFAULT_LAYOUT) -> list[TextBlock]:
    """Reading order for positioned blocks (columns, spanning blocks); unpositioned blocks keep order at the end."""
    positioned = [block for block in blocks if block.bbox is not None]
    proxies = [Line(block.text, block.bbox, block.method) for block in positioned]
    owner = {id(proxy): block for proxy, block in zip(proxies, positioned)}
    ordered = [owner[id(item)] for item, _ in _Orderer(policy, structure=False).order(proxies)]
    return ordered + [block for block in blocks if block.bbox is None]


def block_markdown(block: TextBlock) -> str:
    if block.kind == "heading":
        return "#" * (block.level or 2) + " " + block.text
    return block.text


def blocks_to_markdown(blocks: Sequence[TextBlock]) -> str:
    return "\n\n".join(text for text in (block_markdown(block) for block in blocks) if text)


__all__ = [
    "DEFAULT_LAYOUT",
    "LayoutPolicy",
    "LayoutResult",
    "Line",
    "analyze_lines",
    "block_markdown",
    "blocks_to_markdown",
    "order_blocks",
]
