"""Text cleanup and block normalization that never rewrites numbers, units, negations or identifiers.

Also finds running headers/footers: lines repeated in the page margins of enough pages.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.schemas.extraction import BBox

# Presentation-form ligatures only; NFKC would also rewrite symbols such as "m²" or "µ".
LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
INVISIBLE = {"\u00ad", "\u200b", "\u2060", "\ufeff"}
SPACE_LIKE = re.compile(r"[\t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
MULTI_SPACE = re.compile(r" {2,}")
# "»" and "›" also cover OCR misreads of "•"; "➢"/"❖" are common in Vietnamese slides.
BULLETS = "•◦▪▫●○■□‣⁃∙·»›➢➤►▶✓✔◆◇❖\\-–—*+"
BULLET_PATTERN = re.compile(rf"^[{BULLETS}]\s+")
NUMBERED_PATTERN = re.compile(r"^(?:\(?\d{1,3}[.)]|[a-zđ][.)]|[ivxlc]{1,6}[.)])\s+", re.IGNORECASE)
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
TRAILING_LETTERS = re.compile(r"([^\W\d_]+)-$", re.UNICODE)
LEADING_LETTERS = re.compile(r"^([^\W\d_]+)", re.UNICODE)
DIGITS = re.compile(r"\d+")
LINE_END_HYPHEN = re.compile(r"\w-$", re.UNICODE)


def clean_text(text: str) -> str:
    """NFC, ligatures, odd spaces and invisible characters; keeps line breaks and every visible symbol."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    characters = []
    for character in text:
        if character in INVISIBLE:
            continue
        if character in LIGATURES:
            characters.append(LIGATURES[character])
        elif character != "\n" and unicodedata.category(character) == "Cc" and character != "\t":
            continue
        else:
            characters.append(character)
    text = SPACE_LIKE.sub(" ", "".join(characters))
    return "\n".join(MULTI_SPACE.sub(" ", line).strip() for line in text.split("\n"))


def document_vocabulary(texts: Iterable[str]) -> frozenset[str]:
    """Casefolded words and hyphenated compounds seen in a document; evidence for de-hyphenation."""
    words: set[str] = set()
    for text in texts:
        words.update(match.casefold() for match in WORD_PATTERN.findall(unicodedata.normalize("NFC", text)))
    return frozenset(words)


def is_list_item(text: str) -> bool:
    return bool(BULLET_PATTERN.match(text) or NUMBERED_PATTERN.match(text))


def _join_wrapped(lines: list[str], vocabulary: frozenset[str]) -> str:
    joined = lines[0]
    for line in lines[1:]:
        left = TRAILING_LETTERS.search(joined)
        right = LEADING_LETTERS.match(line)
        if left and right:
            head, tail = left.group(1), right.group(1)
            merged, compound = (head + tail).casefold(), f"{head}-{tail}".casefold()
            # Remove a line-break hyphen only with evidence; otherwise keep it (IL-6, beta-blocker).
            if head.islower() and tail.islower() and merged in vocabulary and compound not in vocabulary:
                joined = joined[:-1] + line
            else:
                joined += line
        elif LINE_END_HYPHEN.search(joined) and line[:1].isalnum():
            joined += line
        else:
            joined += " " + line
    return joined


def _normalize_list(lines: list[str], wrapped: bool, vocabulary: frozenset[str]) -> str:
    items: list[list[str]] = []
    for line in lines:
        if is_list_item(line) or not items or not wrapped:
            bullet = BULLET_PATTERN.match(line)
            if bullet:
                rest = line[bullet.end() :]
                while repeated := BULLET_PATTERN.match(rest):  # OCR often doubles a marker ("» - item")
                    rest = rest[repeated.end() :]
                line = f"- {rest}"
            items.append([line])
        else:
            items[-1].append(line)
    return "\n".join(_join_wrapped(item, vocabulary) for item in items)


def normalize_block(
    text: str,
    *,
    kind: str,
    wrapped: bool = False,
    vocabulary: frozenset[str] = frozenset(),
) -> str:
    """Normalize one block. ``wrapped`` means newlines inside are layout line wraps (PDF/OCR)."""
    lines = [line for line in clean_text(text).split("\n") if line]
    if not lines:
        return ""
    if kind == "table":
        return "\n".join(lines)
    if kind == "list":
        return _normalize_list(lines, wrapped, vocabulary)
    return _join_wrapped(lines, vocabulary) if wrapped else "\n".join(lines)


class MarginLine(Protocol):
    text: str
    bbox: BBox | None
    font_size: float | None


@dataclass(frozen=True)
class MarginPolicy:
    zone: float = 0.12  # top/bottom share of the page height where headers/footers live
    outer_lines: int = 2  # positioned: only the two outermost lines per edge are candidates
    unpositioned_outer_lines: int = 1
    min_pages: int = 3
    min_share: float = 0.6
    max_words: int = 20
    max_counter_words: int = 6  # word limit for lines that repeat only up to a changing number
    max_font_ratio: float = 1.15  # bigger text (titles) is never treated as page furniture
    max_height_ratio: float = 1.5  # same guard for lines without font size (OCR)


def body_font_size(lines: Iterable[MarginLine]) -> float | None:
    """Most common font size weighted by characters (the body text size)."""
    weights: Counter[float] = Counter()
    for line in lines:
        if line.font_size:
            weights[round(line.font_size, 1)] += len(line.text.strip())
    return weights.most_common(1)[0][0] if weights else None


def _signature(text: str) -> str:
    return DIGITS.sub("#", clean_text(text).casefold())


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _candidates(
    lines: Sequence[MarginLine], policy: MarginPolicy, body_size, body_height
) -> dict[int, tuple[str, int]]:
    """``{line_index: (reason, rank)}``; rank 0 is the outermost line of the top/bottom margin."""
    positioned = [index for index, line in enumerate(lines) if line.bbox is not None and line.text.strip()]
    if not positioned:
        indexes = [index for index, line in enumerate(lines) if line.text.strip()]
        if len(indexes) < 3:
            return {}
        count = policy.unpositioned_outer_lines
        found = {i: ("header", rank) for rank, i in enumerate(indexes[:count])}
        found.update({i: ("footer", rank) for rank, i in enumerate(reversed(indexes[-count:]))})
        return found

    def eligible(index: int) -> bool:
        line = lines[index]
        if len(line.text.split()) > policy.max_words:
            return False
        if line.font_size is not None and body_size:
            return line.font_size <= body_size * policy.max_font_ratio
        height = line.bbox[3] - line.bbox[1]
        return not body_height or height <= body_height * policy.max_height_ratio

    top = sorted((i for i in positioned if lines[i].bbox[3] <= policy.zone), key=lambda i: lines[i].bbox[1])
    bottom = sorted((i for i in positioned if lines[i].bbox[1] >= 1 - policy.zone), key=lambda i: -lines[i].bbox[3])
    found = {i: ("header", rank) for rank, i in enumerate(top[: policy.outer_lines]) if eligible(i)}
    found.update({i: ("footer", rank) for rank, i in enumerate(bottom[: policy.outer_lines]) if eligible(i)})
    return found


def find_repeated_margins(
    pages: Mapping[int, Sequence[MarginLine]], *, policy: MarginPolicy = MarginPolicy()
) -> dict[int, dict[int, str]]:
    """Return ``{page_number: {line_index: "header"|"footer"}}`` for lines to suppress.

    A margin line is suppressed when the same text (digits treated as wildcards, so "Trang 3" matches
    "Trang 4") sits in the same margin on at least ``min_pages`` pages and ``min_share`` of the pages that have
    text. Repeated sentences in the body are never candidates.
    """
    all_lines = [line for lines in pages.values() for line in lines if line.text.strip()]
    content_pages = sum(1 for lines in pages.values() if any(line.text.strip() for line in lines))
    if content_pages < policy.min_pages:
        return {}
    body_size = body_font_size(all_lines)
    body_height = _median([line.bbox[3] - line.bbox[1] for line in all_lines if line.bbox is not None])

    groups: dict[tuple[str, str], list[tuple[int, int, int, str]]] = defaultdict(list)
    for page_number, lines in pages.items():
        for index, (reason, rank) in _candidates(lines, policy, body_size, body_height).items():
            text = clean_text(lines[index].text).casefold()
            groups[(reason, _signature(text))].append((page_number, index, rank, text))

    needed = max(policy.min_pages, policy.min_share * content_pages)
    suppressed: dict[int, dict[int, str]] = defaultdict(dict)
    for (reason, signature), occurrences in groups.items():
        if not signature:
            continue
        if len({text for *_, text in occurrences}) > 1:
            # Text differs only in numbers ("Trang 3"/"Trang 4"): accept just the outermost line and short
            # labels, so a body sentence such as "... ở trang 3." near the margin is never removed.
            if len(WORD_PATTERN.findall(signature)) > policy.max_counter_words:
                continue
            occurrences = [occurrence for occurrence in occurrences if occurrence[2] == 0]
        if len({page for page, *_ in occurrences}) >= needed:
            for page_number, index, *_ in occurrences:
                suppressed[page_number][index] = reason
    return dict(suppressed)
