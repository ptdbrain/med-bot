"""Cut long text to a token limit while keeping a target span (the matched child of a parent section)."""

from __future__ import annotations

from app.ingestion.tokenization import TokenCounter


def _prefix(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """Longest whitespace-ended prefix within the limit (binary search; only verified prefixes are kept)."""
    low, high, best = 0, len(text), 0
    while low <= high:
        middle = (low + high) // 2
        if counter.count(text[:middle].rstrip()) <= max_tokens:
            best, low = middle, middle + 1
        else:
            high = middle - 1
    cut = text[:best]
    if best < len(text) and " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.strip()


def anchor_span(parent: str, child: str, probe: int = 80) -> tuple[int, int]:
    """Where `child` sits in `parent`; (0, 0) when it cannot be found.

    The whole child is searched first. A table chunk is not a verbatim part of its parent (its caption and header are
    repeated from the top of the table), so it is then located by its last characters (the matched rows), and only
    after that by its first ones.
    """
    if not child:
        return (0, 0)
    position = parent.find(child)
    if position >= 0:
        return (position, position + len(child))
    tail = child[-probe:]
    position = parent.find(tail)
    if position >= 0:
        end = position + len(tail)
        return (max(0, end - len(child)), end)
    position = parent.find(child[:probe])
    return (position, position + len(child)) if position >= 0 else (0, 0)


def window_around(text: str, start: int, end: int, max_tokens: int, counter: TokenCounter) -> tuple[str, bool]:
    """`text` itself when it fits, else the widest window around `text[start:end]` that does (`(window, cut)`).

    The target span is kept whole when it fits; a target longer than the limit is cut from its start. The window
    grows on both sides and ends on whitespace, so words are never split.
    """
    if max_tokens <= 0:
        return "", bool(text)
    if counter.count(text) <= max_tokens:
        return text, False
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    if counter.count(text[start:end]) > max_tokens or start == end:
        return _prefix(text[start:], max_tokens, counter), True
    low, high, best = 0, len(text), 0
    while low <= high:
        middle = (low + high) // 2
        if counter.count(text[max(0, start - middle) : min(len(text), end + middle)].strip()) <= max_tokens:
            best, low = middle, middle + 1
        else:
            high = middle - 1
    left, right = max(0, start - best), min(len(text), end + best)
    if left > 0:
        space = text.find(" ", left, start)
        left = space + 1 if space != -1 else start
    if right < len(text):
        space = text.rfind(" ", end, right)
        right = space if space != -1 else end
    return text[left:right].strip(), True
