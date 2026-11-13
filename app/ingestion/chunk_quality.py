"""Per-document chunk statistics, computed from chunk metadata only."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from app.schemas.document import Chunk


@dataclass(frozen=True)
class ChunkQualityReport:
    chunks: int
    token_counter: str | None
    token_counter_revision: str | None
    chunker_version: str | None
    token_p50: int
    token_p95: int
    token_max: int
    indexed_token_max: int
    below_min_tokens: int
    over_max_tokens: int
    duplicates_merged: int
    empty_dropped: int
    index_prefix_truncated: int
    table_header_repeats: int
    token_splits: int
    ocr_chunks: int
    low_confidence_ocr_chunks: int
    budget: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(values: list[int], share: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def assess_chunks(
    chunks: list[Chunk],
    *,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    empty_dropped: int = 0,
    low_confidence: float = 0.6,
    budget: dict[str, int] | None = None,
) -> ChunkQualityReport:
    extras = [chunk.metadata.extra for chunk in chunks]
    tokens = [int(extra.get("token_count", 0)) for extra in extras]
    indexed = [int(extra.get("indexed_token_count", extra.get("token_count", 0))) for extra in extras]
    ocr = [extra for extra in extras if "ocr" in str(extra.get("extraction_method", ""))]
    first = extras[0] if extras else {}
    return ChunkQualityReport(
        chunks=len(chunks),
        token_counter=first.get("token_counter"),
        token_counter_revision=first.get("token_counter_revision"),
        chunker_version=first.get("chunker_version"),
        token_p50=_percentile(tokens, 0.5),
        token_p95=_percentile(tokens, 0.95),
        token_max=max(tokens, default=0),
        indexed_token_max=max(indexed, default=0),
        below_min_tokens=sum(count < min_tokens for count in tokens) if min_tokens else 0,
        over_max_tokens=sum(count > max_tokens for count in indexed) if max_tokens else 0,
        duplicates_merged=sum(len(extra.get("source_occurrences", [])) for extra in extras),
        empty_dropped=empty_dropped,
        index_prefix_truncated=sum(bool(extra.get("index_prefix_truncated")) for extra in extras),
        table_header_repeats=sum(bool(extra.get("table_header_repeated")) for extra in extras),
        token_splits=sum(bool(extra.get("split_by_tokens")) for extra in extras),
        ocr_chunks=len(ocr),
        low_confidence_ocr_chunks=sum(
            extra.get("ocr_confidence") is not None and float(extra["ocr_confidence"]) < low_confidence for extra in ocr
        ),
        budget=dict(budget or {}),
    )
