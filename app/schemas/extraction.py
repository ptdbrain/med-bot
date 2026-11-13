"""Page/block extraction records with provenance for PDF and image ingestion."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

BBox = tuple[float, float, float, float]
BlockKind = Literal["heading", "paragraph", "list", "table", "caption"]
BlockMethod = Literal["text", "ocr"]
PageClassification = Literal["text", "scan", "mixed", "blank"]
PageStatus = Literal["usable", "review", "failed", "blank"]

BLOCK_KINDS = {"heading", "paragraph", "list", "table", "caption"}
BLOCK_METHODS = {"text", "ocr"}
PAGE_CLASSIFICATIONS = {"text", "scan", "mixed", "blank"}
PAGE_STATUSES = {"usable", "review", "failed", "blank"}


def _check_confidence(value: float | None) -> None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f"confidence must be None or within [0, 1], got {value}")


@dataclass(frozen=True)
class TextBlock:
    """A unit of extracted text.

    ``bbox`` is normalized ``(x0, y0, x1, y1)`` in ``[0, 1]`` with a top-left origin, relative to the
    page (PDF) or image. ``confidence=None`` means the provider gave no confidence; it is not ``0.0``.
    """

    block_id: str
    page_number: int
    kind: BlockKind
    text: str
    bbox: BBox | None = None
    method: BlockMethod = "text"
    confidence: float | None = None
    # Heading level 1-6 (Markdown "#" count); None for other kinds.
    level: int | None = None

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number is 1-based")
        if self.level is not None and (self.kind != "heading" or not 1 <= self.level <= 6):
            raise ValueError("level is only valid for headings and must be within 1-6")
        if self.kind not in BLOCK_KINDS:
            raise ValueError(f"unsupported block kind '{self.kind}'")
        if self.method not in BLOCK_METHODS:
            raise ValueError(f"unsupported block method '{self.method}'")
        if self.bbox is not None:
            x0, y0, x1, y1 = self.bbox
            if not (0.0 <= x0 <= x1 <= 1.0 and 0.0 <= y0 <= y1 <= 1.0):
                raise ValueError(f"bbox must be normalized and ordered, got {self.bbox}")
        _check_confidence(self.confidence)
        object.__setattr__(self, "text", unicodedata.normalize("NFC", self.text))


@dataclass(frozen=True)
class OCRResult:
    blocks: tuple[TextBlock, ...]
    confidence: float | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)

    def weighted_confidence(self) -> float | None:
        return weighted_confidence(self.blocks)


def weighted_confidence(blocks: tuple[TextBlock, ...] | list[TextBlock]) -> float | None:
    """Character-weighted mean confidence over blocks that report one."""
    scored = [(len(block.text), block.confidence) for block in blocks if block.confidence is not None and block.text]
    total = sum(weight for weight, _ in scored)
    if not total:
        return None
    return sum(weight * confidence for weight, confidence in scored) / total


@dataclass(frozen=True)
class SuppressedText:
    """A line removed as page furniture, kept for audit."""

    text: str
    reason: Literal["header", "footer"]

    def to_dict(self) -> dict[str, str]:
        return {"text": self.text, "reason": self.reason}


@dataclass(frozen=True)
class PageExtraction:
    page_number: int
    classification: PageClassification
    blocks: tuple[TextBlock, ...]
    status: PageStatus
    warnings: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)
    suppressed: tuple[SuppressedText, ...] = ()
    # Printed label from the PDF /PageLabels tree when it differs from the 1-based page index.
    page_label: str | None = None

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number is 1-based")
        if self.classification not in PAGE_CLASSIFICATIONS:
            raise ValueError(f"unsupported page classification '{self.classification}'")
        if self.status not in PAGE_STATUSES:
            raise ValueError(f"unsupported page status '{self.status}'")

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks if block.text)

    @property
    def methods(self) -> list[str]:
        return [method for method in ("text", "ocr") if any(block.method == method for block in self.blocks)]

    def to_dict(self) -> dict[str, Any]:
        """Compact provenance record; block text is intentionally not duplicated into metadata."""
        record: dict[str, Any] = {
            "page_number": self.page_number,
            "classification": self.classification,
            "status": self.status,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "block_count": len(self.blocks),
            "methods": self.methods,
        }
        kinds: dict[str, int] = {}
        for block in self.blocks:
            kinds[block.kind] = kinds.get(block.kind, 0) + 1
        if kinds:
            record["block_kinds"] = kinds
        if self.suppressed:
            record["suppressed"] = [item.to_dict() for item in self.suppressed]
        if self.page_label is not None:
            record["page_label"] = self.page_label
        return record


@dataclass(frozen=True)
class ExtractionReport:
    pages: tuple[PageExtraction, ...]
    ocr_provider: str | None = None
    fingerprint: str | None = None
    # "blocks" (layout + normalization) or "legacy"; None for loaders that do not analyze layout.
    layout: str | None = None

    @property
    def usable_pages(self) -> tuple[int, ...]:
        return tuple(page.page_number for page in self.pages if page.status in {"usable", "review"} and page.text)

    def summary(self) -> dict[str, Any]:
        def count(classification: str) -> int:
            return sum(1 for page in self.pages if page.classification == classification)

        return {
            "pages": len(self.pages),
            "text_pages": count("text"),
            "scan_pages": count("scan"),
            "mixed_pages": count("mixed"),
            "blank_pages": count("blank"),
            "ocr_pages": sum(1 for page in self.pages if "ocr" in page.methods),
            "review_pages": sum(1 for page in self.pages if page.status == "review"),
            "failed_pages": [page.page_number for page in self.pages if page.status == "failed"],
            "warnings": sum(len(page.warnings) for page in self.pages),
            "ocr_provider": self.ocr_provider,
            "suppressed_lines": sum(len(page.suppressed) for page in self.pages),
            "tables": sum(1 for page in self.pages for block in page.blocks if block.kind == "table"),
            "headings": sum(1 for page in self.pages for block in page.blocks if block.kind == "heading"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "ocr_provider": self.ocr_provider,
            "fingerprint": self.fingerprint,
            "layout": self.layout,
            "summary": self.summary(),
            "pages": [page.to_dict() for page in self.pages],
        }
