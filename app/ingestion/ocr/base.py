"""OCR provider contract shared by PDF and image ingestion."""

from __future__ import annotations

from typing import Protocol

from app.schemas.extraction import OCRResult


class OCRProvider(Protocol):
    """Recognize text in one image (PNG/JPEG/... bytes).

    ``revision`` identifies engine version and language data so OCR output can be versioned.
    Implementations must raise ``OCRUnavailableError`` when the engine or a requested language pack is
    missing instead of silently falling back to another language, and ``ExtractionError`` for unreadable
    input images.
    """

    name: str

    @property
    def revision(self) -> str: ...

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult: ...
