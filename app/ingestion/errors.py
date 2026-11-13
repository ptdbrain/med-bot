"""Coded extraction errors shared by loaders, OCR adapters and API routes."""

from __future__ import annotations


class ExtractionError(ValueError):
    """The uploaded content cannot produce usable text (client-side problem, HTTP 400)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{message} [{code}]")
        self.code = code


class OCRUnavailableError(RuntimeError):
    """The configured OCR engine, binary or language pack is not installed (server-side problem)."""
