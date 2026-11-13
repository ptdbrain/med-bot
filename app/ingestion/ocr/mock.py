"""Deterministic demo OCR. It never reads pixels and is labelled as mock output."""

from __future__ import annotations

from app.schemas.extraction import OCRResult, TextBlock


class MockOCRProvider:
    name = "mock"
    revision = "mock-1"
    languages: tuple[str, ...] = ()

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        block = TextBlock(
            block_id=f"p{page_number}-o0",
            page_number=page_number,
            kind="paragraph",
            text="Mock OCR (chế độ demo): chưa trích xuất chữ thật. Cấu hình OCR_PROVIDER=tesseract hoặc paddle.",
            method="ocr",
        )
        return OCRResult(blocks=(block,), confidence=None, warnings=("mock_ocr",))
