from __future__ import annotations

from pathlib import Path
from typing import Protocol

from app.ingestion.base import DocumentLoader
from app.ingestion.errors import ExtractionError
from app.ingestion.layout import Line, analyze_lines, blocks_to_markdown
from app.ingestion.normalizer import document_vocabulary
from app.ingestion.ocr.base import OCRProvider
from app.schemas.document import Document
from app.schemas.extraction import ExtractionReport, OCRResult, PageExtraction


class ImageCaptionProvider(Protocol):
    name: str

    def caption(self, filename: str, content: bytes) -> str: ...


class MockImageCaptioner:
    name = "mock"

    def caption(self, filename: str, content: bytes) -> str:
        return f"Mo ta anh hoc tap y khoa tu file {filename}. Can thay provider vision that neu dung production."


class ImageProcessor(DocumentLoader):
    """OCR an educational image; a caption is indexed only when a caption provider is configured."""

    source_type = "image"

    def __init__(
        self,
        ocr: OCRProvider | None = None,
        captioner: ImageCaptionProvider | None = None,
    ) -> None:
        self.ocr = ocr
        self.captioner = captioner

    def load(self, path: Path, content: bytes) -> Document:
        if self.ocr is None and self.captioner is None:
            raise ExtractionError("ocr_unavailable", "Chưa cấu hình OCR_PROVIDER để đọc chữ trong ảnh.")
        result = self.ocr.recognize(content, page_number=1) if self.ocr is not None else OCRResult(blocks=())
        lines = [Line.from_block(block) for block in result.blocks if block.text.strip()]
        # Same reading order, structure and normalization as scanned PDF pages.
        layout = analyze_lines(lines, page_number=1, vocabulary=document_vocabulary(line.text for line in lines))
        blocks = layout.blocks
        ocr_text = blocks_to_markdown(blocks).strip()
        caption = self.captioner.caption(path.name, content).strip() if self.captioner is not None else ""
        if not ocr_text and not caption:
            raise ExtractionError("no_usable_text", f"Không trích xuất được chữ từ ảnh {path.name}.")

        confidence = result.weighted_confidence()
        metrics = {"ocr_confidence": round(confidence, 4)} if confidence is not None else {}
        metrics.update(layout.metrics)
        warnings = result.warnings + layout.warnings + (() if blocks else ("ocr_empty",))
        page = PageExtraction(
            page_number=1,
            classification="scan",
            blocks=blocks,
            status="usable" if blocks and not layout.warnings else "review",
            warnings=warnings,
            metrics=metrics,
        )
        ocr_name = self.ocr.name if self.ocr is not None else None
        report = ExtractionReport(pages=(page,), ocr_provider=ocr_name, layout="blocks")

        text = f"OCR text:\n{ocr_text}"
        if caption:
            text += f"\n\nImage caption:\n{caption}"
        return self._document(
            path,
            text,
            {
                "image_path": path.as_posix(),
                "caption": caption or None,
                "ocr_provider": ocr_name,
                "caption_provider": self.captioner.name if self.captioner is not None else None,
                "extraction": report.to_dict(),
            },
        )
