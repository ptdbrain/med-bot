from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path

from app.ingestion.base import DocumentLoader
from app.ingestion.errors import ExtractionError, OCRUnavailableError
from app.ingestion.extraction_quality import DEFAULT_POLICY, PageQualityPolicy, assess_text, classify_page
from app.ingestion.layout import Line, analyze_lines, blocks_to_markdown
from app.ingestion.normalizer import body_font_size, clean_text, document_vocabulary, find_repeated_margins
from app.ingestion.ocr.base import OCRProvider
from app.ingestion.ocr.factory import ocr_fingerprint
from app.ingestion.pdf_renderer import PageLayout, PdfiumDocument, RenderedPage, pdfium_available
from app.schemas.document import Document
from app.schemas.extraction import (
    BBox,
    ExtractionReport,
    PageExtraction,
    SuppressedText,
    TextBlock,
    weighted_confidence,
)

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)
TABLE_SEPARATOR = re.compile(r"^\|(?: --- \|)+$")
PDF_LAYOUTS = {"blocks", "legacy"}
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PdfExtractionOptions:
    dpi: int = 250
    max_pages: int = 1000
    max_pixels: int = 25_000_000
    min_ocr_confidence: float = 0.6
    # "blocks": positioned text -> reading order, header/footer removal, structure, normalization.
    # "legacy": pypdf text as-is (sub-project A output), kept as a rollback path.
    layout: str = "blocks"

    def __post_init__(self) -> None:
        if self.layout not in PDF_LAYOUTS:
            raise ValueError(f"layout must be one of {sorted(PDF_LAYOUTS)}")


@dataclass
class _PageDraft:
    """Per-page extraction before document-level header/footer removal and layout analysis."""

    page_number: int
    classification: str
    status: str
    warnings: list[str]
    metrics: dict[str, float]
    lines: list[Line] = field(default_factory=list)  # native lines first, then OCR lines
    legacy_blocks: tuple[TextBlock, ...] = ()
    page_label: str | None = None


def _tokens(text: str) -> list[str]:
    return WORD_PATTERN.findall(unicodedata.normalize("NFC", text).casefold())


def _area(box: BBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(a: BBox, b: BBox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def is_duplicate_of_native(block: TextBlock, native_boxes: tuple[BBox, ...], native_tokens: set[str]) -> bool:
    """True when an OCR line repeats text the PDF text layer already provides at the same place."""
    tokens = _tokens(block.text)
    if not tokens:
        return True
    token_overlap = sum(1 for token in tokens if token in native_tokens) / len(tokens)
    block_area = _area(block.bbox) if block.bbox is not None else 0.0
    if block_area <= 0 or not native_boxes:
        # Without positions, only drop lines whose words all come from the text layer.
        return token_overlap == 1.0
    covered = min(1.0, sum(_intersection(block.bbox, box) for box in native_boxes) / block_area)
    best_coefficient = max(
        (_intersection(block.bbox, box) / min(block_area, _area(box)) for box in native_boxes if _area(box) > 0),
        default=0.0,
    )
    return covered >= 0.5 or (best_coefficient >= 0.5 and token_overlap >= 0.6)


class PdfLoader(DocumentLoader):
    """Native text first; render and OCR only scanned, garbled or mixed pages; then recover layout."""

    source_type = "pdf"

    def __init__(
        self,
        ocr: OCRProvider | None = None,
        *,
        options: PdfExtractionOptions | None = None,
        policy: PageQualityPolicy | None = None,
    ) -> None:
        self.ocr = ocr
        self.options = options or PdfExtractionOptions()
        self.policy = policy or DEFAULT_POLICY

    @property
    def legacy(self) -> bool:
        return self.options.layout == "legacy"

    def load(self, path: Path, content: bytes, progress=None) -> Document:
        """`progress(done, total)` is called after every page (ingest jobs show it and renew their lease)."""
        reader, labels = self._open_reader(content)
        renderer = self._open_renderer(content)
        try:
            total = len(reader.pages)
            drafts = []
            for index, page in enumerate(reader.pages, start=1):
                drafts.append(self._extract_page(index, page, renderer, labels.get(index)))
                if progress is not None:
                    progress(index, total)
        finally:
            if renderer is not None:
                renderer.close()
        pages = [self._legacy_page(draft) for draft in drafts] if self.legacy else self._structure(drafts)

        used_ocr = any("ocr" in page.methods for page in pages)
        report = ExtractionReport(
            pages=tuple(pages),
            ocr_provider=self.ocr.name if self.ocr is not None else None,
            fingerprint=self._fingerprint() if used_ocr else None,
            layout=self.options.layout,
        )
        if not report.usable_pages:
            failed = [page for page in pages if page.status == "failed"]
            reasons = sorted({warning for page in failed for warning in page.warnings})
            numbers = ", ".join(str(page.page_number) for page in failed) or "-"
            raise ExtractionError(
                "no_usable_text",
                f"PDF không có trang nào trích xuất được chữ. Trang lỗi: {numbers} ({', '.join(reasons) or 'blank'}).",
            )
        # Keep the Markdown/page-marker contract; legacy text-only output is byte-identical to the old loader.
        bodies = [page.text if self.legacy else blocks_to_markdown(page.blocks) for page in pages]
        text = "\n".join(f"\n\n<!-- page:{page.page_number} -->\n{body}" for page, body in zip(pages, bodies))
        return self._document(path, text, {"page_count": len(drafts), "extraction": report.to_dict()})

    @staticmethod
    def _open_renderer(content: bytes) -> PdfiumDocument | None:
        if not pdfium_available():
            return None
        try:
            return PdfiumDocument(content)
        except ExtractionError as exc:
            # pypdf already read the file; keep native text pages instead of failing the whole document.
            logger.warning("PDFium could not open a PDF that pypdf read (%s); OCR is disabled for it", exc.code)
            return None

    def _open_reader(self, content: bytes):
        try:
            from pypdf import PdfReader
            from pypdf.errors import PdfReadError
        except ImportError as exc:
            raise RuntimeError("Install pypdf to ingest PDF files.") from exc

        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted and not reader.decrypt(""):
                raise ExtractionError("pdf_encrypted", "PDF được bảo vệ bằng mật khẩu.")
            page_count = len(reader.pages)
        except ExtractionError:
            raise
        except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
            raise ExtractionError("pdf_corrupt", "Không đọc được cấu trúc PDF.") from exc
        if page_count > self.options.max_pages:
            raise ExtractionError(
                "pdf_too_many_pages", f"PDF có {page_count} trang, vượt giới hạn {self.options.max_pages}."
            )
        return reader, self._page_labels(reader)

    @staticmethod
    def _page_labels(reader) -> dict[int, str]:
        """Printed labels from /PageLabels (e.g. "iv", "A-3") when they differ from the 1-based page index."""
        try:
            if "/PageLabels" not in reader.root_object:
                return {}
            labels = reader.page_labels
        except Exception:  # noqa: BLE001 - labels are optional metadata; a broken tree must not fail ingest.
            logger.warning("Ignoring an unreadable /PageLabels tree")
            return {}
        return {index: label for index, label in enumerate(labels, start=1) if label and label != str(index)}

    def _positioned_lines(self, page_number: int, renderer: PdfiumDocument | None) -> list[Line]:
        if self.legacy or renderer is None:
            return []
        try:
            return list(renderer.text_lines(page_number) or ())
        except Exception:  # noqa: BLE001 - fall back to pypdf text for this page.
            logger.warning("PDFium text layout failed on page %d; using pypdf text", page_number)
            return []

    def _extract_page(self, page_number: int, pdf_page, renderer: PdfiumDocument | None, label: str | None):
        native_lines = self._positioned_lines(page_number, renderer)
        if native_lines:
            native = "\n".join(line.text for line in native_lines)
        else:
            # Legacy mode, rotated pages, or no PDFium text: pypdf text without positions.
            native = pdf_page.extract_text() or ""
            native_lines = [Line(text) for text in native.splitlines() if text.strip()]
        metrics = dict(assess_text(native))
        if renderer is None:
            layout = PageLayout(image_coverage=0.0, has_images=not native.strip())
        else:
            layout = renderer.layout(page_number)
        metrics["image_coverage"] = round(layout.image_coverage, 4)
        classification = classify_page(
            native, image_coverage=layout.image_coverage, has_visual_content=layout.has_images, policy=self.policy
        )
        native_blocks = (
            (TextBlock(block_id=f"p{page_number}-b0", page_number=page_number, kind="paragraph", text=native),)
            if native.strip()
            else ()
        )

        def draft(status: str, warnings=(), lines=(), blocks=()) -> _PageDraft:
            return _PageDraft(
                page_number, classification, status, list(warnings), metrics, list(lines), tuple(blocks), label
            )

        if classification == "blank":
            return draft("blank")
        if classification == "text":
            return draft("usable", lines=native_lines, blocks=native_blocks)

        # scan pages ignore a garbled/empty text layer; mixed pages keep native text and add OCR.
        mixed = classification == "mixed"
        keep_lines = native_lines if mixed else []
        keep_native = native_blocks if mixed else ()
        if renderer is None or self.ocr is None:
            warning = "renderer_unavailable" if renderer is None else "ocr_unavailable"
            return draft("review" if keep_native else "failed", (warning,), keep_lines, keep_native)

        warnings: list[str] = []
        try:
            rendered = renderer.render(page_number, dpi=self.options.dpi, max_pixels=self.options.max_pixels)
            result = self.ocr.recognize(rendered.png, page_number=page_number)
        except ExtractionError:
            raise
        except Exception as exc:  # noqa: BLE001 - one failed page must not abort the whole document.
            warning = "ocr_unavailable" if isinstance(exc, OCRUnavailableError) else "ocr_failed"
            logger.warning("OCR failed on PDF page %d (%s)", page_number, type(exc).__name__)
            return draft("review" if keep_native else "failed", (warning,), keep_lines, keep_native)
        if rendered.downscaled:
            warnings.append("page_downscaled")
        warnings.extend(warning for warning in result.warnings if warning not in warnings)

        ocr_blocks = self._ocr_blocks(result.blocks, rendered, keep_native, metrics)
        blocks = keep_native + ocr_blocks
        confidence = weighted_confidence(ocr_blocks)
        if confidence is not None:
            metrics["ocr_confidence"] = round(confidence, 4)
        status = "usable"
        if not blocks:
            warnings.append("ocr_empty")
            status = "failed"
        elif confidence is not None and confidence < self.options.min_ocr_confidence:
            warnings.append("low_ocr_confidence")
            status = "review"
        return draft(status, warnings, keep_lines + [Line.from_block(block) for block in ocr_blocks], blocks)

    @staticmethod
    def _legacy_page(draft: _PageDraft) -> PageExtraction:
        return PageExtraction(
            draft.page_number,
            draft.classification,
            draft.legacy_blocks,
            draft.status,
            tuple(draft.warnings),
            draft.metrics,
            page_label=draft.page_label,
        )

    @staticmethod
    def _structure(drafts: list[_PageDraft]) -> list[PageExtraction]:
        """Remove repeated headers/footers, then order, structure and normalize each page."""
        all_lines = [line for draft in drafts for line in draft.lines]
        vocabulary = document_vocabulary(line.text for line in all_lines)
        body_size = body_font_size(all_lines)
        margins = find_repeated_margins({draft.page_number: draft.lines for draft in drafts})
        pages: list[PageExtraction] = []
        for draft in drafts:
            drop = margins.get(draft.page_number, {})
            suppressed = tuple(
                SuppressedText(clean_text(draft.lines[index].text), reason) for index, reason in sorted(drop.items())
            )
            kept = [line for index, line in enumerate(draft.lines) if index not in drop]
            result = analyze_lines(kept, page_number=draft.page_number, vocabulary=vocabulary, body_size=body_size)
            warnings = draft.warnings + [warning for warning in result.warnings if warning not in draft.warnings]
            metrics = {**draft.metrics, **result.metrics}
            if suppressed:
                metrics["suppressed_lines"] = float(len(suppressed))
            status = draft.status
            if status in {"usable", "review"} and not result.blocks and suppressed:
                status = "blank"  # the page held only running headers/footers
            elif status == "usable" and "table_structure_uncertain" in result.warnings:
                status = "review"
            pages.append(
                PageExtraction(
                    draft.page_number,
                    draft.classification,
                    result.blocks,
                    status,
                    tuple(warnings),
                    metrics,
                    suppressed,
                    draft.page_label,
                )
            )
        return _continue_tables(pages)

    @staticmethod
    def _ocr_blocks(
        blocks: tuple[TextBlock, ...],
        rendered: RenderedPage,
        native_blocks: tuple[TextBlock, ...],
        metrics: dict[str, float],
    ) -> tuple[TextBlock, ...]:
        cleaned = tuple(block for block in blocks if block.text.strip())
        if not native_blocks:
            return cleaned
        native_tokens = set(_tokens(" ".join(block.text for block in native_blocks)))
        kept = tuple(
            block for block in cleaned if not is_duplicate_of_native(block, rendered.text_boxes, native_tokens)
        )
        metrics["ocr_lines_dropped"] = float(len(cleaned) - len(kept))
        return kept

    def _fingerprint(self) -> str:
        assert self.ocr is not None
        return ocr_fingerprint(self.ocr, dpi=self.options.dpi, max_pixels=self.options.max_pixels)


def _continue_tables(pages: list[PageExtraction]) -> list[PageExtraction]:
    """A table that opens a page and matches the column layout of a table closing the previous page is a
    continuation: repeat the previous header row so the continued rows stay self-describing."""
    result = list(pages)
    for index in range(1, len(result)):
        previous, page = result[index - 1], result[index]
        if not previous.blocks or not page.blocks:
            continue
        last, first = previous.blocks[-1], page.blocks[0]
        if last.kind != "table" or first.kind != "table":
            continue
        last_lines, first_lines = last.text.split("\n"), first.text.split("\n")
        if len(last_lines) < 2 or len(first_lines) < 2 or not TABLE_SEPARATOR.match(last_lines[1]):
            continue
        if first_lines[1] != last_lines[1]:
            continue  # different column count (or an uncertain table without a grid)
        metrics = {**page.metrics, "table_continued_from_page": float(previous.page_number)}
        if first_lines[0] != last_lines[0]:
            # The continuation's first line is a data row that was rendered as a header.
            first = replace(first, text="\n".join([last_lines[0], last_lines[1], first_lines[0], *first_lines[2:]]))
            metrics["table_header_repeated"] = 1.0
        result[index] = replace(page, blocks=(first, *page.blocks[1:]), metrics=metrics)
    return result
