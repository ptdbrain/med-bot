"""PDFium-backed page layout inspection and grayscale rendering for OCR.

Only ``pypdfium2`` is required: PNG encoding is done here so rendering needs neither Pillow nor numpy.
"""

from __future__ import annotations

import ctypes
import math
import statistics
import struct
import zlib
from dataclasses import dataclass, field
from typing import Self

from app.ingestion.errors import ExtractionError
from app.ingestion.layout import Line
from app.schemas.extraction import BBox

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class PageLayout:
    image_coverage: float
    has_images: bool


@dataclass(frozen=True)
class RenderedPage:
    png: bytes
    width: int
    height: int
    downscaled: bool
    # Native text rectangles, normalized to the rendered image (top-left origin).
    text_boxes: tuple[BBox, ...]


# A new segment starts after a horizontal gap wider than this many font sizes (column gutters, table cells).
SEGMENT_GAP_EM = 1.5
BOLD_WEIGHT = 600
BOLD_NAME_MARKERS = ("bold", "black", "heavy", "semibold", "demi")
FORCE_BOLD_FLAG = 1 << 18


@dataclass
class _Segment:
    chars: list[str] = field(default_factory=list)
    left: float = math.inf
    right: float = -math.inf
    bottom: float = math.inf
    top: float = -math.inf
    last_right: float = -math.inf
    sizes: list[float] = field(default_factory=list)
    letters: int = 0
    bold_letters: int = 0

    def add(self, character: str, box: tuple[float, float, float, float], size: float, bold: bool) -> None:
        left, bottom, right, top = box
        self.chars.append(character)
        self.left, self.right = min(self.left, left), max(self.right, right)
        self.bottom, self.top = min(self.bottom, bottom), max(self.top, top)
        self.last_right = right
        if size > 0:
            self.sizes.append(size)
        if character.isalpha():
            self.letters += 1
            self.bold_letters += bold

    @property
    def size(self) -> float:
        return statistics.median(self.sizes) if self.sizes else max(1.0, (self.top - self.bottom) * 1.4)

    def continues(self, box: tuple[float, float, float, float], size: float) -> bool:
        left, bottom, _, top = box
        em = max(size, self.size, 1.0)
        height = top - bottom
        line_height = self.top - self.bottom
        if height <= 0.1 or line_height <= 0.1:
            same_line = abs(bottom - self.bottom) < 0.5 * em
        else:
            same_line = min(top, self.top) - max(bottom, self.bottom) >= 0.3 * min(height, line_height)
        gap = left - self.last_right
        return same_line and -0.5 * em <= gap <= SEGMENT_GAP_EM * em


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_png_gray(buffer: bytes, width: int, height: int, stride: int) -> bytes:
    """Encode an 8-bit grayscale buffer (rows of ``stride`` bytes) as PNG."""
    data = bytes(buffer)  # one copy from the ctypes buffer; slicing bytes is cheap
    raw = bytearray()
    for row in range(height):
        start = row * stride
        raw += b"\x00"
        raw += data[start : start + width]
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )


def pdfium_available() -> bool:
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        return False
    return True


class PdfiumDocument:
    """One open PDF; pages are inspected and rendered one at a time."""

    def __init__(self, content: bytes) -> None:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_raw

        self._pdfium = pdfium
        self._raw = pdfium_raw
        self._image_type = pdfium_raw.FPDF_PAGEOBJ_IMAGE
        try:
            self._document = pdfium.PdfDocument(content)
        except pdfium.PdfiumError as exc:
            code = "pdf_encrypted" if "password" in str(exc).lower() else "pdf_corrupt"
            raise ExtractionError(code, "PDFium không mở được tệp PDF.") from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._document.close()

    def __len__(self) -> int:
        return len(self._document)

    def text_lines(self, page_number: int) -> tuple[Line, ...] | None:
        """Positioned native text segments in content order; ``None`` for rotated pages.

        Characters join a segment while they stay on the same baseline band and the horizontal gap is below
        ``SEGMENT_GAP_EM`` font sizes, so column gutters and table cells become separate segments.
        """
        page = self._document[page_number - 1]
        try:
            if page.get_rotation() % 360:
                return None
            crop = page.get_bbox()  # effective (inherited) crop box; get_cropbox ignores inheritance
            textpage = page.get_textpage()
            try:
                return tuple(self._segments(textpage, crop))
            finally:
                textpage.close()
        finally:
            page.close()

    def _segments(self, textpage, crop) -> list[Line]:
        raw = self._raw
        handle = textpage.raw
        left, right, bottom, top = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        font_name, flags = ctypes.create_string_buffer(128), ctypes.c_int()
        segments: list[_Segment] = []
        current: _Segment | None = None
        pending_space = pending_break = False
        high_surrogate: int | None = None
        for index in range(textpage.count_chars()):
            if raw.FPDFText_IsHyphen(handle, index) == 1:
                character = "-"  # PDFium marks a line-end hyphen (unicode 0x2); evidence is checked later
            else:
                code = raw.FPDFText_GetUnicode(handle, index)
                if 0xD800 <= code <= 0xDBFF:
                    high_surrogate = code
                    continue
                if 0xDC00 <= code <= 0xDFFF and high_surrogate is not None:
                    code = 0x10000 + ((high_surrogate - 0xD800) << 10) + (code - 0xDC00)
                high_surrogate = None
                if code in (0, 0xFFFE, 0xFFFF) or 0xD800 <= code <= 0xDFFF:
                    continue
                character = chr(code)
            if character in "\r\n":
                pending_break = True
                continue
            if character.isspace():
                pending_space = True
                continue
            if not raw.FPDFText_GetCharBox(handle, index, left, right, bottom, top):
                continue
            box = (left.value, bottom.value, right.value, top.value)
            size = raw.FPDFText_GetFontSize(handle, index)
            bold = character.isalpha() and self._is_bold(handle, index, font_name, flags)
            if current is not None and current.continues(box, size):
                gap = box[0] - current.last_right
                # PDFium's generated line break inside one visual line (e.g. a subscript) is not a space.
                if pending_space or (pending_break and gap > 0.2 * max(size, 1.0)):
                    current.chars.append(" ")
            else:
                current = _Segment()
                segments.append(current)
            current.add(character, box, size, bold)
            pending_space = pending_break = False
        return [line for line in (self._line(segment, crop) for segment in segments) if line is not None]

    def _is_bold(self, handle, index: int, font_name, flags) -> bool:
        if self._raw.FPDFText_GetFontWeight(handle, index) >= BOLD_WEIGHT:
            return True
        # Non-embedded standard fonts (e.g. Helvetica-Bold) report no weight; their name carries it.
        length = self._raw.FPDFText_GetFontInfo(handle, index, font_name, len(font_name), ctypes.byref(flags))
        name = font_name.value[: max(0, length - 1)].decode("latin-1", errors="ignore").lower()
        return any(marker in name for marker in BOLD_NAME_MARKERS) or bool(flags.value & FORCE_BOLD_FLAG)

    @staticmethod
    def _line(segment: _Segment, crop) -> Line | None:
        text = "".join(segment.chars).strip()
        if not text:
            return None
        crop_left, crop_bottom, crop_right, crop_top = crop
        width, height = max(crop_right - crop_left, 1e-6), max(crop_top - crop_bottom, 1e-6)

        def clamp(value: float) -> float:
            return min(1.0, max(0.0, value))

        bbox = (
            clamp((segment.left - crop_left) / width),
            clamp((crop_top - segment.top) / height),
            clamp((segment.right - crop_left) / width),
            clamp((crop_top - segment.bottom) / height),
        )
        bold = segment.letters > 0 and segment.bold_letters == segment.letters
        return Line(text, bbox, "text", None, round(segment.size, 2), bold)

    def layout(self, page_number: int) -> PageLayout:
        page = self._document[page_number - 1]
        try:
            width, height = page.get_size()
            page_area = max(width * height, 1.0)
            area = 0.0
            count = 0
            for image in page.get_objects(filter=[self._image_type]):
                left, bottom, right, top = image.get_bounds()
                clipped_w = max(0.0, min(right, width) - max(left, 0.0))
                clipped_h = max(0.0, min(top, height) - max(bottom, 0.0))
                if clipped_w * clipped_h <= 0:
                    continue
                area += clipped_w * clipped_h
                count += 1
            coverage = min(1.0, area / page_area)
            # Ignore tiny decorations such as logos or bullets.
            return PageLayout(image_coverage=coverage, has_images=count > 0 and coverage >= 0.01)
        finally:
            page.close()

    def render(self, page_number: int, *, dpi: int, max_pixels: int) -> RenderedPage:
        page = self._document[page_number - 1]
        try:
            width_pt, height_pt = page.get_size()
            scale = dpi / 72.0
            downscaled = False
            if max_pixels > 0 and width_pt * height_pt * scale * scale > max_pixels:
                scale = math.sqrt(max_pixels / (width_pt * height_pt))
                downscaled = True
            for _ in range(5):
                bitmap = page.render(scale=scale, grayscale=True)
                if max_pixels <= 0 or bitmap.width * bitmap.height <= max_pixels:
                    break
                bitmap.close()
                scale *= 0.98
                downscaled = True
            try:
                if bitmap.n_channels != 1:
                    raise ExtractionError("pdf_render_failed", "PDFium did not return a grayscale bitmap.")
                png = encode_png_gray(bitmap.buffer, bitmap.width, bitmap.height, bitmap.stride)
                text_boxes = self._text_boxes(page, bitmap)
                return RenderedPage(png, bitmap.width, bitmap.height, downscaled, text_boxes)
            finally:
                bitmap.close()
        finally:
            page.close()

    @staticmethod
    def _text_boxes(page, bitmap) -> tuple[BBox, ...]:
        converter = bitmap.get_posconv(page)
        text_page = page.get_textpage()
        boxes: list[BBox] = []
        try:
            for index in range(text_page.count_rects()):
                left, bottom, right, top = text_page.get_rect(index)
                corners = [converter.to_bitmap(x, y) for x, y in ((left, bottom), (right, top))]
                xs = [corner[0] / bitmap.width for corner in corners]
                ys = [corner[1] / bitmap.height for corner in corners]
                x0, x1 = (min(1.0, max(0.0, value)) for value in sorted(xs))
                y0, y1 = (min(1.0, max(0.0, value)) for value in sorted(ys))
                if x1 > x0 and y1 > y0:
                    boxes.append((x0, y0, x1, y1))
        finally:
            text_page.close()
        return tuple(boxes)
