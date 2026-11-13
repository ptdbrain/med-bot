"""Build tiny deterministic PDFs for extraction tests without extra dependencies."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PdfText:
    x: float
    y: float
    text: str
    size: float = 12
    bold: bool = False


@dataclass(frozen=True)
class PdfImage:
    """A gray image placed at PDF points (x, y, width, height)."""

    x: float
    y: float
    width: float
    height: float
    pixels: tuple[int, int] = (8, 8)
    gray: int = 128


@dataclass
class PdfPageSpec:
    texts: list[PdfText] = field(default_factory=list)
    images: list[PdfImage] = field(default_factory=list)


def _escape(text: str) -> bytes:
    raw = text.encode("latin-1")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def build_pdf(pages: list[PdfPageSpec], *, width: float = 612, height: float = 792) -> bytes:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # placeholder, filled after pages are known
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    bold_font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    page_ids: list[int] = []
    for spec in pages:
        xobjects: list[tuple[str, int]] = []
        content = b""
        for index, image in enumerate(spec.images):
            pixel_w, pixel_h = image.pixels
            data = zlib.compress(bytes([image.gray]) * (pixel_w * pixel_h))
            image_id = add(
                b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n" % (pixel_w, pixel_h, len(data))
                + data
                + b"\nendstream"
            )
            name = f"Im{index}"
            xobjects.append((name, image_id))
            content += b"q %.2f 0 0 %.2f %.2f %.2f cm /%s Do Q\n" % (
                image.width,
                image.height,
                image.x,
                image.y,
                name.encode(),
            )
        for text in spec.texts:
            font_name = b"F2" if text.bold else b"F1"
            content += b"BT /%s %.2f Tf %.2f %.2f Td (%s) Tj ET\n" % (
                font_name,
                text.size,
                text.x,
                text.y,
                _escape(text.text),
            )
        stream = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        resources = b"<< /Font << /F1 %d 0 R /F2 %d 0 R >>" % (font, bold_font)
        if xobjects:
            resources += b" /XObject << " + b" ".join(b"/%s %d 0 R" % (n.encode(), i) for n, i in xobjects) + b" >>"
        resources += b" >>"
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Resources %s /Contents %d 0 R >>"
                % (pages_obj, width, height, resources, stream)
            )
        )
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects[pages_obj - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(output)
    output += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        output += b"%010d 00000 n \n" % offset
    output += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, catalog, xref)
    return bytes(output)


def text_page(*lines: str) -> PdfPageSpec:
    return PdfPageSpec(texts=[PdfText(72, 720 - 18 * index, line) for index, line in enumerate(lines)])


def scan_page() -> PdfPageSpec:
    return PdfPageSpec(images=[PdfImage(0, 0, 612, 792)])
