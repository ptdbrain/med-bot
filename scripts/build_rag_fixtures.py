"""Build the PDF fixtures of the evaluation corpus from its Markdown gold sources.

    python -m scripts.build_rag_fixtures [--source tests/fixtures/rag/source] [--output data/fixtures/rag] [--font F]

Every source becomes a text PDF (Unicode text with an embedded TrueType font) and an image-only scan. A few
sources also get one layout or failure variant: mixed text/scan pages, two columns, a page rotated 90 degrees,
a blurred noisy scan, a trailing blank page, password protection and a truncated (corrupt) file. Tables and
bullets come from the sources. Output is deterministic; `fixtures.json` lists each file with its SHA-256, the
source digest and what extraction should report. The gold text stays the Markdown source.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_CANDIDATES = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
PAGE_W, PAGE_H, MARGIN = 595.0, 842.0, 56.0
SCAN_DPI = 150
PAGE_MARKER = re.compile(r"<!--\s*page:(\d+)\s*-->")
# source stem -> extra variant
VARIANTS = {
    "vi_ho_hap": "mixed",
    "en_liver": "two_column",
    "en_muscle": "rotated",
    "vi_mien_dich": "blurred",
    "en_calcium_bone": "blank_page",
    "vi_than_loc": "encrypted",
    "vi_tuan_hoan": "corrupt",
}
EXPECT = {
    "text": "native",
    "scan": "ocr",
    "mixed": "native page 1, ocr page 2",
    "two_column": "native, two-column reading order on page 2",
    "rotated": "ocr, page 2 rotated 90 degrees",
    "blurred": "ocr, degraded scan",
    "blank_page": "native, page 3 blank",
    "encrypted": "error:pdf_encrypted",
    "corrupt": "error:pdf_corrupt",
}


@dataclass(frozen=True)
class Line:
    x: float
    y: float  # top, in points from the top edge
    text: str
    size: float
    bold: bool = False


def find_font(explicit: str | None = None) -> Path:
    for candidate in ([explicit] if explicit else []) + list(FONT_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit("No TrueType font with Vietnamese glyphs found; pass --font PATH")


def bold_variant(font: Path) -> Path:
    for name in (font.name.replace("Regular", "Bold"), font.name.replace(".ttf", "-Bold.ttf")):
        if (font.parent / name).is_file() and name != font.name:
            return font.parent / name
    return font


def split_pages(markdown: str) -> list[str]:
    parts = PAGE_MARKER.split(markdown)
    if len(parts) == 1:
        return [markdown]
    return [parts[index + 1] for index in range(1, len(parts), 2)]


class Layout:
    """Places Markdown lines on pages; widths are measured with the same font the PDF embeds."""

    def __init__(self, font: Path, bold: Path) -> None:
        from PIL import ImageFont

        self._fonts = {}
        self._paths = (font, bold)
        self._image_font = ImageFont

    def width(self, text: str, size: float, bold: bool = False) -> float:
        key = (round(size * 4), bold)
        if key not in self._fonts:
            self._fonts[key] = self._image_font.truetype(str(self._paths[bold]), size=int(size * 4))
        return self._fonts[key].getlength(text) / 4

    def wrap(self, text: str, size: float, width: float, bold: bool = False) -> list[str]:
        lines, current = [], ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if current and self.width(candidate, size, bold) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        return lines + ([current] if current else [])

    def page(self, markdown: str) -> list[Line]:
        width = PAGE_W - 2 * MARGIN
        lines: list[Line] = []
        y = MARGIN
        for raw in markdown.strip().splitlines():
            stripped = raw.strip()
            if not stripped:
                y += 6
                continue
            if re.fullmatch(r"\|[\s|:-]+\|", stripped):  # table separator row
                continue
            if stripped.startswith("|"):
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                cell_width = width / len(cells)
                lines += [Line(MARGIN + index * cell_width, y, cell, 10) for index, cell in enumerate(cells)]
                y += 16
                continue
            size, bold, indent, text = 11.0, False, 0.0, stripped
            if stripped.startswith("# "):
                size, bold, text = 18.0, True, stripped[2:]
            elif stripped.startswith("## "):
                size, bold, text = 13.5, True, stripped[3:]
            elif stripped.startswith("> "):
                size, text = 9.5, stripped[2:]
            elif stripped.startswith("- "):
                indent, text = 14.0, "• " + stripped[2:]
            for piece in self.wrap(text, size, width - indent, bold):
                lines.append(Line(MARGIN + indent, y, piece, size, bold))
                y += size * 1.45
        return lines

    def two_column_page(self, markdown: str) -> list[Line]:
        """Headings and paragraphs split evenly into a left and a right column."""
        blocks = [block for block in re.split(r"\n\s*\n", markdown.strip()) if block.strip()]
        half = (len(blocks) + 1) // 2
        left, right = "\n\n".join(blocks[:half]), "\n\n".join(blocks[half:])
        gap = 24.0
        width = (PAGE_W - 2 * MARGIN - gap) / 2
        placed = []
        for column, text in enumerate((left, right)):
            y = MARGIN
            for raw in text.splitlines():
                stripped = raw.strip()
                if not stripped:
                    y += 6
                    continue
                size, bold, body = (13.5, True, stripped[3:]) if stripped.startswith("## ") else (11.0, False, stripped)
                for piece in self.wrap(body, size, width, bold):
                    placed.append(Line(MARGIN + column * (width + gap), y, piece, size, bold))
                    y += size * 1.45
        return placed


def render_image(lines: list[Line], font: Path, bold: Path, *, blur: bool = False, seed: int = 0):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    scale = SCAN_DPI / 72
    image = Image.new("L", (int(PAGE_W * scale), int(PAGE_H * scale)), 255)
    draw = ImageDraw.Draw(image)
    cache = {}
    for line in lines:
        key = (line.size, line.bold)
        if key not in cache:
            cache[key] = ImageFont.truetype(str(bold if line.bold else font), size=max(1, round(line.size * scale)))
        draw.text((line.x * scale, line.y * scale), line.text, fill=0, font=cache[key])
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(1.3))
        rng = random.Random(seed)
        pixels = image.load()
        for _ in range(image.width * image.height // 60):
            x, y = rng.randrange(image.width), rng.randrange(image.height)
            pixels[x, y] = rng.choice((0, 90, 170, 255))
    return image


class PdfBuilder:
    def __init__(self, font: Path, bold: Path) -> None:
        import pypdfium2 as pdfium
        from pypdfium2 import raw

        self.pdfium, self.raw = pdfium, raw
        self.pdf = pdfium.PdfDocument.new()
        self._buffers = []
        self.fonts = {False: self._load_font(font), True: self._load_font(bold)}

    def _load_font(self, path: Path):
        data = path.read_bytes()
        buffer = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        self._buffers.append(buffer)
        return self.raw.FPDFText_LoadFont(self.pdf.raw, buffer, len(data), self.raw.FPDF_FONT_TRUETYPE, 1)

    def text_page(self, lines: list[Line]) -> None:
        page = self.pdf.new_page(PAGE_W, PAGE_H)
        for line in lines:
            obj = self.raw.FPDFPageObj_CreateTextObj(self.pdf.raw, self.fonts[line.bold], line.size)
            encoded = ctypes.create_string_buffer((line.text + "\0").encode("utf-16-le"))
            self.raw.FPDFText_SetText(obj, ctypes.cast(encoded, ctypes.POINTER(self.raw.FPDF_WCHAR)))
            baseline = PAGE_H - line.y - line.size
            self.raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, line.x, baseline)
            self.raw.FPDFPage_InsertObject(page.raw, obj)
        page.gen_content()

    def image_page(self, image, *, rotate: bool = False) -> None:
        if rotate:
            image = image.rotate(90, expand=True)
        width, height = (PAGE_H, PAGE_W) if rotate else (PAGE_W, PAGE_H)
        page = self.pdf.new_page(width, height)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        obj = self.pdfium.PdfImage.new(self.pdf)
        obj.load_jpeg(buffer, inline=False)
        obj.set_matrix(self.pdfium.PdfMatrix().scale(width, height))
        page.insert_obj(obj)
        page.gen_content()

    def blank_page(self) -> None:
        self.pdf.new_page(PAGE_W, PAGE_H).gen_content()

    def save(self) -> bytes:
        output = io.BytesIO()
        self.pdf.save(output)
        return deterministic_id(output.getvalue())


def deterministic_id(content: bytes) -> bytes:
    """PDFium writes the current time and a random file /ID; pin both (same lengths, so offsets stay valid)."""
    content = re.sub(rb"/CreationDate\(D:\d{14}", b"/CreationDate(D:20260101000000", content, count=1)
    match = re.search(rb"/ID\s*\[<([0-9A-Fa-f]+)><([0-9A-Fa-f]+)>\]", content)
    if not match:
        return content
    digest = hashlib.sha256(content[: match.start()]).hexdigest().upper()[: len(match.group(1))].encode()
    return content[: match.start()] + b"/ID[<" + digest + b"><" + digest + b">]" + content[match.end() :]


def encrypt(content: bytes, password: str = "fixture") -> bytes:
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import ArrayObject, ByteStringObject

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(content)))
    file_id = ByteStringObject(hashlib.md5(content).digest())
    writer._ID = ArrayObject([file_id, file_id])  # pypdf would pick a random ID (and so a random key)
    writer.encrypt(user_password=password, owner_password=password, algorithm="RC4-128")
    output = io.BytesIO()
    writer.write(output)
    # The first ID element keys the RC4 encryption and stays; pypdf makes the second one random.
    content = output.getvalue()
    match = re.search(rb"/ID\s*\[\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\]", content)
    if match:
        content = content[: match.start(2)] + match.group(1) + content[match.end(2) :]
    return content


def build_document(source: Path, variant: str, font: Path, bold: Path) -> bytes:
    layout = Layout(font, bold)
    pages = split_pages(source.read_text(encoding="utf-8"))
    builder = PdfBuilder(font, bold)
    for number, markdown in enumerate(pages, start=1):
        lines = layout.two_column_page(markdown) if variant == "two_column" and number == 2 else layout.page(markdown)
        as_image = variant in {"scan", "rotated", "blurred"} or (variant == "mixed" and number == 2)
        if as_image:
            image = render_image(lines, font, bold, blur=variant == "blurred", seed=number)
            builder.image_page(image, rotate=variant == "rotated" and number == 2)
        else:
            builder.text_page(lines)
    if variant == "blank_page":
        builder.blank_page()
    content = builder.save()
    if variant == "encrypted":
        content = encrypt(content)
    elif variant == "corrupt":
        content = content[: int(len(content) * 0.6)]
    return content


def build_fixtures(
    source_dir: Path, output_dir: Path, *, font: str | None = None, only: list[str] | None = None
) -> dict:
    font_path = find_font(font)
    bold = bold_variant(font_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for source in sorted(source_dir.glob("*.md")):
        if only and source.stem not in only:
            continue
        for variant in ("text", "scan", *([VARIANTS[source.stem]] if source.stem in VARIANTS else [])):
            content = build_document(source, variant, font_path, bold)
            name = f"{source.stem}.{variant}.pdf"
            (output_dir / name).write_bytes(content)
            entries.append(
                {
                    "file": name,
                    "source": source.name,
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "variant": variant,
                    "expect": EXPECT[variant],
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
    index = {"schema_version": 1, "font": font_path.name, "scan_dpi": SCAN_DPI, "fixtures": entries}
    (output_dir / "fixtures.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "tests/fixtures/rag/source")
    parser.add_argument("--output", type=Path, default=ROOT / "data/fixtures/rag")
    parser.add_argument("--font", help="TrueType font with Vietnamese glyphs (default: Liberation Sans or DejaVu Sans)")
    args = parser.parse_args(argv)
    index = build_fixtures(args.source, args.output, font=args.font)
    print(f"{len(index['fixtures'])} fixtures in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
