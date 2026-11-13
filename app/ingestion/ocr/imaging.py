"""Image decoding and geometry helpers for OCR adapters (requires Pillow)."""

from __future__ import annotations

import io
import math

from app.ingestion.errors import ExtractionError, OCRUnavailableError
from app.schemas.extraction import BBox


def load_image(content: bytes, max_pixels: int):
    """Decode ``content`` as an RGB/L Pillow image, downscaling it to ``max_pixels``.

    Returns ``(image, downscaled)``.
    """
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as exc:
        raise OCRUnavailableError("Install Pillow (pip install -r requirements-ocr.txt) to run OCR.") from exc

    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ExtractionError("image_unreadable", "Không đọc được ảnh để OCR.") from exc
    image = ImageOps.exif_transpose(image)
    if image.mode not in {"L", "RGB"}:
        image = image.convert("RGB")
    downscaled = False
    width, height = image.size
    if max_pixels > 0 and width * height > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        downscaled = True
    return image, downscaled


def normalize_box(left: float, top: float, right: float, bottom: float, width: int, height: int) -> BBox:
    def clamp(value: float) -> float:
        return min(1.0, max(0.0, value))

    x0, x1 = sorted((clamp(left / width), clamp(right / width)))
    y0, y1 = sorted((clamp(top / height), clamp(bottom / height)))
    return (x0, y0, x1, y1)


def polygon_box(points, width: int, height: int) -> BBox:
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return normalize_box(min(xs), min(ys), max(xs), max(ys), width, height)
