"""Reuse OCR results for identical page images, so a retried or resumed ingest does not repeat OCR.

The key is the rendered page image (it already reflects DPI and pixel limits) plus the OCR fingerprint (engine,
revision, languages): a new engine version or language pack never reuses old text. Failures are not cached.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.ingestion.ocr.base import OCRProvider
from app.ingestion.ocr.factory import ocr_fingerprint
from app.schemas.extraction import OCRResult, TextBlock


class CachingOCRProvider:
    def __init__(self, inner: OCRProvider, cache_dir: Path) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.name = inner.name

    @property
    def revision(self) -> str:
        return self.inner.revision

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(getattr(self.inner, "languages", ()))

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        key = hashlib.sha256(image).hexdigest()
        path = self.cache_dir / ocr_fingerprint(self.inner) / key[:2] / f"{key}.json"
        cached = _read(path, page_number)
        if cached is not None:
            return cached
        result = self.inner.recognize(image, page_number=page_number)
        _write(path, result)
        return result


def _read(path: Path, page_number: int) -> OCRResult | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        blocks = tuple(
            TextBlock(
                **{
                    **block,
                    "page_number": page_number,
                    # IDs name a page ("p3-o0"); a page image reused elsewhere gets IDs of the new page.
                    "block_id": re.sub(r"^p\d+-", f"p{page_number}-", block["block_id"]),
                    "bbox": tuple(block["bbox"]) if block["bbox"] else None,
                }
            )
            for block in data["blocks"]
        )
        return OCRResult(blocks=blocks, confidence=data["confidence"], warnings=tuple(data["warnings"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None  # missing or unreadable entry: recognize again


def _write(path: Path, result: OCRResult) -> None:
    payload = {
        "blocks": [asdict(block) for block in result.blocks],
        "confidence": result.confidence,
        "warnings": list(result.warnings),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as staged:
            json.dump(payload, staged, ensure_ascii=False)
        Path(staged.name).replace(path)
    except OSError:
        pass  # caching is an optimisation; OCR output is still returned
