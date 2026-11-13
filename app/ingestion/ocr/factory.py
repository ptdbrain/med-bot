"""Create the configured OCR provider. Engines are loaded lazily on first use."""

from __future__ import annotations

import hashlib
import json

from app.config import Settings
from app.ingestion.ocr.base import OCRProvider
from app.ingestion.ocr.mock import MockOCRProvider
from app.ingestion.ocr.paddle import PaddleOCRProvider
from app.ingestion.ocr.tesseract import TesseractOCRProvider

SUPPORTED_OCR_PROVIDERS = ("mock", "tesseract", "paddle", "http", "none")


def create_ocr_provider(settings: Settings) -> OCRProvider | None:
    provider = settings.ocr_provider.strip().lower()
    if provider == "none":
        return None
    if provider == "mock":
        return MockOCRProvider()
    if provider == "tesseract":
        return TesseractOCRProvider(
            settings.ocr_languages,
            tesseract_cmd=settings.tesseract_cmd or None,
            max_pixels=settings.ocr_max_pixels,
        )
    if provider == "paddle":
        return PaddleOCRProvider(settings.ocr_languages, max_pixels=settings.ocr_max_pixels)
    if provider == "http":
        from app.ingestion.ocr.http import HttpOCRProvider
        from app.providers.http_transport import HttpTransport

        transport = HttpTransport.from_settings(settings, stage="ocr")
        if not settings.ocr_http_fingerprint:
            raise ValueError("OCR_HTTP_FINGERPRINT is required for OCR_PROVIDER=http.")
        return HttpOCRProvider(
            transport,
            model_fingerprint=settings.ocr_http_fingerprint,
            languages=settings.ocr_languages,
        )
    raise ValueError(
        f"OCR_PROVIDER='{settings.ocr_provider}' không hợp lệ. Hỗ trợ: {', '.join(SUPPORTED_OCR_PROVIDERS)}."
    )


def is_real_ocr(provider: OCRProvider | None) -> bool:
    """Mock output must never be indexed as the content of a scanned PDF."""
    return provider is not None and provider.name != "mock"


def ocr_fingerprint(provider: OCRProvider, **options: object) -> str:
    payload = {
        "provider": provider.name,
        "revision": provider.revision,
        "languages": list(getattr(provider, "languages", ())),
        **options,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
