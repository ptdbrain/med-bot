"""OCR through the /v1 gateway. `confidence: null` stays None (unknown is not 0.0); boxes are validated as
normalized top-left (x0, y0, x1, y1). Gateway failures are `OCRUnavailableError` (server-side, not bad input)."""

from __future__ import annotations

import base64
import math

from app.ingestion.errors import OCRUnavailableError
from app.providers.http_transport import HttpTransport, ProviderError, ProviderProtocolError, require_fingerprint
from app.schemas.extraction import OCRResult, TextBlock

KINDS = {"heading", "paragraph", "list", "table", "caption"}


class HttpOCRProvider:
    name = "http"

    def __init__(self, transport: HttpTransport, *, model_fingerprint: str, languages: tuple[str, ...] = ("vi", "en")):
        if not model_fingerprint:
            raise ValueError("OCR_HTTP_FINGERPRINT is required for OCR_PROVIDER=http")
        self.transport = transport.with_stage("ocr")
        self.model_fingerprint = model_fingerprint
        self.languages = tuple(languages)

    @property
    def revision(self) -> str:
        return self.model_fingerprint

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        payload = {
            "image_base64": base64.b64encode(image).decode("ascii"),
            "page_number": page_number,
            "languages": list(self.languages),
        }
        try:
            body = self.transport.post_json("/v1/ocr", payload)
            require_fingerprint(body, self.model_fingerprint, stage=self.transport.stage)
            return self._result(body, page_number)
        except ProviderError as exc:
            raise OCRUnavailableError(f"Hosted OCR failed: {exc}") from exc

    def _result(self, body: dict, page_number: int) -> OCRResult:
        stage = self.transport.stage
        blocks = body.get("blocks")
        if not isinstance(blocks, list):
            raise ProviderProtocolError("blocks must be a list", stage=stage)
        parsed = []
        for index, block in enumerate(blocks, start=1):
            text = block.get("text") if isinstance(block, dict) else None
            if not isinstance(text, str):
                raise ProviderProtocolError("every block needs text", stage=stage)
            parsed.append(
                TextBlock(
                    block_id=f"p{page_number}-ocr-{index}",
                    page_number=page_number,
                    kind=block.get("kind") if block.get("kind") in KINDS else "paragraph",
                    text=text,
                    bbox=self._bbox(block.get("bbox"), stage),
                    method="ocr",
                    confidence=self._confidence(block.get("confidence"), stage),
                )
            )
        warnings = body.get("warnings") or []
        return OCRResult(tuple(parsed), self._confidence(body.get("confidence"), stage), tuple(map(str, warnings)))

    @staticmethod
    def _confidence(value, stage: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ProviderProtocolError("confidence must be null or within [0, 1]", stage=stage)
        return float(value)

    @staticmethod
    def _bbox(value, stage: str):
        if value is None:
            return None
        if not isinstance(value, list) or len(value) != 4 or not all(isinstance(v, (int, float)) for v in value):
            raise ProviderProtocolError("bbox must be [x0, y0, x1, y1]", stage=stage)
        x0, y0, x1, y1 = (float(v) for v in value)
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)) or x0 >= x1 or y0 >= y1:
            raise ProviderProtocolError("bbox must be normalized with x0 < x1 and y0 < y1", stage=stage)
        return (x0, y0, x1, y1)
