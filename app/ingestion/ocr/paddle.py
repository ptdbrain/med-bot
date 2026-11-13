"""Optional PaddleOCR adapter (lazy import; PaddleOCR 3.x ``predict`` and 2.x ``ocr`` result shapes)."""

from __future__ import annotations

from app.ingestion.errors import OCRUnavailableError
from app.ingestion.ocr.imaging import load_image, polygon_box
from app.schemas.extraction import OCRResult, TextBlock, weighted_confidence


class PaddleOCRProvider:
    name = "paddle"

    def __init__(
        self,
        languages: tuple[str, ...] = ("vi", "en"),
        *,
        max_pixels: int = 25_000_000,
        engine=None,
    ) -> None:
        self.languages = tuple(languages)
        self.max_pixels = max_pixels
        self._engine = engine
        self._version = "injected" if engine is not None else None

    @property
    def paddle_lang(self) -> str:
        # The Vietnamese recognition model is Latin-script and also reads English text.
        return "vi" if "vi" in self.languages else "en"

    @property
    def revision(self) -> str:
        self._load_engine()
        return f"paddleocr-{self._version}:{self.paddle_lang}"

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            import paddleocr
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRUnavailableError(
                "Install PaddleOCR (pip install -r requirements-ocr-paddle.txt) on a Python version "
                "supported by paddlepaddle."
            ) from exc
        self._version = getattr(paddleocr, "__version__", "unknown")
        try:
            # PaddleOCR 3.x
            self._engine = PaddleOCR(
                lang=self.paddle_lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
            )
        except TypeError:
            # PaddleOCR 2.x
            self._engine = PaddleOCR(lang=self.paddle_lang, use_angle_cls=True, show_log=False)
        return self._engine

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        engine = self._load_engine()
        picture, downscaled = load_image(image, self.max_pixels)
        width, height = picture.size
        try:
            import numpy as np
        except ImportError as exc:
            raise OCRUnavailableError("PaddleOCR requires numpy.") from exc
        # PaddleOCR expects an OpenCV-style BGR array.
        array = np.asarray(picture.convert("RGB"))[:, :, ::-1].copy()
        if hasattr(engine, "predict"):
            lines = list(self._parse_v3(engine.predict(array)))
        else:
            lines = list(self._parse_v2(engine.ocr(array, cls=True)))
        blocks = tuple(
            TextBlock(
                block_id=f"p{page_number}-o{index}",
                page_number=page_number,
                kind="paragraph",
                text=text,
                bbox=polygon_box(points, width, height),
                method="ocr",
                confidence=min(1.0, max(0.0, float(score))) if score is not None else None,
            )
            for index, (text, points, score) in enumerate(line for line in lines if line[0].strip())
        )
        warnings = ("image_downscaled",) if downscaled else ()
        return OCRResult(blocks=blocks, confidence=weighted_confidence(blocks), warnings=warnings)

    @staticmethod
    def _field(result, name: str):
        try:
            return result[name]
        except (KeyError, TypeError):
            payload = getattr(result, "json", None) or {}
            return payload.get("res", payload).get(name)

    @classmethod
    def _parse_v3(cls, results):
        for result in results or []:
            texts = cls._field(result, "rec_texts") or []
            scores = cls._field(result, "rec_scores")
            polys = cls._field(result, "rec_polys")
            if polys is None:
                boxes = cls._field(result, "rec_boxes")
                polys = [[(box[0], box[1]), (box[2], box[3])] for box in boxes] if boxes is not None else []
            scores = list(scores) if scores is not None else [None] * len(texts)
            for text, points, score in zip(texts, polys, scores, strict=False):
                yield str(text).strip(), points, score

    @staticmethod
    def _parse_v2(results):
        for page in results or []:
            for line in page or []:
                points, (text, score) = line[0], line[1]
                yield str(text).strip(), points, score
