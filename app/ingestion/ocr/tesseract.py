"""Tesseract 5 adapter through pytesseract (system binary + traineddata per language)."""

from __future__ import annotations

from app.ingestion.errors import OCRUnavailableError
from app.ingestion.ocr.imaging import load_image, normalize_box
from app.schemas.extraction import OCRResult, TextBlock, weighted_confidence

# ISO 639-1 codes used in configuration -> Tesseract traineddata names.
TESSERACT_LANGUAGES = {"vi": "vie", "en": "eng"}
# Words further apart than this many word heights start a new line segment.
SEGMENT_GAP_HEIGHTS = 1.5


class TesseractOCRProvider:
    name = "tesseract"

    def __init__(
        self,
        languages: tuple[str, ...] = ("vi", "en"),
        *,
        tesseract_cmd: str | None = None,
        max_pixels: int = 25_000_000,
        psm: int = 3,
        timeout_seconds: int = 120,
        backend=None,
    ) -> None:
        self.languages = tuple(languages)
        self.tesseract_cmd = tesseract_cmd
        self.max_pixels = max_pixels
        self.psm = psm
        self.timeout_seconds = timeout_seconds
        self._backend = backend
        self._checked = False
        self._version: str | None = None

    @property
    def tesseract_languages(self) -> tuple[str, ...]:
        try:
            return tuple(TESSERACT_LANGUAGES[language] for language in self.languages)
        except KeyError as exc:
            raise OCRUnavailableError(f"Tesseract adapter has no mapping for language '{exc.args[0]}'.") from exc

    @property
    def revision(self) -> str:
        self._ensure_ready()
        return f"tesseract-{self._version}:{'+'.join(self.tesseract_languages)}"

    def _load_backend(self):
        if self._backend is None:
            try:
                import pytesseract
            except ImportError as exc:
                raise OCRUnavailableError(
                    "Install pytesseract (pip install -r requirements-ocr.txt) and the tesseract binary."
                ) from exc
            self._backend = pytesseract
        if self.tesseract_cmd:
            self._backend.pytesseract.tesseract_cmd = self.tesseract_cmd
        return self._backend

    def _ensure_ready(self):
        backend = self._load_backend()
        if self._checked:
            return backend
        try:
            self._version = str(backend.get_tesseract_version())
            installed = set(backend.get_languages(config=""))
        except Exception as exc:  # TesseractNotFoundError and OS errors vary by platform.
            raise OCRUnavailableError(f"Tesseract binary is not available ({type(exc).__name__}).") from exc
        missing = [language for language in self.tesseract_languages if language not in installed]
        if missing:
            raise OCRUnavailableError(
                f"Tesseract language data missing: {', '.join(missing)}. "
                "Install e.g. tesseract-langpack-vie (Fedora) or tesseract-ocr-vie (Debian/Ubuntu)."
            )
        self._checked = True
        return backend

    def recognize(self, image: bytes, *, page_number: int) -> OCRResult:
        backend = self._ensure_ready()
        picture, downscaled = load_image(image, self.max_pixels)
        width, height = picture.size
        data = backend.image_to_data(
            picture,
            lang="+".join(self.tesseract_languages),
            config=f"--oem 1 --psm {self.psm}",
            output_type=backend.Output.DICT,
            timeout=self.timeout_seconds,
        )
        blocks = tuple(self._lines(data, page_number, width, height))
        warnings = ("image_downscaled",) if downscaled else ()
        return OCRResult(blocks=blocks, confidence=weighted_confidence(blocks), warnings=warnings)

    @staticmethod
    def _segments(data: dict, indexes: list[int]) -> list[list[int]]:
        """Split a Tesseract line at wide gaps (table cells, column gutters), like native PDF segments."""
        ordered = sorted(indexes, key=lambda index: int(data["left"][index]))
        heights = sorted(int(data["height"][index]) for index in ordered)
        limit = SEGMENT_GAP_HEIGHTS * max(1, heights[len(heights) // 2])
        segments = [[ordered[0]]]
        for index in ordered[1:]:
            previous = segments[-1][-1]
            gap = int(data["left"][index]) - (int(data["left"][previous]) + int(data["width"][previous]))
            if gap > limit:
                segments.append([index])
            else:
                segments[-1].append(index)
        return segments

    @classmethod
    def _lines(cls, data: dict, page_number: int, width: int, height: int):
        grouped: dict[tuple[int, int, int], list[int]] = {}
        for index, word in enumerate(data.get("text", [])):
            if not str(word).strip():
                continue
            key = (int(data["block_num"][index]), int(data["par_num"][index]), int(data["line_num"][index]))
            grouped.setdefault(key, []).append(index)
        lines = [segment for indexes in grouped.values() for segment in cls._segments(data, indexes)]
        for line_index, indexes in enumerate(lines):
            words = [str(data["text"][index]).strip() for index in indexes]
            left = min(int(data["left"][index]) for index in indexes)
            top = min(int(data["top"][index]) for index in indexes)
            right = max(int(data["left"][index]) + int(data["width"][index]) for index in indexes)
            bottom = max(int(data["top"][index]) + int(data["height"][index]) for index in indexes)
            scores = [float(data["conf"][index]) for index in indexes if float(data["conf"][index]) >= 0]
            yield TextBlock(
                block_id=f"p{page_number}-o{line_index}",
                page_number=page_number,
                kind="paragraph",
                text=" ".join(words),
                bbox=normalize_box(left, top, right, bottom, width, height),
                method="ocr",
                confidence=(sum(scores) / len(scores) / 100.0) if scores else None,
            )
