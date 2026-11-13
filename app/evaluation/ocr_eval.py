"""Live OCR quality check on synthetic Vietnamese/English fixtures (CER/WER, critical-token loss).

Fixtures are rendered locally from known text, so the ground truth is exact. Results describe these
fixtures only; they are not a guarantee for arbitrary scans.
"""

from __future__ import annotations

import io
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

FIXTURE_TEXT = {
    "vi": [
        "Tăng huyết áp khi huyết áp tâm thu từ 140 mmHg trở lên.",
        "Không dùng thuốc khi chưa có chỉ định của bác sĩ.",
        "Natri máu bình thường khoảng 135-145 mmol/L.",
        "Dấu hiệu FAST: méo miệng, yếu tay, nói khó, gọi cấp cứu.",
    ],
    "en": [
        "Hypertension means systolic pressure of 140 mmHg or higher.",
        "Do not take medication without a prescription.",
        "Normal serum sodium is about 135-145 mmol/L.",
        "FAST signs: face drooping, arm weakness, speech difficulty.",
    ],
}
VARIANTS = ("clean", "blur", "rotate")
FONT_CANDIDATES = (
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
CRITICAL_WORDS = {"không", "not", "mmhg", "mmol/l"}
NUMBER_PATTERN = re.compile(r"\d+(?:[.,-]\d+)*")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _edit_distance(reference: list, hypothesis: list) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_item in enumerate(hypothesis, start=1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_item != hyp_item))
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    return _edit_distance(list(reference), list(hypothesis)) / max(1, len(reference))


def wer(reference: str, hypothesis: str) -> float:
    reference_words, hypothesis_words = normalize(reference).split(), normalize(hypothesis).split()
    return _edit_distance(reference_words, hypothesis_words) / max(1, len(reference_words))


def missing_critical_tokens(reference: str, hypothesis: str) -> list[str]:
    """Numbers, units and negations from the reference that do not appear in the OCR output."""
    hypothesis_norm = normalize(hypothesis).casefold()
    critical = NUMBER_PATTERN.findall(reference) + [
        word for word in normalize(reference).casefold().replace(".", " ").split() if word in CRITICAL_WORDS
    ]
    return [token for token in critical if token.casefold() not in hypothesis_norm]


def find_font(explicit: str | None = None) -> str | None:
    for candidate in ([explicit] if explicit else []) + list(FONT_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def render_fixture(lines: list[str], variant: str, font_path: str):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    font = ImageFont.truetype(font_path, 40)
    image = Image.new("L", (1800, 120 + 80 * len(lines)), color=255)
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((60, 60 + 80 * index), line, fill=0, font=font)
    if variant == "blur":
        image = image.filter(ImageFilter.GaussianBlur(radius=1.6))
    elif variant == "rotate":
        image = image.rotate(2.0, expand=True, fillcolor=255, resample=Image.Resampling.BICUBIC)
    elif variant != "clean":
        raise ValueError(f"unknown variant {variant}")
    return image


@dataclass(frozen=True)
class OCREvalCase:
    language: str
    variant: str
    source: str
    cer: float
    wer: float
    missing_critical: list[str]
    confidence: float | None
    seconds: float


def run_ocr_eval(provider, font_path: str, *, pdf_dpi: int = 250) -> list[OCREvalCase]:
    from app.ingestion.pdf_loader import PdfExtractionOptions, PdfLoader

    cases: list[OCREvalCase] = []
    for language, lines in FIXTURE_TEXT.items():
        reference = "\n".join(lines)
        for variant in VARIANTS:
            image = render_fixture(lines, variant, font_path)
            png = io.BytesIO()
            image.save(png, format="PNG")
            started = time.perf_counter()
            result = provider.recognize(png.getvalue(), page_number=1)
            elapsed = time.perf_counter() - started
            hypothesis = "\n".join(block.text for block in result.blocks)
            cases.append(_case(language, variant, "image", reference, hypothesis, result.confidence, elapsed))

        # The clean fixture as a scanned PDF exercises page classification, rendering and OCR together.
        pdf = io.BytesIO()
        render_fixture(lines, "clean", font_path).save(pdf, format="PDF", resolution=200)
        loader = PdfLoader(provider, options=PdfExtractionOptions(dpi=pdf_dpi))
        started = time.perf_counter()
        document = loader.load(Path(f"ocr-eval-{language}.pdf"), pdf.getvalue())
        elapsed = time.perf_counter() - started
        page = document.metadata["extraction"]["pages"][0]
        hypothesis = document.text.split("-->", 1)[1]
        confidence = page["metrics"].get("ocr_confidence")
        cases.append(_case(language, "clean", "scanned_pdf", reference, hypothesis, confidence, elapsed))
    return cases


def _case(language, variant, source, reference, hypothesis, confidence, seconds) -> OCREvalCase:
    return OCREvalCase(
        language=language,
        variant=variant,
        source=source,
        cer=round(cer(reference, hypothesis), 4),
        wer=round(wer(reference, hypothesis), 4),
        missing_critical=missing_critical_tokens(reference, hypothesis),
        confidence=round(confidence, 4) if confidence is not None else None,
        seconds=round(seconds, 3),
    )


def summarize(cases: list[OCREvalCase], clean_cer_target: float = 0.05) -> dict:
    clean = [case for case in cases if case.variant == "clean"]
    return {
        "clean_cer_target": clean_cer_target,
        "clean_cer_max": max((case.cer for case in clean), default=None),
        "clean_target_met": bool(clean) and all(case.cer <= clean_cer_target for case in clean),
        "cases": [asdict(case) for case in cases],
    }
