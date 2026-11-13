"""Measure the configured OCR provider on synthetic Vietnamese/English scans.

Usage: python -m scripts.run_ocr_eval [--provider tesseract|paddle] [--json] [--enforce]
Requires the OCR provider's dependencies and a TrueType font with Vietnamese glyphs (--font).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from app.config import get_settings
from app.evaluation.ocr_eval import find_font, run_ocr_eval, summarize
from app.ingestion.errors import OCRUnavailableError
from app.ingestion.ocr.factory import create_ocr_provider, is_real_ocr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", help="Override OCR_PROVIDER (tesseract or paddle).")
    parser.add_argument("--font", help="Path to a .ttf font that covers Vietnamese.")
    parser.add_argument("--json", action="store_true", help="Print the full JSON report.")
    parser.add_argument("--enforce", action="store_true", help="Exit 1 when clean-fixture CER exceeds 5%%.")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.provider:
        settings = replace(settings, ocr_provider=args.provider)
    provider = create_ocr_provider(settings)
    if not is_real_ocr(provider):
        print(f"OCR_PROVIDER={settings.ocr_provider} does not read images; use tesseract or paddle.", file=sys.stderr)
        return 1
    font = find_font(args.font)
    if font is None:
        print("No Vietnamese-capable TrueType font found; pass --font.", file=sys.stderr)
        return 1
    try:
        revision = provider.revision
        cases = run_ocr_eval(provider, font, pdf_dpi=settings.ocr_pdf_dpi)
    except OCRUnavailableError as exc:
        print(f"OCR provider unavailable: {exc}", file=sys.stderr)
        return 1

    report = {"provider": provider.name, "revision": revision, "font": font, **summarize(cases)}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{provider.name} ({revision}), font={font}")
        for case in cases:
            missing = ",".join(case.missing_critical) or "-"
            print(
                f"  {case.language} {case.variant:<6} {case.source:<11} CER={case.cer:.3f} WER={case.wer:.3f} "
                f"conf={case.confidence} missing={missing} {case.seconds:.2f}s"
            )
        print(
            f"clean CER max={report['clean_cer_max']} target<= {report['clean_cer_target']}: "
            f"{'met' if report['clean_target_met'] else 'NOT met'} (synthetic fixtures only)"
        )
    return 1 if args.enforce and not report["clean_target_met"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
