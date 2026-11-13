import pytest

from app.evaluation.ocr_eval import cer, find_font, missing_critical_tokens, render_fixture, wer


def test_cer_and_wer_count_unicode_edits():
    assert cer("huyết áp", "huyết áp") == 0.0
    assert cer("huyết áp", "huyet áp") == pytest.approx(1 / 8)
    assert wer("không dùng thuốc", "dùng thuốc") == pytest.approx(1 / 3)


def test_missing_critical_tokens_reports_numbers_units_and_negation():
    reference = "Không dùng thuốc. Natri 135-145 mmol/L."

    assert missing_critical_tokens(reference, reference) == []
    assert set(missing_critical_tokens(reference, "dùng thuốc. Natri 135-14 mmol/L.")) == {"135-145", "không"}


def test_fixture_rendering_variants():
    pytest.importorskip("PIL")
    font = find_font()
    if font is None:
        pytest.skip("no Vietnamese-capable font on this machine")

    clean = render_fixture(["Huyết áp 140 mmHg"], "clean", font)
    rotated = render_fixture(["Huyết áp 140 mmHg"], "rotate", font)

    assert clean.mode == "L"
    assert rotated.size != clean.size
