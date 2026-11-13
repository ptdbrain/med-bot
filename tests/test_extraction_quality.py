import pytest

from app.ingestion.extraction_quality import PageQualityPolicy, assess_text, classify_page

GOOD_TEXT = (
    "Tăng huyết áp là tình trạng huyết áp động mạch tăng kéo dài. "
    "Sinh viên cần phân biệt đo tại phòng khám và đo tại nhà."
)


def test_assess_text_reports_letter_and_replacement_ratios():
    metrics = assess_text("ab�1 ")

    assert metrics["chars"] == 4
    assert metrics["alpha_ratio"] == pytest.approx(0.5)
    assert metrics["replacement_ratio"] == pytest.approx(0.25)
    assert assess_text("")["chars"] == 0


def test_good_native_text_page_is_text():
    assert classify_page(GOOD_TEXT, image_coverage=0.0, has_visual_content=False) == "text"
    assert classify_page(GOOD_TEXT, image_coverage=0.05, has_visual_content=True) == "text"


def test_empty_page_with_image_is_scan_and_without_image_is_blank():
    assert classify_page("", image_coverage=1.0, has_visual_content=True) == "scan"
    assert classify_page("  \n ", image_coverage=0.0, has_visual_content=False) == "blank"


def test_page_with_small_text_and_large_image_is_mixed():
    assert classify_page("Lecture title", image_coverage=0.8, has_visual_content=True) == "mixed"


def test_long_text_with_large_image_is_still_mixed():
    assert classify_page(GOOD_TEXT, image_coverage=0.5, has_visual_content=True) == "mixed"


def test_garbled_text_layer_is_treated_as_scan():
    garbled = "��� #$%^ 12 ��"
    assert classify_page(garbled, image_coverage=0.0, has_visual_content=False) == "scan"


def test_short_text_without_images_is_text_not_ocr():
    assert classify_page("12", image_coverage=0.0, has_visual_content=False) == "text"


def test_policy_thresholds_are_configurable():
    strict = PageQualityPolicy(mixed_image_coverage=0.9)
    assert classify_page(GOOD_TEXT, image_coverage=0.5, has_visual_content=True, policy=strict) == "text"
