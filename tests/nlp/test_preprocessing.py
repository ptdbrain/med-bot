import unicodedata

import pytest

from app.nlp_lab.preprocessing import PreprocessConfig, TextCleaner


def test_cleaner_preserves_raw_input_and_negation_diacritics():
    raw = "KHÔNG tốt 😊 https://example.com"
    texts = [raw, "chưa hài lòng"]
    out = TextCleaner().fit(texts).transform(texts)
    assert texts == [raw, "chưa hài lòng"]
    assert "không" in out[0] and "tốt" in out[0]
    assert "chưa" in out[1]
    assert "example.com" not in out[0]
    assert "😊" in out[0]


def test_cleaner_normalizes_nfd_and_is_idempotent():
    nfd = unicodedata.normalize("NFD", "không tốt")
    cleaner = TextCleaner()
    cleaned = cleaner.transform([nfd])[0]
    assert cleaned == "không tốt"
    assert cleaner.transform([cleaned])[0] == cleaned


def test_cleaner_config_can_strip_accents_replace_urls_and_stopwords():
    cleaner = TextCleaner(PreprocessConfig(strip_accents=True, replace_urls=True, remove_stopwords=True))
    result = cleaner.transform(["Không phải bài học ở https://x.test"])[0]
    assert "https://" not in result
    assert "khong" in result  # negation is retained by default
    assert "bai" in result


def test_cleaner_removes_html_structure_without_destroying_text():
    result = TextCleaner().transform(["<p>Không <b>tốt</b></p>"])[0]
    assert result == "không tốt"


def test_invalid_unicode_form_is_rejected():
    with pytest.raises(ValueError):
        TextCleaner(PreprocessConfig(unicode_form="BAD"))
