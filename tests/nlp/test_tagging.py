import pytest

from app.nlp_lab.tagging import Entity, TokenSpan, entity_metrics, spans_to_bio, validate_entities


def test_unicode_offsets_and_overlap():
    text = "Học 📚 Python"
    e = Entity(0, 3, "COURSE")
    validate_entities(text, [e])
    assert text[e.start : e.end] == "Học"
    with pytest.raises(ValueError):
        validate_entities(text, [Entity(0, 5, "X"), Entity(4, 7, "Y")])


def test_bio_and_invalid_i():
    text = "Học Python"
    toks = [TokenSpan("Học", 0, 3), TokenSpan("Python", 4, 10)]
    assert spans_to_bio(text, toks, [Entity(4, 10, "COURSE")]) == ["O", "B-COURSE"]


def test_metrics_exact():
    m = entity_metrics([Entity(0, 1, "X"), Entity(2, 3, "Y")], [Entity(0, 1, "X")])
    assert m["precision"] == pytest.approx(1)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 / 3)
