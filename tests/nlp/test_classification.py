import pytest

from app.nlp_lab.classifiers import build_text_pipeline


def test_pipeline_fits_and_keeps_validation_sentinel_out_of_vocabulary():
    model = build_text_pipeline("logistic_regression")
    model.fit(["python code", "course registration", "student help"], ["technical", "admin", "support"])
    assert "sentinel" not in model.named_steps["tfidf"].vocabulary_
    assert len(model.predict(["python"])) == 1


def test_unknown_classifier_is_rejected():
    with pytest.raises(ValueError):
        build_text_pipeline("unknown")
