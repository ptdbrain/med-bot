import pytest

from app.nlp_lab.metrics import classification_metrics, ranking_metrics


def test_classification_metrics_returns_macro_f1_and_confusion():
    report = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["confusion_matrix"] == [[1, 1], [0, 2]]
    assert report["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_ranking_metrics_hand_calculation():
    report = ranking_metrics(["x", "a", "b"], {"a", "b"}, 2)
    assert report["recall_at_k"] == pytest.approx(0.5)
    assert report["mrr"] == pytest.approx(0.5)
    assert report["ndcg_at_k"] == pytest.approx(0.38685280723454163)


def test_empty_metrics_are_explicit():
    report = classification_metrics([], [], ["a"])
    assert report["support"] == 0
    assert report["macro_f1"] == 0.0
