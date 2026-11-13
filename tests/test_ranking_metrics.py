"""Ranking metrics on toy rankings: duplicate evidence counts once, empty retrieval is zero, no positives is excluded."""

from __future__ import annotations

import pytest

from app.evaluation.metrics import ranking_metrics, wilson_interval


def test_recall_and_mrr_on_known_ranking():
    result = ranking_metrics(["wrong", "e1", "e2"], {"e1": 2, "e2": 1}, k=2)
    assert result["recall"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["hit"] == 1.0 and result["full_coverage"] == 0.0


def test_duplicate_evidence_counts_once():
    result = ranking_metrics(["e1", "e1", "e2"], {"e1": 1, "e2": 1}, k=3)

    assert result["recall"] == 1.0 and result["full_coverage"] == 1.0
    ideal = 1 + 1 / 1.584962500721156
    assert result["ndcg"] == pytest.approx(1.5 / ideal)


def test_a_rank_can_hold_several_evidence_items_and_empty_retrieval_is_zero():
    assert ranking_metrics([["e1", "e2"]], {"e1": 1, "e2": 1}, k=1)["recall"] == 1.0
    empty = ranking_metrics([], {"e1": 1}, k=5)
    assert empty == {"recall": 0.0, "hit": 0.0, "mrr": 0.0, "ndcg": 0.0, "full_coverage": 0.0}


def test_cases_without_positives_are_excluded_from_retrieval_metrics():
    assert ranking_metrics(["e1"], {}, k=5) is None
    with pytest.raises(ValueError):
        ranking_metrics(["e1"], {"e1": 1}, k=0)


def test_wilson_interval_reports_uncertainty_for_small_samples():
    low, high = wilson_interval(19, 20)
    assert 0.75 < low < 0.95 < high <= 1.0
    assert wilson_interval(0, 0) == (None, None)


def test_sign_test_needs_consistent_paired_improvements():
    from app.evaluation.metrics import sign_test

    assert sign_test([1, 1, 0.5], [0.5, 0.5, 0.5]) == {"wins": 2, "losses": 0, "p_value": 0.5}
    strong = sign_test([1.0] * 10, [0.5] * 10)
    assert strong["wins"] == 10 and strong["p_value"] < 0.01
