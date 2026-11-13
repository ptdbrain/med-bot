import pytest

from app.nlp_lab.recommendation import ContentRecommender, ranking_metrics

ITEMS = [
    {"id": "a", "title": "Python cơ bản", "description": "lập trình dữ liệu", "tags": ["python"]},
    {"id": "b", "title": "Python nâng cao", "description": "lập trình dữ liệu", "tags": ["python"]},
    {"id": "c", "title": "Quản trị", "description": "quản lý lớp", "tags": ["admin"]},
]


def test_recommendation_filters_query_and_ties():
    r = ContentRecommender().fit(ITEMS)
    out = r.recommend_item("a", k=3)
    assert all(x.item_id != "a" for x in out)
    assert [x.item_id for x in out] == sorted(x.item_id for x in out) if len(out) == 2 else True
    with pytest.raises(KeyError):
        r.recommend_item("missing")
    with pytest.raises(ValueError):
        r.recommend_item("a", 0)


def test_history_excludes_seen_and_empty_profile():
    r = ContentRecommender().fit(ITEMS)
    assert all(x.item_id not in {"a", "b"} for x in r.recommend_history(["a", "b"], 2))
    assert r.recommend_history([], 2) == []


def test_ranking_metrics():
    m = ranking_metrics(["x", "a", "b"], {"a", "b"}, 2)
    assert m["recall@2"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)
    assert m["ndcg@2"] == pytest.approx((1 / 1.584962500721156) / (1 + 1 / 1.584962500721156))
    with pytest.raises(ValueError):
        ranking_metrics([], set(), 1)
