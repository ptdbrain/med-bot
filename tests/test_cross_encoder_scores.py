"""Cross-encoder scores: raw logits normalized exactly once, validated, kept apart from the dense cosine."""

from __future__ import annotations

import math

import pytest

from app.retrieval.reranker import CrossEncoderReranker, RerankerUnavailable, normalize_logit
from app.schemas.document import Chunk, ChunkMetadata, SearchResult


def _result(chunk_id: str, text: str, signals: dict | None = None) -> SearchResult:
    metadata = ChunkMetadata(chunk_id, f"data/raw/{chunk_id}.md", "md", "Notes", "2026-01-01", chunk_id)
    return SearchResult(Chunk(chunk_id, text, metadata), 0.5, dict(signals or {}))


class SentenceTransformersLike:
    """Mimics CrossEncoder.predict: applies a sigmoid unless an activation function is passed."""

    def __init__(self, logits, keyword="activation_fn") -> None:
        self.logits = logits
        self.keyword = keyword
        self.pairs = None

    def predict(self, pairs, batch_size=32, show_progress_bar=None, **kwargs):
        self.pairs = pairs
        activation = kwargs.get(self.keyword)
        if activation is None:
            return [1 / (1 + math.exp(-value)) for value in self.logits]
        return [activation(value) for value in self.logits]


def test_logits_are_normalized_once():
    assert normalize_logit(0.0) == pytest.approx(0.5)
    assert normalize_logit(-4.0) < 0.02
    assert normalize_logit(4.0) > 0.98
    assert normalize_logit(1000.0) == pytest.approx(1.0) and normalize_logit(-1000.0) == pytest.approx(0.0)


@pytest.mark.parametrize("keyword", ["activation_fn", "activation_fct"])
def test_model_sigmoid_is_disabled_so_scores_are_not_squashed_twice(keyword):
    model = SentenceTransformersLike([-4.0, 4.0], keyword)
    model.predict = _with_signature(model, keyword)
    reranker = CrossEncoderReranker(model_name="fake", model=model)

    scored = reranker.score("enzyme", [_result("neg", "unrelated"), _result("pos", "enzyme kinetics")])

    by_id = {result.chunk.chunk_id: result for result in scored}
    assert by_id["neg"].signals["reranker_logit"] == pytest.approx(-4.0)
    assert by_id["neg"].signals["reranker_score"] < 0.02  # sigmoid twice would give about 0.50
    assert by_id["pos"].signals["reranker_score"] > 0.98
    assert [result.chunk.chunk_id for result in scored] == ["pos", "neg"]


def _with_signature(model, keyword):
    """A predict function whose signature names the activation keyword, as the real library does."""
    if keyword == "activation_fn":

        def predict(pairs, batch_size=32, show_progress_bar=None, activation_fn=None):
            return SentenceTransformersLike.predict(
                model, pairs, batch_size, show_progress_bar, activation_fn=activation_fn
            )

    else:

        def predict(pairs, batch_size=32, show_progress_bar=None, activation_fct=None):
            return SentenceTransformersLike.predict(
                model, pairs, batch_size, show_progress_bar, activation_fct=activation_fct
            )

    return predict


def test_dense_cosine_is_kept_apart_from_the_reranker_score():
    class Logits:
        def predict(self, pairs, **kwargs):
            return [2.0]

    scored = CrossEncoderReranker(model_name="fake", model=Logits()).score(
        "enzyme", [_result("a", "enzyme", {"semantic_score": 0.31, "dense_rank": 4.0})]
    )

    signals = scored[0].signals
    assert signals["semantic_score"] == pytest.approx(0.31)
    assert signals["dense_rank"] == 4.0
    assert signals["reranker_logit"] == pytest.approx(2.0)
    assert signals["reranker_score"] == pytest.approx(normalize_logit(2.0), abs=1e-6)
    assert scored[0].score == pytest.approx(signals["reranker_score"])


@pytest.mark.parametrize(
    "output",
    [[math.nan, 1.0], [math.inf, 1.0], [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0], [3.0, 4.0]], ["x", 1.0]],
)
def test_invalid_model_output_is_rejected(output):
    class Broken:
        def predict(self, pairs, **kwargs):
            return output

    with pytest.raises(RerankerUnavailable, match="cross-encoder"):
        CrossEncoderReranker(model_name="fake", model=Broken()).score("q", [_result("a", "x"), _result("b", "y")])


def test_long_pairs_keep_the_query_and_flag_the_truncated_passage():
    class Recording:
        pairs = None

        def predict(self, pairs, **kwargs):
            self.pairs = pairs
            return [0.0] * len(pairs)

    model = Recording()
    query = "Kali máu tham chiếu bao nhiêu"
    long_text = " ".join(f"word{index}" for index in range(400))
    reranker = CrossEncoderReranker(model_name="fake", model=model, max_pair_tokens=64)

    scored = reranker.score(query, [_result("long", long_text), _result("short", "Kali 3.5 mmol/L")])

    by_id = {result.chunk.chunk_id: result for result in scored}
    long_pair = next(pair for pair in model.pairs if "word0" in pair[1])
    assert long_pair[0] == query
    assert "word399" not in long_pair[1]
    assert by_id["long"].signals["reranker_truncated"] == 1.0
    assert "reranker_truncated" not in by_id["short"].signals


def test_failure_is_explicit_without_a_configured_fallback():
    class Down:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("CUDA/CPU model failed to load")

    with pytest.raises(RerankerUnavailable):
        CrossEncoderReranker(model_name="fake", model=Down()).rerank("enzyme", [_result("a", "enzyme")])

    fallback = CrossEncoderReranker(model_name="fake", model=Down(), fallback="lexical")
    reranked = fallback.rerank("enzyme", [_result("a", "enzyme kinetics")], top_k=1)
    assert reranked[0].signals["reranker_fallback"] == 1.0
    assert "reranker_score" not in reranked[0].signals


def test_missing_sentence_transformers_is_reported_as_unavailable(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_sentence_transformers(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sentence_transformers)
    with pytest.raises(RerankerUnavailable, match="requirements-rag"):
        CrossEncoderReranker(model_name="fake").score("q", [_result("a", "x")])


def test_api_returns_503_when_the_reranker_is_unavailable(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    class Down:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("model missing")

    app = create_app(index_settings(tmp_path, ingest_worker_enabled=False))
    app.state.rag_service.rerank_rag.reranker = CrossEncoderReranker(model_name="fake", model=Down())
    client = TestClient(app)
    client.post("/ingest/file", files={"file": ("notes.md", b"Enzyme kinetics notes.", "text/markdown")})

    chat = client.post("/chat", json={"question": "Enzyme kinetics?", "rag_mode": "rerank"})
    retrieve = client.get("/retrieve", params={"query": "Enzyme kinetics", "rag_mode": "rerank"})

    assert chat.status_code == 503 and "reranker" in chat.json()["detail"].lower()
    assert retrieve.status_code == 503
