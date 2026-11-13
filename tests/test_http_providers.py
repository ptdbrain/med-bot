"""HTTP adapters for the project's /v1 inference gateway: strict response checks, bounded retries, no secrets in logs."""

from __future__ import annotations

import json
import os

import pytest
import requests

from app.providers.http_transport import (
    HttpTransport,
    ProviderAuthError,
    ProviderCancelled,
    ProviderError,
    ProviderProtocolError,
    ProviderTimeout,
    is_retryable_status,
)
from tests.rag_helpers import make_result


class Response:
    def __init__(self, status: int, body=None, headers: dict | None = None, text: str | None = None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class FakeSession:
    """Replays responses (or raises exceptions) in order and records requests."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome(json)
        return outcome


def transport(session, **overrides) -> HttpTransport:
    options = {"stage": "test", "token": "secret-token", "sleep": lambda seconds: None, "session": session}
    options.update(overrides)
    return HttpTransport("https://gateway.test", **options)


def ok(body: dict) -> Response:
    return Response(200, {"request_id": "r1", **body})


def test_retry_policy_excludes_authentication_failures():
    assert is_retryable_status(429)
    assert is_retryable_status(503)
    assert not is_retryable_status(401)
    assert not is_retryable_status(400)


def test_429_and_503_are_retried_at_most_twice_with_capped_retry_after():
    waits: list[float] = []
    session = FakeSession(
        Response(429, {}, {"Retry-After": "120"}), Response(503, {}, {}), ok({"model_fingerprint": "m", "x": 1})
    )

    body = transport(session, sleep=waits.append, retry_after_cap=5).post_json("/v1/rerank", {"q": 1})

    assert body["x"] == 1 and len(session.requests) == 3
    assert waits[0] == 5  # Retry-After capped
    assert session.requests[0]["headers"]["Authorization"] == "Bearer secret-token"
    assert session.requests[0]["headers"]["X-Request-ID"]

    exhausted = FakeSession(Response(429, {}), Response(429, {}), Response(429, {}), ok({}))
    with pytest.raises(ProviderError) as error:
        transport(exhausted).post_json("/v1/rerank", {})
    assert len(exhausted.requests) == 3 and error.value.status == 429


def test_authentication_failures_and_timeouts_are_not_retried(caplog):
    for status in (401, 403):
        session = FakeSession(Response(status, {"detail": "bad token"}), ok({}))
        with pytest.raises(ProviderAuthError):
            transport(session).post_json("/v1/generate", {})
        assert len(session.requests) == 1

    session = FakeSession(requests.Timeout("read timed out"), ok({}))
    with caplog.at_level("INFO"), pytest.raises(ProviderTimeout):
        transport(session).post_json("/v1/generate", {"messages": [{"content": "patient text"}]})
    assert len(session.requests) == 1
    # Logs carry stage/status/latency, never the token or the payload.
    assert "secret-token" not in caplog.text and "patient text" not in caplog.text


def test_deadline_and_cancellation_stop_retries():
    session = FakeSession(Response(503, {}, {"Retry-After": "3"}), ok({}))
    with pytest.raises(ProviderTimeout):
        transport(session, deadline_seconds=2).post_json("/v1/rerank", {})
    assert len(session.requests) == 1

    session = FakeSession(Response(503, {}), ok({}))
    with pytest.raises(ProviderCancelled):
        transport(session, cancelled=lambda: True).post_json("/v1/rerank", {})
    assert len(session.requests) == 1


def test_malformed_json_and_missing_request_id_are_protocol_errors():
    with pytest.raises(ProviderProtocolError, match="JSON"):
        transport(FakeSession(Response(200, None, text="<html>"))).post_json("/v1/embeddings", {})
    with pytest.raises(ProviderProtocolError, match="request_id"):
        transport(FakeSession(Response(200, {"vectors": []}))).post_json("/v1/embeddings", {})


# --- embeddings ---------------------------------------------------------------------------------------------


def _embedder(session, **overrides):
    from app.embeddings.http import HttpEmbeddingProvider

    options = {"model_fingerprint": "bge-m3@v1", "dimension": 2}
    options.update(overrides)
    return HttpEmbeddingProvider(transport(session), **options)


def test_embeddings_are_checked_reordered_and_normalized():
    session = FakeSession(ok({"model_fingerprint": "bge-m3@v1", "indices": [1, 0], "vectors": [[0, 2], [3, 4]]}))

    vectors = _embedder(session).embed_documents(["a", "b"])

    assert vectors == [pytest.approx([0.6, 0.8]), pytest.approx([0.0, 1.0])]
    assert session.requests[0]["json"] == {"texts": ["a", "b"], "purpose": "document"}
    assert _embedder(FakeSession(ok({"model_fingerprint": "bge-m3@v1", "vectors": [[1, 0]]}))).fingerprint == (
        "http:bge-m3@v1:normalized"
    )


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"model_fingerprint": "other", "vectors": [[1, 0]]}, "fingerprint"),
        ({"model_fingerprint": "bge-m3@v1", "vectors": [[1, 0], [0, 1]]}, "count"),
        ({"model_fingerprint": "bge-m3@v1", "vectors": [[1, 0, 0]]}, "dimension"),
        ({"model_fingerprint": "bge-m3@v1", "vectors": [[float("nan"), 0]]}, "finite"),
        ({"model_fingerprint": "bge-m3@v1", "indices": [3], "vectors": [[1, 0]]}, "indices"),
    ],
)
def test_embedding_responses_that_break_the_contract_are_rejected(body, message):
    with pytest.raises(ProviderProtocolError, match=message):
        _embedder(FakeSession(ok(body))).embed_query("q")


# --- reranker -----------------------------------------------------------------------------------------------


def test_rerank_logits_are_normalized_and_probabilities_used_as_is():
    from app.retrieval.http_reranker import HttpReranker
    from app.retrieval.reranker import normalize_logit

    results = [make_result("c1", "alpha"), make_result("c2", "beta")]
    logits = ok(
        {
            "model_fingerprint": "rr",
            "score_type": "logit",
            "results": [{"id": "c2", "score": 2.0}, {"id": "c1", "score": -1.0}],
        }
    )

    scored = HttpReranker(transport(FakeSession(logits)), model_fingerprint="rr").score("q", results)

    assert [item.chunk.chunk_id for item in scored] == ["c2", "c1"]
    assert scored[0].signals["reranker_score"] == pytest.approx(normalize_logit(2.0), abs=1e-6)
    assert scored[0].signals["reranker_logit"] == 2.0

    probabilities = ok(
        {
            "model_fingerprint": "rr",
            "score_type": "probability",
            "results": [{"id": "c1", "score": 0.9}, {"id": "c2", "score": 0.1}],
        }
    )
    scored = HttpReranker(transport(FakeSession(probabilities)), model_fingerprint="rr").score("q", results)
    assert scored[0].signals["reranker_score"] == 0.9 and "reranker_logit" not in scored[0].signals


@pytest.mark.parametrize(
    "body",
    [
        {"model_fingerprint": "rr", "score_type": "logit", "results": [{"id": "c1", "score": 1.0}]},  # missing c2
        {
            "model_fingerprint": "rr",
            "score_type": "relevance",
            "results": [{"id": "c1", "score": 1}, {"id": "c2", "score": 0}],
        },
        {
            "model_fingerprint": "rr",
            "score_type": "probability",
            "results": [{"id": "c1", "score": 1.5}, {"id": "c2", "score": 0}],
        },
        {
            "model_fingerprint": "other",
            "score_type": "logit",
            "results": [{"id": "c1", "score": 1}, {"id": "c2", "score": 0}],
        },
    ],
)
def test_rerank_contract_violations_make_the_reranker_unavailable(body):
    from app.retrieval.http_reranker import HttpReranker
    from app.retrieval.reranker import RerankerUnavailable

    with pytest.raises(RerankerUnavailable):
        HttpReranker(transport(FakeSession(ok(body))), model_fingerprint="rr").score(
            "q", [make_result("c1", "a"), make_result("c2", "b")]
        )


# --- OCR ----------------------------------------------------------------------------------------------------


def test_ocr_without_confidence_keeps_none_and_failures_are_ocr_unavailable():
    from app.ingestion.errors import OCRUnavailableError
    from app.ingestion.ocr.http import HttpOCRProvider

    body = ok(
        {
            "model_fingerprint": "ocr@1",
            "blocks": [{"text": "Thận lọc máu", "bbox": [0.1, 0.1, 0.9, 0.2]}],
            "confidence": None,
            "warnings": [],
        }
    )
    session = FakeSession(body)
    provider = HttpOCRProvider(transport(session), model_fingerprint="ocr@1", languages=("vi", "en"))

    result = provider.recognize(b"\x89PNG fake", page_number=3)

    assert result.confidence is None and result.blocks[0].confidence is None
    assert (
        result.blocks[0].text == "Thận lọc máu"
        and result.blocks[0].method == "ocr"
        and result.blocks[0].page_number == 3
    )
    assert session.requests[0]["json"]["languages"] == ["vi", "en"] and session.requests[0]["json"]["page_number"] == 3
    assert provider.revision == "ocr@1"

    with pytest.raises(OCRUnavailableError):
        HttpOCRProvider(transport(FakeSession(Response(401, {}))), model_fingerprint="ocr@1").recognize(
            b"x", page_number=1
        )
    bad_box = ok({"model_fingerprint": "ocr@1", "blocks": [{"text": "x", "bbox": [0.9, 0, 0.1, 1]}]})
    with pytest.raises(OCRUnavailableError, match="bbox"):
        HttpOCRProvider(transport(FakeSession(bad_box)), model_fingerprint="ocr@1").recognize(b"x", page_number=1)


# --- generation ---------------------------------------------------------------------------------------------


def _llm(session, **overrides):
    from app.llm.http_llm import HttpLLM

    options = {"model_fingerprint": "qwen3-8b@q4", "max_output_tokens": 512}
    options.update(overrides)
    return HttpLLM(transport(session), **options)


def test_structured_generation_sends_schema_and_never_returns_reasoning():
    draft = {"short_answer": "FAST [1].", "explanation": "", "claims": [{"text": "Méo miệng.", "citation_ids": ["1"]}]}
    session = FakeSession(
        ok(
            {
                "model_fingerprint": "qwen3-8b@q4",
                "content": json.dumps(draft),
                "finish_reason": "stop",
                "reasoning": "secret chain",
                "usage": {"completion_tokens": 7},
            }
        )
    )

    result = _llm(session).generate_structured("FAST?", [make_result("a", "x")])

    request = session.requests[0]["json"]
    assert request["schema"]["required"] == ["short_answer", "claims"] and request["max_output_tokens"] == 512
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert result.draft.claims[0].citation_ids == ["1"] and result.usage["completion_tokens"] == 7
    assert "secret chain" not in json.dumps(result.usage) and "secret chain" not in (result.raw_text or "")


def test_generation_timeouts_and_auth_errors_are_llm_unavailable_after_the_retry_budget():
    from app.llm.base import LLMUnavailable

    session = FakeSession(Response(429, {}), Response(429, {}), Response(429, {}))
    with pytest.raises(LLMUnavailable):
        _llm(session).generate_structured("Q?", [make_result("a", "x")])
    assert len(session.requests) == 3

    for outcome in (Response(401, {}), requests.Timeout("slow")):
        with pytest.raises(LLMUnavailable):
            _llm(FakeSession(outcome)).generate_structured("Q?", [make_result("a", "x")])

    truncated = ok({"model_fingerprint": "qwen3-8b@q4", "content": '{"short_answer": "FA', "finish_reason": "length"})
    result = _llm(FakeSession(truncated)).generate_structured("Q?", [make_result("a", "x")])
    assert result.draft is None and result.finish_reason == "length"

    with pytest.raises(LLMUnavailable, match="fingerprint"):
        _llm(
            FakeSession(ok({"model_fingerprint": "other", "content": "{}", "finish_reason": "stop"}))
        ).generate_structured("Q?", [make_result("a", "x")])


def test_support_judge_goes_through_the_generate_endpoint():
    verdict = {"verdict": "supported", "evidence_ids": ["1"], "reason": "ok"}
    session = FakeSession(
        ok({"model_fingerprint": "qwen3-8b@q4", "content": json.dumps(verdict), "finish_reason": "stop"})
    )

    assert _llm(session).judge_support("claim", [("1", "source")], timeout=5)["verdict"] == "supported"
    assert session.requests[0]["json"]["schema"]["properties"]["verdict"]["enum"] == [
        "supported",
        "unsupported",
        "unknown",
    ]

    with pytest.raises(TimeoutError):
        _llm(FakeSession(requests.Timeout("slow"))).judge_support("claim", [("1", "s")], timeout=5)


@pytest.mark.skipif(os.getenv("CLOUD_LIVE") != "1", reason="live gateway smoke is opt-in (CLOUD_LIVE=1)")
def test_live_gateway_smoke():
    """At most 3 requests, ~200 input tokens, 128 generated tokens: embeddings, rerank, generate."""
    from app.config import get_settings
    from app.embeddings.http import HttpEmbeddingProvider
    from app.llm.http_llm import HttpLLM
    from app.retrieval.http_reranker import HttpReranker

    settings = get_settings()
    live = HttpTransport.from_settings(settings, stage="live-smoke")
    vector = HttpEmbeddingProvider(
        live, model_fingerprint=settings.embedding_http_fingerprint, dimension=settings.embedding_dimension
    ).embed_query("hemoglobin vận chuyển oxy")
    assert len(vector) == settings.embedding_dimension
    scored = HttpReranker(live, model_fingerprint=settings.reranker_http_fingerprint).score(
        "hemoglobin", [make_result("c1", "Hemoglobin carries oxygen."), make_result("c2", "Bone stores calcium.")]
    )
    assert scored[0].chunk.chunk_id == "c1"
    result = HttpLLM(live, model_fingerprint=settings.llm_http_fingerprint, max_output_tokens=128).generate_structured(
        "Hemoglobin làm gì?", [make_result("c1", "Hemoglobin vận chuyển oxy trong máu.")]
    )
    assert result.finish_reason in {"stop", "length"}
