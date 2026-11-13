"""The /v1 inference gateway: token auth, request limits, and the contract the HTTP adapters expect."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from app.schemas.extraction import OCRResult, TextBlock
from services.inference_gateway.app import GatewayBackends, GatewaySettings, create_gateway
from tests.rag_helpers import make_result

TOKEN = "gateway-token"


class FakeBackends(GatewayBackends):
    def ocr(self, image: bytes, page_number: int, languages: list[str]) -> OCRResult:
        return OCRResult((TextBlock("b1", page_number, "paragraph", "Thận lọc máu", None, "ocr", None),), None, ())

    def embed(self, texts: list[str], purpose: str) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def rerank(self, query: str, documents: list[dict]) -> list[float]:
        return [2.0 if "oxygen" in document["text"] else -2.0 for document in documents]

    def generate(self, messages, schema, max_output_tokens, temperature) -> dict:
        if schema and "verdict" in schema.get("properties", {}):
            content = {"verdict": "supported", "evidence_ids": ["1"], "reason": "fake"}
        else:
            content = {
                "short_answer": "Hemoglobin chở oxy [1].",
                "explanation": "",
                "claims": [{"text": "Hemoglobin carries oxygen.", "citation_ids": ["1"]}],
            }
        return {
            "content": json.dumps(content),
            "finish_reason": "stop",
            "usage": {"completion_tokens": 9},
            "thinking": "hidden",
        }


SETTINGS = GatewaySettings(
    token=TOKEN,
    fingerprints={"ocr": "fake-ocr@1", "embeddings": "fake-emb@1", "rerank": "fake-rr@1", "generate": "fake-llm@1"},
    max_texts=4,
    max_documents=4,
    max_image_bytes=1000,
    max_output_tokens=256,
)


@pytest.fixture
def client():
    return TestClient(create_gateway(SETTINGS, FakeBackends()))


def auth(request_id: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if request_id:
        headers["X-Request-ID"] = request_id
    return headers


def test_every_endpoint_requires_the_token(client):
    for path in ("/v1/ocr", "/v1/embeddings", "/v1/rerank", "/v1/generate"):
        assert client.post(path, json={}).status_code == 401
        assert client.post(path, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/health").status_code == 200  # liveness carries no data


def test_responses_follow_the_contract_and_echo_the_request_id(client):
    body = client.post("/v1/embeddings", json={"texts": ["ab", "c"], "purpose": "query"}, headers=auth("req-7")).json()
    assert body == {
        "request_id": "req-7",
        "model_fingerprint": "fake-emb@1",
        "dimension": 2,
        "vectors": [[2.0, 1.0], [1.0, 1.0]],
    }

    rerank = client.post(
        "/v1/rerank",
        json={"query": "q", "documents": [{"id": "c1", "text": "oxygen"}, {"id": "c2", "text": "bone"}]},
        headers=auth(),
    ).json()
    assert rerank["score_type"] == "logit" and rerank["results"] == [
        {"id": "c1", "score": 2.0},
        {"id": "c2", "score": -2.0},
    ]
    assert rerank["request_id"]

    image = base64.b64encode(b"\x89PNG").decode()
    ocr = client.post(
        "/v1/ocr", json={"image_base64": image, "page_number": 2, "languages": ["vi"]}, headers=auth()
    ).json()
    assert (
        ocr["blocks"][0]["text"] == "Thận lọc máu"
        and ocr["blocks"][0]["confidence"] is None
        and ocr["confidence"] is None
    )

    generated = client.post(
        "/v1/generate",
        json={"messages": [{"role": "user", "content": "Q"}], "schema": None, "max_output_tokens": 64},
        headers=auth(),
    ).json()
    assert generated["finish_reason"] == "stop" and "thinking" not in generated and "reasoning" not in generated


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/embeddings", {"texts": ["a"] * 5, "purpose": "document"}),
        ("/v1/rerank", {"query": "q", "documents": [{"id": str(i), "text": "t"} for i in range(5)]}),
        ("/v1/ocr", {"image_base64": base64.b64encode(b"x" * 2000).decode(), "page_number": 1, "languages": ["vi"]}),
        ("/v1/generate", {"messages": [{"role": "user", "content": "Q"}], "max_output_tokens": 10_000}),
        ("/v1/embeddings", {"texts": ["a"], "purpose": "training"}),
    ],
)
def test_request_limits_are_enforced(client, path, payload):
    assert client.post(path, json=payload, headers=auth()).status_code in {413, 422}


def test_http_adapters_work_against_the_gateway(client):
    from app.embeddings.http import HttpEmbeddingProvider
    from app.llm.http_llm import HttpLLM
    from app.providers.http_transport import HttpTransport
    from app.retrieval.http_reranker import HttpReranker

    class Session:
        def post(self, url, json=None, headers=None, timeout=None):
            return client.post(url.replace("https://gateway.test", ""), json=json, headers=headers)

    transport = HttpTransport("https://gateway.test", stage="gateway", token=TOKEN, session=Session())

    vectors = HttpEmbeddingProvider(transport, model_fingerprint="fake-emb@1", dimension=2).embed_documents(["ab"])
    assert len(vectors[0]) == 2
    scored = HttpReranker(transport, model_fingerprint="fake-rr@1").score(
        "q", [make_result("c1", "bone"), make_result("c2", "oxygen")]
    )
    assert scored[0].chunk.chunk_id == "c2"
    llm = HttpLLM(transport, model_fingerprint="fake-llm@1", max_output_tokens=128)
    result = llm.generate_structured("Hemoglobin?", [make_result("c1", "Hemoglobin carries oxygen.")])
    assert result.draft.claims[0].citation_ids == ["1"]
    assert (
        llm.judge_support("Hemoglobin carries oxygen.", [("1", "Hemoglobin carries oxygen.")], timeout=5)["verdict"]
        == "supported"
    )
