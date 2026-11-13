"""MedTutor inference gateway: the project's versioned /v1 HTTP contract (docs/providers/http-contract.md).

Deploy it next to the models (a GPU host, a private cloud VM) and point the app's `http` stages at it:

    GATEWAY_TOKEN=... GATEWAY_LLM_FINGERPRINT=... uvicorn --factory services.inference_gateway.app:create_app_from_env --port 9000

Every /v1 endpoint needs `Authorization: Bearer <GATEWAY_TOKEN>` (compared in constant time); `/v1/health` is
open and returns no data. Requests are bounded (texts per embedding call, documents per rerank call, image bytes,
output tokens). Backends reuse the project's local adapters (Tesseract/PaddleOCR, sentence-transformers BGE-M3,
the cross-encoder with raw logits, Ollama) and load lazily. Logs carry the endpoint, status and latency only.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger("inference_gateway")


@dataclass(frozen=True)
class GatewaySettings:
    token: str = field(repr=False)
    fingerprints: dict[str, str]
    max_texts: int = 64
    max_documents: int = 64
    max_image_bytes: int = 20 * 1024 * 1024
    max_output_tokens: int = 2048


class GatewayBackends:
    """Override these four methods; the gateway validates inputs and shapes the responses."""

    def ocr(self, image: bytes, page_number: int, languages: list[str]):  # -> OCRResult
        raise NotImplementedError

    def embed(self, texts: list[str], purpose: str) -> list[list[float]]:
        raise NotImplementedError

    def rerank(self, query: str, documents: list[dict]) -> list[float]:
        """Raw logits, one per document, in request order."""
        raise NotImplementedError

    def generate(self, messages: list[dict], schema: dict | None, max_output_tokens: int, temperature: float) -> dict:
        """{content, finish_reason, usage}; anything else (e.g. thinking) is dropped by the gateway."""
        raise NotImplementedError


class OCRRequest(BaseModel):
    image_base64: str
    page_number: int = Field(ge=1)
    languages: list[str] = Field(default_factory=lambda: ["vi", "en"], max_length=8)


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    purpose: Literal["query", "document"]


class RerankDocument(BaseModel):
    id: str
    text: str


class RerankRequest(BaseModel):
    query: str
    documents: list[RerankDocument] = Field(min_length=1)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    schema_: dict | None = Field(default=None, alias="schema")
    max_output_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


def create_gateway(settings: GatewaySettings, backends: GatewayBackends) -> FastAPI:
    if not settings.token:
        raise ValueError("GATEWAY_TOKEN is required; the gateway never runs without authentication.")
    app = FastAPI(title="MedTutor inference gateway", version="1")

    def authorized(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {settings.token}"
        if authorization is None or not hmac.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="missing or invalid token")

    def request_id(x_request_id: str | None = Header(default=None)) -> str:
        return (x_request_id or uuid.uuid4().hex)[:128]

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        latency = int((time.perf_counter() - started) * 1000)
        logger.info("gateway path=%s status=%s latency_ms=%d", request.url.path, response.status_code, latency)
        return response

    def run(stage: str, call):
        try:
            return call()
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("gateway backend failed stage=%s error=%s", stage, type(exc).__name__)
            raise HTTPException(status_code=503, detail=f"{stage} backend unavailable") from exc

    @app.get("/v1/health")
    def health() -> dict:
        return {"status": "ok", "stages": sorted(settings.fingerprints)}

    @app.post("/v1/ocr", dependencies=[Depends(authorized)])
    def ocr(payload: OCRRequest, rid: str = Depends(request_id)) -> dict:
        if len(payload.image_base64) > settings.max_image_bytes * 4 // 3 + 4:
            raise HTTPException(status_code=413, detail="image too large")
        try:
            image = base64.b64decode(payload.image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail="image_base64 is not valid base64") from exc
        if len(image) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="image too large")
        result = run("ocr", lambda: backends.ocr(image, payload.page_number, payload.languages))
        blocks = [
            {
                "text": block.text,
                "bbox": list(block.bbox) if block.bbox is not None else None,
                "confidence": block.confidence,
                "kind": block.kind,
            }
            for block in result.blocks
        ]
        return {
            "request_id": rid,
            "model_fingerprint": settings.fingerprints["ocr"],
            "blocks": blocks,
            "confidence": result.confidence,
            "warnings": list(result.warnings),
        }

    @app.post("/v1/embeddings", dependencies=[Depends(authorized)])
    def embeddings(payload: EmbeddingRequest, rid: str = Depends(request_id)) -> dict:
        if len(payload.texts) > settings.max_texts:
            raise HTTPException(status_code=413, detail=f"at most {settings.max_texts} texts per request")
        vectors = run("embeddings", lambda: backends.embed(payload.texts, payload.purpose))
        dimension = len(vectors[0]) if vectors else 0
        return {
            "request_id": rid,
            "model_fingerprint": settings.fingerprints["embeddings"],
            "dimension": dimension,
            "vectors": [[float(value) for value in vector] for vector in vectors],
        }

    @app.post("/v1/rerank", dependencies=[Depends(authorized)])
    def rerank(payload: RerankRequest, rid: str = Depends(request_id)) -> dict:
        if len(payload.documents) > settings.max_documents:
            raise HTTPException(status_code=413, detail=f"at most {settings.max_documents} documents per request")
        documents = [document.model_dump() for document in payload.documents]
        scores = run("rerank", lambda: backends.rerank(payload.query, documents))
        if len(scores) != len(documents):
            raise HTTPException(status_code=503, detail="rerank backend returned the wrong number of scores")
        return {
            "request_id": rid,
            "model_fingerprint": settings.fingerprints["rerank"],
            "score_type": "logit",
            "results": [{"id": d["id"], "score": float(s)} for d, s in zip(documents, scores, strict=True)],
        }

    @app.post("/v1/generate", dependencies=[Depends(authorized)])
    def generate(payload: GenerateRequest, rid: str = Depends(request_id)) -> dict:
        if payload.max_output_tokens > settings.max_output_tokens:
            raise HTTPException(status_code=413, detail=f"max_output_tokens is capped at {settings.max_output_tokens}")
        messages = [message.model_dump() for message in payload.messages]
        result = run(
            "generate",
            lambda: backends.generate(messages, payload.schema_, payload.max_output_tokens, payload.temperature),
        )
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        return {  # reasoning/thinking fields are never forwarded
            "request_id": rid,
            "model_fingerprint": settings.fingerprints["generate"],
            "content": str(result.get("content") or ""),
            "finish_reason": "length" if result.get("finish_reason") == "length" else "stop",
            "usage": {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens")},
        }

    return app


class LocalBackends(GatewayBackends):
    """Backends built from the project's local adapters, loaded on first use."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self.env = dict(os.environ if env is None else env)
        self._ocr = self._embedder = self._reranker = None

    def ocr(self, image: bytes, page_number: int, languages: list[str]):
        if self._ocr is None:
            from app.ingestion.ocr.tesseract import TesseractOCRProvider

            engine = self.env.get("GATEWAY_OCR_ENGINE", "tesseract")
            if engine == "paddle":
                from app.ingestion.ocr.paddle import PaddleOCRProvider

                self._ocr = PaddleOCRProvider(tuple(languages))
            else:
                self._ocr = TesseractOCRProvider(tuple(languages))
        return self._ocr.recognize(image, page_number=page_number)

    def embed(self, texts: list[str], purpose: str) -> list[list[float]]:
        if self._embedder is None:
            from app.embeddings.sentence_transformer import SentenceTransformerEmbedding

            self._embedder = SentenceTransformerEmbedding(
                model_name=self.env.get("GATEWAY_EMBEDDING_MODEL", "BAAI/bge-m3"),
                device=self.env.get("GATEWAY_DEVICE", "cpu"),
            )
        if purpose == "query":
            return [self._embedder.embed_query(text) for text in texts]
        return self._embedder.embed_documents(texts)

    def rerank(self, query: str, documents: list[dict]) -> list[float]:
        from app.retrieval.reranker import CrossEncoderReranker
        from app.schemas.document import Chunk, ChunkMetadata, SearchResult

        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                model_name=self.env.get("GATEWAY_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
                device=self.env.get("GATEWAY_DEVICE", "cpu"),
            )
        metadata = ChunkMetadata(
            doc_id="gateway", source_path="", source_type="text", title="", created_at="", hash="gateway"
        )
        results = [SearchResult(Chunk(chunk_id=d["id"], text=d["text"], metadata=metadata), 0.0, {}) for d in documents]
        scored = {r.chunk.chunk_id: r.signals["reranker_logit"] for r in self._reranker.score(query, results)}
        return [scored[d["id"]] for d in documents]

    def generate(self, messages: list[dict], schema: dict | None, max_output_tokens: int, temperature: float) -> dict:
        import requests

        payload = {
            "model": self.env.get("GATEWAY_OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M"),
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_output_tokens},
        }
        if schema:
            payload["format"] = schema
        if self.env.get("GATEWAY_OLLAMA_NUM_CTX"):
            payload["options"]["num_ctx"] = int(self.env["GATEWAY_OLLAMA_NUM_CTX"])
        url = self.env.get("GATEWAY_OLLAMA_URL", "http://localhost:11434").rstrip("/")
        response = requests.post(f"{url}/api/chat", json=payload, timeout=float(self.env.get("GATEWAY_TIMEOUT", "300")))
        response.raise_for_status()
        body = response.json()
        return {
            "content": (body.get("message") or {}).get("content") or "",
            "finish_reason": body.get("done_reason") or "stop",
            "usage": {"prompt_tokens": body.get("prompt_eval_count"), "completion_tokens": body.get("eval_count")},
        }


def settings_from_env(env: dict[str, str] | None = None) -> GatewaySettings:
    env = dict(os.environ if env is None else env)
    return GatewaySettings(
        token=env.get("GATEWAY_TOKEN", ""),
        fingerprints={
            "ocr": env.get("GATEWAY_OCR_FINGERPRINT", "tesseract"),
            "embeddings": env.get("GATEWAY_EMBEDDING_FINGERPRINT", "bge-m3"),
            "rerank": env.get("GATEWAY_RERANKER_FINGERPRINT", "bge-reranker-v2-m3"),
            "generate": env.get("GATEWAY_LLM_FINGERPRINT", "qwen3-4b-instruct-2507-q4_K_M"),
        },
        max_texts=int(env.get("GATEWAY_MAX_TEXTS", "64")),
        max_documents=int(env.get("GATEWAY_MAX_DOCUMENTS", "64")),
        max_image_bytes=int(env.get("GATEWAY_MAX_IMAGE_BYTES", str(20 * 1024 * 1024))),
        max_output_tokens=int(env.get("GATEWAY_MAX_OUTPUT_TOKENS", "2048")),
    )


def create_app_from_env() -> FastAPI:
    return create_gateway(settings_from_env(), LocalBackends())
