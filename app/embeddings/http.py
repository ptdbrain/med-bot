"""Embeddings from the /v1 gateway. The model fingerprint and dimension are declared in configuration (never
guessed from a response); a response with another fingerprint, count, dimension or ordering is rejected."""

from __future__ import annotations

import math

from app.embeddings.base import EmbeddingProvider
from app.providers.http_transport import HttpTransport, ProviderProtocolError, require_fingerprint


class HttpEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self, transport: HttpTransport, *, model_fingerprint: str, dimension: int, batch_size: int = 32
    ) -> None:
        if not model_fingerprint:
            raise ValueError("EMBEDDING_HTTP_FINGERPRINT is required for EMBEDDING_PROVIDER=http")
        if dimension <= 0:
            raise ValueError("EMBEDDING_DIMENSION must be declared for EMBEDDING_PROVIDER=http")
        self.transport = transport.with_stage("embedding")
        self.model_fingerprint = model_fingerprint
        self.dimension = dimension
        self.batch_size = batch_size
        # Index manifests compare this exactly: another hosted model means a new index generation.
        self.fingerprint = f"http:{model_fingerprint}:normalized"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors += self._embed(texts[start : start + self.batch_size], "document")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: list[str], purpose: str) -> list[list[float]]:
        if not texts:
            return []
        body = self.transport.post_json("/v1/embeddings", {"texts": texts, "purpose": purpose})
        stage = self.transport.stage
        require_fingerprint(body, self.model_fingerprint, stage=stage)
        vectors = body.get("vectors")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            got = len(vectors) if isinstance(vectors, list) else "no"
            raise ProviderProtocolError(f"vector count {got} != {len(texts)} texts", stage=stage)
        indices = body.get("indices")
        if indices is not None:
            valid = isinstance(indices, list) and all(type(i) is int for i in indices)
            if not valid or sorted(indices) != list(range(len(texts))):
                raise ProviderProtocolError("indices must be a permutation of the request order", stage=stage)
            ordered: list = [None] * len(texts)
            for index, vector in zip(indices, vectors, strict=True):
                ordered[index] = vector
            vectors = ordered
        return [self._checked(vector, stage) for vector in vectors]

    def _checked(self, vector, stage: str) -> list[float]:
        if not isinstance(vector, list) or len(vector) != self.dimension:
            raise ProviderProtocolError(f"vector dimension != declared {self.dimension}", stage=stage)
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise ProviderProtocolError("vector values must be numbers", stage=stage) from exc
        if not all(math.isfinite(value) for value in values):
            raise ProviderProtocolError("vector values must be finite", stage=stage)
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0:
            raise ProviderProtocolError("zero vector", stage=stage)
        return [value / norm for value in values]
