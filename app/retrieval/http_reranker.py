"""Cross-encoder reranking through the /v1 gateway, with the same score semantics as the local cross-encoder:
`score_type=logit` scores are normalized once with `normalize_logit` (raw logit kept), `probability` scores must lie
in [0, 1] and are used as they are. Any contract violation makes the reranker unavailable (HTTP 503) unless
RERANKER_FALLBACK=lexical, which marks every result."""

from __future__ import annotations

import math

from app.providers.http_transport import HttpTransport, ProviderError, require_fingerprint
from app.retrieval.reranker import LexicalReranker, RerankerUnavailable, normalize_logit, select_diverse
from app.schemas.document import SearchResult


class HttpReranker:
    def __init__(
        self,
        transport: HttpTransport,
        *,
        model_fingerprint: str,
        diversity_lambda: float = 0.75,
        fallback: str = "none",
        max_documents: int = 64,
    ) -> None:
        if not model_fingerprint:
            raise ValueError("RERANKER_HTTP_FINGERPRINT is required for RERANKER_PROVIDER=http")
        self.transport = transport.with_stage("reranker")
        self.model_fingerprint = model_fingerprint
        self.model_name = f"http:{model_fingerprint}"
        self.diversity_lambda = diversity_lambda
        self.fallback = fallback
        self.max_documents = max_documents

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        return select_diverse(self.score(query, results), top_k=top_k, diversity_lambda=self.diversity_lambda)

    def score(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []
        try:
            return self._score(query, results)
        except RerankerUnavailable:
            if self.fallback != "lexical":
                raise
        fallback = LexicalReranker(self.diversity_lambda).score(query, results)
        return [SearchResult(item.chunk, item.score, {**item.signals, "reranker_fallback": 1.0}) for item in fallback]

    def _score(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        scores: dict[str, float] = {}
        score_type = None
        for start in range(0, len(results), self.max_documents):
            batch = results[start : start + self.max_documents]
            documents = [{"id": item.chunk.chunk_id, "text": item.chunk.text} for item in batch]
            try:
                body = self.transport.post_json("/v1/rerank", {"query": query, "documents": documents})
                require_fingerprint(body, self.model_fingerprint, stage=self.transport.stage)
            except ProviderError as exc:
                raise RerankerUnavailable(f"The hosted reranker failed: {exc}") from exc
            score_type = body.get("score_type")
            if score_type not in {"logit", "probability"}:
                raise RerankerUnavailable(f"The hosted reranker returned score_type {score_type!r}")
            returned = body.get("results")
            ids = [document["id"] for document in documents]
            if not isinstance(returned, list) or sorted(str(r.get("id")) for r in returned) != sorted(ids):
                raise RerankerUnavailable("The hosted reranker did not score each document exactly once")
            for row in returned:
                value = row.get("score")
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise RerankerUnavailable("The hosted reranker returned a non-numeric score")
                if score_type == "probability" and not 0.0 <= value <= 1.0:
                    raise RerankerUnavailable("A probability score lies outside [0, 1]")
                scores[str(row["id"])] = float(value)
        rescored = []
        for result in results:
            raw = scores[result.chunk.chunk_id]
            if score_type == "logit":
                normalized = round(normalize_logit(raw), 6)
                signals = {**result.signals, "reranker_logit": raw, "reranker_score": normalized}
            else:
                normalized = raw
                signals = {**result.signals, "reranker_score": raw}
            rescored.append(SearchResult(chunk=result.chunk, score=normalized, signals=signals))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored
