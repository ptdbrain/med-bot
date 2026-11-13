"""Rerankers and diversity selection.

`score()` rescores candidates (sorted, nothing dropped) so the relevance gate can run before diversity selection;
`rerank()` = `select_diverse(score())` for callers that want the old one-step behaviour.

The cross-encoder returns raw logits: sentence-transformers applies a sigmoid by default for one-label models, so
the adapter asks for an identity activation and normalizes the logit exactly once (`normalize_logit`). The
normalized value is a squashed logit, not a calibrated probability. The dense cosine (`semantic_score`) is never
overwritten; the cross-encoder adds `reranker_logit` and `reranker_score`.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import replace
from typing import Any, Protocol

from app.ingestion.tokenization import HuggingFaceTokenCounter, LexicalTokenCounter
from app.retrieval.relevance import meaningful_query_terms
from app.retrieval.vector_store import tokenize
from app.schemas.document import Chunk, SearchResult

PAIR_SPECIAL_TOKENS = 4  # <s> query </s></s> passage </s> for XLM-R based rerankers (BGE)
DUPLICATE_SHINGLE_JACCARD = 0.8


class RerankerUnavailable(RuntimeError):
    """The configured cross-encoder cannot score (missing package/model, failed inference, invalid output)."""


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]: ...


def normalize_logit(logit: float) -> float:
    """Logistic squashing of one raw cross-encoder logit into [0, 1] (applied exactly once)."""
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


def _identity(value):
    return value


def _context_text(result: SearchResult) -> str:
    metadata = result.chunk.metadata
    return "\n".join(value for value in (metadata.title, metadata.section_title, result.chunk.text) if value)


def _jaccard_similarity(left: SearchResult, right: SearchResult) -> float:
    left_terms = set(tokenize(left.chunk.text))
    right_terms = set(tokenize(right.chunk.text))
    union = left_terms | right_terms
    if not union:
        return 0.0
    return len(left_terms & right_terms) / len(union)


def _shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    tokens = tokenize(text)
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def _relevance_values(results: list[SearchResult]) -> dict[str, float]:
    """Nonnegative [0, 1] relevance for MMR: the reranker score when present, else score / max (shifted by the
    minimum only if some score is negative)."""
    if all("reranker_score" in result.signals for result in results):
        return {result.chunk.chunk_id: float(result.signals["reranker_score"]) for result in results}
    scores = [result.score for result in results]
    low, high = min(scores), max(scores)
    if low >= 0:
        return {result.chunk.chunk_id: result.score / high if high else 1.0 for result in results}
    span = high - low
    return {result.chunk.chunk_id: (result.score - low) / span if span else 1.0 for result in results}


def _with_duplicate(kept: SearchResult, duplicate: SearchResult) -> SearchResult:
    """A copy of `kept` that also names `duplicate`'s source; the shared snapshot chunk is not mutated."""
    metadata = duplicate.chunk.metadata
    occurrence = {
        "chunk_id": duplicate.chunk.chunk_id,
        "doc_id": metadata.doc_id,
        "title": metadata.title,
        "source_path": metadata.source_path,
        "page_number": metadata.page_number,
    }
    extra = {**kept.chunk.metadata.extra}
    extra["duplicate_sources"] = [*extra.get("duplicate_sources", []), occurrence]
    chunk = Chunk(kept.chunk.chunk_id, kept.chunk.text, replace(kept.chunk.metadata, extra=extra))
    return SearchResult(chunk, kept.score, dict(kept.signals))


def _merge_duplicates(results: list[SearchResult], relevance: dict[str, float]) -> list[SearchResult]:
    """Near-identical text (3-token shingle Jaccard >= 0.8) keeps one result that lists every other source."""
    kept: list[tuple[SearchResult, set]] = []
    for result in sorted(results, key=lambda item: relevance[item.chunk.chunk_id], reverse=True):
        mine = _shingles(result.chunk.text)
        for index, (prior, theirs) in enumerate(kept):
            if mine and theirs and len(mine & theirs) / len(mine | theirs) >= DUPLICATE_SHINGLE_JACCARD:
                kept[index] = (_with_duplicate(prior, result), theirs)
                break
        else:
            kept.append((result, mine))
    return [result for result, _ in kept]


def select_diverse(results: list[SearchResult], top_k: int, diversity_lambda: float) -> list[SearchResult]:
    """Merge near-duplicates, then MMR over normalized nonnegative relevance."""
    if top_k <= 0 or not results:
        return []
    if not 0.0 <= diversity_lambda <= 1.0:
        raise ValueError("diversity_lambda must be between 0 and 1")
    relevance = _relevance_values(results)
    remaining = _merge_duplicates(results, relevance)
    selected: list[SearchResult] = []
    while remaining and len(selected) < top_k:
        if not selected:
            chosen = max(remaining, key=lambda item: relevance[item.chunk.chunk_id])
        else:
            chosen = max(
                remaining,
                key=lambda item: (
                    diversity_lambda * relevance[item.chunk.chunk_id]
                    - (1.0 - diversity_lambda) * max(_jaccard_similarity(item, prior) for prior in selected)
                ),
            )
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


# Kept for callers of the previous private name.
_select_diverse = select_diverse


class LexicalReranker:
    """Deterministic multi-signal reranker for offline and test environments."""

    def __init__(self, diversity_lambda: float = 0.75) -> None:
        self.diversity_lambda = diversity_lambda

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        return select_diverse(self.score(query, results), top_k=top_k, diversity_lambda=self.diversity_lambda)

    def score(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []
        query_terms = meaningful_query_terms(query)
        maximum_retrieval_score = max(result.score for result in results) or 1.0
        has_semantic_scores = any("semantic_score" in result.signals for result in results)
        normalized_query = " ".join(tokenize(query))
        rescored: list[SearchResult] = []
        for result in results:
            context_terms = set(tokenize(_context_text(result)))
            headings = " ".join(filter(None, (result.chunk.metadata.title, result.chunk.metadata.section_title)))
            title_terms = set(tokenize(headings))
            coverage = len(query_terms & context_terms) / max(1, len(query_terms))
            title_coverage = len(query_terms & title_terms) / max(1, len(query_terms))
            normalized_context = " ".join(tokenize(_context_text(result)))
            phrase_match = float(bool(normalized_query) and normalized_query in normalized_context)
            retrieval_score = result.score / maximum_retrieval_score
            semantic_score = max(0.0, min(1.0, result.signals.get("semantic_score", 0.0)))
            dense_rank = result.signals.get("dense_rank")
            dense_rank_component = 1.0 / math.sqrt(max(1.0, dense_rank)) if dense_rank is not None else 0.0
            if has_semantic_scores:
                score = (
                    0.15 * retrieval_score
                    + 0.40 * semantic_score
                    + 0.20 * dense_rank_component
                    + 0.17 * coverage
                    + 0.06 * title_coverage
                    + 0.02 * phrase_match
                )
            else:
                score = 0.40 * retrieval_score + 0.40 * coverage + 0.15 * title_coverage + 0.05 * phrase_match
            signals = {
                **result.signals,
                "retrieval_score": float(result.score),
                "semantic_component": round(semantic_score, 6),
                "dense_rank_component": round(dense_rank_component, 6),
                "lexical_coverage": round(coverage, 6),
                "title_coverage": round(title_coverage, 6),
                "phrase_match": phrase_match,
            }
            rescored.append(SearchResult(chunk=result.chunk, score=round(score, 6), signals=signals))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored


def _scalar(value: Any) -> float:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("one score per pair expected")
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"non-numeric score {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite score {number}")
    return number


class CrossEncoderReranker:
    """Lazy sentence-transformers CrossEncoder adapter (raw logits, pair token budget, explicit failure)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 8,
        diversity_lambda: float = 0.75,
        model: Any | None = None,
        max_pair_tokens: int = 512,
        fallback: str = "none",
    ) -> None:
        if fallback not in {"none", "lexical"}:
            raise ValueError("fallback must be none or lexical")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.diversity_lambda = diversity_lambda
        self.max_pair_tokens = max_pair_tokens
        self.fallback = fallback
        self._model = model
        self._counter = None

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
        # Configured fallback: say so in every result instead of pretending the cross-encoder ran.
        fallback = LexicalReranker(self.diversity_lambda).score(query, results)
        return [SearchResult(item.chunk, item.score, {**item.signals, "reranker_fallback": 1.0}) for item in fallback]

    def _score(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        model = self._get_model()
        pairs, truncated = self._pairs(model, query, results)
        try:
            raw = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False, **self._raw_logits(model))
        except Exception as exc:  # any inference failure makes the reranker unavailable
            raise RerankerUnavailable(f"The cross-encoder reranker failed: {type(exc).__name__}: {exc}") from exc
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        try:
            if not isinstance(raw, (list, tuple)) or len(raw) != len(pairs):
                raise ValueError(
                    f"{len(raw) if isinstance(raw, (list, tuple)) else 'no'} scores for {len(pairs)} pairs"
                )
            logits = [_scalar(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise RerankerUnavailable(f"The cross-encoder returned invalid scores: {exc}") from exc
        rescored = []
        for result, logit, cut in zip(results, logits, truncated, strict=True):
            normalized = round(normalize_logit(logit), 6)
            signals = {**result.signals, "reranker_logit": logit, "reranker_score": normalized}
            if cut:
                signals["reranker_truncated"] = 1.0
            rescored.append(SearchResult(chunk=result.chunk, score=normalized, signals=signals))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored

    @staticmethod
    def _raw_logits(model) -> dict:
        """Ask sentence-transformers for raw logits (v4 `activation_fn`, v3 `activation_fct`)."""
        try:
            parameters = inspect.signature(model.predict).parameters
        except (TypeError, ValueError):
            return {}
        for name in ("activation_fn", "activation_fct"):
            if name in parameters:
                return {name: _identity}
        return {}

    def _token_counter(self, model):
        if self._counter is None:
            tokenizer = getattr(model, "tokenizer", None)
            if tokenizer is not None and getattr(tokenizer, "is_fast", False):
                self._counter = HuggingFaceTokenCounter(self.model_name, tokenizer=tokenizer)
            else:
                self._counter = LexicalTokenCounter()  # approximation for adapters without a fast tokenizer
        return self._counter

    def _pairs(self, model, query: str, results: list[SearchResult]) -> tuple[list[list[str]], list[bool]]:
        """Fit query + title + section + chunk into the pair budget; the passage is cut, the query kept."""
        counter = self._token_counter(model)
        budget = self.max_pair_tokens - PAIR_SPECIAL_TOKENS
        minimum_passage = min(64, budget // 2)
        query_offsets = counter.offsets(query)
        query_text = query
        if len(query_offsets) > budget - minimum_passage:
            query_text = query[: query_offsets[budget - minimum_passage - 1][1]]
        passage_budget = budget - min(len(query_offsets), budget - minimum_passage)
        pairs, truncated = [], []
        for result in results:
            passage = _context_text(result)
            offsets = counter.offsets(passage)
            cut = len(offsets) > passage_budget
            if cut:
                passage = passage[: offsets[passage_budget - 1][1]]
            pairs.append([query_text, passage])
            truncated.append(cut or query_text != query)
        return pairs, truncated

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerUnavailable(
                "Cross-encoder reranking requires sentence-transformers. "
                "Install it with: pip install -r requirements-rag.txt"
            ) from exc
        try:
            self._model = CrossEncoder(self.model_name, device=self.device)
        except Exception as exc:  # a missing or broken model makes the reranker unavailable
            raise RerankerUnavailable(f"The cross-encoder reranker model could not be loaded: {exc}") from exc
        return self._model
