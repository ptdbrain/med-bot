from __future__ import annotations

import math

from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.observability import tracing
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import RagOutput, generate_grounded
from app.rag.rag_fusion import reciprocal_rank_fusion
from app.retrieval.bm25_store import BM25Store
from app.retrieval.query_normalizer import NormalizedQuery, normalize_query
from app.retrieval.relevance import RelevancePolicy
from app.retrieval.vector_store import VectorStore
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import SearchResult


def validate_branch_weights(dense_weight: float, sparse_weight: float) -> None:
    weights = (dense_weight, sparse_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Hybrid weights must be finite and non-negative.")
    if not any(weight > 0 for weight in weights):
        raise ValueError("At least one hybrid weight (dense or sparse) must be positive.")


class HybridRAG:
    """Dense + BM25 candidates fused with weighted RRF.

    Each branch is searched once per question with its own candidate count (`dense_k`, `sparse_k`; 40 by default,
    spec 6.2), independent from the final `top_k` and from the reranker's candidate count, so wrapping modes never
    multiply the candidate pools. The dense branch receives the question as written (precomposed Unicode); BM25
    folds diacritics and keeps entity tokens (`query_normalizer`).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        dense_k: int = 40,
        sparse_k: int = 40,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        relevance: RelevancePolicy | None = None,
        context: GenerationContext | None = None,
    ) -> None:
        self.context = context or GenerationContext.unbounded()
        self.relevance = relevance or RelevancePolicy.default()
        validate_branch_weights(dense_weight, sparse_weight)
        if dense_k <= 0 or sparse_k <= 0:
            raise ValueError("Hybrid candidate counts must be positive.")
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.llm = llm
        self.guardrails = guardrails
        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def candidate_budget(self, top_k: int = 0) -> dict[str, int]:
        """Per-branch candidate counts for a request; a larger `top_k` widens the pools, nothing multiplies them."""
        return {"dense_k": max(self.dense_k, top_k), "sparse_k": max(self.sparse_k, top_k)}

    def retrieve_candidates(
        self,
        question: str | NormalizedQuery,
        dense_k: int | None = None,
        sparse_k: int | None = None,
    ) -> list[SearchResult]:
        query = question if isinstance(question, NormalizedQuery) else normalize_query(question)
        if not query.dense_text:
            return []
        dense_k = dense_k or self.dense_k
        sparse_k = sparse_k or self.sparse_k
        # A branch with weight 0 contributes nothing, so it is not searched at all.
        dense: list[SearchResult] = []
        sparse: list[SearchResult] = []
        if self.dense_weight:
            with tracing.span("retrieve.dense", k=dense_k):
                dense = self.vector_store.search(query.dense_text, top_k=dense_k, min_score=0.0)
        if self.sparse_weight:
            with tracing.span("retrieve.sparse", k=sparse_k):
                sparse = self.bm25_store.search(query.dense_text, top_k=sparse_k)
        with tracing.span("retrieve.fuse", dense=len(dense), sparse=len(sparse)):
            return reciprocal_rank_fusion(
                [dense, sparse],
                k=self.rrf_k,
                weights=[self.dense_weight, self.sparse_weight],
                source_names=["dense", "sparse"],
            )

    def retrieve(self, question: str, top_k: int = 5) -> list[SearchResult]:
        return self.retrieve_candidates(question, **self.candidate_budget(top_k))[:top_k]

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(answer=safety.message or "", results=[], safety_warning=safety.safety_warning)

        results = self.relevance.filter(
            question,
            self.retrieve(question, top_k=top_k),
        )
        if not results:
            answer = self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE)
            return RagOutput(answer=answer, results=[])

        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
