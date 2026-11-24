from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.observability import tracing
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import RagOutput, generate_grounded
from app.retrieval.relevance import RelevancePolicy
from app.retrieval.reranker import Reranker, select_diverse
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import SearchResult
from app.schemas.relevance import RelevanceDecision


class RerankRAG:
    def __init__(
        self,
        retriever,
        reranker: Reranker,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        candidate_k: int = 20,
        relevance: RelevancePolicy | None = None,
        diversity_lambda: float = 0.75,
        context: GenerationContext | None = None,
        candidate_policy: str = "fused",
    ) -> None:
        if candidate_policy not in {"fused", "per_branch"}:
            raise ValueError("candidate_policy must be fused or per_branch")
        self.candidate_policy = candidate_policy
        self.context = context or GenerationContext.unbounded()
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.guardrails = guardrails
        self.candidate_k = candidate_k
        self.relevance = relevance or RelevancePolicy.default()
        self.diversity_lambda = diversity_lambda

    def rerank_budget(self, top_k: int = 5) -> int:
        return max(self.candidate_k, top_k)

    def candidates(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """What the reranker scores. `fused`: the first `rerank_budget` fused results. `per_branch`: the best
        `budget // 2` of each retrieval branch (by `dense_rank` / `sparse_rank`), in fused order — RRF adds both
        branches' votes, so a hit found by one branch only (a cross-language match) can fall below same-language
        lexical matches; this keeps each branch's top hits in front of the reranker."""
        limit = self.rerank_budget(top_k)
        retrieve_candidates = getattr(self.retriever, "retrieve_candidates", None)
        if not callable(retrieve_candidates):
            return self.retriever.retrieve(question, top_k=limit)
        fused = retrieve_candidates(question)
        if self.candidate_policy == "fused":
            return fused[:limit]
        per_branch = max(1, limit // 2)

        def best_rank(result: SearchResult) -> float:
            ranks = [result.signals.get(name) for name in ("dense_rank", "sparse_rank")]
            return min((rank for rank in ranks if rank is not None), default=float("inf"))

        return [result for result in fused if best_rank(result) <= per_branch][:limit]

    def retrieve(self, question: str, top_k: int = 5) -> list[SearchResult]:
        return self.retrieve_with_decisions(question, top_k)[0]

    def retrieve_with_decisions(
        self, question: str, top_k: int = 5
    ) -> tuple[list[SearchResult], list[RelevanceDecision]]:
        """Rerank the first `candidate_k` fused candidates, drop irrelevant ones, then pick diverse results.

        Relevance runs before diversity so an irrelevant candidate never takes a slot; every candidate's decision
        is returned for diagnostics. Each retrieval branch is searched once.
        """
        if top_k <= 0:
            return [], []
        candidates = self.candidates(question, top_k)
        if not candidates:
            return [], []
        score = getattr(self.reranker, "score", None)
        if not callable(score):  # rerankers without a separate scoring step
            with tracing.span("rerank", candidates=len(candidates)):
                reranked = self.reranker.rerank(question, candidates, top_k=top_k)
            return reranked, self.relevance.decisions(question, reranked)
        with tracing.span("rerank", candidates=len(candidates)):
            scored = score(question, candidates)
        decisions = self.relevance.decisions(question, scored)
        accepted = [result for result, decision in zip(scored, decisions, strict=True) if decision.accepted]
        return select_diverse(accepted, top_k=top_k, diversity_lambda=self.diversity_lambda), decisions

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(
                answer=safety.message or "",
                results=[],
                safety_warning=safety.safety_warning,
            )

        results = self.relevance.filter(question, self.retrieve(question, top_k=top_k))
        if not results:
            return RagOutput(
                answer=self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE),
                results=[],
            )
        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
