from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import RagOutput, generate_grounded
from app.rag.rag_fusion import reciprocal_rank_fusion
from app.retrieval.relevance import RelevancePolicy
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import SearchResult


class MultiQueryRAG:
    def __init__(
        self,
        retriever,
        query_transformer,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        candidate_multiplier: int = 4,
        relevance: RelevancePolicy | None = None,
        context: GenerationContext | None = None,
    ) -> None:
        self.context = context or GenerationContext.unbounded()
        self.relevance = relevance or RelevancePolicy.default()
        self.retriever = retriever
        self.query_transformer = query_transformer
        self.llm = llm
        self.guardrails = guardrails
        self.candidate_multiplier = candidate_multiplier

    def _queries(self, question: str) -> list[str]:
        return list(dict.fromkeys(query for query in self.query_transformer.expand(question) if query.strip()))

    def _result_lists(self, queries: list[str], top_k: int) -> list[list[SearchResult]]:
        # One candidate search per query variant; variants exist only in this (comparison) mode.
        retrieve_candidates = getattr(self.retriever, "retrieve_candidates", None)
        if callable(retrieve_candidates):
            return [retrieve_candidates(query) for query in queries]
        candidate_k = max(top_k, top_k * self.candidate_multiplier)
        return [self.retriever.retrieve(query, top_k=candidate_k) for query in queries]

    def retrieve(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """Fused candidates of all variants (no relevance filter; used for diagnostics)."""
        queries = self._queries(question)
        if not queries:
            return []
        return reciprocal_rank_fusion(self._result_lists(queries, top_k))[:top_k]

    def retrieve_relevant(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """Accepted evidence where every sub-question (side of a comparison) gets its best result first."""
        queries = self._queries(question)
        if not queries or top_k <= 0:
            return []
        lists = [
            [
                result
                for result in results
                if self.relevance.evaluate(question, result).accepted
                or (query != question and self.relevance.evaluate(query, result).accepted)
            ]
            for query, results in zip(queries, self._result_lists(queries, top_k), strict=True)
        ]
        fused = reciprocal_rank_fusion(lists)
        by_id = {result.chunk.chunk_id: result for result in fused}
        selected: list[SearchResult] = []
        for results, query in zip(lists, queries, strict=True):
            if query == question:
                continue
            best = next(
                (result for result in results if result.chunk.chunk_id not in {s.chunk.chunk_id for s in selected}),
                None,
            )
            if best is not None and len(selected) < top_k:
                selected.append(by_id[best.chunk.chunk_id])
        chosen = {result.chunk.chunk_id for result in selected}
        selected += [result for result in fused if result.chunk.chunk_id not in chosen][: top_k - len(selected)]
        return selected

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(
                answer=safety.message or "",
                results=[],
                safety_warning=safety.safety_warning,
            )

        results = self.retrieve_relevant(question, top_k=top_k)
        if not results:
            return RagOutput(
                answer=self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE),
                results=[],
            )
        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
