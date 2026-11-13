from __future__ import annotations

from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import RagOutput, generate_grounded
from app.retrieval.relevance import RelevancePolicy
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import SearchResult


class CorrectiveRAG:
    def __init__(
        self,
        retriever,
        query_transformer,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        relevance: RelevancePolicy | None = None,
        context: GenerationContext | None = None,
    ) -> None:
        self.context = context or GenerationContext.unbounded()
        self.relevance = relevance or RelevancePolicy.default()
        self.retriever = retriever
        self.query_transformer = query_transformer
        self.llm = llm
        self.guardrails = guardrails
        # Explicit retrieval budget: the first search and at most one rewritten retry.
        self.max_retrievals = 2

    def retrieve(self, question: str, top_k: int = 5) -> list[SearchResult]:
        initial = self.retriever.retrieve(question, top_k=top_k)
        relevant = self.relevance.filter(question, initial)
        if relevant:
            return relevant

        rewritten = self.query_transformer.rewrite(question).strip()
        if not rewritten or rewritten == question.strip():
            return []
        retry = self.retriever.retrieve(rewritten, top_k=top_k)
        return self.relevance.filter(question, retry)

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(
                answer=safety.message or "",
                results=[],
                safety_warning=safety.safety_warning,
            )

        results = self.retrieve(question, top_k=top_k)
        if not results:
            return RagOutput(
                answer=self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE),
                results=[],
            )
        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
