from __future__ import annotations

from dataclasses import replace

from app.ingestion.tokenization import LexicalTokenCounter, TokenCounter
from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import RagOutput, generate_grounded
from app.retrieval.context_budget import anchor_span, window_around
from app.retrieval.relevance import RelevancePolicy
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import Chunk, SearchResult


class ParentChildRAG:
    def __init__(
        self,
        child_retriever,
        parent_store,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        max_context_tokens: int = 1024,
        token_counter: TokenCounter | None = None,
        relevance: RelevancePolicy | None = None,
        context: GenerationContext | None = None,
    ) -> None:
        self.context = context or GenerationContext.unbounded()
        self.relevance = relevance or RelevancePolicy.default()
        self.child_retriever = child_retriever
        self.parent_store = parent_store
        self.llm = llm
        self.guardrails = guardrails
        self.max_context_tokens = max_context_tokens
        self.token_counter = token_counter or LexicalTokenCounter()

    def retrieve(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """Relevance on the children first; only accepted children are expanded, each parent to a window of at
        most `max_context_tokens` around its child (the whole request is bounded later by the context builder)."""
        children = self.child_retriever.retrieve(question, top_k=top_k * 4)
        accepted = self.relevance.filter(question, children)
        parents = self.parent_store.expand_parent_results(accepted, top_k=top_k)
        return [self._window(parent) for parent in parents]

    def _window(self, parent: SearchResult) -> SearchResult:
        text = parent.chunk.text
        child = parent.chunk.metadata.extra.get("matched_child_text") or ""
        window, cut = window_around(text, *anchor_span(text, child), self.max_context_tokens, self.token_counter)
        if not cut:
            return parent
        extra = {**parent.chunk.metadata.extra, "parent_window": True, "context_truncated": True}
        chunk = Chunk(parent.chunk.chunk_id, window, replace(parent.chunk.metadata, extra=extra))
        return SearchResult(chunk, parent.score, dict(parent.signals))

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(
                answer=safety.message or "",
                results=[],
                safety_warning=safety.safety_warning,
            )

        results = self.retrieve(question, top_k=top_k)  # already filtered on the children
        if not results:
            return RagOutput(
                answer=self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE),
                results=[],
            )
        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
