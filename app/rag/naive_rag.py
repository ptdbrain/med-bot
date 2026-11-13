from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import LLMProvider
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.context_builder import GenerationContext, PackedContext
from app.retrieval.relevance import RelevancePolicy
from app.retrieval.vector_store import VectorStore
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import SearchResult


@dataclass(frozen=True)
class RagOutput:
    answer: str
    results: list[SearchResult]
    safety_warning: str | None = None
    # The packed generator input (budget, numbering, source map); None when nothing was generated.
    context: PackedContext | None = None
    # {status: valid|repaired|failed, errors, attempts, trace_id} from the shared answer service.
    validation: dict | None = None
    # Packed source IDs of `results` (the [n] the answer cites) and the whole packed context.
    source_ids: list[int] | None = None
    retrieved: list[SearchResult] | None = None


def generate_grounded(
    llm: LLMProvider, guardrails: MedicalGuardrails, context: GenerationContext, question: str, results
) -> RagOutput:
    """Pack accepted evidence into the generator budget, then answer through the shared answer service."""
    from app.rag.answer_service import AnswerService

    packed = context.pack(llm, question, results)
    if not packed.items:
        return RagOutput(answer=guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE), results=[], context=packed)
    service = AnswerService(
        llm,
        guardrails,
        verifier=getattr(context, "verifier", None),
        policy=getattr(context, "support_policy", "strict"),
    )
    return service.answer(question, packed)


class NaiveRAG:
    def __init__(
        self,
        vector_store: VectorStore,
        llm: LLMProvider,
        guardrails: MedicalGuardrails,
        min_score: float = 0.08,
        relevance: RelevancePolicy | None = None,
        context: GenerationContext | None = None,
    ) -> None:
        self.context = context or GenerationContext.unbounded()
        self.relevance = relevance or RelevancePolicy.default()
        self.vector_store = vector_store
        self.llm = llm
        self.guardrails = guardrails
        self.min_score = min_score

    def answer(self, question: str, top_k: int = 5) -> RagOutput:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return RagOutput(answer=safety.message or "", results=[], safety_warning=safety.safety_warning)

        results = self.relevance.filter(
            question,
            self.vector_store.search(
                question,
                top_k=top_k,
                min_score=self.min_score,
            ),
        )
        if not results:
            answer = self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE)
            return RagOutput(answer=answer, results=[])

        return generate_grounded(self.llm, self.guardrails, self.context, question, results)
