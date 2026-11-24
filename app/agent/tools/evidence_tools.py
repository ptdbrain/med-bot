from __future__ import annotations

import re
import uuid

from app.agent.schemas import ToolResult
from app.agent.tools.base import AgentTool
from app.observability import tracing
from app.rag.answer_service import AnswerService
from app.rag.answer_validation import strip_citations
from app.rag.context_builder import GenerationContext
from app.rag.naive_rag import sanitize_results
from app.rag.support_verifier import ExtractiveVerifier
from app.retrieval.relevance import meaningful_query_terms
from app.safety.medical_guardrails import MedicalGuardrails

_BRACKETS = re.compile(r"\[(?!REDACTED_)([^\]]*)\]")


class CompareSourcesTool(AgentTool):
    name = "compare_sources"

    def run(self, arguments, context):
        ids = list(dict.fromkeys(arguments["source_ids"]))
        if set(ids) - set(context.evidence):
            return ToolResult(step_id=context.step_id, tool_name=self.name, ok=False, error_code="unknown_evidence")
        question = arguments.get("question", "")
        question = __import__("re").sub(r"^(?:so sánh|so sanh|compare)\s+", "", question, flags=__import__("re").I)
        question = __import__("re").sub(
            r"\s+(?:và|va|với|voi|and|versus|vs\.?)\s+", " ", question, flags=__import__("re").I
        )
        query_terms = meaningful_query_terms(question)
        evidence_terms = (
            set().union(*(meaningful_query_terms(context.evidence[key].text) for key in ids)) if ids else set()
        )
        if query_terms and not query_terms.issubset(evidence_terms):
            return ToolResult(
                step_id=context.step_id, tool_name=self.name, ok=False, error_code="insufficient_comparison_evidence"
            )
        terms = {key: meaningful_query_terms(context.evidence[key].text) for key in ids}
        common = sorted(set.intersection(*terms.values()))[:20] if terms else []
        rows = [
            {
                "chunk_id": key,
                "title": context.evidence[key].metadata.title,
                "excerpt": context.evidence[key].text[:600],
            }
            for key in ids
        ]
        return ToolResult(
            step_id=context.step_id,
            tool_name=self.name,
            ok=True,
            source_ids=ids,
            observation={
                "sources": rows,
                "shared_terms": common,
                "method": "source excerpts and lexical overlap, not clinical comparison",
            },
        )


def _plain(text: str) -> str:
    """One line without brackets: model text cannot pose as a source ID ("[HCO3-]" becomes "(HCO3-)")."""
    return " ".join(_BRACKETS.sub(r"(\1)", strip_citations(text)).split())


class SummarizeEvidenceTool(AgentTool):
    """Answer from the selected evidence through the gate /chat uses: structured draft, citation checks, one repair,
    and a support verdict per claim. Always strict; without a configured verifier only quotes are accepted."""

    name = "summarize_evidence"
    timeout_seconds = 90.0

    def __init__(self, llm, generation: GenerationContext | None = None, *, timeout_seconds: float | None = None):
        self.llm = llm
        self.generation = generation or GenerationContext.unbounded()
        self.guardrails = MedicalGuardrails()
        if timeout_seconds is not None:
            self.timeout_seconds = timeout_seconds

    def run(self, arguments, context):
        ids = list(dict.fromkeys(arguments["evidence_ids"]))
        if set(ids) - set(context.evidence):
            return ToolResult(step_id=context.step_id, tool_name=self.name, ok=False, error_code="unknown_evidence")
        verifier = self.generation.verifier or ExtractiveVerifier()
        observation = {
            "short_answer": "",
            "claims": [],
            "verifier": verifier.name,
            "validation": "no_evidence",
            "validation_errors": [],
        }
        results = [context.evidence[key].to_search_result() for key in ids]
        if self.generation.sanitize_sources:
            results = sanitize_results(results)
        question = arguments["question"]
        packed = self.generation.pack(self.llm, question, results)
        if packed.items:
            service = AnswerService(
                self.llm, self.guardrails, verifier=verifier, policy="strict", is_abandoned=context.is_abandoned
            )
            outcome = service.attempt(question, packed, tracing.current_trace_id() or uuid.uuid4().hex)
            observation["validation"] = "failed" if outcome.errors else "valid"
            # The part after ":" can hold text the model wrote (an invented citation), so only the code is kept.
            observation["validation_errors"] = list(dict.fromkeys(error.split(":")[0] for error in outcome.errors))
            if outcome.draft is not None:
                limit = min(context.max_result_chars // 2, arguments["max_tokens"] * 4)
                observation["short_answer"] = _plain(outcome.draft.short_answer)[:limit]
                observation["claims"] = self._claims(outcome.draft.claims, packed, limit)
        return ToolResult(
            step_id=context.step_id, tool_name=self.name, ok=True, source_ids=ids, observation=observation
        )

    @staticmethod
    def _claims(claims, packed, limit: int) -> list[dict]:
        """Whole claims only, up to the output limit: a shortened claim is not the claim that was checked."""
        kept, used = [], 0
        for claim in claims:
            text = _plain(claim.text)
            sources = [
                packed.source_map[cited]["chunk_id"]
                for cited in dict.fromkeys(claim.citation_ids)
                if cited in packed.source_map
            ]
            used += len(text)
            if used > limit:
                break
            if text and sources:
                kept.append({"text": text, "source_ids": sources})
        return kept
