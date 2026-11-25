"""One answer path for every RAG mode: structured generation → validation → at most one repair → rendering.

The application renders the four sections, the source list (from the packed source map; the model never writes
file paths or pages) and the exact medical disclaimer. Providers with only the legacy `generate()` are parsed
into the same draft and pass the same gate. When the repaired answer still fails, the user gets the controlled
insufficient-context response with no sources; the failure is logged under a trace ID without document text.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from app.llm.base import LLMUnavailable
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.observability import tracing
from app.rag.answer_validation import (
    citation_ids,
    neutralize_citations,
    parse_text_answer,
    strip_citations,
    validate_generation,
)
from app.rag.context_builder import PackedContext
from app.rag.support_verifier import INFRASTRUCTURE_REASONS, ClaimSupport, SupportVerifier, VerifierUnavailable
from app.safety.medical_guardrails import MedicalGuardrails
from app.safety.policy import MEDICAL_DISCLAIMER
from app.schemas.answer import AnswerDraft, CitedClaim, GenerationResult
from app.schemas.document import SearchResult

logger = logging.getLogger(__name__)

SECTION_HEADINGS = ("1. Câu trả lời ngắn gọn:", "2. Giải thích chi tiết:", "3. Nguồn đã dùng:", "4. Cảnh báo y tế:")


def structured_generation(
    llm, question: str, contexts: list[SearchResult], errors: list[str] | None
) -> GenerationResult:
    """Ask a provider for a draft (providers with only `generate()` are parsed by the base adapter).

    An unreachable or unconfigured generator raises `LLMUnavailable` (HTTP 503); any other `RuntimeError` (for
    example an empty answer) is a content failure the answer gate handles like malformed output.
    """
    try:
        generate_structured = getattr(llm, "generate_structured", None)
        if callable(generate_structured):
            return generate_structured(question, contexts, errors=errors)
        return parse_text_answer(llm.generate(question, contexts))
    except LLMUnavailable:
        raise
    except NotImplementedError as exc:
        raise LLMUnavailable(f"The configured generator is not available: {exc}") from exc
    except RuntimeError as exc:
        return GenerationResult(None, "error", {"error": type(exc).__name__}, None)


def _location(entry: dict) -> str:
    location = entry.get("section_title") or entry.get("title") or ""
    page, label = entry.get("page_number"), entry.get("page_label")
    if page is not None:
        location += f", trang {page}" + (f" (số in {label})" if label and str(label) != str(page) else "")
    return location


def render_answer(draft: AnswerDraft, packed: PackedContext) -> tuple[str, list[str]]:
    """The answer text and the cited source IDs (packed numbering), in order.

    `draft.explanation` is not shown: it carries no citation and no support verdict covers it.
    """
    cited: list[str] = []
    claim_lines = []
    for claim in draft.claims:
        ids = [source_id for source_id in dict.fromkeys(claim.citation_ids) if source_id in packed.source_map]
        if not ids:
            continue
        cited += ids
        markers = "".join(f"[{source_id}]" for source_id in ids)
        claim_lines.append(f"- {strip_citations(claim.text)} {markers}")
    for marker in re.findall(r"\[(\d+)\]", draft.short_answer):
        if marker in packed.source_map:
            cited.append(marker)
    cited = sorted(dict.fromkeys(cited), key=int)
    source_lines = []
    for source_id in cited:
        entry = packed.source_map[source_id]
        source_lines.append(f"[{source_id}] {entry.get('title')} - {_location(entry)} ({entry.get('source_path')})")
    text = "\n\n".join(
        [
            f"{SECTION_HEADINGS[0]}\n{draft.short_answer.strip()}",
            f"{SECTION_HEADINGS[1]}\n" + "\n".join(claim_lines),
            f"{SECTION_HEADINGS[2]}\n" + "\n".join(source_lines),
            f"{SECTION_HEADINGS[3]}\n{MEDICAL_DISCLAIMER}",
        ]
    )
    return text, cited


def verifiable_claims(draft: AnswerDraft, question: str | None = None) -> list[CitedClaim]:
    """The short answer is a factual claim too: it is checked against its own citations, or those of the claims, and
    as the answer to the question. The other claims must stand on their own."""
    union = list(dict.fromkeys(cited for claim in draft.claims for cited in claim.citation_ids))
    short_ids = list(dict.fromkeys(citation_ids(draft.short_answer))) or union
    claims = [CitedClaim(draft.short_answer, short_ids, "short-answer", question)] if draft.short_answer.strip() else []
    return claims + [
        CitedClaim(c.text, list(c.citation_ids), f"claim-{i}") for i, c in enumerate(draft.claims, start=1)
    ]


def support_errors(support: list[ClaimSupport], *, strict: bool) -> list[str]:
    errors = []
    for result in support:
        failing = result.verdict == "unsupported" or (strict and result.verdict == "unknown")
        if failing:
            kind = "unsupported" if result.verdict == "unsupported" else "unverified"
            target = "short_answer" if result.claim_id == "short-answer" else f"claim:{result.claim_id}"
            errors.append(f"{kind}_{target}")
    if not any(result.verdict == "supported" for result in support):
        errors.append("no_supported_claim")
    return list(dict.fromkeys(errors))


class AnswerAbandoned(RuntimeError):
    """The caller stopped waiting (its time limit passed), so no further model call is made for it."""


@dataclass(frozen=True)
class AnswerAttempt:
    """What came out of the gate. `errors` empty: `draft` may be shown; otherwise it must not be."""

    draft: AnswerDraft | None
    errors: list[str]
    support: list[ClaimSupport]
    dropped: list[str]
    generations: int
    usage: dict


class AnswerService:
    """Generation → format/citation validation → claim support, with at most ONE more generation for all of them.

    When the short answer and at least one claim pass, the failing claims are dropped instead; that needs no model
    call, so it applies to the second draft too. Otherwise the second draft gets the error codes and the same context.
    Neither adds sources.
    """

    def __init__(
        self,
        llm,
        guardrails: MedicalGuardrails,
        *,
        max_repairs: int = 1,
        verifier: SupportVerifier | None = None,
        policy: str = "strict",
        is_abandoned: Callable[[], bool] | None = None,
    ) -> None:
        self.llm = llm
        self.is_abandoned = is_abandoned
        self.guardrails = guardrails
        self.max_repairs = max_repairs
        self.verifier = verifier
        self.strict = policy == "strict"
        self.policy = policy

    def _check(
        self, result: GenerationResult, packed: PackedContext, question: str
    ) -> tuple[list[str], list[ClaimSupport]]:
        with tracing.span("validate"):
            errors = validate_generation(result, set(packed.source_map))
        if errors or self.verifier is None:
            return errors, []
        self._continue()
        claims = verifiable_claims(result.draft, question)
        with tracing.span("verify", claims=len(claims)):
            support = self.verifier.verify(claims, packed)
        return support_errors(support, strict=self.strict), support

    def _drop_failing(self, result: GenerationResult, support: list[ClaimSupport]):
        """The draft without failing claims, or None when the short answer fails or no claim would remain."""
        failing = {
            s.claim_id for s in support if s.verdict == "unsupported" or (self.strict and s.verdict == "unknown")
        }
        if "short-answer" in failing or not failing:
            return None
        kept = [claim for i, claim in enumerate(result.draft.claims, start=1) if f"claim-{i}" not in failing]
        kept_support = [s for s in support if s.claim_id not in failing]
        if not kept or not any(s.verdict == "supported" for s in kept_support):
            return None
        draft = AnswerDraft(result.draft.short_answer, result.draft.explanation, kept)
        return (
            GenerationResult(draft, result.finish_reason, result.usage, result.raw_text),
            kept_support,
            sorted(failing),
        )

    def _continue(self) -> None:
        if self.is_abandoned is not None and self.is_abandoned():
            raise AnswerAbandoned("answer_abandoned")

    def attempt(self, question: str, packed: PackedContext, trace_id: str) -> AnswerAttempt:
        """Generate, check and repair. Raises `LLMUnavailable`/`VerifierUnavailable` when a model cannot be used."""
        repairs_left = self.max_repairs
        errors: list[str] | None = None
        support: list[ClaimSupport] = []
        dropped: list[str] = []
        generations = 0
        result: GenerationResult | None = None
        while True:
            self._continue()
            generations += 1
            with tracing.span("generate", attempt=generations, sources=len(packed.items)):
                result = structured_generation(self.llm, question, packed.items, errors)
            errors, support = self._check(result, packed, question)
            if errors and support:
                repaired = self._drop_failing(result, support)
                if repaired is not None:
                    result, support, dropped = repaired
                    errors = []
            if not errors or not repairs_left:
                break
            repairs_left -= 1
        if errors:
            failing = [s for s in support if s.verdict != "supported"]
            if failing and all(s.reason_code in INFRASTRUCTURE_REASONS for s in failing):
                logger.warning("Support verification timed out trace=%s claims=%d", trace_id, len(failing))
                raise VerifierUnavailable(
                    f"support_verification: verifier '{self.verifier.name}' timed out on {len(failing)} claim(s)"
                )
            # Never show truncated, reasoning-only, uncited or unsupported text as an answer.
            logger.warning("Answer validation failed trace=%s attempts=%d errors=%s", trace_id, generations, errors)
        return AnswerAttempt(
            None if errors else result.draft, errors, support, dropped, generations, dict(result.usage)
        )

    def answer(self, question: str, packed: PackedContext):
        from app.rag.naive_rag import RagOutput

        trace_id = tracing.current_trace_id() or uuid.uuid4().hex
        outcome = self.attempt(question, packed, trace_id)
        support_report = self._support_report(outcome.support)
        if outcome.errors:
            return RagOutput(
                answer=self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE),
                results=[],
                context=packed,
                validation={
                    "status": "failed",
                    "errors": outcome.errors,
                    "attempts": outcome.generations,
                    "trace_id": trace_id,
                    "support": support_report,
                },
                retrieved=list(packed.items),
            )
        with tracing.span("render"):
            text, cited = render_answer(outcome.draft, packed)
        by_id = {str(index): item for index, item in enumerate(packed.items, start=1)}
        repaired = outcome.generations > 1 or bool(outcome.dropped)
        return RagOutput(
            answer=text,
            results=[by_id[source_id] for source_id in cited],
            context=packed,
            validation={
                "status": "repaired" if repaired else "valid",
                "errors": [],
                "attempts": outcome.generations,
                "trace_id": trace_id,
                "uncited_sentences_dropped": int(outcome.usage.get("uncited_sentences_dropped", 0)),
                "dropped_claims": outcome.dropped,
                "support": support_report,
            },
            source_ids=[int(source_id) for source_id in cited],
            retrieved=list(packed.items),
        )

    def _support_report(self, support: list[ClaimSupport]) -> dict:
        if self.verifier is None:
            return {"verifier": None, "policy": self.policy, "status": "not_evaluated", "claims": []}
        return {
            "verifier": self.verifier.name,
            "policy": self.policy,
            "status": "evaluated" if support else "not_reached",
            "claims": [result.to_dict() for result in support],
            "supported": sum(result.verdict == "supported" for result in support),
            "total": len(support),
        }


def source_text(result: SearchResult) -> str:
    """A source as the model sees it: document labels like [12] cannot pose as citations."""
    return neutralize_citations(result.chunk.text)
