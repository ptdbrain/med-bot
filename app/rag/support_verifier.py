"""Does each claim follow from the sources it cites?

A verifier sees one claim at a time with only the sources that claim cites (never the whole corpus, and it
never retrieves anything itself). Verdicts are `supported`, `unsupported` or `unknown`; unknown never counts as
supported, and the strict policy rejects it. Numbers, units, negation and named entities that differ between a
claim and its sources are reported as suspicion flags only: string checks do not decide meaning.

- `ExtractiveVerifier` (offline default): supported only when the claim is a quote of a cited source after
  normalization; everything else is `unknown`. It never says `unsupported`, because that needs a semantic judge.
- `LLMSupportVerifier`: asks a judge (e.g. Ollama with a JSON schema) per claim. A judge timeout gives
  `unknown`/`verifier_timeout`; an unreachable judge raises `VerifierUnavailable` (HTTP 503 naming the stage).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from app.llm.base import LLMUnavailable
from app.rag.answer_validation import neutralize_citations, strip_citations
from app.retrieval.query_normalizer import fold
from app.schemas.answer import CitedClaim

Verdict = Literal["supported", "unsupported", "unknown"]
VERDICTS = ("supported", "unsupported", "unknown")
INFRASTRUCTURE_REASONS = frozenset({"verifier_timeout"})
NUMBER = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?:\s*(%|mg/dl|mmol/l|mmhg|ml|mv|m/s|lit|l|mg|kg|g|giay|s|met|m)(?![a-z0-9/]))?"
)
UNIT_ALIASES = {"lit": "l", "giay": "s", "met": "m"}
NEGATION = re.compile(r"\b(?:khong|chang|chua\s+(?:he|tung)|not|never|cannot|no\s+longer|without|n't)\b")
ENTITY = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9+\-]*|[A-Za-z]{1,3}\d+[A-Za-z0-9]*|Ig[A-Z])")


@dataclass(frozen=True)
class ClaimSupport:
    claim_id: str
    verdict: Verdict
    evidence_ids: list[str]
    reason_code: str
    flags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "verdict": self.verdict,
            "evidence_ids": list(self.evidence_ids),
            "reason_code": self.reason_code,
            "flags": list(self.flags),
        }


class VerifierUnavailable(RuntimeError):
    """The support verifier could not run (stage `support_verification`); not a statement about the corpus."""


class SupportVerifier(Protocol):
    name: str

    def verify(self, claims: list[CitedClaim], context) -> list[ClaimSupport]: ...


def supported_answer(results: list[ClaimSupport], *, strict: bool) -> bool:
    """Strict: every claim supported. Lenient: no claim unsupported. Both need at least one supported claim."""
    if not any(result.verdict == "supported" for result in results):
        return False
    if strict:
        return all(result.verdict == "supported" for result in results)
    return not any(result.verdict == "unsupported" for result in results)


def _numbers(text: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for number, unit in NUMBER.findall(fold(text)):
        found.setdefault(number.replace(",", "."), set()).add(UNIT_ALIASES.get(unit, unit))
    return found


def suspicion_flags(claim: str, evidence: str) -> list[str]:
    """Differences worth a look; never a verdict."""
    flags = []
    claim_numbers, evidence_numbers = _numbers(claim), _numbers(evidence)
    if set(claim_numbers) - set(evidence_numbers):
        flags.append("number_mismatch")
    for number, units in claim_numbers.items():
        stated = units - {""}
        if number in evidence_numbers and stated and not stated & evidence_numbers[number]:
            flags.append("unit_mismatch")
            break
    if bool(NEGATION.search(fold(claim))) != bool(NEGATION.search(fold(evidence))):
        flags.append("negation_mismatch")
    evidence_entities = {entity.casefold() for entity in ENTITY.findall(evidence)}
    if {entity.casefold() for entity in ENTITY.findall(claim)} - evidence_entities:
        flags.append("entity_mismatch")
    return flags


def _normalized(text: str) -> str:
    text = fold(neutralize_citations(strip_citations(text)))
    return " ".join(text.split()).strip(" .;:,")


def cited_evidence(claim: CitedClaim, context) -> list[tuple[str, str]]:
    """(source ID, source text) for the claim's valid citations, with document labels neutralized."""
    items = {str(index): item for index, item in enumerate(context.items, start=1)}
    return [
        (source_id, neutralize_citations(items[source_id].chunk.text))
        for source_id in dict.fromkeys(claim.citation_ids)
        if source_id in items
    ]


class ExtractiveVerifier:
    name = "extractive"
    min_words = 3

    def verify(self, claims: list[CitedClaim], context) -> list[ClaimSupport]:
        results = []
        all_sources = {str(i): _normalized(item.chunk.text) for i, item in enumerate(context.items, start=1)}
        for index, claim in enumerate(claims, start=1):
            claim_id = claim.claim_id or f"claim-{index}"
            evidence = cited_evidence(claim, context)
            if not evidence:
                results.append(ClaimSupport(claim_id, "unsupported", [], "no_valid_citation"))
                continue
            text = _normalized(claim.text)
            flags = tuple(suspicion_flags(claim.text, " ".join(source for _, source in evidence)))
            quoted_in = [source_id for source_id, source in evidence if text and text in _normalized(source)]
            if len(text.split()) < self.min_words:
                results.append(ClaimSupport(claim_id, "unknown", [], "too_short", flags))
            elif quoted_in:
                results.append(ClaimSupport(claim_id, "supported", quoted_in, "verbatim_in_cited_source"))
            elif any(text in source for source in all_sources.values()):
                results.append(ClaimSupport(claim_id, "unknown", [], "not_in_cited_source", flags))
            else:
                results.append(ClaimSupport(claim_id, "unknown", [], "not_verbatim", flags))
        return results


def judged_text(claim: CitedClaim) -> str:
    """What the judge is shown. The question is one line without bracketed numbers: it cannot pose as a source."""
    text = strip_citations(claim.text)
    if not claim.question:
        return text
    question = " ".join(neutralize_citations(claim.question).split())
    return f"Câu hỏi: {question} Trả lời: {text}"


class SupportJudge(Protocol):
    def judge_support(self, claim: str, evidence: list[tuple[str, str]], *, timeout: float) -> dict: ...


class LLMSupportVerifier:
    def __init__(self, judge: SupportJudge, *, name: str, timeout_seconds: float = 60, max_claims: int = 8) -> None:
        self.judge = judge
        self.name = name
        self.timeout_seconds = timeout_seconds
        self.max_claims = max_claims

    def verify(self, claims: list[CitedClaim], context) -> list[ClaimSupport]:
        results = []
        for index, claim in enumerate(claims, start=1):
            claim_id = claim.claim_id or f"claim-{index}"
            evidence = cited_evidence(claim, context)
            if not evidence:
                results.append(ClaimSupport(claim_id, "unsupported", [], "no_valid_citation"))
                continue
            flags = tuple(suspicion_flags(claim.text, " ".join(source for _, source in evidence)))
            if index > self.max_claims:
                results.append(ClaimSupport(claim_id, "unknown", [], "verifier_budget_exceeded", flags))
                continue
            try:
                judged = self.judge.judge_support(judged_text(claim), evidence, timeout=self.timeout_seconds)
            except TimeoutError:
                results.append(ClaimSupport(claim_id, "unknown", [], "verifier_timeout", flags))
                continue
            except (LLMUnavailable, ConnectionError) as exc:
                raise VerifierUnavailable(f"support_verification: {exc}") from exc
            except ValueError:
                results.append(ClaimSupport(claim_id, "unknown", [], "verifier_malformed", flags))
                continue
            verdict = judged.get("verdict") if isinstance(judged, dict) else None
            if verdict not in VERDICTS:
                results.append(ClaimSupport(claim_id, "unknown", [], "verifier_malformed", flags))
                continue
            cited = {source_id for source_id, _ in evidence}
            evidence_ids = [str(item) for item in judged.get("evidence_ids") or [] if str(item) in cited]
            results.append(ClaimSupport(claim_id, verdict, evidence_ids, f"judge_{verdict}", flags))
        return results


def create_support_verifier(settings, llm) -> SupportVerifier | None:
    choice = settings.support_verifier
    if choice == "none":
        return None
    judge = getattr(llm, "judge_support", None)
    if choice == "llm" or (choice == "auto" and callable(judge) and settings.llm_provider != "mock"):
        if not callable(judge):
            raise ValueError("SUPPORT_VERIFIER=llm needs an LLM provider with a support judge (ollama).")
        return LLMSupportVerifier(
            llm,
            name=f"llm:{getattr(llm, 'model', settings.llm_provider)}",
            timeout_seconds=settings.support_verifier_timeout_seconds,
            max_claims=settings.support_max_claims,
        )
    return ExtractiveVerifier()
