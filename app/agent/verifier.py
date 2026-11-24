"""Source provenance for the agent's answer; the meaning of a claim is judged elsewhere.

`summarize_evidence` runs each claim through the claim-support verifier that /chat uses and records who accepted it.
Here the recorded draft is checked again without a model: every citation must be evidence this run retrieved, the text
must respect the output policy, and a claim nobody accepted must be an exact quote of each source it cites.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from app.agent.content import unsafe_source_text
from app.safety.policy import MEDICAL_DISCLAIMER

_CITATION = re.compile(r"\[([^\]]+)\]")
_ID = re.compile(r"[A-Za-z0-9_.:-]+")
_REDACTIONS = {"REDACTED_EMAIL", "REDACTED_PHONE", "REDACTED_PATIENT_ID"}


@dataclass(frozen=True)
class CitedClaim:
    text: str
    source_ids: list[str] = field(default_factory=list)
    # The support verifier that accepted the claim; None = only an exact quote counts.
    verified_by: str | None = None


@dataclass(frozen=True)
class RecordedDraft:
    """The answer step's accepted draft. `rejected`: there was evidence, but no answer passed the checks."""

    short_answer: str = ""
    claims: list[CitedClaim] = field(default_factory=list)
    verifier: str | None = None
    rejected: bool = False


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    allowed_source_ids: set[str] = field(default_factory=set)
    invalid_source_ids: set[str] = field(default_factory=set)
    unsupported_claims: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _get(value: Any, name: str, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def normalized_span(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def evidence_texts(trace) -> dict[str, str]:
    texts = {}
    declared = set(_get(trace, "evidence_ids", []) or [])
    for result in _get(trace, "tool_results", []) or []:
        if not _get(result, "ok", True) or _get(result, "tool_name") not in {None, "retrieve"}:
            continue
        listed = set(_get(result, "source_ids", []) or [])
        observation = _get(result, "observation", {}) or {}
        rows = observation.get("results", [])
        for row in rows:
            key, text = row.get("chunk_id"), row.get("text")
            if key in listed and key in declared and isinstance(text, str) and text.strip():
                texts.setdefault(key, text)
        # Backwards-compatible text observations used by explicit evidence fixtures.
        text = observation.get("text")
        if isinstance(text, str) and text.strip():
            for key in listed & declared:
                texts.setdefault(key, text)
    return texts


def trace_source_ids(trace) -> set[str]:
    return set(evidence_texts(trace))


def verify_claims(
    claims: Iterable[CitedClaim], trace, evidence_spans: Mapping[str, str] | None = None
) -> VerificationResult:
    original = evidence_texts(trace)
    allowed = set(original)
    spans = (
        original
        if evidence_spans is None
        else {
            key: text
            for key, text in evidence_spans.items()
            if key in original and normalized_span(text) in normalized_span(original[key])
        }
    )
    invalid, unsupported, errors = set(), [], []
    claim_list = list(claims)
    if not claim_list:
        errors.append("no_claims")
    for claim in claim_list:
        ids = set(claim.source_ids)
        invalid.update(ids - allowed)
        quote = normalized_span(claim.text)
        if (
            not ids
            or not quote
            or unsafe_source_text(claim.text)
            or any(not spans.get(key) for key in ids)
            or (claim.verified_by is None and any(quote not in normalized_span(spans[key]) for key in ids))
        ):
            unsupported.append(claim.text)
    if invalid:
        errors.append("claim cites unknown source IDs")
    if unsupported:
        errors.append("claim is not supported by its evidence or violates output policy")
    return VerificationResult(not errors, allowed, invalid, unsupported, errors)


def answer_citation_ids(answer: str) -> set[str]:
    found = set()
    for body in _CITATION.findall(answer):
        if body in _REDACTIONS:
            continue
        for key in re.split(r"[,;]\s*", body):
            if _ID.fullmatch(key.strip()):
                found.add(key.strip())
    return found


def verify_answer(
    answer: str, claims: Iterable[CitedClaim], trace, *, required_headings=(), question=None
) -> VerificationResult:
    from app.safety.medical_guardrails import MedicalGuardrails

    result = verify_claims(claims, trace)
    errors = list(result.errors)
    invalid = answer_citation_ids(answer) - result.allowed_source_ids
    if invalid:
        errors.append("answer cites unknown source IDs")
    claim_texts = {normalized_span(claim.text) for claim in claims}
    for line in answer.splitlines():
        marker_ids = answer_citation_ids(line)
        if marker_ids:
            stripped = _CITATION.sub("", line).strip(" -:")
            if not stripped or all(not char.isalpha() for char in stripped):
                continue
            if not any(text and text in normalized_span(line) for text in claim_texts):
                errors.append("answer contains unsupported cited text")
                break
    if MEDICAL_DISCLAIMER not in answer:
        errors.append("medical disclaimer missing")
    if unsafe_source_text(answer):
        errors.append("unsafe output")
    for heading in required_headings:
        if heading not in answer:
            errors.append("required heading missing")
    if question and not MedicalGuardrails().check(question).allowed:
        errors.append("unsafe question")
    return VerificationResult(
        not errors, result.allowed_source_ids, result.invalid_source_ids | invalid, result.unsupported_claims, errors
    )


def draft_from_trace(trace) -> RecordedDraft:
    results = [result for result in trace.tool_results if result.ok and result.tool_name == "summarize_evidence"]
    if not results:
        return RecordedDraft()
    observation = results[-1].observation
    verifier = observation.get("verifier")
    claims = [CitedClaim(claim["text"], list(claim["source_ids"]), verifier) for claim in observation.get("claims", [])]
    rejected = observation.get("validation") != "no_evidence" and not claims
    return RecordedDraft(observation.get("short_answer", ""), claims, verifier, rejected)
