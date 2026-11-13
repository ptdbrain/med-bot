"""Checks a generated answer must pass before it is shown.

Every cited ID must be one of the packed source IDs; an answer must cite at least once; empty, truncated
(`finish_reason=length`), reasoning-only and unparsable output fail; second-person treatment directives fail
(educational statements about drugs pass). Documents cannot forge citation labels: bracketed numbers inside a
source are serialized as "(n)" before the model sees them.
"""

from __future__ import annotations

import re

from app.ingestion.token_chunker import split_sentences
from app.retrieval.query_normalizer import fold
from app.schemas.answer import AnswerDraft, CitedClaim, GenerationResult

CITATION = re.compile(r"\[(\s*\d+(?:\s*,\s*\d+)*\s*)\]")
THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
SECTION = re.compile(r"(?m)^\s*([1-4])\.\s+[^\n:]*:?\s*$")
PERSONAL_ADVICE = re.compile(
    r"\b(?:ban|you)\s+(?:nen|hay|can|phai|should|must|need\s+to)\s+(?:uong|dung|tiem|ngung|bo|tang|giam|take|use|stop|inject)\b"
    r"|\blieu\s+(?:dung\s+)?(?:cho|danh\s+cho)\s+ban\b"
    r"|\b(?:toi\s+khuyen|i\s+recommend\s+that\s+you)\b"
)


def citation_ids(text: str) -> list[str]:
    ids: list[str] = []
    for group in CITATION.findall(text):
        ids += [part.strip() for part in group.split(",") if part.strip()]
    return ids


def validate_citations(text: str, allowed: set[str]) -> list[str]:
    """Cited IDs that are not packed sources, in order of appearance (each once)."""
    return list(dict.fromkeys(cited for cited in citation_ids(text) if cited not in allowed))


def neutralize_citations(text: str) -> str:
    """Bracketed numbers in a document become "(n)" so they cannot pose as citation labels."""
    return CITATION.sub(lambda match: f"({match.group(1)})", text)


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", CITATION.sub("", text)).strip()


def _section(raw: str, number: str) -> str | None:
    matches = list(SECTION.finditer(raw))
    for index, match in enumerate(matches):
        if match.group(1) == number:
            end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
            return raw[match.end() : end].strip()
    return None


def parse_text_answer(raw: str | None, *, finish_reason: str = "stop", usage: dict | None = None) -> GenerationResult:
    """Draft from a text-only provider: section 1 is the short answer; cited sentences of section 2 (or of the
    whole text when there are no sections) become claims; uncited sentences are dropped and counted. The model's
    own source list and warning sections are ignored — the application renders those."""
    usage = dict(usage or {})
    text = THINK_BLOCK.sub("", raw or "").strip()
    if not text:
        return GenerationResult(None, finish_reason, usage, raw)
    short = _section(text, "1")
    body = _section(text, "2")
    if body is None:
        sentences = split_sentences(text)
        short, body = (sentences[0] if sentences else text), " ".join(sentences[1:]) or text
    claims, dropped = [], 0
    for sentence in split_sentences(body or ""):
        ids = citation_ids(sentence)
        if ids:
            claims.append(CitedClaim(strip_citations(sentence), list(dict.fromkeys(ids))))
        else:
            dropped += 1
    usage["uncited_sentences_dropped"] = dropped
    return GenerationResult(AnswerDraft((short or "").strip(), "", claims), finish_reason, usage, raw)


def validate_generation(result: GenerationResult, allowed: set[str]) -> list[str]:
    """Error codes (empty list = valid). Codes may carry detail after a colon, e.g. `invalid_citation:99`."""
    errors: list[str] = []
    if result.finish_reason == "length":
        errors.append("truncated")
    draft = result.draft
    if draft is None:
        raw = (result.raw_text or "").strip()
        if not raw:
            errors.append("empty_content")
        elif not THINK_BLOCK.sub("", raw).strip():
            errors.append("reasoning_only")
        else:
            errors.append("malformed_output")
        return errors
    if not draft.short_answer.strip() and not draft.claims:
        errors.append("empty_content")
    invalid: list[str] = []
    for text in (draft.short_answer, draft.explanation, *(claim.text for claim in draft.claims)):
        invalid += validate_citations(text, allowed)
    invalid += [cited for claim in draft.claims for cited in claim.citation_ids if cited not in allowed]
    if invalid:
        errors.append("invalid_citation:" + ",".join(dict.fromkeys(invalid)))
    if not any(claim.citation_ids for claim in draft.claims):
        errors.append("no_citation")
    content = fold(" ".join((draft.short_answer, draft.explanation, *(claim.text for claim in draft.claims))))
    if PERSONAL_ADVICE.search(content):
        errors.append("personal_treatment_advice")
    return errors
