"""A generated answer before the application renders it: a short answer plus claims with citation IDs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CitedClaim:
    text: str
    citation_ids: list[str]
    # Stable ID for verification reports (`short-answer`, `claim-1`, ...); None until assigned.
    claim_id: str | None = None
    # Set on the short answer: what it answers. "75%" or "Có" cannot be judged without it.
    question: str | None = None


@dataclass(frozen=True)
class AnswerDraft:
    short_answer: str
    explanation: str  # accepted from the model for validation, never shown: nothing verifies it
    claims: list[CitedClaim]


@dataclass(frozen=True)
class GenerationResult:
    """`draft` is None when the output could not be parsed; `raw_text` is kept only for validation, never shown."""

    draft: AnswerDraft | None
    finish_reason: str  # stop | length | error
    usage: dict = field(default_factory=dict)
    raw_text: str | None = None
