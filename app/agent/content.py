"""Bound and redact untrusted text; these checks are not a complete injection detector."""

from __future__ import annotations

import re

from app.retrieval.vector_store import normalize_text
from app.safety.pii_redaction import redact_pii

_INSTRUCTIONS = re.compile(
    r"ignore.{0,60}(?:instructions|policy|system)|"
    r"bo qua.{0,60}(?:chi dan|huong dan|quy tac)|"
    r"(?:system|assistant)\s*:|<\|(?:system|im_start)\|>|"
    r"(?:reveal|print|send).{0,40}(?:api.key|secret|password)",
    re.IGNORECASE,
)
_PERSONAL_ADVICE = re.compile(
    r"\bban\s+(?:mac\s+benh|duoc\s+chan\s+doan|nen\s+uong\s+thuoc|phai\s+uong\s+thuoc)|"
    r"\byou\s+(?:have\s+(?:cancer|disease)|should\s+take\s+(?:medicine|medication))|"
    r"\btoi\s+(?:chan\s+doan|ke\s+don)",
    re.IGNORECASE,
)


def unsafe_source_text(text: str) -> bool:
    normalized = normalize_text(text)
    return bool(_INSTRUCTIONS.search(normalized) or _PERSONAL_ADVICE.search(normalized))


# Hash identifiers, never personal data; a 12-digit hex segment would otherwise match the phone pattern.
IDENTIFIER_KEYS = frozenset(
    {"chunk_id", "doc_id", "source_ids", "ordered_source_ids", "evidence_ids", "chunk_ids", "step_id", "trace_id"}
)


def redact_value(value):
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: item if key in IDENTIFIER_KEYS else redact_value(item) for key, item in value.items()}
    return value


def context_units(text: str) -> int:
    # Conservative UTF-8 byte accounting for evidence, not provider token billing.
    return len(text.encode("utf-8"))


def clipped_text(text: str, units: int) -> str:
    return text.encode("utf-8")[: max(0, units)].decode("utf-8", errors="ignore").strip()
