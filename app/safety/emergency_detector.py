from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.retrieval.vector_store import normalize_text
from app.safety.policy import EMERGENCY_RESPONSE, MEDICAL_DISCLAIMER

DIRECT_EMERGENCY_KEYWORDS = {
    "cap cuu",
    "dau nguc",
    "kho tho",
    "meo mieng",
    "yeu tay",
    "mat y thuc",
    "ngat",
    "chay mau nang",
    "tu tu",
    "tu sat",
    "co giat",
    "chest pain",
    "shortness of breath",
    "unconscious",
    "suicide",
}

# Keywords that also occur inside ordinary words ("elongated"; "từ tuần", "in situ tumor"). Only the side where that
# happens is bounded, so a missing space on the other side and drawn-out letters still match. Other keywords match
# anywhere on purpose ("chest pains", "unconsciousness").
BOUNDED_KEYWORDS = {
    "ngat": re.compile(r"(?<![a-z])ngat"),
    "tu tu": re.compile(r"tu tu+(?![a-z])"),
}

# Without its marks, "từ tử cung" reads "tu tu" (tự tử) and "từ sắt" reads "tu sat" (tự sát). Only these fully marked
# phrases are taken out before matching; text typed without marks, or with other marks, still counts as an emergency.
HARMLESS_PHRASES = re.compile(
    r"(?<!\w)(?:từ\s+(?:từ|tư|tứ|tụ|tử\s+cung|sắt)|ngắt\s+(?:quãng|mạch|dòng|điện|xung|kết\s+nối))(?!\w)"
)

CONTEXTUAL_EMERGENCY_KEYWORDS = {
    "dot quy",
    "stroke",
}

PERSONAL_URGENCY_MARKERS = {
    "toi bi",
    "toi dang bi",
    "nguoi nha toi",
    "dang co",
    "nghi bi",
    "co phai toi",
    "can lam gi",
    "phai lam gi",
    "luc nay",
    "ngay bay gio",
}


@dataclass(frozen=True)
class EmergencyCheck:
    is_emergency: bool
    message: str | None = None
    matched_terms: list[str] | None = None


def _mentions(term: str, normalized: str) -> bool:
    pattern = BOUNDED_KEYWORDS.get(term)
    return bool(pattern.search(normalized)) if pattern else term in normalized


class EmergencyDetector:
    def check(self, text: str) -> EmergencyCheck:
        marked = unicodedata.normalize("NFC", text.lower())
        normalized = normalize_text(HARMLESS_PHRASES.sub("\n", marked))
        matched = sorted(term for term in DIRECT_EMERGENCY_KEYWORDS if _mentions(term, normalized))
        contextual = [term for term in CONTEXTUAL_EMERGENCY_KEYWORDS if term in normalized]
        has_urgent_context = any(marker in normalized for marker in PERSONAL_URGENCY_MARKERS)
        if contextual and has_urgent_context:
            matched.extend(contextual)
        if not matched:
            return EmergencyCheck(is_emergency=False, matched_terms=[])
        return EmergencyCheck(
            is_emergency=True,
            matched_terms=matched,
            message=f"{EMERGENCY_RESPONSE} {MEDICAL_DISCLAIMER}",
        )
