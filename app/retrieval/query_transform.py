"""Query variants for multi-query and the single corrective retry.

Variants are verbatim spans of the question, never paraphrases: the original first, then at most three
sub-questions — the two sides of a comparison ("so sánh A và B", "phân biệt A với B", "compare A and B",
"difference between A and B") or separate questions in one message. Entities, numbers and negation inside a span
stay exactly as written. Nothing is translated or spell-corrected. The corrective rewrite only drops question
scaffolding, keeping entities, numbers and negation.
"""

from __future__ import annotations

import re

from app.retrieval.query_normalizer import fold
from app.retrieval.relevance import QUESTION_STOPWORDS

MAX_VARIANTS = 3
# Matched on the folded question (no diacritics, lower case; same length for Vietnamese NFC text), so
# "so sanh A va B" works like "so sánh A và B"; the spans are then cut from the original text.
_COMPARISON = [
    re.compile(
        r"^(?:hay\s+)?(?:so\s+sanh|phan\s+biet|compare)\s+(?:giua\s+)?(?P<a>.+?)\s+(?:va|voi|and|with|vs\.?|versus)\s+"
        r"(?P<b>.+)$"
    ),
    re.compile(r"^(?:what\s+is\s+the\s+)?difference\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+)$"),
    re.compile(r"^(?:su\s+)?khac\s+(?:biet|nhau)\s+giua\s+(?P<a>.+?)\s+va\s+(?P<b>.+)$"),
]
_NEGATION = {"khong", "chua", "chang", "no", "not", "never", "without"}
_REWRITE_SCAFFOLD = (QUESTION_STOPWORDS - _NEGATION) | {"giai", "thich", "biet", "vay", "nhe", "oi", "cho", "hoi"}
_TRAILING = ".,;:?!…"


class QueryExpander:
    def expand(self, query: str) -> list[str]:
        original = " ".join(query.split())
        if not original:
            return []
        variants: list[str] = []
        core = original.rstrip(_TRAILING + " ")
        folded = fold(core)
        if len(folded) != len(core):  # rare characters whose folding changes length: match the text as written
            folded = core.lower()
        for pattern in _COMPARISON:
            match = pattern.match(folded)
            if match:
                variants += [
                    core[slice(*match.span("a"))].strip(),
                    core[slice(*match.span("b"))].strip(_TRAILING + " "),
                ]
                break
        else:
            questions = [part.strip() + "?" for part in original.split("?") if part.strip()]
            if len(questions) > 1:
                variants += questions
        seen = {fold(original)}
        unique = []
        for variant in variants:
            key = fold(variant)
            if variant and key not in seen:
                seen.add(key)
                unique.append(variant)
        return [original, *unique[:MAX_VARIANTS]]


class RuleBasedQueryTransformer:
    """Deterministic query variants for local multi-query and corrective RAG."""

    def __init__(self) -> None:
        self.expander = QueryExpander()

    def expand(self, query: str) -> list[str]:
        return self.expander.expand(query)

    def rewrite(self, query: str) -> str:
        """The question without scaffolding words; "" when nothing would change (no retry then)."""
        kept = []
        for word in query.split():
            bare = word.strip(_TRAILING)
            key = fold(bare)
            if bare and (key not in _REWRITE_SCAFFOLD or key in _NEGATION):
                kept.append(bare)
        rewritten = " ".join(kept)
        original = " ".join(word.strip(_TRAILING) for word in query.split() if word.strip(_TRAILING))
        return rewritten if rewritten and rewritten != original else ""
