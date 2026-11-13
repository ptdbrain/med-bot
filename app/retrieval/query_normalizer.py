"""Two forms of one question: the dense form keeps it as written, the sparse form folds it for BM25.

Dense retrieval (multilingual embeddings) gets the question in precomposed Unicode with whitespace collapsed and
nothing else changed: diacritics, case, numbers, units, signs and negation stay as the user wrote them. The sparse
form folds diacritics and case so `dai thao duong` matches `đái tháo đường`, and adds compound tokens so medical
entities survive tokenization: decimals (`3,5` and `3.5` → `3.5`), units (`mmol/l`), letter-digit codes (`IL-6` →
`il6`) and ions (`Na+`, `Ca2+`, `Cl-`). Nothing is spell-corrected, translated or expanded.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9_]+")
_DECIMAL = re.compile(r"(?<![\d.,])(\d+)[.,](\d+)(?![\d])")
_UNIT = re.compile(r"(?<![a-z0-9])([a-z]{1,5}/[a-z]{1,5})(?![a-z0-9])")
_CODE = re.compile(r"(?<![a-z0-9-])([a-z0-9]+(?:-[a-z0-9]+)+)(?![a-z0-9-])")
_ION = re.compile(r"(?<![a-z0-9])([a-z]{1,2}\d?[+-])(?![a-z0-9+-])")
_ENTITY = re.compile(
    r"(?<![\w-])("
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+"  # hyphenated codes with a digit (checked below): IL-6, COVID-19
    r"|[A-Z][a-z]?\d?[+-](?![\w+-])"  # ions: Na+, Ca2+, Cl-
    r"|[A-Za-z]*\d[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*|[A-Za-z]+\d[A-Za-z0-9]*"  # letter-digit codes: HbA1c, CD4
    r"|\d+(?:[.,]\d+)?%?"  # numbers, decimals, percentages
    r"|[A-Z]{2,}(?![a-z])"  # acronyms: FAST, ATP, GFR
    r")"
)
_VIETNAMESE_LETTERS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")
_VIETNAMESE_WORDS = frozenset(
    {
        "la",
        "gi",
        "cua",
        "nhung",
        "khong",
        "benh",
        "thuoc",
        "chung",
        "nhieu",
        "nao",
        "sao",
        "duoc",
        "trong",
        "huyet",
        "nguyen",
        "nhan",
        "dieu",
        "tri",
        "cach",
        "nhu",
        "va",
        "voi",
        "cac",
        "mot",
        "hay",
        "bi",
        "khi",
        "tang",
        "giam",
        "muc",
        "chi",
        "so",
    }
)
_ENGLISH_WORDS = frozenset(
    {
        "the",
        "what",
        "is",
        "are",
        "of",
        "and",
        "how",
        "which",
        "does",
        "do",
        "with",
        "for",
        "to",
        "why",
        "when",
        "causes",
        "cause",
        "treatment",
        "between",
    }
)


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    dense_text: str
    sparse_text: str
    language: str  # vi | en | mixed | unknown — reported, never used to refuse a query
    entities: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "dense_text": self.dense_text,
            "sparse_text": self.sparse_text,
            "language": self.language,
            "entities": list(self.entities),
        }


def fold(text: str) -> str:
    """Lowercase without diacritics (`đ` → `d`)."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn").replace("đ", "d")


def sparse_tokens(text: str) -> list[str]:
    """BM25 terms for documents and queries alike: folded words plus compound entity tokens."""
    folded = fold(unicodedata.normalize("NFC", text))
    tokens = _WORD.findall(folded)
    tokens += [f"{whole}.{fraction}" for whole, fraction in _DECIMAL.findall(folded)]
    tokens += _UNIT.findall(folded)
    tokens += [code.replace("-", "") for code in _CODE.findall(folded) if any(char.isdigit() for char in code)]
    tokens += _ION.findall(folded)
    return tokens


def _language(text: str, words: list[str]) -> str:
    vietnamese = any(char in _VIETNAMESE_LETTERS for char in text.lower()) or bool(_VIETNAMESE_WORDS & set(words))
    english = bool(_ENGLISH_WORDS & set(words))
    if vietnamese and english:
        return "mixed"
    if vietnamese:
        return "vi"
    return "en" if english else "unknown"


def _entities(text: str) -> tuple[str, ...]:
    found = []
    for match in _ENTITY.finditer(text):
        value = match.group(1)
        if "-" in value and not any(char.isdigit() for char in value):
            continue  # plain hyphenated words (non-steroidal) are not entities
        found.append(value)
    return tuple(dict.fromkeys(found))


def normalize_query(query: str) -> NormalizedQuery:
    dense = " ".join(unicodedata.normalize("NFC", query).split())
    tokens = sparse_tokens(dense)
    return NormalizedQuery(
        original=query,
        dense_text=dense,
        sparse_text=" ".join(tokens),
        language=_language(dense, _WORD.findall(fold(dense))),
        entities=_entities(dense),
    )
