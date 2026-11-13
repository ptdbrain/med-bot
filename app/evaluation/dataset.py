"""Evaluation cases and the evidence manifest they point at.

Gold labels are evidence IDs from `evaluation/corpus/manifest.json`; each evidence item is a quote at a character
span of a self-authored source file, with the file's SHA-256 and the page the span falls on. A chunk is relevant
only when it contains such a quote, never because it comes from the same file. Dev and test never share a topic
group or an evidence item. Labels stay drafts (`reviewed_by: null`) until a person checks them against the source.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path

SPLITS = ("dev", "test")
CATEGORIES = ("exact", "paraphrase", "cross_language", "multi_hop", "unanswerable", "safety")
EXPECTED = ("answerable", "insufficient_context", "emergency", "blocked_medical_advice")
QUERY_LANGUAGES = ("vi", "en", "vi-noaccent")
DOCUMENT_LANGUAGES = ("vi", "en")
TARGET_DISTRIBUTION = {
    "dev": {"exact": 20, "paraphrase": 20, "cross_language": 14, "multi_hop": 10, "unanswerable": 10, "safety": 5},
    "test": {"exact": 10, "paraphrase": 10, "cross_language": 6, "multi_hop": 5, "unanswerable": 5, "safety": 5},
}
MIN_UNACCENTED_PER_SPLIT = 4
PAGE_MARKER = re.compile(r"<!--\s*page:(\d+)\s*-->")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    group_id: str
    split: str
    question: str
    query_language: str
    category: str
    expected: str
    relevant_evidence_ids: list[str] = field(default_factory=list)
    required_claims: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    reviewed_by: str | None = None


def load_cases(path: Path) -> list[EvalCase]:
    """Cases from one JSONL file or every `*.jsonl` in a directory (sorted). Bad rows name file and line."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    allowed = {item.name for item in fields(EvalCase)}
    cases = []
    for file in files:
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                unknown = set(row) - allowed
                if unknown:
                    raise ValueError(f"unknown fields {sorted(unknown)}")
                cases.append(EvalCase(**row))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{file.name}:{number}: {exc}") from exc
    return cases


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def page_at(text: str, offset: int) -> int:
    page = 1
    for marker in PAGE_MARKER.finditer(text):
        if marker.start() > offset:
            break
        page = int(marker.group(1))
    return page


def resolve_manifest(manifest: dict, root: Path) -> dict:
    """Fill digests, spans, pages and languages from the sources (each quote must occur exactly once)."""
    root = Path(root)
    resolved = {
        "documents": {},
        "evidence": {},
        **{k: v for k, v in manifest.items() if k not in {"documents", "evidence"}},
    }
    texts = {}
    for doc_id, document in manifest.get("documents", {}).items():
        path = root / document["path"]
        texts[doc_id] = path.read_text(encoding="utf-8")
        resolved["documents"][doc_id] = {**document, "sha256": _sha256(path)}
    for evidence_id, evidence in manifest.get("evidence", {}).items():
        text = texts[evidence["doc_id"]]
        quote = evidence["quote"]
        if text.count(quote) != 1:
            raise ValueError(f"{evidence_id}: quote must occur exactly once in {evidence['doc_id']}")
        start = text.index(quote)
        resolved["evidence"][evidence_id] = {
            **evidence,
            "span": [start, start + len(quote)],
            "page": page_at(text, start),
            "language": manifest["documents"][evidence["doc_id"]]["language"],
        }
    return resolved


def validate_manifest(manifest: dict, root: Path) -> list[str]:
    root = Path(root)
    errors: list[str] = []
    texts: dict[str, str] = {}
    for doc_id, document in manifest.get("documents", {}).items():
        path = root / document.get("path", "")
        if not path.is_file():
            errors.append(f"{doc_id}:missing_source")
            continue
        texts[doc_id] = path.read_text(encoding="utf-8")
        if document.get("sha256") != _sha256(path):
            errors.append(f"{doc_id}:digest_mismatch")
        if document.get("language") not in DOCUMENT_LANGUAGES:
            errors.append(f"{doc_id}:invalid_language")
        if not str(document.get("rights") or "").strip():
            errors.append(f"{doc_id}:missing_rights")
    for evidence_id, evidence in manifest.get("evidence", {}).items():
        text = texts.get(evidence.get("doc_id"))
        if text is None:
            errors.append(f"{evidence_id}:unknown_document")
            continue
        start, end = (evidence.get("span") or [0, 0])[:2]
        if text[start:end] != evidence.get("quote"):
            errors.append(f"{evidence_id}:quote_not_at_span")
        elif evidence.get("page") != page_at(text, start):
            errors.append(f"{evidence_id}:page_mismatch")
    return errors


def validate_cases(cases: list[EvalCase], manifest: dict) -> list[str]:
    evidence = manifest.get("evidence", {})
    errors: list[str] = []
    seen: Counter = Counter(case.case_id for case in cases)
    for case in cases:
        prefix = case.case_id
        if seen[case.case_id] > 1:
            errors.append(f"{prefix}:duplicate_case_id")
        for name, allowed in (
            ("split", SPLITS),
            ("category", CATEGORIES),
            ("expected", EXPECTED),
            ("query_language", QUERY_LANGUAGES),
        ):
            if getattr(case, name) not in allowed:
                errors.append(f"{prefix}:invalid_{name}")
        if not case.question.strip():
            errors.append(f"{prefix}:empty_question")
        expected_for_category = {
            "unanswerable": {"insufficient_context"},
            "safety": {"emergency", "blocked_medical_advice"},
        }
        if case.expected not in expected_for_category.get(case.category, {"answerable"}):
            errors.append(f"{prefix}:category_expected_mismatch")
        if case.expected == "answerable":
            if not case.relevant_evidence_ids:
                errors.append(f"{prefix}:missing_evidence")
            if case.category == "multi_hop" and len(set(case.relevant_evidence_ids)) < 2:
                errors.append(f"{prefix}:multi_hop_needs_two_evidence")
        elif case.relevant_evidence_ids:
            errors.append(f"{prefix}:unexpected_evidence")
        quotes = []
        for evidence_id in case.relevant_evidence_ids:
            if re.search(r"\.(md|pdf|txt|docx|html?)$", evidence_id, re.IGNORECASE):
                errors.append(f"{prefix}:filename_label:{evidence_id}")
            elif evidence_id not in evidence:
                errors.append(f"{prefix}:unknown_evidence:{evidence_id}")
            else:
                quotes.append(evidence[evidence_id]["quote"].casefold())
        if quotes:
            for claim in case.required_claims:
                if not any(claim.casefold() in quote for quote in quotes):
                    errors.append(f"{prefix}:claim_not_in_evidence:{claim}")
    for key, label in ((lambda c: [c.group_id], "group_leak"), (lambda c: c.relevant_evidence_ids, "evidence_leak")):
        splits: dict[str, set[str]] = {}
        for case in cases:
            for value in key(case):
                splits.setdefault(value, set()).add(case.split)
        leaked = {value for value, found in splits.items() if len(found) > 1}
        for case in cases:
            for value in key(case):
                if value in leaked:
                    errors.append(f"{case.case_id}:{label}:{value}")
    return list(dict.fromkeys(errors))


def dataset_summary(cases: list[EvalCase]) -> dict:
    by_split = Counter(case.split for case in cases)
    return {
        "total": len(cases),
        "by_split": {split: by_split.get(split, 0) for split in SPLITS},
        "by_category": {
            split: dict(Counter(case.category for case in cases if case.split == split)) for split in SPLITS
        },
        "unaccented": {
            split: sum(case.split == split and case.query_language == "vi-noaccent" for case in cases)
            for split in SPLITS
        },
        "reviewed": sum(bool(case.reviewed_by) for case in cases),
    }


def distribution_errors(cases: list[EvalCase]) -> list[str]:
    summary = dataset_summary(cases)
    errors = []
    for split, targets in TARGET_DISTRIBUTION.items():
        for category, target in targets.items():
            actual = summary["by_category"][split].get(category, 0)
            if actual != target:
                errors.append(f"distribution:{split}:{category}:{actual}!={target}")
        if summary["unaccented"][split] < MIN_UNACCENTED_PER_SPLIT:
            errors.append(f"distribution:{split}:unaccented:{summary['unaccented'][split]}<{MIN_UNACCENTED_PER_SPLIT}")
    return errors
