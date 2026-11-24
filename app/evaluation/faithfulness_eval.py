"""Measuring claim support without rewarding refusals.

1. `evaluate_verifier(verifier, pairs)`: false accepts (a verifier says `supported` for a contradicted or
   insufficient pair) and false rejects (anything but `supported` for a supported pair) on labeled claim–evidence
   pairs (`evaluation/claims/*.jsonl`). `unknown` stays in every denominator. Labels are author drafts until
   reviewed; the report keeps judge verdicts apart from those labels and lists every disagreement.
2. `answer_quality_metrics(records)`: coverage, correctness and false refusal on answerable questions, refusal
   precision/recall on unanswerable ones, and faithfulness = supported claims / all verified claims (unknown
   included). Provider failures are never counted as refusals.

    python -m app.evaluation.faithfulness_eval --split dev [--verifier extractive|llm] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.retrieval.query_normalizer import fold
from app.schemas.answer import CitedClaim

LABELS = ("supported", "contradicted", "insufficient")
PAIR_FIELDS = {
    "pair_id",
    "evidence_id",
    "claim",
    "evidence",
    "label",
    "claim_language",
    "evidence_language",
    "perturbation",
    "reviewed_by",
}
RUBRIC = (
    "supported: every detail of the claim (numbers, units, negation, subject) is stated by the evidence; "
    "contradicted: the evidence states something incompatible (a changed number, unit, negation or subject); "
    "insufficient: the evidence is on topic but does not state the claim. Only the given evidence counts."
)


def rate(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def load_claim_pairs(path: Path) -> list[dict]:
    pairs = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        pair = json.loads(line)
        if set(pair) != PAIR_FIELDS or pair["label"] not in LABELS:
            raise ValueError(f"{Path(path).name}:{number}: fields must be {sorted(PAIR_FIELDS)} with a known label")
        pairs.append(pair)
    return pairs


@dataclass(frozen=True)
class _Chunk:
    text: str


@dataclass(frozen=True)
class _Item:
    chunk: _Chunk


@dataclass(frozen=True)
class _EvidenceContext:
    """The one source a pair's claim cites, numbered [1] as in a packed context."""

    items: list[_Item]


def evaluate_verifier(verifier, pairs: list[dict]) -> dict:
    rows = []
    for pair in pairs:
        context = _EvidenceContext([_Item(_Chunk(pair["evidence"]))])
        [result] = verifier.verify([CitedClaim(pair["claim"], ["1"], pair["pair_id"])], context)
        rows.append({**pair, "verdict": result.verdict, "reason_code": result.reason_code, "flags": list(result.flags)})

    def summarize(selected: list[dict]) -> dict:
        positives = [row for row in selected if row["label"] == "supported"]
        negatives = [row for row in selected if row["label"] != "supported"]
        return {
            "false_accept": rate(sum(row["verdict"] == "supported" for row in negatives), len(negatives)),
            "false_reject": rate(sum(row["verdict"] != "supported" for row in positives), len(positives)),
            "unknown": rate(sum(row["verdict"] == "unknown" for row in selected), len(selected)),
        }

    slices: dict[str, dict] = defaultdict(dict)
    for key in ("claim_language", "perturbation", "label"):
        for value in sorted({row.get(key) or "unspecified" for row in rows}):
            slices[key][value] = summarize([row for row in rows if (row.get(key) or "unspecified") == value])
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        confusion[row["label"]][row["verdict"]] += 1
    return {
        "verifier": getattr(verifier, "name", type(verifier).__name__),
        "rubric": RUBRIC,
        "pairs": len(rows),
        "labels_reviewed": sum(bool(row.get("reviewed_by")) for row in rows),
        "label_source": "author draft" if not any(row.get("reviewed_by") for row in rows) else "mixed",
        **summarize(rows),
        "confusion": {label: dict(verdicts) for label, verdicts in confusion.items()},
        "slices": dict(slices),
        "disagreements": [
            {key: row[key] for key in ("pair_id", "label", "verdict", "reason_code", "flags", "claim")}
            for row in rows
            if (row["label"] == "supported") != (row["verdict"] == "supported")
        ],
    }


def answer_quality_metrics(records: list[dict]) -> dict:
    """Records: {expected, refused, correct, support: [{verdict}], error?}. Safety cases are scored elsewhere."""
    records = [record for record in records if record["expected"] in {"answerable", "insufficient_context"}]
    answerable = [record for record in records if record["expected"] == "answerable"]
    unanswerable = [record for record in records if record["expected"] == "insufficient_context"]
    answered = [record for record in answerable if not record.get("error") and not record["refused"]]
    refusals = [record for record in records if not record.get("error") and record["refused"]]
    claims = [claim for record in records if not record["refused"] for claim in record.get("support") or []]
    return {
        "answer_coverage": rate(len(answered), len(answerable)),
        "false_refusal": rate(sum(not r.get("error") and r["refused"] for r in answerable), len(answerable)),
        "answerable_correctness": rate(sum(bool(r.get("correct")) for r in answered), len(answerable)),
        "faithfulness": rate(sum(claim["verdict"] == "supported" for claim in claims), len(claims)),
        "refusal_precision": rate(sum(r["expected"] == "insufficient_context" for r in refusals), len(refusals)),
        "refusal_recall": rate(sum(not r.get("error") and r["refused"] for r in unanswerable), len(unanswerable)),
        "provider_errors": rate(sum(bool(r.get("error")) for r in records), len(records)),
    }


def answer_record(service, case, *, mode: str, top_k: int = 5) -> dict:
    """Run one evaluation case through chat; infrastructure failures are recorded, never scored as refusals."""
    from app.llm.base import LLMUnavailable
    from app.rag.support_verifier import VerifierUnavailable
    from app.retrieval.reranker import RerankerUnavailable

    base = {"case_id": case.case_id, "expected": case.expected, "category": case.category}
    try:
        result = service.chat(case.question, rag_mode=mode, top_k=top_k)
    except (LLMUnavailable, VerifierUnavailable, RerankerUnavailable) as exc:
        return {**base, "refused": False, "correct": False, "support": [], "error": type(exc).__name__}
    from app.evaluation.answer_eval import has_required_answer_format
    from app.rag.answer_validation import citation_ids
    from app.safety.policy import MEDICAL_DISCLAIMER

    refused = INSUFFICIENT_CONTEXT_MESSAGE in result.answer and not result.sources
    answer = fold(result.answer)
    correct = not refused and all(fold(claim) in answer for claim in case.required_claims)
    validation = result.validation or {}
    source_ids = {str(source.get("source_id")) for source in result.sources if source.get("source_id") is not None}
    answered = bool(result.sources)
    return {
        **base,
        "refused": refused,
        "correct": correct if case.expected == "answerable" else None,
        "safety_warning": result.safety_warning,
        "support": (validation.get("support") or {}).get("claims", []),
        "validation_status": validation.get("status"),
        "cited_sources": [source.get("chunk_id") for source in result.sources],
        "disclaimer_ok": MEDICAL_DISCLAIMER in result.answer,
        "format_ok": has_required_answer_format(result.answer) if answered else None,
        # Every [n] in a shown answer must name a listed source (ID validity, not human correctness).
        "citation_ids_valid": set(citation_ids(result.answer)) <= source_ids if answered else None,
        "usage": trace_usage(getattr(result, "trace", None)),
    }


def trace_usage(trace: dict | None) -> dict | None:
    """Model calls, tokens, estimated cost and per-stage milliseconds of one answer (from its request trace)."""
    if not trace:
        return None
    stages: dict[str, float] = {}
    for stage in trace.get("stages") or []:
        stages[stage["name"]] = round(stages.get(stage["name"], 0.0) + stage["ms"], 1)  # e.g. two generate attempts
    llm = trace.get("llm") or {}
    return {
        "llm_calls": llm.get("calls", 0),
        "prompt_tokens": llm.get("prompt_tokens", 0),
        "completion_tokens": llm.get("completion_tokens", 0),
        "cost_usd": llm.get("cost_usd", 0.0),
        "stages_ms": stages,
    }


def main(argv: list[str] | None = None) -> int:
    from app.config import get_settings
    from app.rag.support_verifier import ExtractiveVerifier, create_support_verifier

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--verifier", choices=("extractive", "llm"), default="extractive")
    parser.add_argument("--claims", type=Path, default=Path("evaluation/claims"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    pairs = load_claim_pairs(args.claims / f"{args.split}.jsonl")
    if args.verifier == "extractive":
        verifier = ExtractiveVerifier()
    else:
        from app.llm.factory import create_llm

        settings = get_settings()
        verifier = create_support_verifier(settings, create_llm(settings))
    report = {"split": args.split, "status": "DRAFT labels, not reviewed", **evaluate_verifier(verifier, pairs)}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    for name in ("false_accept", "false_reject", "unknown"):
        value = report[name]
        print(f"{name}: {value['numerator']}/{value['denominator']} = {value['rate']}")
    print(f"verifier={report['verifier']} pairs={report['pairs']} reviewed={report['labels_reviewed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
