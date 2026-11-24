"""Ablation study: one benchmark run per system (each removes one component), compared with the full system.

`compare_systems` reads the per-system `scripts.run_benchmark` reports and gives, per row: retrieval (Recall@10,
MRR@10), answers (coverage, correctness, refusal precision/recall, verifier support), latency (answer p50/p95) and
model usage (calls, tokens per question), each with its difference from the reference, plus paired two-sided sign
tests on the same cases (reciprocal rank; answered correctly; correct refusal). Labels are drafts: the table shows
what each component does on this corpus, not a release-quality claim.
"""

from __future__ import annotations

from app.evaluation.metrics import sign_test

ANSWER_METRICS = (
    "answer_coverage",
    "answerable_correctness",
    "refusal_precision",
    "refusal_recall",
    "verifier_support_rate",
)


def _rate(metric: dict | None) -> float | None:
    return None if not metric else metric.get("rate")


def _system(report: dict) -> dict:
    systems = [system for system in report.get("systems", []) if system.get("status") == "ok"]
    if len(systems) != 1:
        raise ValueError("an ablation report holds exactly one system that ran")
    return systems[0]


def _per_case(system: dict) -> dict[str, dict]:
    cases = {}
    for prediction in system.get("predictions", []):
        answer = prediction.get("answer") or {}
        k10 = (prediction.get("metrics") or {}).get("k10") or {}
        cases[prediction["case_id"]] = {
            "rr": k10.get("mrr"),
            "correct": None if answer.get("expected") != "answerable" else float(bool(answer.get("correct"))),
            # Cases without an answer in the documents are labelled `insufficient_context` by the benchmark.
            "abstained": (
                float(bool(answer.get("refused")))
                if answer.get("expected") in {"insufficient_context", "unanswerable"}
                else None
            ),
        }
    return cases


def row(report: dict, *, ablates: str = "") -> dict:
    system = _system(report)
    usage = system.get("usage") or {}
    latency = (system.get("latency") or {}).get("answer_ms") or {}
    k10 = (system.get("retrieval") or {}).get("k10") or {}
    return {
        "name": system["name"],
        "ablates": ablates,
        "recall_at_10": _rate(k10.get("recall")),
        "mrr_at_10": _rate(k10.get("mrr")),
        **{name: _rate(system["answers"].get(name)) for name in ANSWER_METRICS},
        "counts": {
            name: f"{system['answers'][name]['numerator']}/{system['answers'][name]['denominator']}"
            for name in ANSWER_METRICS
            if system["answers"].get(name)
        },
        "answer_p50_ms": latency.get("p50"),
        "answer_p95_ms": latency.get("p95"),
        "llm_calls_per_question": usage.get("llm_calls_per_question"),
        "tokens_per_question": (
            round(usage.get("prompt_tokens_per_question", 0) + usage.get("completion_tokens_per_question", 0), 1)
            if usage.get("questions")
            else None
        ),
        "provider_errors": (system["answers"].get("provider_errors") or {}).get("numerator"),
    }


def _paired(system: dict[str, dict], reference: dict[str, dict], key: str) -> dict:
    shared = [case for case in sorted(system) if case in reference]
    pairs = [(system[case][key], reference[case][key]) for case in shared]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return {"wins": 0, "losses": 0, "p_value": 1.0, "cases": 0}
    return {**sign_test([a for a, _ in pairs], [b for _, b in pairs]), "cases": len(pairs)}


def compare_systems(reports: dict[str, dict], reference: str, notes: dict[str, str] | None = None) -> dict:
    if reference not in reports:
        raise ValueError(f"the reference system {reference!r} has no report")
    notes = notes or {}
    rows = {name: row(report, ablates=notes.get(name, "")) for name, report in reports.items()}
    base = rows[reference]
    base_cases = _per_case(_system(reports[reference]))
    numeric = ("recall_at_10", "mrr_at_10", *ANSWER_METRICS, "answer_p50_ms", "llm_calls_per_question")
    for name, entry in rows.items():
        entry["delta"] = {
            key: None if entry[key] is None or base[key] is None else round(entry[key] - base[key], 4)
            for key in numeric
        }
        if name != reference:
            cases = _per_case(_system(reports[name]))
            entry["paired_vs_reference"] = {
                "reciprocal_rank": _paired(cases, base_cases, "rr"),
                "answered_correctly": _paired(cases, base_cases, "correct"),
                "refused_unanswerable": _paired(cases, base_cases, "abstained"),
            }
    ordered = [rows[reference], *[rows[name] for name in reports if name != reference]]
    return {"reference": reference, "rows": ordered}


def markdown(comparison: dict) -> str:
    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    def delta(value):
        return "" if value in (None, 0) else f" ({value:+.3f})"

    lines = [
        (
            "| System | Removes | Recall@10 | MRR@10 | Coverage | Correct | Refusal P | Refusal R | Answer p50 s"
            " | LLM calls/q |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in comparison["rows"]:
        d = entry["delta"]
        lines.append(
            "| {name} | {ablates} | {r}{dr} | {m}{dm} | {c}{dc} | {k}{dk} | {p}{dp} | {q}{dq} | {lat} | {calls} |".format(
                name=entry["name"],
                ablates=entry["ablates"] or "—",
                r=fmt(entry["recall_at_10"]),
                dr=delta(d["recall_at_10"]),
                m=fmt(entry["mrr_at_10"]),
                dm=delta(d["mrr_at_10"]),
                c=entry["counts"].get("answer_coverage", "—"),
                dc=delta(d["answer_coverage"]),
                k=entry["counts"].get("answerable_correctness", "—"),
                dk=delta(d["answerable_correctness"]),
                p=entry["counts"].get("refusal_precision", "—"),
                dp=delta(d["refusal_precision"]),
                q=entry["counts"].get("refusal_recall", "—"),
                dq=delta(d["refusal_recall"]),
                lat=fmt(None if entry["answer_p50_ms"] is None else entry["answer_p50_ms"] / 1000, 1),
                calls=fmt(entry["llm_calls_per_question"], 1),
            )
        )
    lines.append("")
    lines.append("Paired sign tests against the reference (wins/losses on the same cases, two-sided p):")
    lines.append("")
    for entry in comparison["rows"][1:]:
        tests = entry["paired_vs_reference"]
        parts = [
            f"{label} {tests[key]['wins']}/{tests[key]['losses']} p={tests[key]['p_value']:.3g}"
            for key, label in (
                ("reciprocal_rank", "rank"),
                ("answered_correctly", "correct"),
                ("refused_unanswerable", "refusal"),
            )
        ]
        lines.append(f"- {entry['name']}: " + "; ".join(parts))
    return "\n".join(lines) + "\n"
