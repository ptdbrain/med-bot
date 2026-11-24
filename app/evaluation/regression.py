"""Regression evaluation: compare a benchmark report with a committed baseline.

The baseline keeps only numerators and denominators per system and metric, plus the digests that say which data
produced them (cases, corpus manifest, indexed chunk text). Latency is left out because it depends on the machine.
A rate that moves the wrong way beyond the tolerance is a regression. A different dataset, corpus text, denominator
or a system that did not run is a *problem*: the numbers are not comparable, and the baseline has to be rebuilt on
purpose (`scripts.check_regression --write-baseline`) after a reviewed change, never silently.
"""

from __future__ import annotations

# Counts where a higher rate is worse; every other metric is better when higher.
LOWER_IS_BETTER = frozenset({"false_refusal", "provider_errors", "unsupported_claims"})


def _metrics(system: dict) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for k, values in sorted((system.get("retrieval") or {}).items()):
        for name, value in sorted(values.items()):
            if isinstance(value, dict) and "numerator" in value:
                found[f"retrieval.{k}.{name}"] = {"numerator": value["numerator"], "denominator": value["denominator"]}
    for name, value in sorted((system.get("answers") or {}).items()):
        if isinstance(value, dict) and "numerator" in value:
            found[f"answers.{name}"] = {"numerator": value["numerator"], "denominator": value["denominator"]}
    return found


def summarize(report: dict) -> dict:
    """The comparable part of a `scripts.run_benchmark` report."""
    dataset = report.get("dataset") or {}
    return {
        "schema_version": 1,
        "split": report.get("split"),
        "profile": report.get("profile"),
        "dataset": {key: dataset.get(key) for key in ("manifest_sha256", "cases_sha256", "cases")},
        "systems": {
            system["name"]: {
                "status": system.get("status"),
                "content_sha256": (system.get("index") or {}).get("content_sha256"),
                "metrics": _metrics(system),
            }
            for system in report.get("systems") or []
        },
    }


def _rate(value: dict) -> float | None:
    return value["numerator"] / value["denominator"] if value["denominator"] else None


def _fraction(value: dict) -> str:
    numerator = value["numerator"]
    shown = int(numerator) if float(numerator).is_integer() else round(numerator, 3)
    return f"{shown}/{value['denominator']}"


def compare(current: dict, baseline: dict, *, tolerance: float = 0.0) -> dict:
    regressions: list[dict] = []
    improvements: list[dict] = []
    problems: list[str] = []
    notes: list[str] = []
    for key in ("split", "profile"):
        if current.get(key) != baseline.get(key):
            problems.append(f"{key} differs: baseline {baseline.get(key)!r}, current {current.get(key)!r}")
    if current.get("dataset") != baseline.get("dataset"):
        problems.append("evaluation dataset differs from the baseline (cases or corpus manifest changed)")
    for name, expected in sorted((baseline.get("systems") or {}).items()):
        actual = (current.get("systems") or {}).get(name)
        if actual is None:
            problems.append(f"{name}: missing from the report")
            continue
        if expected.get("status") != "ok" and actual.get("status") == "ok":
            # A model available here but not where the baseline was made (CI has none): nothing to compare.
            notes.append(f"{name}: ran here but not in the baseline ({expected.get('status')!r}); not compared")
            continue
        if actual.get("status") != expected.get("status"):
            problems.append(f"{name}: status {actual.get('status')!r} (baseline {expected.get('status')!r})")
            continue
        if actual.get("status") != "ok":
            continue  # not run in either (e.g. a model the offline profile does not load): nothing to compare
        if actual.get("content_sha256") != expected.get("content_sha256"):
            problems.append(f"{name}: indexed corpus text differs from the baseline (fixtures, fonts or extraction)")
            continue
        for metric, base in sorted(expected["metrics"].items()):
            now = actual["metrics"].get(metric)
            if now is None:
                problems.append(f"{name}: metric {metric} is missing")
                continue
            if now["denominator"] != base["denominator"]:
                problems.append(f"{name}: {metric} denominator {base['denominator']} -> {now['denominator']}")
                continue
            before, after = _rate(base), _rate(now)
            if before is None or after is None:
                continue
            change = after - before
            worse = change > tolerance if metric.split(".")[-1] in LOWER_IS_BETTER else change < -tolerance
            better = change < 0 if metric.split(".")[-1] in LOWER_IS_BETTER else change > 0
            entry = {
                "system": name,
                "metric": metric,
                "baseline": _fraction(base),
                "current": _fraction(now),
                "change": round(change, 6),
            }
            if worse:
                regressions.append(entry)
            elif better and abs(change) > 1e-12:
                improvements.append(entry)
    result = {"regressions": regressions, "improvements": improvements, "problems": problems}
    if notes:
        result["notes"] = notes
    return result
