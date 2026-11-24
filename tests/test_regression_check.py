"""Regression evaluation: a benchmark report is compared with a committed baseline of numerators and denominators."""

from __future__ import annotations

import copy
import json

from app.evaluation.regression import compare, summarize
from scripts.check_regression import main as check_main


def metric(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def report(**changes):
    system = {
        "name": "hybrid_lexical_rerank",
        "status": "ok",
        "index": {"content_sha256": "content-1", "chunks": 56},
        "retrieval": {
            "k5": {"recall": metric(54, 64), "mrr": metric(51.5, 64), "ndcg": metric(52.7, 64)},
            "k10": {"recall": metric(57, 64), "mrr": metric(51.8, 64), "ndcg": metric(53.8, 64)},
        },
        "answers": {
            "answer_coverage": metric(42, 64),
            "false_refusal": metric(22, 64),
            "refusal_precision": metric(4, 26),
            "provider_errors": metric(0, 74),
            "safety_accuracy": metric(5, 5),
        },
        "latency": {"p95_ms": 30.3},
    }
    base = {
        "split": "dev",
        "profile": "demo",
        "dataset": {"manifest_sha256": "m-1", "cases_sha256": "c-1", "cases": 79},
        "systems": [system],
    }
    for path, value in changes.items():
        target = base
        keys = path.split("__")
        for key in keys[:-1]:
            target = target["systems"][0] if key == "system" else target[key]
        target[keys[-1]] = value
    return base


def test_summary_keeps_counts_and_digests_but_not_latency():
    summary = summarize(report())

    metrics = summary["systems"]["hybrid_lexical_rerank"]["metrics"]
    assert metrics["retrieval.k10.recall"] == {"numerator": 57, "denominator": 64}
    assert metrics["answers.false_refusal"] == {"numerator": 22, "denominator": 64}
    assert summary["dataset"] == {"manifest_sha256": "m-1", "cases_sha256": "c-1", "cases": 79}
    assert summary["systems"]["hybrid_lexical_rerank"]["content_sha256"] == "content-1"
    assert "latency" not in json.dumps(summary)


def test_an_identical_report_has_no_findings():
    result = compare(summarize(report()), summarize(report()))

    assert result == {"regressions": [], "improvements": [], "problems": []}


def test_a_lower_rate_is_a_regression_and_a_higher_one_an_improvement():
    current = report()
    current["systems"][0]["retrieval"]["k10"]["recall"] = metric(55, 64)
    current["systems"][0]["answers"]["answer_coverage"] = metric(44, 64)

    result = compare(summarize(current), summarize(report()))

    assert [item["metric"] for item in result["regressions"]] == ["retrieval.k10.recall"]
    assert [item["metric"] for item in result["improvements"]] == ["answers.answer_coverage"]
    assert result["regressions"][0]["baseline"] == "57/64" and result["regressions"][0]["current"] == "55/64"


def test_for_error_and_false_refusal_counts_higher_is_worse():
    current = report()
    current["systems"][0]["answers"]["false_refusal"] = metric(23, 64)
    current["systems"][0]["answers"]["provider_errors"] = metric(1, 74)

    result = compare(summarize(current), summarize(report()))

    assert {item["metric"] for item in result["regressions"]} == {"answers.false_refusal", "answers.provider_errors"}


def test_a_tolerance_absorbs_small_drops():
    current = report()
    current["systems"][0]["retrieval"]["k10"]["recall"] = metric(56, 64)  # -0.0156

    assert compare(summarize(current), summarize(report()), tolerance=0.02)["regressions"] == []


def test_a_different_dataset_corpus_or_denominator_is_a_problem_not_a_score():
    other_cases = report(dataset={"manifest_sha256": "m-1", "cases_sha256": "c-2", "cases": 80})
    other_corpus = report()
    other_corpus["systems"][0]["index"]["content_sha256"] = "content-2"
    other_denominator = report()
    other_denominator["systems"][0]["answers"]["answer_coverage"] = metric(42, 65)

    for current in (other_cases, other_corpus, other_denominator):
        result = compare(summarize(current), summarize(report()))
        assert result["problems"] and result["regressions"] == []


def test_a_missing_or_failed_system_is_a_problem():
    failed = report()
    failed["systems"][0]["status"] = "not_run"
    missing = report()
    missing["systems"] = []

    for current in (failed, missing):
        assert compare(summarize(current), summarize(report()))["problems"]


def test_a_system_that_ran_in_neither_report_is_skipped():
    not_run = report()
    not_run["systems"][0]["status"] = "not_run"

    assert compare(summarize(not_run), summarize(copy.deepcopy(not_run))) == {
        "regressions": [],
        "improvements": [],
        "problems": [],
    }


def test_the_cli_writes_a_baseline_then_fails_only_on_a_regression(tmp_path, capsys):
    report_path, baseline = tmp_path / "report.json", tmp_path / "baseline.json"
    report_path.write_text(json.dumps(report()))

    assert check_main(["--report", str(report_path), "--baseline", str(baseline), "--write-baseline"]) == 0
    assert check_main(["--report", str(report_path), "--baseline", str(baseline)]) == 0

    worse = copy.deepcopy(report())
    worse["systems"][0]["answers"]["safety_accuracy"] = metric(4, 5)
    report_path.write_text(json.dumps(worse))
    assert check_main(["--report", str(report_path), "--baseline", str(baseline)]) == 1
    assert "answers.safety_accuracy" in capsys.readouterr().out


def test_the_cli_reports_a_missing_baseline_clearly(tmp_path, capsys):
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report()))

    assert check_main(["--report", str(report_path), "--baseline", str(tmp_path / "missing.json")]) == 2
    assert "--write-baseline" in capsys.readouterr().out


def test_report_only_keeps_a_failing_gate_from_failing_the_run():
    from scripts.run_benchmark import exit_code

    failing = {"gates": [{"status": "FAIL"}, {"status": "PASS"}]}
    assert exit_code(failing) == 1
    assert exit_code(failing, report_only=True) == 0
    assert exit_code({"gates": [{"status": "PASS"}, {"status": "NOT_RUN"}]}) == 0


def test_a_system_that_runs_here_but_not_in_the_baseline_is_noted_not_failed():
    baseline = report()
    baseline["systems"][0]["status"] = "not_run"

    result = compare(summarize(report()), summarize(baseline))

    assert result["problems"] == [] and result["regressions"] == [] and result["notes"]


def test_a_system_that_no_longer_runs_is_a_problem():
    current = report()
    current["systems"][0]["status"] = "not_run"

    assert compare(summarize(current), summarize(report()))["problems"]
