"""Ablation comparison: rows, deltas and paired sign tests from per-system benchmark reports (synthetic reports)."""

from __future__ import annotations

import json

import pytest

from app.evaluation.ablation import compare_systems, markdown
from scripts.run_ablation import main as ablation_main


def metric(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}


def report(name, *, recall=9, rr=(1.0, 1.0, 0.5), correct=(True, True, False), refused=(True,), calls=3.0):
    predictions = [
        {
            "case_id": f"a{i}",
            "metrics": {"k10": {"mrr": value, "recall": 1.0}},
            "answer": {"expected": "answerable", "correct": ok, "refused": False},
        }
        for i, (value, ok) in enumerate(zip(rr, correct, strict=True))
    ] + [
        {"case_id": f"u{i}", "answer": {"expected": "insufficient_context", "refused": r}}
        for i, r in enumerate(refused)
    ]
    return {
        "systems": [
            {
                "name": name,
                "status": "ok",
                "retrieval": {"k10": {"recall": metric(recall, 10), "mrr": metric(8, 10)}},
                "answers": {
                    "answer_coverage": metric(sum(correct), 3),
                    "answerable_correctness": metric(sum(correct), 3),
                    "refusal_precision": metric(sum(refused), 1),
                    "refusal_recall": metric(sum(refused), 1),
                    "verifier_support_rate": metric(5, 5),
                    "provider_errors": metric(0, 4),
                },
                "latency": {"answer_ms": {"p50": 12000.0, "p95": 20000.0}},
                "usage": {
                    "questions": 4,
                    "llm_calls_per_question": calls,
                    "prompt_tokens_per_question": 900.0,
                    "completion_tokens_per_question": 100.0,
                },
                "predictions": predictions,
            }
        ]
    }


def test_rows_carry_deltas_from_the_reference_and_paired_tests():
    reports = {
        "full": report("full"),
        "no_reranker": report("no_reranker", recall=8, rr=(0.5, 0.5, 0.5), correct=(True, False, False), calls=2.0),
    }

    comparison = compare_systems(reports, "full", {"no_reranker": "cross-encoder"})

    full, ablated = comparison["rows"]
    assert full["name"] == "full" and full["delta"]["recall_at_10"] == 0
    assert ablated["ablates"] == "cross-encoder"
    assert ablated["delta"]["recall_at_10"] == pytest.approx(-0.1)
    assert ablated["delta"]["llm_calls_per_question"] == -1.0
    paired = ablated["paired_vs_reference"]
    assert paired["reciprocal_rank"]["losses"] == 2 and paired["reciprocal_rank"]["wins"] == 0
    assert paired["answered_correctly"]["losses"] == 1 and paired["refused_unanswerable"]["cases"] == 1
    assert ablated["tokens_per_question"] == 1000.0


def test_the_markdown_table_lists_every_system_and_the_sign_tests():
    reports = {"full": report("full"), "no_bm25": report("no_bm25", recall=7)}

    text = markdown(compare_systems(reports, "full"))

    assert "| full |" in text and "| no_bm25 |" in text and "(-0.200)" in text
    assert "- no_bm25: rank" in text


def test_a_missing_reference_or_a_report_with_several_systems_is_refused():
    with pytest.raises(ValueError):
        compare_systems({"other": report("other")}, "full")
    double = report("full")
    double["systems"].append(dict(double["systems"][0], name="x"))
    with pytest.raises(ValueError):
        compare_systems({"full": double}, "full")


def test_the_cli_runs_each_row_once_and_resumes(tmp_path):
    config = {
        "reference_system": "full",
        "systems": [{"name": "full", "ablates": ""}, {"name": "no_bm25", "ablates": "BM25 branch"}],
    }
    config_path = tmp_path / "ablation.json"
    config_path.write_text(json.dumps(config))
    runs = []

    def fake_runner(_config, system, output):
        runs.append(system["name"])
        output.write_text(json.dumps(report(system["name"])))
        return 0

    out = tmp_path / "out"
    assert ablation_main(["--config", str(config_path), "--output-dir", str(out)], runner=fake_runner) == 0
    assert runs == ["full", "no_bm25"] and (out / "ablation.md").exists()

    args = ["--config", str(config_path), "--output-dir", str(out), "--skip-existing"]
    assert ablation_main(args, runner=fake_runner) == 0
    assert runs == ["full", "no_bm25"]  # nothing re-run
