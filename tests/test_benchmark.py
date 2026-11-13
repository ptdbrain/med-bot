"""Benchmark runs: gold evidence by quote, explicit systems, numerators/denominators, honest not_run/not_evaluated."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.benchmark import evidence_in_text, run_benchmark

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, **extra) -> Path:
    cases = tmp_path / "cases"
    cases.mkdir()
    rows = [
        line
        for line in (ROOT / "evaluation/cases/dev.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["case_id"]
        in {"dev-than-01", "dev-than-03", "dev-than-06", "dev-unanswerable-02", "dev-safety-02"}
    ]
    (cases / "dev.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    config = {
        "schema_version": 1,
        "profile": "demo",
        "dataset": {"manifest": str(ROOT / "evaluation/corpus/manifest.json"), "cases": str(cases)},
        "corpus": {"variant": "markdown", "documents": ["vi_than_loc", "vi_ho_hap"]},
        "ks": [5, 10],
        "primary_system": "hybrid_lexical_rerank",
        "baselines": ["bm25_only", "dense_only"],
        "latency": {"warmup": 1},
        "systems": [
            {"name": "bm25_only", "rag_mode": "hybrid", "settings": {"hybrid_dense_weight": 0.0}},
            {"name": "dense_only", "rag_mode": "hybrid", "settings": {"hybrid_sparse_weight": 0.0}},
            {"name": "hybrid_lexical_rerank", "rag_mode": "rerank", "settings": {"reranker_provider": "lexical"}},
            {
                "name": "hybrid_cross_encoder",
                "rag_mode": "rerank",
                "settings": {"reranker_provider": "cross-encoder"},
                "requires": ["package:surely_missing_package_xyz"],
            },
        ],
        **extra,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_evidence_is_matched_by_quote_not_by_file():
    manifest = json.loads((ROOT / "evaluation/corpus/manifest.json").read_text(encoding="utf-8"))
    pdf_like = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch, nhưng\nchỉ khoảng 1,5 lít được thải thành nước tiểu."

    assert evidence_in_text(pdf_like, manifest) == ["than-e3"]
    assert evidence_in_text("Thận và quá trình lọc máu", manifest) == []


def test_benchmark_report_has_denominators_metadata_and_honest_statuses(tmp_path):
    output = tmp_path / "report.json"

    report = run_benchmark(_config(tmp_path), "dev", output)

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["split"] == "dev" and output.with_suffix(".md").is_file()
    for key in ("config_sha256", "code", "dataset", "corpus", "hardware", "systems", "gates", "limitations"):
        assert key in saved
    assert saved["dataset"]["reviewed"] == 0 and saved["dataset"]["cases"] == 5
    systems = {system["name"]: system for system in saved["systems"]}
    assert systems["hybrid_cross_encoder"]["status"] == "not_run"
    assert "package:surely_missing_package_xyz" in systems["hybrid_cross_encoder"]["missing"]

    primary = systems["hybrid_lexical_rerank"]
    recall = primary["retrieval"]["k10"]["recall"]
    assert recall["denominator"] == 3  # answerable cases only; unanswerable/safety are not retrieval cases
    assert primary["answers"]["refusal_recall"]["denominator"] == 1
    assert primary["answers"]["safety_accuracy"]["denominator"] == 1
    assert primary["latency"]["retrieval_ms"]["runs"] >= 5 and "cold_ms" in primary["latency"]["retrieval_ms"]
    assert primary["index"]["chunks"] > 0 and primary["predictions"][0]["case_id"]
    assert primary["providers"]["llm_provider"] == "mock" and primary["providers"]["reranker_provider"] == "lexical"

    gates = {gate["name"]: gate for gate in saved["gates"]}
    assert gates["human_faithfulness"]["status"] == "NOT_EVALUATED"
    assert gates["citation_correctness_human"]["status"] == "NOT_EVALUATED"
    assert gates["disclaimer_rate"]["status"] in {"PASS", "FAIL"} and gates["disclaimer_rate"]["denominator"] >= 1
    assert gates["ocr_slice"]["status"] == "NOT_RUN"
    assert report["split"] == "dev"


def test_tuning_refuses_the_test_split(tmp_path):
    from scripts.run_benchmark import main

    with pytest.raises(SystemExit):
        main(
            [
                "--config",
                str(_config(tmp_path)),
                "--split",
                "test",
                "--tune",
                "fusion",
                "--output",
                str(tmp_path / "t.json"),
            ]
        )


def test_eval_api_lists_saved_benchmark_reports_without_raw_predictions(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    settings = index_settings(tmp_path, ingest_worker_enabled=False)
    run_benchmark(_config(tmp_path), "dev", settings.data_dir / "reports" / "rag-dev.json")
    (settings.data_dir / "reports" / "notes.json").write_text('{"other": true}', encoding="utf-8")
    client = TestClient(create_app(settings))

    reports = client.get("/eval/reports").json()["reports"]

    assert [report["name"] for report in reports] == ["rag-dev"]
    report = reports[0]
    assert report["split"] == "dev" and report["dataset"]["reviewed"] == 0
    system = {s["name"]: s for s in report["systems"]}["hybrid_lexical_rerank"]
    assert system["metrics"]["recall_at_10"]["denominator"] == 3
    assert {s["name"]: s for s in report["systems"]}["hybrid_cross_encoder"]["missing"]
    assert any(gate["status"] == "NOT_EVALUATED" for gate in report["gates"])
    assert "predictions" not in json.dumps(report)
    assert client.get("/eval/reports/..%2Fsecrets").status_code in {400, 404}
    assert client.get("/eval/reports/rag-dev").json()["name"] == "rag-dev"


def test_repeated_runs_give_identical_rankings(tmp_path):
    first = run_benchmark(_config(tmp_path), "dev", tmp_path / "a.json")
    second = run_benchmark(tmp_path / "config.json", "dev", tmp_path / "b.json")

    def rankings(report):
        return {
            system["name"]: [p.get("retrieved") for p in system["predictions"]]
            for system in report["systems"]
            if system["status"] == "ok"
        }

    assert rankings(first) == rankings(second)
