import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from app.evaluation.benchmark import demo_settings, evaluate_cases, load_dataset, score_retrieval


def hit(source, text="evidence"):
    return NS(chunk=NS(chunk_id=source, text=text, metadata=NS(source_path=source)), score=1.0)


def test_metrics_deduplicate_documents_and_include_missing_ideal_labels():
    case = {
        "relevance": {"a.md": 3, "b.md": 1, "missing.md": 2},
        "evidence": {"a.md": ["evidence"], "b.md": ["support"], "missing.md": ["absent"]},
    }
    metrics = score_retrieval([hit("noise.md"), hit("a.md"), hit("a.md"), hit("b.md", "support")], case, 4)
    assert metrics["recall_at_k"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == 0.5
    ideal = 7 + 3 / math.log2(3) + 1 / math.log2(4)
    assert metrics["ndcg_at_k"] == pytest.approx((7 / math.log2(3) + 1 / math.log2(4)) / ideal)
    assert metrics["chunk_evidence_precision"] == 0.75


def test_source_names_match_exactly_and_evidence_is_required():
    case = {"relevance": {"a.md": 1}, "evidence": {"a.md": ["evidence"]}}
    metrics = score_retrieval([hit("prefix-a.md"), hit("a.md", "irrelevant")], case, 2)
    assert metrics["recall_at_k"] == 1
    assert metrics["mrr"] == 0.5
    assert metrics["chunk_evidence_precision"] == 0


def test_unanswerable_denominator_and_chat_are_separate():
    from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE

    class Service:
        def retrieve(self, *args, **kwargs):
            return [hit("a.md")]

        def chat(self, *args, **kwargs):
            return NS(answer=INSUFFICIENT_CONTEXT_MESSAGE, sources=[])

    cases = [
        {"id": "a", "question": "A", "relevance": {"a.md": 1}, "evidence": {"a.md": ["evidence"]}},
        {"id": "u", "question": "U", "relevance": {}, "evidence": {}},
    ]
    report = evaluate_cases(Service(), cases, "naive", 5)
    assert report["metrics"]["answerable_count"] == 1
    assert report["metrics"]["unanswerable_count"] == 1
    assert report["metrics"]["recall_at_k"] == 1
    assert report["metrics"]["abstention_accuracy"] == 1
    assert report["cases"][1]["retrieved"][0]["source"] == "a.md"


def test_dataset_integrity_and_explicit_synthetic_provenance():
    dataset, corpus = load_dataset(Path("data/benchmarks/rag_foundations/dataset.json"))
    assert dataset["provenance"]["synthetic"] is True
    assert dataset["provenance"]["human_reviewed"] is False
    assert len(corpus) >= 10
    assert len(dataset["cases"]) >= 30
    dev = {c["id"] for c in dataset["cases"] if c["split"] == "dev"}
    test = {c["id"] for c in dataset["cases"] if c["split"] == "test"}
    assert dev and test and not dev & test
    assert {"no_accents", "abbreviation", "paraphrase", "multi_source", "unanswerable", "distractor"} <= {
        tag for c in dataset["cases"] for tag in c["tags"]
    }


def test_demo_configuration_ignores_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("VECTOR_STORE_PROVIDER", "qdrant")
    settings = demo_settings(tmp_path, False)
    assert settings.llm_provider == "mock"
    assert settings.vector_store_provider == "memory"
    assert settings.metadata_db_path.is_relative_to(tmp_path)


def test_bad_top_k_is_rejected():
    with pytest.raises(ValueError, match="top_k"):
        score_retrieval([], {"relevance": {}, "evidence": {}}, 0)


def test_empty_metrics_do_not_invent_perfect_results():
    case = {"relevance": {"a.md": 1}, "evidence": {"a.md": ["evidence"]}}
    assert score_retrieval([], case, 5) == {"recall_at_k": 0, "ndcg_at_k": 0, "mrr": 0, "chunk_evidence_precision": 0}
    report = evaluate_cases(None, [], "naive", 5)
    assert report["metrics"]["abstention_accuracy"] is None
    assert report["metrics"]["recall_at_k"] is None


def test_dataset_rejects_unknown_sources_and_missing_evidence(tmp_path):
    import json

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("evidence")
    dataset = {
        "schema_version": 1,
        "provenance": {"synthetic": True},
        "corpus_dir": "corpus",
        "cases": [
            {
                "id": "a",
                "split": "dev",
                "question": "q",
                "relevance": {"missing.md": 3},
                "evidence": {"missing.md": ["evidence"]},
            }
        ],
    }
    path = tmp_path / "data.json"
    path.write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match="source"):
        load_dataset(path)
    dataset["cases"][0]["relevance"] = {"a.md": 3}
    dataset["cases"][0]["evidence"] = {}
    path.write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match="Evidence"):
        load_dataset(path)


def test_isolated_comparison_with_hostile_environment(monkeypatch, tmp_path):
    from app.evaluation.benchmark import run_comparison

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "must-not-exist"))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("VECTOR_STORE_PROVIDER", "qdrant")
    report = run_comparison(
        Path("data/benchmarks/rag_foundations/dataset.json"), "test", ["naive"], ["plain", "contextual"], 3
    )
    assert not (tmp_path / "must-not-exist").exists()
    assert len(report["runs"]) == 2
    assert [c["id"] for c in report["runs"][0]["cases"]] == [c["id"] for c in report["runs"][1]["cases"]]
    for run in report["runs"]:
        assert run["config"]["llm_provider"] == "mock"
        assert not Path(run["config"]["data_dir"]).exists()
        assert run["metrics"]["unanswerable_count"] == 3


def test_latency_percentiles_use_linear_interpolation():
    from app.evaluation.benchmark import percentile

    assert percentile([40, 10, 30, 20], 0.5) == 25
    assert percentile([40, 10, 30, 20], 0.95) == pytest.approx(38.5)
    assert percentile([], 0.95) is None


def test_cli_invalid_top_k_fails_before_creating_output(tmp_path):
    import subprocess
    import sys

    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.compare_rag",
            "--dataset",
            "missing.json",
            "--split",
            "dev",
            "--top-k",
            "0",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--top-k must be positive" in result.stderr
    assert not output.exists()
