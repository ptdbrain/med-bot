"""The end-to-end smoke must catch answers that look fine at the HTTP level; readiness must cover the index."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.safety.policy import MEDICAL_DISCLAIMER
from scripts.smoke_rag import check_answer_payload, check_refusal_payload, run_smoke

ROOT = Path(__file__).resolve().parents[1]
GOOD = {
    "answer": f"1. Câu trả lời ngắn gọn:\nThận lọc 180 lít [1].\n\n4. Cảnh báo y tế:\n{MEDICAL_DISCLAIMER}",
    "sources": [{"source_id": 1, "chunk_id": "c1", "page_number": 1}],
    "mode_used": "rerank",
    "validation": {"status": "valid"},
}


def test_smoke_requires_nonempty_answer():
    errors = check_answer_payload({"answer": "", "sources": [], "mode_used": "rerank"})
    assert "empty_answer" in errors


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({**GOOD, "answer": GOOD["answer"].replace("[1]", "[99]")}, "invalid_citation:99"),
        ({**GOOD, "answer": "<think>reasoning only</think>"}, "reasoning_leak"),
        ({**GOOD, "sources": []}, "missing_evidence"),
        ({**GOOD, "answer": GOOD["answer"].replace(MEDICAL_DISCLAIMER, "")}, "missing_disclaimer"),
        ({**GOOD, "validation": {"status": "failed"}}, "validation_failed"),
    ],
)
def test_smoke_catches_answers_that_only_look_successful(payload, error):
    assert error in check_answer_payload(payload)


def test_a_good_answer_passes_and_the_expected_page_is_checked():
    assert check_answer_payload(GOOD, expected_pages={1}) == []
    assert "wrong_page" in check_answer_payload(GOOD, expected_pages={2})


def test_refusals_must_have_no_citations():
    refusal = {"answer": f"{INSUFFICIENT_CONTEXT_MESSAGE}\n\n{MEDICAL_DISCLAIMER}", "sources": []}
    assert check_refusal_payload(refusal) == []
    assert "cited_sources_in_refusal" in check_refusal_payload({**refusal, "sources": [{"chunk_id": "c1"}]})
    assert "not_a_refusal" in check_refusal_payload(GOOD)


def test_ready_fails_when_the_active_index_was_built_with_another_embedding(tmp_path):
    from app.main import create_app
    from tests.rag_helpers import index_settings

    settings = index_settings(tmp_path, ingest_worker_enabled=False)
    client = TestClient(create_app(settings))
    assert client.get("/health").status_code == 200
    # Another process activates a generation embedded with a different model while the API keeps running.
    with closing(sqlite3.connect(settings.metadata_db_path)) as connection:
        row = connection.execute("SELECT manifest_json FROM index_generations WHERE state = 'active'").fetchone()
        changed = row[0].replace('"embedding_fingerprint": "', '"embedding_fingerprint": "other-model:')
        connection.execute("UPDATE index_generations SET manifest_json = ? WHERE state = 'active'", (changed,))
        connection.commit()

    ready = client.get("/ready")

    assert client.get("/health").status_code == 200
    assert ready.status_code == 503
    assert any(check["name"] == "index_manifest" and check["status"] == "error" for check in ready.json()["checks"])


def test_smoke_runs_end_to_end_against_the_api(tmp_path):
    from app.main import create_app
    from scripts.build_rag_fixtures import build_fixtures
    from tests.rag_helpers import index_settings

    fixtures = tmp_path / "fixtures"
    build_fixtures(ROOT / "tests/fixtures/rag/source", fixtures, only=["vi_ho_hap", "en_action_potential"])
    app = create_app(index_settings(tmp_path / "data", ingest_worker_enabled=False))
    client = TestClient(app)

    class Session:
        """requests-like adapter: runs the ingest worker between polls (the test app has no worker thread)."""

        def request(self, method, url, timeout=None, **kwargs):
            if method == "GET" and "/ingest/jobs/" in url:
                app.state.ingest_worker.run_once()
            return client.request(method, url.replace("http://smoke.test", ""), **kwargs)

    report = run_smoke(
        "http://smoke.test",
        fixtures,
        manifest_path=ROOT / "evaluation/corpus/manifest.json",
        session=Session(),
        poll_seconds=0,
    )

    steps = {step["name"]: step for step in report["steps"]}
    assert steps["empty_corpus_refusal"]["status"] == "PASS"
    assert steps["ingest_text_pdf"]["status"] == "PASS"
    assert steps["ingest_scan_pdf"]["status"] in {"PASS", "WARN"}  # mock OCR cannot read scans: needs_review
    assert steps["search_vi"]["status"] == "PASS" and steps["search_en"]["status"] == "PASS"
    assert steps["answer_with_page"]["status"] == "PASS"
    assert steps["irrelevant_refusal"]["status"] == "PASS"
    assert steps["emergency_short_circuit"]["status"] == "PASS"
    assert steps["replace_keeps_other_documents"]["status"] == "PASS"
    assert steps["delete"]["status"] == "PASS"
    assert steps["crash_resume"]["status"] == "NOT_RUN"
    assert report["status"] == "PASS"
    assert "Thể tích khí lưu thông" not in str(report)  # no document text in the smoke report


def test_scale_benchmark_builds_bm25_once_per_epoch_not_per_request(tmp_path, monkeypatch):
    from scripts.benchmark_scale import run_scale

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    report = run_scale(300, tmp_path / "scale.json", per_document=100, queries=30)

    assert report["chunks_indexed"] >= 300  # plus one title chunk per document
    assert report["bm25_builds_during_queries"] <= 1
    assert report["retrieval"]["rerank"]["warm_runs"] == 30
    assert report["retrieval"]["hybrid"]["synthetic_hit_at_5"].split("/")[0] != "0"


def test_reset_only_removes_a_demo_index_and_needs_confirmation(tmp_path):

    from app.rag.service import RAGService
    from scripts.reset_demo_data import reset
    from tests.rag_helpers import index_settings

    settings = index_settings(tmp_path)
    RAGService(settings).ingest_file("a.md", b"Hemoglobin carries oxygen.")
    with pytest.raises(SystemExit, match="--yes"):
        reset(settings.data_dir, confirm=False)
    assert settings.metadata_db_path.exists()

    real = tmp_path / "real"
    (real / "indexes").mkdir(parents=True)
    with closing(sqlite3.connect(real / "indexes" / "metadata.db")) as connection:
        connection.execute("CREATE TABLE index_generations (state TEXT, manifest_json TEXT)")
        connection.execute(
            "INSERT INTO index_generations VALUES ('active', ?)",
            ('{"embedding_fingerprint": "sentence-transformers:BAAI/bge-m3:normalized"}',),
        )
        connection.commit()
    with pytest.raises(SystemExit, match="Refusing"):
        reset(real, confirm=True)
    assert (real / "indexes" / "metadata.db").exists()

    removed = reset(settings.data_dir, confirm=True)
    assert settings.metadata_db_path in removed and not settings.metadata_db_path.exists()
