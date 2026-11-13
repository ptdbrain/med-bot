"""Durable ingest jobs: state machine, worker leases, partial extraction review, cancel/retry and the HTTP API."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.jobs.ingest_jobs import (
    IngestJobStore,
    IngestWorker,
    assess_partial,
    classify_error,
    require_transition,
)
from app.main import create_app
from app.rag.service import RAGService
from app.retrieval.publication import IndexPublisher
from tests.pdf_fixtures import build_pdf, scan_page, text_page
from tests.rag_helpers import SimulatedCrash, index_settings
from tests.test_pdf_extraction import FakeOCR

TEXT_PDF = build_pdf([text_page("Hemoglobin carries oxygen in red blood cells."), text_page("Second page notes.")])


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def settings_for(root: Path, **overrides):
    return index_settings(root, ocr_pdf_dpi=72, ingest_worker_enabled=False, **overrides)


def make_client(root: Path, ocr=None, **overrides):
    settings = settings_for(root, **overrides)
    service = RAGService(settings, ocr_provider=ocr if ocr is not None else FakeOCR())
    app = create_app(settings, rag_service=service)
    return TestClient(app), app


def submit(client, name: str, content: bytes, kind: str = "document", **form):
    data = {"kind": kind, **{key: str(value).lower() for key, value in form.items()}}
    return client.post("/ingest/jobs", files={"file": (name, content, "application/octet-stream")}, data=data)


def run_all(app) -> None:
    while app.state.ingest_worker.run_once():
        pass


# --- state machine ------------------------------------------------------------------------------------------


def test_terminal_job_cannot_return_to_embedding():
    with pytest.raises(ValueError):
        require_transition("completed", "embedding")


def test_transitions_follow_the_pipeline_and_completion_needs_publishing():
    for current, new in [
        ("queued", "extracting"),
        ("extracting", "chunking"),
        ("chunking", "embedding"),
        ("embedding", "publishing"),
        ("publishing", "completed"),
        ("extracting", "needs_review"),
        ("needs_review", "queued"),
        ("failed", "queued"),
        ("embedding", "cancelled"),
    ]:
        require_transition(current, new)
    for current, new in [
        ("embedding", "completed"),
        ("queued", "completed"),
        ("publishing", "cancelled"),
        ("cancelled", "queued"),
        ("embedding", "queued"),
    ]:
        with pytest.raises(ValueError):
            require_transition(current, new)
    require_transition("embedding", "queued", recovery=True)


# --- store, leases and workers ------------------------------------------------------------------------------


def test_expired_lease_is_reclaimed_by_another_worker(tmp_path):
    clock = Clock()
    store = IngestJobStore(tmp_path / "jobs.db", clock=clock)
    job = store.create(kind="document", filename="a.md", payload_path=str(tmp_path / "a.md"), sha256="x", size=1)

    claimed = store.claim("worker-a", lease_seconds=30)
    store.transition(job["job_id"], "extracting", worker_id="worker-a")
    assert store.claim("worker-b", lease_seconds=30) is None
    clock.now += 31
    reclaimed = store.claim("worker-b", lease_seconds=30)

    assert claimed["job_id"] == reclaimed["job_id"] == job["job_id"]
    assert reclaimed["status"] == "queued" and reclaimed["attempts"] == 2
    with pytest.raises(ValueError, match="lease"):
        store.transition(job["job_id"], "extracting", worker_id="worker-a")


def test_job_runs_through_every_stage_in_order_and_completes_after_publish(tmp_path):
    client, app = make_client(tmp_path)
    seen: list[str] = []
    original = app.state.ingest_jobs.transition

    def record(job_id, status, **fields):
        seen.append(status)
        return original(job_id, status, **fields)

    created = submit(client, "notes.pdf", TEXT_PDF)
    with patch.object(app.state.ingest_jobs, "transition", side_effect=record):
        run_all(app)
    job = client.get(f"/ingest/jobs/{created.json()['job_id']}").json()

    assert created.status_code == 202 and created.json()["status"] == "queued"
    assert seen == ["extracting", "chunking", "embedding", "publishing", "completed"]
    assert job["status"] == "completed"
    assert job["progress"]["pages_done"] == job["progress"]["pages_total"] == 2
    assert job["progress"]["vectors_done"] == job["progress"]["vectors_total"] >= 1
    assert job["report"]["revision_id"] == job["doc_id"]
    assert job["report"]["extraction"]["text_pages"] == 2
    assert [doc["doc_id"] for doc in client.get("/documents").json()["documents"]] == [job["doc_id"]]
    assert not (tmp_path / "jobs" / job["job_id"]).exists()


def test_worker_thread_processes_jobs_in_the_background(tmp_path):
    settings = index_settings(tmp_path, ocr_pdf_dpi=72, ingest_worker_enabled=True)
    service = RAGService(settings, ocr_provider=FakeOCR())
    with TestClient(create_app(settings, rag_service=service)) as client:
        job_id = submit(client, "notes.pdf", TEXT_PDF).json()["job_id"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            job = client.get(f"/ingest/jobs/{job_id}").json()
            if job["status"] in {"completed", "failed", "needs_review", "cancelled"}:
                break
            time.sleep(0.05)
        hits = client.get("/retrieve", params={"query": "Hemoglobin oxygen", "rag_mode": "hybrid"}).json()

    assert job["status"] == "completed", job
    assert hits["results"]


def test_idempotency_key_returns_the_same_job(tmp_path):
    client, _ = make_client(tmp_path)
    headers = {"Idempotency-Key": "upload-123"}
    files = {"file": ("notes.pdf", TEXT_PDF, "application/pdf")}

    first = client.post("/ingest/jobs", files=files, data={"kind": "document"}, headers=headers)
    second = client.post("/ingest/jobs", files=files, data={"kind": "document"}, headers=headers)

    assert first.json()["job_id"] == second.json()["job_id"]
    assert len(client.get("/ingest/jobs").json()["jobs"]) == 1


def test_crashed_worker_job_is_resumed_without_duplicates(tmp_path):
    clock = Clock()
    client, app = make_client(tmp_path)
    app.state.ingest_jobs.clock = clock
    job_id = submit(client, "notes.pdf", TEXT_PDF).json()["job_id"]

    with (
        patch.object(IndexPublisher, "verify", side_effect=SimulatedCrash("worker died")),
        pytest.raises(SimulatedCrash),
    ):
        app.state.ingest_worker.run_once()
    assert client.get(f"/ingest/jobs/{job_id}").json()["status"] == "embedding"

    clock.now += 10_000
    restarted = RAGService(app.state.rag_service.settings, ocr_provider=FakeOCR())
    worker = IngestWorker(restarted, app.state.ingest_jobs, jobs_dir=tmp_path / "jobs", worker_id="worker-2")
    assert worker.run_once() == job_id

    job = client.get(f"/ingest/jobs/{job_id}").json()
    assert job["status"] == "completed" and job["attempts"] == 2
    store = restarted.metadata_store
    assert list(store.revision_states().values()) == ["published"]
    assert restarted.vector_store.store.existing_chunk_ids() == store.known_chunk_ids()


# --- partial extraction ---------------------------------------------------------------------------------------


def test_failed_page_stops_at_review_and_publish_anyway_records_provenance(tmp_path):
    client, app = make_client(tmp_path, ocr=FakeOCR(fail_pages={2}))
    content = build_pdf([text_page("Insulin lowers blood glucose."), scan_page()])
    job_id = submit(client, "insulin.pdf", content).json()["job_id"]

    run_all(app)
    review = client.get(f"/ingest/jobs/{job_id}").json()

    assert review["status"] == "needs_review"
    assert review["warnings"][0]["code"] == "pages_failed"
    assert review["warnings"][0]["pages"] == [2]
    assert review["report"]["extraction"]["failed_pages"] == [2]
    assert client.get("/documents").json()["documents"] == []

    retried = client.post(f"/ingest/jobs/{job_id}/retry", json={"allow_partial": True})
    run_all(app)
    done = client.get(f"/ingest/jobs/{job_id}").json()
    [document] = client.get("/documents").json()["documents"]

    assert retried.status_code == 202
    assert done["status"] == "completed" and done["allow_partial"] is True
    assert document["metadata"]["partial_publication"]["pages"] == [2]
    assert document["metadata"]["partial_publication"]["reasons"] == ["pages_failed"]


def test_replacement_with_fewer_usable_pages_needs_review(tmp_path):
    client, app = make_client(tmp_path)
    full = build_pdf([text_page("Page one text."), text_page("Page two text."), text_page("Page three text.")])
    shorter = build_pdf([text_page("Page one text."), text_page("Page two text.")])
    submit(client, "lecture.pdf", full)
    run_all(app)
    job_id = submit(client, "lecture.pdf", shorter).json()["job_id"]

    run_all(app)
    job = client.get(f"/ingest/jobs/{job_id}").json()

    assert job["status"] == "needs_review"
    assert job["warnings"][0]["code"] == "pages_lost"
    assert "3" in job["warnings"][0]["message"] and "2" in job["warnings"][0]["message"]
    [active] = client.get("/documents").json()["documents"]
    assert active["metadata"]["page_count"] == 3


def test_document_without_any_text_always_fails(tmp_path):
    client, app = make_client(tmp_path, ocr=FakeOCR(fail_pages={1}))
    job_id = submit(client, "scan.pdf", build_pdf([scan_page()]), allow_partial=True).json()["job_id"]

    run_all(app)
    job = client.get(f"/ingest/jobs/{job_id}").json()

    assert job["status"] == "failed"
    assert job["error"]["code"] == "no_usable_text"
    assert job["error"]["stage"] == "extracting"
    assert job["error"]["retryable"] is False


def test_assess_partial_reports_failed_and_lost_pages():
    summary = {"pages": 4, "blank_pages": 1, "failed_pages": [3]}
    previous = {"pages": 5, "blank_pages": 0, "failed_pages": []}

    issues = assess_partial(summary, previous)

    assert [issue["code"] for issue in issues] == ["pages_failed", "pages_lost"]
    assert assess_partial({"pages": 2, "blank_pages": 0, "failed_pages": []}, None) == []
    assert assess_partial(None, None) == []


# --- cancel, retry, errors --------------------------------------------------------------------------------------


def test_cancel_queued_job_and_reject_cancel_of_finished_job(tmp_path):
    client, app = make_client(tmp_path)
    job_id = submit(client, "notes.pdf", TEXT_PDF).json()["job_id"]

    cancelled = client.post(f"/ingest/jobs/{job_id}/cancel")
    run_all(app)

    assert cancelled.status_code == 202 and cancelled.json()["status"] == "cancelled"
    assert client.post(f"/ingest/jobs/{job_id}/cancel").status_code == 409
    assert client.post(f"/ingest/jobs/{job_id}/retry").status_code == 409
    assert client.get("/documents").json()["documents"] == []


def test_cancel_during_embedding_stops_at_a_checkpoint_without_publishing(tmp_path):
    client, app = make_client(tmp_path, dense_write_batch_size=1)
    content = b"# One\n\nFirst section text.\n\n# Two\n\nSecond section text."
    job_id = submit(client, "notes.md", content).json()["job_id"]
    store = app.state.ingest_jobs
    original = store.progress

    def cancel_midway(job, worker_id, **counts):
        if counts.get("vectors_done") == 1:
            store.request_cancel(job)
        return original(job, worker_id, **counts)

    with patch.object(store, "progress", side_effect=cancel_midway):
        run_all(app)
    job = client.get(f"/ingest/jobs/{job_id}").json()

    assert job["status"] == "cancelled"
    assert client.get("/documents").json()["documents"] == []
    metadata = app.state.rag_service.metadata_store
    assert metadata.revision_states() == {}
    assert app.state.rag_service.vector_store.store.existing_chunk_ids() == set()


def test_provider_timeout_is_retryable_and_retry_succeeds(tmp_path):
    client, app = make_client(tmp_path)
    job_id = submit(client, "notes.pdf", TEXT_PDF).json()["job_id"]

    with patch.object(IndexPublisher, "index", side_effect=TimeoutError("embedding service timed out")):
        run_all(app)
    failed = client.get(f"/ingest/jobs/{job_id}").json()
    client.post(f"/ingest/jobs/{job_id}/retry")
    run_all(app)
    done = client.get(f"/ingest/jobs/{job_id}").json()

    assert failed["status"] == "failed"
    assert failed["error"] == {
        "code": "provider_timeout",
        "stage": "embedding",
        "message": "embedding service timed out",
        "retryable": True,
        "provider": None,
    }
    assert done["status"] == "completed" and done["attempts"] == 2
    assert len(client.get("/documents").json()["documents"]) == 1


def test_classify_error_separates_bad_input_from_provider_failures():
    from app.ingestion.errors import ExtractionError

    bad = classify_error(ExtractionError("invalid_pdf", "Tệp PDF hỏng."), "extracting")
    down = classify_error(ConnectionError("refused"), "embedding")

    assert bad["code"] == "invalid_pdf" and bad["retryable"] is False
    assert down["code"] == "provider_unavailable" and down["retryable"] is True


def test_two_jobs_for_the_same_document_publish_in_order(tmp_path):
    client, app = make_client(tmp_path)
    first = submit(client, "notes.md", b"Alphaenzyme first version.").json()["job_id"]
    second = submit(client, "notes.md", b"Betaenzyme second version.").json()["job_id"]

    run_all(app)
    jobs = {job_id: client.get(f"/ingest/jobs/{job_id}").json() for job_id in (first, second)}
    [active] = client.get("/documents").json()["documents"]

    assert {job["status"] for job in jobs.values()} == {"completed"}
    assert active["doc_id"] == jobs[second]["doc_id"]
    assert jobs[second]["report"]["previous_revision_id"] == jobs[first]["doc_id"]


# --- upload checks ------------------------------------------------------------------------------------------------


def test_oversized_upload_is_rejected_before_the_form_is_read(tmp_path):
    client, _ = make_client(tmp_path, max_upload_bytes=1_000)

    # Far above the limit: refused from the Content-Length header, before the multipart body is parsed.
    with patch("starlette.requests.Request.form", side_effect=AssertionError("form parsed")):
        response = client.post(
            "/ingest/jobs", content=b"x" * 200_000, headers={"Content-Type": "multipart/form-data; boundary=x"}
        )
    # Within the multipart allowance but the file itself is too large: refused while it is staged.
    streamed = submit(client, "big.md", b"a" * 1_500)

    assert response.status_code == 413
    assert streamed.status_code == 413
    assert client.get("/ingest/jobs").json()["jobs"] == []
    assert not any((tmp_path / "jobs").glob("*/*"))


def test_unsupported_type_and_wrong_magic_bytes_are_rejected(tmp_path):
    client, _ = make_client(tmp_path)

    wrong = submit(client, "notes.pdf", b"plain text pretending to be a PDF")
    unsupported = submit(client, "notes.exe", b"MZ")
    image = submit(client, "scan.png", b"GIF89a....", kind="image")
    good_image = submit(client, "scan.png", b"\x89PNG\r\n\x1a\n" + b"0" * 32, kind="image")

    assert wrong.status_code == 400 and "PDF" in wrong.json()["detail"]
    assert unsupported.status_code == 400
    assert image.status_code == 400
    assert good_image.status_code == 202


# --- legacy endpoint, raw files, sample corpus ----------------------------------------------------------------------


def test_legacy_file_endpoint_adds_a_report_with_partial_issues(tmp_path):
    client, _ = make_client(tmp_path, ocr=FakeOCR(fail_pages={2}))
    content = build_pdf([text_page("Insulin lowers blood glucose."), scan_page()])

    response = client.post("/ingest/file", files={"file": ("insulin.pdf", content, "application/pdf")})

    assert response.status_code == 200
    report = response.json()["report"]
    assert report["status"] == "published"
    assert report["issues"][0]["code"] == "pages_failed"


def test_raw_file_is_served_by_document_id_only_from_the_raw_folder(tmp_path):
    from app.schemas.document import Document

    client, app = make_client(tmp_path)
    job_id = submit(client, "notes.pdf", TEXT_PDF).json()["job_id"]
    run_all(app)
    doc_id = client.get(f"/ingest/jobs/{job_id}").json()["doc_id"]
    outside = app.state.rag_service.pipeline.ingest_document(
        Document("x", "hosts", str(tmp_path / "outside.md"), "md", "Gammaenzyme outside the raw folder.")
    )
    (tmp_path / "outside.md").write_text("secret")

    served = client.get(f"/documents/{doc_id}/raw")

    assert served.status_code == 200 and served.content == TEXT_PDF
    assert served.headers["content-type"] == "application/pdf"
    assert client.get(f"/documents/{outside.doc_id}/raw").status_code == 404
    assert client.get("/documents/unknown/raw").status_code == 404


def test_sample_corpus_is_enqueued_for_an_empty_library(tmp_path):
    sample = tmp_path / "sample"
    sample.mkdir()
    (sample / "stroke.md").write_text("# FAST\n\nFace Arm Speech Time.", encoding="utf-8")
    (sample / "notes.bin").write_bytes(b"\x00\x01")
    client, app = make_client(tmp_path, sample_data_dir=sample)

    response = client.post("/ingest/jobs/sample")
    run_all(app)

    assert response.status_code == 202
    assert [job["filename"] for job in response.json()["jobs"]] == ["stroke.md"]
    assert [doc["title"] for doc in client.get("/documents").json()["documents"]] == ["stroke"]


def test_chat_sources_carry_document_id_and_page_label(tmp_path):
    client, app = make_client(tmp_path)
    submit(client, "notes.pdf", TEXT_PDF)
    run_all(app)

    response = client.post("/chat", json={"question": "Hemoglobin carries oxygen?", "rag_mode": "hybrid", "top_k": 3})
    source = response.json()["sources"][0]

    assert source["doc_id"].startswith("pdf-")
    assert "page_label" in source


# --- directory CLI and OCR cache ---------------------------------------------------------------------------------


def test_directory_plan_lists_eligible_files_and_skips_unchanged(tmp_path):
    from scripts.ingest_directory import enqueue_directory, plan_directory

    folder = tmp_path / "incoming"
    (folder / "nested").mkdir(parents=True)
    (folder / "notes.md").write_text("Alphaenzyme notes.", encoding="utf-8")
    (folder / "lecture.pdf").write_bytes(TEXT_PDF)
    (folder / "fake.pdf").write_bytes(b"not a pdf")
    (folder / "run.exe").write_bytes(b"MZ")
    (folder / "nested" / "deep.md").write_text("Deep file.", encoding="utf-8")
    settings = settings_for(tmp_path)

    plan = plan_directory(folder, settings)
    assert [item["name"] for item in plan["eligible"]] == ["lecture.pdf", "notes.md"]
    assert {item["name"]: item["reason"] for item in plan["skipped"]} == {
        "fake.pdf": "signature_mismatch",
        "run.exe": "unsupported_type",
    }
    assert [item["name"] for item in plan_directory(folder, settings, recursive=True)["eligible"]] == [
        "lecture.pdf",
        "deep.md",
        "notes.md",
    ]

    report = enqueue_directory(folder, settings)
    service = RAGService(settings, ocr_provider=FakeOCR())
    worker = IngestWorker(
        service, IngestJobStore(settings.data_dir / "indexes" / "ingest_jobs.db"), jobs_dir=tmp_path / "jobs"
    )
    while worker.run_once():
        pass
    again = plan_directory(folder, settings)

    assert len(report["jobs"]) == 2
    assert [item["name"] for item in again["eligible"]] == []
    assert {item["name"]: item["reason"] for item in again["skipped"]}["notes.md"] == "unchanged"
    assert json.loads(json.dumps(report))  # machine-readable


def test_ocr_cache_reuses_results_and_respects_the_engine_revision(tmp_path):
    from app.ingestion.ocr.cache import CachingOCRProvider

    inner = FakeOCR()
    cached = CachingOCRProvider(inner, tmp_path / "ocr")
    image = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + b"\x00\x00\x00\x10\x00\x00\x00\x10" + b"rest"

    first = cached.recognize(image, page_number=1)
    second = CachingOCRProvider(inner, tmp_path / "ocr").recognize(image, page_number=1)
    inner.revision = "fake-2"
    cached.recognize(image, page_number=1)

    assert first == second
    assert len(inner.calls) == 2
    assert cached.name == inner.name and cached.revision == "fake-2"
