"""Structured logs and Prometheus metrics. Question text may be health data: it must never reach a log line."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient

from app.main import create_app
from app.security.api_keys import ApiKeyStore
from app.utils.logging import JsonFormatter, configure_logging
from tests.rag_helpers import index_settings

SECRET = "SECRET-QUESTION-TEXT"


def secured(tmp_path, **overrides):
    store = ApiKeyStore(tmp_path / "keys.json")
    user, admin = store.create("alice", "user"), store.create("root", "admin")
    settings = index_settings(
        tmp_path, auth_mode="api_key", api_keys_file=tmp_path / "keys.json", ingest_worker_enabled=False, **overrides
    )
    return create_app(settings), {"Authorization": f"Bearer {user}"}, {"Authorization": f"Bearer {admin}"}


def metric_value(text: str, series: str) -> float | None:
    for line in text.splitlines():
        if line.startswith(series + " "):
            return float(line.rsplit(" ", 1)[1])
    return None


def test_the_json_formatter_writes_one_object_per_record_with_extras():
    record = logging.LogRecord("medtutor.access", logging.INFO, __file__, 1, "request %s", ("done",), None)
    record.status = 200

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "INFO" and payload["logger"] == "medtutor.access"
    assert payload["message"] == "request done" and payload["status"] == 200 and "time" in payload


def test_configuring_logging_twice_keeps_a_single_handler_of_ours():
    configure_logging("json")
    configure_logging("json")

    ours = [h for h in logging.getLogger().handlers if getattr(h, "name", "") == "medtutor"]

    assert len(ours) == 1 and isinstance(ours[0].formatter, JsonFormatter)
    configure_logging("text")
    assert not isinstance(ours[0].formatter, JsonFormatter)


def test_the_access_log_names_the_route_status_and_key_but_never_the_question(tmp_path, caplog):
    app, user, _ = secured(tmp_path)
    client = TestClient(app)

    with caplog.at_level(logging.INFO, logger="medtutor.access"):
        client.get(f"/retrieve?query={SECRET}", headers=user)
        client.post("/chat", json={"question": SECRET, "rag_mode": "naive", "top_k": 3}, headers=user)
        client.get("/documents/some-id/raw", headers=user)

    records = [r for r in caplog.records if r.name == "medtutor.access"]
    assert len(records) == 3
    assert {r.route for r in records} == {"/retrieve", "/chat", "/documents/{doc_id}/raw"}
    assert all(r.key_id == "alice" and r.duration_ms >= 0 and r.request_id for r in records)
    assert [r.status for r in records] == [200, 200, 404]
    # The HTTP test client logs its own request lines; only the application's records count here.
    everything = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records if not r.name.startswith("httpx"))
    assert SECRET not in everything


def test_metrics_count_requests_by_route_template_and_status(tmp_path):
    app, user, admin = secured(tmp_path)
    client = TestClient(app)
    client.get("/documents", headers=user)
    client.get("/documents", headers=user)
    client.get("/documents/abc/raw", headers=user)
    client.get("/documents/def/raw", headers=user)

    text = client.get("/metrics", headers=admin).text

    assert metric_value(text, 'medtutor_http_requests_total{method="GET",route="/documents",status="200"}') == 2.0
    assert (
        metric_value(text, 'medtutor_http_requests_total{method="GET",route="/documents/{doc_id}/raw",status="404"}')
        == 2.0
    )
    assert "medtutor_http_request_duration_seconds_bucket" in text


def test_unmatched_paths_share_one_label_value_so_scanners_cannot_grow_the_metrics(tmp_path):
    app, _, admin = secured(tmp_path)
    client = TestClient(app)
    for index in range(5):
        client.get(f"/wp-admin/{index}.php")

    text = client.get("/metrics", headers=admin).text

    assert metric_value(text, 'medtutor_http_requests_total{method="GET",route="<unmatched>",status="404"}') == 5.0
    assert "wp-admin" not in text


def test_metrics_need_an_admin_key(tmp_path):
    app, user, admin = secured(tmp_path)
    client = TestClient(app)

    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=user).status_code == 403
    assert client.get("/metrics", headers=admin).status_code == 200
    assert client.get("/metrics", headers=admin).headers["content-type"].startswith("text/plain")


def test_auth_failures_and_rate_limit_rejections_are_counted(tmp_path):
    app, user, admin = secured(tmp_path, rate_limit_chat_per_minute=1)
    client = TestClient(app)
    client.get("/documents", headers={"Authorization": "Bearer mt_wrong"})
    chat = {"question": "Hemoglobin?", "rag_mode": "naive", "top_k": 3}
    client.post("/chat", json=chat, headers=user)
    client.post("/chat", json=chat, headers=user)

    text = client.get("/metrics", headers=admin).text

    assert metric_value(text, "medtutor_auth_failures_total") == 1.0
    assert metric_value(text, 'medtutor_rate_limited_total{bucket="chat"}') == 1.0


def test_chat_outcomes_are_counted_without_the_text(tmp_path):
    app, user, admin = secured(tmp_path)
    client = TestClient(app)
    client.post(
        "/chat", json={"question": "Tôi bị đau ngực dữ dội và khó thở", "rag_mode": "naive", "top_k": 3}, headers=user
    )
    client.post(
        "/chat", json={"question": "Không có tài liệu nào để trả lời", "rag_mode": "naive", "top_k": 3}, headers=user
    )

    text = client.get("/metrics", headers=admin).text

    assert metric_value(text, 'medtutor_chat_outcomes_total{outcome="safety"}') == 1.0
    assert metric_value(text, 'medtutor_chat_outcomes_total{outcome="refused"}') == 1.0
    assert "đau ngực" not in text


def test_ingest_jobs_by_state_and_index_size_are_exposed_at_scrape_time(tmp_path):
    app, _, admin = secured(tmp_path)
    app.state.ingest_jobs.create(kind="document", filename="a.md", payload_path="x", sha256="0", size=1)
    app.state.ingest_jobs.create(kind="document", filename="b.md", payload_path="y", sha256="1", size=1)
    client = TestClient(app)

    text = client.get("/metrics", headers=admin).text

    assert metric_value(text, 'medtutor_ingest_jobs{state="queued"}') == 2.0
    assert metric_value(text, "medtutor_index_chunks") == 0.0


def test_two_applications_in_one_process_do_not_share_or_clash_on_metrics(tmp_path):
    first, _, admin_one = secured(tmp_path / "one")
    second, _, admin_two = secured(tmp_path / "two")
    TestClient(first).get("/documents", headers=admin_one)

    text = TestClient(second).get("/metrics", headers=admin_two).text

    assert metric_value(text, 'medtutor_http_requests_total{method="GET",route="/documents",status="200"}') is None
