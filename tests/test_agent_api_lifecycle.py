from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_trace_get_and_cancel(tmp_path):
    client = TestClient(
        create_app(Settings(data_dir=tmp_path, index_path=tmp_path / "v", metadata_db_path=tmp_path / "m"))
    )
    result = client.post("/agent/run", json={"question": "Hemoglobin?"})
    trace_id = result.json()["trace"]["trace_id"]
    assert client.get("/agent/" + trace_id).status_code == 200
    assert client.post("/agent/" + trace_id + "/cancel").status_code == 200
    assert client.get("/agent/missing").status_code == 404


def test_idempotency_key_returns_same_trace(tmp_path):
    client = TestClient(
        create_app(Settings(data_dir=tmp_path, index_path=tmp_path / "v", metadata_db_path=tmp_path / "m"))
    )
    first = client.post("/agent/run", json={"question": "Hemoglobin?", "idempotency_key": "same-key"}).json()
    second = client.post("/agent/run", json={"question": "Hemoglobin?", "idempotency_key": "same-key"}).json()
    assert first["trace"]["trace_id"] == second["trace"]["trace_id"]


def test_management_api_replays_answers_and_exposes_confirmation(tmp_path):
    with TestClient(
        create_app(Settings(data_dir=tmp_path, index_path=tmp_path / "v", metadata_db_path=tmp_path / "m"))
    ) as client:
        capabilities = client.get("/agent/capabilities")
        assert capabilities.status_code == 200
        assert capabilities.json()["external_ingestion_enabled"] is False
        body = {"question": "Hemoglobin?", "idempotency_key": "api-replay"}
        first = client.post("/agent/run", json=body).json()
        fetched = client.get("/agent/" + first["trace"]["trace_id"]).json()
        assert fetched["answer"] == first["answer"] and fetched["answer"]
        assert client.post("/agent/run", json={**body, "question": "Different question?"}).status_code == 409
        assert client.post("/agent/" + first["trace"]["trace_id"] + "/resume").status_code == 409
        proposal = client.post(
            "/agent/source-proposals",
            json={"url": "https://example.org/lesson", "request": {"question": "Hemoglobin?"}},
        )
        assert proposal.status_code == 200
        pending = proposal.json()
        path = "/agent/" + pending["trace"]["trace_id"] + "/confirm"
        approval = {
            "token": pending["pending_action"]["confirmation_token"],
            "plan_hash": pending["pending_action"]["plan_hash"],
            "approve": True,
        }
        assert client.post(path, json=approval).status_code == 403
        denied = client.post(path, json={**approval, "approve": False})
        assert denied.json()["trace"]["status"] == "cancelled"
        assert client.post(path, json=approval).status_code == 409
        assert client.post("/agent/missing/resume").status_code == 404
        invalid = client.post(
            "/agent/source-proposals", json={"url": "http://127.0.0.1/private", "request": {"question": "Hemoglobin?"}}
        )
        assert invalid.status_code == 400
