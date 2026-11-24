"""Document groups: a learner key sees public documents and those of its groups; an admin sees everything.

The filter runs inside the stores (before top-k), so a restricted document never reaches retrieval, chat, streaming,
the document list, the original download or the agent of a key outside its groups.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.retrieval import access_scope
from app.security.api_keys import ApiKeyError, ApiKeyStore
from tests.rag_helpers import index_settings

PUBLIC = ("public.md", "# Hemoglobin\n\nHemoglobin van chuyen oxy tu phoi den cac mo trong co the.")
SECRET = ("k64.md", "# Hemoglobin K64\n\nHemoglobin glycat hoa HbA1c phan anh duong mau trung binh ba thang.")
QUESTION = {"question": "Hemoglobin van chuyen gi va HbA1c phan anh gi?", "rag_mode": "hybrid", "top_k": 5}


def setup(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    keys = {
        "outsider": store.create("outsider", "user"),
        "student": store.create("student", "user", groups=["k64"]),
        "admin": store.create("root", "admin"),
    }
    settings = index_settings(
        tmp_path, auth_mode="api_key", api_keys_file=tmp_path / "keys.json", ingest_worker_enabled=False
    )
    app = create_app(settings)
    client = TestClient(app)
    admin = {"Authorization": f"Bearer {keys['admin']}"}
    for filename, text in (PUBLIC, SECRET):
        assert client.post("/ingest/file", headers=admin, files={"file": (filename, text.encode(), "text/markdown")})
    docs = client.get("/documents", headers=admin).json()["documents"]
    secret_id = next(doc["doc_id"] for doc in docs if doc["title"] == "k64")
    response = client.put(f"/documents/{secret_id}/access", headers=admin, json={"groups": ["k64"]})
    assert response.status_code == 200 and response.json()["groups"] == ["k64"]
    headers = {name: {"Authorization": f"Bearer {key}"} for name, key in keys.items()}
    return app, client, headers, secret_id


def cited_titles(body):
    return {source["title"] for source in body["sources"]} | {
        chunk["chunk"]["metadata"]["title"] for chunk in body["retrieved_chunks"]
    }


def test_a_key_outside_the_group_never_retrieves_the_restricted_document(tmp_path):
    _, client, headers, _ = setup(tmp_path)

    outsider = client.post("/chat", headers=headers["outsider"], json=QUESTION).json()
    student = client.post("/chat", headers=headers["student"], json=QUESTION).json()
    admin = client.post("/chat", headers=headers["admin"], json=QUESTION).json()

    assert all(title != "k64" for title in cited_titles(outsider))
    assert any(title == "k64" for title in cited_titles(student))
    assert any(title == "k64" for title in cited_titles(admin))
    assert "HbA1c" not in outsider["answer"]


def test_retrieve_and_stream_apply_the_same_filter(tmp_path):
    _, client, headers, _ = setup(tmp_path)
    params = {"query": QUESTION["question"], "rag_mode": "hybrid", "top_k": 5}

    retrieved = client.get("/retrieve", headers=headers["outsider"], params=params).json()["results"]
    with client.stream("POST", "/chat/stream", headers=headers["outsider"], json=QUESTION) as response:
        streamed = "".join(response.iter_text())

    assert retrieved and all("HbA1c" not in result["text"] for result in retrieved)
    assert "HbA1c" not in streamed and "k64" not in streamed


def test_the_document_list_and_the_original_follow_the_groups(tmp_path):
    _, client, headers, secret_id = setup(tmp_path)

    outsider_titles = [
        doc["title"] for doc in client.get("/documents", headers=headers["outsider"]).json()["documents"]
    ]
    student_titles = [doc["title"] for doc in client.get("/documents", headers=headers["student"]).json()["documents"]]

    assert outsider_titles == ["public"]
    assert "k64" in student_titles
    assert client.get(f"/documents/{secret_id}/raw", headers=headers["outsider"]).status_code in {403, 404}


def test_only_an_admin_changes_groups_and_names_are_validated(tmp_path):
    _, client, headers, secret_id = setup(tmp_path)

    assert (
        client.put(f"/documents/{secret_id}/access", headers=headers["student"], json={"groups": []}).status_code == 403
    )
    assert (
        client.put(
            f"/documents/{secret_id}/access", headers=headers["admin"], json={"groups": ["Bad Name!"]}
        ).status_code
        == 422
    )
    public = client.put(f"/documents/{secret_id}/access", headers=headers["admin"], json={"groups": []})
    assert public.status_code == 200 and public.json()["groups"] == []
    titles = [doc["title"] for doc in client.get("/documents", headers=headers["outsider"]).json()["documents"]]
    assert "k64" in titles  # back to public


def test_an_ingest_job_with_groups_is_never_public_even_for_a_moment(tmp_path):
    app, client, headers, _ = setup(tmp_path)
    form = {"kind": "document", "groups": "k65"}
    files = {"file": ("k65.md", b"# Insulin K65\n\nInsulin do te bao beta cua tuy tiet ra.", "text/markdown")}

    job = client.post("/ingest/jobs", headers=headers["admin"], data=form, files=files).json()
    app.state.ingest_worker.run_once()

    assert client.get(f"/ingest/jobs/{job['job_id']}", headers=headers["admin"]).json()["status"] == "completed"
    docs = client.get("/documents", headers=headers["admin"]).json()["documents"]
    assert next(doc for doc in docs if doc["title"] == "k65")["groups"] == ["k65"]
    titles = [doc["title"] for doc in client.get("/documents", headers=headers["student"]).json()["documents"]]
    assert "k65" not in titles


def test_the_agent_sees_only_the_documents_of_the_key(tmp_path):
    _, client, headers, _ = setup(tmp_path)

    body = client.post("/agent/run", headers=headers["outsider"], json={"question": "HbA1c phan anh gi?"}).json()

    text = json.dumps(body, ensure_ascii=False)
    assert "trung binh ba thang" not in text  # the restricted passage never reached the agent's evidence


def test_without_an_explicit_scope_an_authenticated_service_shows_only_public_documents(tmp_path):
    app, _, _, _ = setup(tmp_path)
    service = app.state.rag_service

    results = service.retrieve(QUESTION["question"], rag_mode="hybrid", top_k=5)  # e.g. a thread that lost context
    with access_scope.document_scope(None):  # admin scope: everything
        everything = service.retrieve(QUESTION["question"], rag_mode="hybrid", top_k=5)

    assert results and all("HbA1c" not in result.chunk.text for result in results)
    assert any("HbA1c" in result.chunk.text for result in everything)


def test_key_groups_are_stored_validated_and_changeable(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    key = store.create("bob", "user", groups=["k64", "k64", "lab-2"])

    assert store.verify(key).groups == frozenset({"k64", "lab-2"})
    store.set_groups("bob", ["k65"])
    assert store.verify(key).groups == frozenset({"k65"})
    assert store.list()[0]["groups"] == ["k65"]
    with pytest.raises(ApiKeyError):
        store.create("eve", "user", groups=["Not Valid"])
    with pytest.raises(ApiKeyError):
        store.set_groups("nobody", ["k1"])
