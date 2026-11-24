"""DEPLOY_ENV=production fails closed: the service refuses demo defaults instead of serving them."""

from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.llm.mock_llm import MockLLM
from app.main import create_app
from app.rag.service import RAGService
from app.retrieval.dense_store import SQLiteDenseVectorStore
from app.security.api_keys import ApiKeyStore
from app.security.production import ProductionConfigError, production_problems
from tests.rag_helpers import HashEmbedding, index_settings


def production_settings(root, **overrides):
    """Settings that satisfy every production rule (real provider names; nothing is loaded by the checks)."""
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "keys.json").exists():
        ApiKeyStore(root / "keys.json").create("root", "admin")
    values = {
        "deploy_env": "production",
        "auth_mode": "api_key",
        "api_keys_file": root / "keys.json",
        "llm_provider": "ollama",
        "use_mock_llm": False,
        "embedding_provider": "sentence-transformers",
        "vector_store_provider": "sqlite-dense",
        "frontend_origins": ("https://med.example.org",),
        "allowed_hosts": ("med.example.org",),
        "raw_download_role": "admin",
        "ingest_worker_enabled": False,
        **overrides,
    }
    return index_settings(root, **values)


def production_app(root, **overrides):
    """A production application whose heavy providers are fakes, so no model is needed to start it."""
    settings = production_settings(root, **overrides)
    embedding = HashEmbedding()
    store = SQLiteDenseVectorStore(settings.dense_index_path, embedding, vector_size=embedding.dimension)
    service = RAGService(settings, llm=MockLLM(), embedding_provider=embedding, vector_store=store)
    return create_app(settings, rag_service=service)


def test_a_complete_production_configuration_has_no_problems(tmp_path):
    assert production_problems(production_settings(tmp_path)) == []


def test_development_settings_are_never_checked(tmp_path):
    assert production_problems(index_settings(tmp_path)) == []


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"auth_mode": "off"}, "auth_mode"),
        ({"api_keys_file": None}, "api_keys_file"),
        ({"llm_provider": "mock"}, "llm_provider"),
        ({"embedding_provider": "lexical"}, "embedding_provider"),
        ({"vector_store_provider": "memory"}, "vector_store_provider"),
        ({"frontend_origins": ("*",)}, "frontend_origins"),
        ({"frontend_origins": ("http://localhost:3000",)}, "frontend_origins"),
        ({"frontend_origins": ("http://med.example.org",)}, "frontend_origins"),
        ({"allowed_hosts": ()}, "allowed_hosts"),
        ({"agent_external_ingestion_enabled": True}, "agent_external_ingestion_enabled"),
    ],
)
def test_each_unsafe_setting_is_reported_by_name(tmp_path, override, expected):
    problems = production_problems(production_settings(tmp_path, **override))

    assert any(expected in problem for problem in problems), problems


def test_an_empty_key_file_is_a_problem_because_nobody_could_log_in(tmp_path):
    settings = production_settings(tmp_path)
    (tmp_path / "keys.json").unlink()

    assert any("no active API key" in problem for problem in production_problems(settings))


def test_same_origin_deployments_may_leave_cors_origins_empty(tmp_path):
    assert production_problems(production_settings(tmp_path, frontend_origins=())) == []


def test_create_app_refuses_to_start_a_misconfigured_production_service(tmp_path):
    settings = replace(production_settings(tmp_path), auth_mode="off", llm_provider="mock")

    with pytest.raises(ProductionConfigError) as error:
        create_app(settings)

    assert "auth_mode" in str(error.value) and "llm_provider" in str(error.value)


def test_the_doctor_reports_every_production_problem_as_an_error_and_nothing_in_development(tmp_path):
    from app.runtime.doctor import check_runtime, is_ready

    unsafe = replace(index_settings(tmp_path), deploy_env="production")

    checks = [check for check in check_runtime(unsafe) if check.name == "production"]

    assert len(checks) >= 4 and all(check.status == "error" for check in checks)
    assert any("auth_mode" in check.message for check in checks)
    assert not is_ready(check_runtime(unsafe))
    assert not [check for check in check_runtime(index_settings(tmp_path)) if check.name == "production"]


def test_a_hosted_generator_needs_an_https_api_and_a_key_and_a_model(tmp_path):
    complete = {
        "llm_provider": "openai-compatible",
        "llm_api_base": "https://api.example.org/v1",
        "llm_api_key": "k",
        "llm_api_model": "m",
    }
    assert production_problems(production_settings(tmp_path, **complete)) == []

    def problems(**override):
        return production_problems(production_settings(tmp_path, **{**complete, **override}))

    assert any("llm_api_base" in problem for problem in problems(llm_api_base="http://api.example.org/v1"))
    assert any("llm_api_base" in problem for problem in problems(llm_api_base="https://localhost/v1"))
    assert any("llm_api_base" in problem for problem in problems(llm_api_base=""))
    assert any("llm_api_key" in problem for problem in problems(llm_api_key=""))
    assert any("llm_api_model" in problem for problem in problems(llm_api_model=""))
    # The rules apply only to that provider.
    assert production_problems(production_settings(tmp_path, llm_provider="ollama", llm_api_key="")) == []


def test_the_web_app_may_use_every_method_the_api_declares(tmp_path):
    """A route whose method is missing from the production CORS list works in tests and fails in every browser."""
    app = production_app(tmp_path)
    client = TestClient(app, base_url="https://med.example.org")
    methods = {method.upper() for path in app.openapi()["paths"].values() for method in path}
    assert {"GET", "POST", "PUT", "DELETE"} <= methods

    for method in sorted(methods):
        response = client.options(
            "/documents/any/access",
            headers={
                "Origin": "https://med.example.org",
                "Access-Control-Request-Method": method,
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert response.status_code == 200, f"{method}: {response.text}"
