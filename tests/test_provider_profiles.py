"""Cloud/hybrid profiles: explicit stages, configuration errors instead of silent fallback, no outbound by default."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from app.config import redacted_settings, resolve_profile
from app.providers import outbound_stages
from app.retrieval.index_manifest import embedding_fingerprint, extraction_fingerprint
from app.runtime.doctor import check_runtime, is_ready

GATEWAY = {
    "GATEWAY_URL": "https://gateway.example",
    "GATEWAY_TOKEN": "tok-123456",
    "LLM_HTTP_FINGERPRINT": "qwen3-8b@q4",
    "EMBEDDING_HTTP_FINGERPRINT": "bge-m3@2024",
    "RERANKER_HTTP_FINGERPRINT": "bge-reranker-v2-m3@2024",
    "OCR_HTTP_FINGERPRINT": "paddle@2.9",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in [*GATEWAY, "LLM_PROVIDER", "EMBEDDING_PROVIDER", "RERANKER_PROVIDER", "OCR_PROVIDER"]:
        monkeypatch.delenv(name, raising=False)


def test_demo_and_local_profiles_make_no_outbound_calls_by_default():
    assert outbound_stages(resolve_profile("demo")) == []
    assert outbound_stages(resolve_profile("local")) == []


def test_cloud_profile_selects_every_stage_and_hybrid_only_some():
    cloud = resolve_profile("cloud", GATEWAY)
    assert outbound_stages(cloud) == ["llm", "embedding", "reranker", "ocr"]

    hybrid = resolve_profile("hybrid", GATEWAY)
    assert outbound_stages(hybrid) == ["llm", "reranker"]
    assert hybrid.embedding_provider == "sentence-transformers" and hybrid.ocr_provider == "tesseract"

    explicit = resolve_profile("hybrid", {**GATEWAY, "RERANKER_PROVIDER": "cross-encoder"})
    assert outbound_stages(explicit) == ["llm"]


def test_missing_gateway_settings_are_configuration_errors_not_fallbacks():
    cloud = resolve_profile("cloud")
    checks = {check.name: check for check in check_runtime(cloud)}

    assert checks["gateway"].status == "error" and "GATEWAY_URL" in checks["gateway"].message
    assert not is_ready(list(checks.values()))

    from app.llm.factory import create_llm

    with pytest.raises(ValueError, match="GATEWAY_URL"):
        create_llm(cloud)
    with pytest.raises(ValueError, match="LLM_HTTP_FINGERPRINT"):
        create_llm(resolve_profile("cloud", {k: v for k, v in GATEWAY.items() if k != "LLM_HTTP_FINGERPRINT"}))


def test_configured_gateway_is_not_probed_without_permission():
    checks = {check.name: check for check in check_runtime(resolve_profile("cloud", GATEWAY))}

    assert checks["gateway"].status == "not_checked"  # no request is made without --probe-models
    assert checks["embedding_model"].status != "error" and checks["reranker_model"].status != "error"


def test_cloud_embedding_has_its_own_declared_fingerprint_and_ocr_changes_extraction():
    local = resolve_profile("local")
    cloud = resolve_profile("cloud", GATEWAY)

    assert embedding_fingerprint(cloud) == "http:bge-m3@2024:normalized"
    assert embedding_fingerprint(cloud) != embedding_fingerprint(local)
    assert "paddle@2.9" in extraction_fingerprint(cloud)
    changed = replace(cloud, ocr_http_fingerprint="paddle@3.0")
    assert extraction_fingerprint(changed) != extraction_fingerprint(cloud)


def test_secrets_never_appear_in_reports_or_doctor_output():
    cloud = resolve_profile("cloud", GATEWAY)

    assert "tok-123456" not in json.dumps(redacted_settings(cloud), default=str)
    assert redacted_settings(cloud)["gateway_token"] == "***"
    assert "tok-123456" not in repr(cloud)
    assert all("tok-123456" not in check.message for check in check_runtime(cloud))
