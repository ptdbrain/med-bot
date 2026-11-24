"""HTTP access control: bearer keys, roles, rate limits, minimal public probes and response hardening."""

from __future__ import annotations

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.main import create_app
from app.security.api_keys import ApiKeyStore
from tests.rag_helpers import index_settings

PUBLIC_PATHS = {"/health", "/ready"}


def secured(tmp_path, **overrides):
    store = ApiKeyStore(tmp_path / "keys.json")
    user, admin = store.create("alice", "user"), store.create("root", "admin")
    settings = index_settings(
        tmp_path,
        auth_mode="api_key",
        api_keys_file=tmp_path / "keys.json",
        ingest_worker_enabled=False,
        **overrides,
    )
    app = create_app(settings)
    return app, TestClient(app), {"Authorization": f"Bearer {user}"}, {"Authorization": f"Bearer {admin}"}


CHAT = {"question": "Hemoglobin vận chuyển gì?", "rag_mode": "naive", "top_k": 3}


def test_requests_without_a_valid_key_get_401_with_a_bearer_challenge(tmp_path):
    _, client, _, _ = secured(tmp_path)

    for headers in (
        {},
        {"Authorization": "Bearer mt_wrong"},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer"},
    ):
        response = client.post("/chat", json=CHAT, headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert "mt_wrong" not in response.text


def test_a_user_key_reaches_user_routes_but_not_admin_routes(tmp_path):
    _, client, user, _ = secured(tmp_path)

    assert client.post("/chat", json=CHAT, headers=user).status_code == 200
    assert client.get("/documents", headers=user).status_code == 200
    for method, path in (
        ("DELETE", "/documents/anything"),
        ("GET", "/ingest/jobs"),
        ("POST", "/ingest/jobs/sample"),
        ("POST", "/eval/run"),
        ("GET", "/eval/reports"),
    ):
        assert client.request(method, path, headers=user).status_code == 403, (method, path)


def test_an_admin_key_passes_authorization_on_admin_routes(tmp_path):
    _, client, _, admin = secured(tmp_path)

    assert client.get("/ingest/jobs", headers=admin).status_code == 200
    assert client.delete("/documents/unknown-id", headers=admin).status_code == 404  # authorized, then not found


def test_every_route_declares_an_access_rule_except_the_public_probes(tmp_path):
    app, *_ = secured(tmp_path)

    def rules(dependant):
        found = [getattr(dependant.call, "access_rule", None)]
        for child in dependant.dependencies:
            found += rules(child)
        return found

    unprotected = [
        f"{sorted(route.methods)} {route.path}"
        for route in app.routes
        if isinstance(route, APIRoute) and route.path not in PUBLIC_PATHS and not any(rules(route.dependant))
    ]

    assert unprotected == []


def test_public_probes_reveal_only_the_status_unless_an_admin_asks(tmp_path):
    _, client, user, admin = secured(tmp_path)

    anonymous = client.get("/health").json()
    detailed = client.get("/health", headers=admin).json()

    assert anonymous == {"status": "ok"}
    assert "chunks_indexed" in detailed and "llm_provider" in detailed
    assert client.get("/health", headers=user).json() == {"status": "ok"}
    ready = client.get("/ready")
    assert set(ready.json()) == {"status"} and ready.json()["status"] in {"ready", "not_ready"}
    assert "checks" in client.get("/ready", headers=admin).json()


def test_repeated_bad_keys_from_one_client_are_locked_out_with_429(tmp_path):
    _, client, user, _ = secured(tmp_path, auth_failures_per_minute=3)

    codes = [client.get("/documents", headers={"Authorization": "Bearer mt_bad"}).status_code for _ in range(5)]

    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]
    assert (
        client.get("/documents", headers=user).status_code == 429
    )  # a throttled client is refused until its allowance refills


def test_chat_is_rate_limited_per_key_with_retry_after(tmp_path):
    _, client, user, admin = secured(tmp_path, rate_limit_chat_per_minute=2)

    codes = [client.post("/chat", json=CHAT, headers=user).status_code for _ in range(3)]
    limited = client.post("/chat", json=CHAT, headers=user)

    assert codes == [200, 200, 429]
    assert int(limited.headers["retry-after"]) >= 1
    assert client.post("/chat", json=CHAT, headers=admin).status_code == 200  # another key has its own bucket
    assert client.get("/documents", headers=user).status_code == 200  # other buckets are unaffected


def test_responses_carry_security_headers_and_a_sanitized_request_id(tmp_path):
    _, client, user, _ = secured(tmp_path)

    plain = client.get("/documents", headers=user)
    echoed = client.get("/documents", headers={**user, "X-Request-ID": "trace-1234abcd"})
    hostile = client.get("/documents", headers={**user, "X-Request-ID": "x\r\nSet-Cookie: a=b"})

    assert plain.headers["x-content-type-options"] == "nosniff"
    assert plain.headers["referrer-policy"] == "no-referrer"
    assert plain.headers["cache-control"] == "no-store"
    assert len(plain.headers["x-request-id"]) >= 16
    assert echoed.headers["x-request-id"] == "trace-1234abcd"
    assert "set-cookie" not in hostile.headers and hostile.headers["x-request-id"] != "x\r\nSet-Cookie: a=b"


def test_original_files_follow_the_configured_download_role(tmp_path):
    _, client, user, admin = secured(tmp_path, raw_download_role="admin")
    _, open_client, open_user, _ = secured(tmp_path / "open", raw_download_role="user")

    assert client.get("/documents/x/raw", headers=user).status_code == 403
    assert client.get("/documents/x/raw", headers=admin).status_code == 404
    assert open_client.get("/documents/x/raw", headers=open_user).status_code == 404


def test_auth_off_keeps_every_route_open_for_development(tmp_path):
    client = TestClient(create_app(index_settings(tmp_path, ingest_worker_enabled=False)))

    assert client.get("/ingest/jobs").status_code == 200
    assert client.get("/health").json()["service"] == "medtutor-rag-copilot"


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_docs_are_hidden_in_production_only(tmp_path, path):
    from tests.test_production_settings import production_app

    prod = TestClient(production_app(tmp_path / "prod"), base_url="https://med.example.org")
    dev = TestClient(create_app(index_settings(tmp_path / "dev", ingest_worker_enabled=False)))

    assert prod.get(path).status_code == 404
    assert dev.get(path).status_code == 200


def test_requests_addressed_to_another_host_name_are_rejected_in_production(tmp_path):
    from tests.test_production_settings import production_app

    app = production_app(tmp_path)

    assert TestClient(app, base_url="https://med.example.org").get("/health").status_code == 200
    assert TestClient(app, base_url="https://evil.example.net").get("/health").status_code == 400


def test_me_tells_the_web_app_who_is_calling_and_what_it_may_download(tmp_path):
    _, client, user, admin = secured(tmp_path, raw_download_role="admin")

    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers=user).json() == {
        "key_id": "alice",
        "role": "user",
        "auth": "api_key",
        "can_download_original": False,
    }
    assert client.get("/auth/me", headers=admin).json()["can_download_original"] is True


def test_me_with_auth_off_reports_an_administrator(tmp_path):
    client = TestClient(create_app(index_settings(tmp_path, ingest_worker_enabled=False)))

    assert client.get("/auth/me").json() == {
        "key_id": "anonymous",
        "role": "admin",
        "auth": "off",
        "can_download_original": True,
    }


VERCEL_ORIGIN = "https://med-tutor.vercel.app"


def cross_origin_client(tmp_path):
    from tests.test_production_settings import production_app

    app = production_app(tmp_path, frontend_origins=(VERCEL_ORIGIN,), allowed_hosts=("api.example.org",))
    return TestClient(app, base_url="https://api.example.org")


def test_a_web_app_on_another_origin_may_call_the_api_with_its_key_but_nobody_else_may(tmp_path):
    client = cross_origin_client(tmp_path)
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type",
    }

    allowed = client.options("/chat", headers={"Origin": VERCEL_ORIGIN, **preflight})
    refused = client.options("/chat", headers={"Origin": "https://evil.example.net", **preflight})

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == VERCEL_ORIGIN
    assert "authorization" in allowed.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in allowed.headers  # keys travel in a header, never a cookie
    assert refused.status_code == 400 and "access-control-allow-origin" not in refused.headers


def test_the_upload_idempotency_header_passes_the_preflight_and_other_methods_do_not(tmp_path):
    client = cross_origin_client(tmp_path)

    upload = client.options(
        "/ingest/jobs",
        headers={
            "Origin": VERCEL_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,idempotency-key",
        },
    )
    # No route uses PATCH (PUT is used: the document groups).
    patch = client.options("/documents/x", headers={"Origin": VERCEL_ORIGIN, "Access-Control-Request-Method": "PATCH"})

    assert upload.status_code == 200
    assert patch.status_code == 400


def test_refusals_carry_the_cors_header_so_the_web_app_can_read_them_and_ask_for_a_key(tmp_path):
    client = cross_origin_client(tmp_path)
    headers = {"Origin": VERCEL_ORIGIN}

    unauthorized = client.get("/documents", headers=headers)
    unknown = client.get("/no-such-route", headers=headers)

    assert unauthorized.status_code == 401 and unknown.status_code == 404
    assert unauthorized.headers["access-control-allow-origin"] == VERCEL_ORIGIN
    assert unknown.headers["access-control-allow-origin"] == VERCEL_ORIGIN
