"""Langfuse export: the real SDK talking to a fake Langfuse on localhost. No account, network or content."""

from __future__ import annotations

import base64
import gzip
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.config import Settings
from app.observability import langfuse_export, tracing
from app.observability.langfuse_export import create_langfuse_listener
from app.rag.service import RAGService
from app.security.production import production_problems
from tests.test_production_settings import production_settings

SECRET = "sk-lf-test-secret"


def keys(**overrides):
    # The SDK keeps one client per public key for the life of the process, so every test uses its own.
    return {"langfuse_public_key": f"pk-lf-{uuid.uuid4().hex}", "langfuse_secret_key": SECRET, **overrides}


@pytest.fixture(autouse=True)
def stop_clients():
    yield
    while langfuse_export._clients:
        client, _ = langfuse_export._clients.popitem()[1]
        client.shutdown()


@pytest.fixture
def fake_langfuse():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            answer = b"" if "otel" in self.path else b'{"successes": [], "errors": []}'
            self.send_response(200 if "otel" in self.path else 207)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


def spans_of(received):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    found = {}
    for path, _, body in received:
        if path == "/api/public/otel/v1/traces":
            for resource in ExportTraceServiceRequest.FromString(body).resource_spans:
                for scope in resource.scope_spans:
                    for item in scope.spans:
                        values = {a.key: a.value.string_value or a.value.int_value for a in item.attributes}
                        found[item.name] = (item, values)
    return found


def test_it_is_off_without_keys():
    assert create_langfuse_listener(Settings()) is None


def test_a_missing_sdk_is_a_warning_not_a_crash(monkeypatch, caplog):
    def missing(*_args):
        raise ImportError("langfuse")

    monkeypatch.setattr(langfuse_export, "_client", missing)
    assert create_langfuse_listener(Settings(**keys())) is None
    assert "requirements-langfuse.txt" in caplog.text


def test_one_key_without_the_other_and_bad_environment_names_are_refused():
    with pytest.raises(ValueError, match="LANGFUSE_SECRET_KEY"):
        Settings(langfuse_public_key="pk-lf-x")
    with pytest.raises(ValueError, match="langfuse_environment"):
        Settings(langfuse_environment="langfuse-prod")


def test_the_secret_key_is_not_in_the_settings_repr():
    assert SECRET not in repr(Settings(**keys()))


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://cloud.langfuse.com", True),
        ("http://langfuse-web:3000", True),  # self-hosted in the same compose network
        ("http://127.0.0.1:3000", True),
        ("http://langfuse.example.org", False),
        ("ftp://langfuse.example.org", False),
    ],
)
def test_production_sends_traces_over_https_or_to_this_machine_only(tmp_path, url, allowed):
    problems = production_problems(production_settings(tmp_path, **keys(langfuse_base_url=url)))
    assert (not problems) is allowed, problems
    assert all("langfuse_base_url" in problem and SECRET not in problem for problem in problems)


def test_a_chat_reaches_langfuse_as_typed_observations_and_scores_without_any_text(tmp_path, fake_langfuse):
    pytest.importorskip("langfuse")
    url, received = fake_langfuse
    settings = Settings(
        data_dir=tmp_path,
        index_path=tmp_path / "v.json",
        metadata_db_path=tmp_path / "m.db",
        langfuse_base_url=url,
        langfuse_environment="test",
        **keys(),
    )
    rag = RAGService(settings)
    rag.ingest_file("secretfile.md", b"Hemoglobin carries oxygen in red blood cells.")
    rag.trace_listeners.append(create_langfuse_listener(settings))

    result = rag.chat("Hemoglobin?", rag_mode="hybrid")
    client, provider = langfuse_export._clients[settings.langfuse_public_key]
    client.flush()
    provider.force_flush()

    spans = spans_of(received)
    root, attributes = spans["medtutor.chat"]
    assert root.trace_id.hex() == result.trace["trace_id"]  # what the user sees is what Langfuse shows
    assert not root.parent_span_id
    assert attributes["langfuse.observation.type"] == "chain" and attributes["langfuse.trace.name"] == "chat"
    assert spans["retrieve.dense"][1]["langfuse.observation.type"] == "retriever"
    assert spans["guardrails"][1]["langfuse.observation.type"] == "guardrail"
    assert spans["retrieve.dense"][0].parent_span_id == root.span_id

    posted = b"".join(body for path, _, body in received if "otel" not in path)
    for name in ("answered", "validation_status"):
        assert f'"{name}"'.encode() in posted
    assert result.trace["trace_id"].encode() in posted

    expected = base64.b64encode(f"{settings.langfuse_public_key}:{SECRET}".encode()).decode()
    assert all(headers["authorization"] == f"Basic {expected}" for _, headers, _ in received)
    everything = b"".join(body for _, _, body in received).lower()
    for private in (b"hemoglobin", b"oxygen", b"secretfile", b"host.name", SECRET.encode()):
        assert private not in everything, private


def test_model_calls_carry_model_tokens_and_cost(fake_langfuse):
    pytest.importorskip("langfuse")
    url, received = fake_langfuse
    settings = Settings(langfuse_base_url=url, **keys())
    listener = create_langfuse_listener(settings)

    with (
        tracing.trace("chat", listeners=[listener], price_input_per_mtok=2.0, price_output_per_mtok=10.0),
        tracing.span("verify"),
    ):
        tracing.record_llm("judge", model="qwen3:4b", seconds=0.0, prompt_tokens=1000, completion_tokens=100)
    langfuse_export._clients[settings.langfuse_public_key][1].force_flush()

    item, attributes = spans_of(received)["llm.judge"]
    assert attributes["langfuse.observation.type"] == "generation"
    assert attributes["langfuse.observation.model.name"] == "qwen3:4b"
    assert json.loads(attributes["langfuse.observation.usage_details"]) == {"input": 1000, "output": 100}
    assert json.loads(attributes["langfuse.observation.cost_details"]) == {"input": 0.002, "output": 0.001}
    assert item.parent_span_id == spans_of(received)["verify"][0].span_id


def test_two_applications_with_the_same_keys_both_export(fake_langfuse):
    pytest.importorskip("langfuse")
    url, received = fake_langfuse
    settings = Settings(langfuse_base_url=url, **keys())
    listeners = [create_langfuse_listener(settings) for _ in range(2)]

    for number, listener in enumerate(listeners):
        with tracing.trace(f"app{number}", listeners=[listener]):
            pass
    langfuse_export._clients[settings.langfuse_public_key][1].force_flush()

    assert {"medtutor.app0", "medtutor.app1"} <= set(spans_of(received))


def test_an_unreachable_langfuse_neither_breaks_nor_delays_the_request(tmp_path):
    pytest.importorskip("langfuse")
    settings = Settings(
        data_dir=tmp_path,
        index_path=tmp_path / "v.json",
        metadata_db_path=tmp_path / "m.db",
        langfuse_base_url="http://127.0.0.1:9",
        **keys(),
    )
    rag = RAGService(settings)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    rag.trace_listeners.append(create_langfuse_listener(settings))

    result = rag.chat("Hemoglobin?", rag_mode="hybrid")

    assert result.sources and result.trace["duration_ms"] < 2000
