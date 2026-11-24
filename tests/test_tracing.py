"""Request tracing: stage timings, model calls, tokens and estimated cost, without any question or answer text."""

from __future__ import annotations

import json
import logging

import pytest

from app.observability import tracing
from app.observability.metrics import Metrics


def test_without_an_active_trace_spans_and_model_calls_are_no_ops():
    with tracing.span("retrieve.dense", k=40):
        pass
    tracing.record_llm("generate", model="m", prompt_tokens=10, completion_tokens=5, seconds=0.1)

    assert tracing.current() is None


def test_a_trace_records_stages_model_calls_tokens_and_cost():
    with tracing.trace("chat", price_input_per_mtok=2.0, price_output_per_mtok=10.0, mode="hybrid") as active:
        with tracing.span("retrieve.dense", k=40):
            pass
        with tracing.span("generate", attempt=1):
            tracing.record_llm("generate", model="m", prompt_tokens=1000, completion_tokens=200, seconds=1.5)
        tracing.record_llm("judge", model="m", prompt_tokens=300, completion_tokens=20, seconds=0.5)
        tracing.record_llm("judge", model="m", seconds=0.2, outcome="timeout")

    summary = active.summary()
    assert summary["name"] == "chat" and summary["attributes"] == {"mode": "hybrid"}
    assert [stage["name"] for stage in summary["stages"]] == ["retrieve.dense", "generate"]
    assert summary["stages"][0]["attributes"] == {"k": 40}
    llm = summary["llm"]
    assert llm["calls"] == 3 and llm["prompt_tokens"] == 1300 and llm["completion_tokens"] == 220
    assert llm["by_purpose"]["judge"]["calls"] == 2 and llm["by_purpose"]["judge"]["errors"] == 1
    assert llm["cost_usd"] == pytest.approx((1300 * 2.0 + 220 * 10.0) / 1_000_000)
    assert summary["duration_ms"] >= 0 and summary["outcome"] == "ok"


def test_an_exception_marks_the_stage_and_the_trace_as_errors_and_still_finishes():
    finished = []
    with pytest.raises(RuntimeError), tracing.trace("chat", listeners=[finished.append]), tracing.span("generate"):
        raise RuntimeError("model down")

    summary = finished[0].summary()
    assert summary["outcome"] == "error" and summary["stages"][0]["status"] == "error"
    assert "model down" not in json.dumps(summary)  # an error message could quote user text


def test_listeners_run_once_and_a_failing_listener_never_breaks_the_request(caplog):
    seen = []

    def broken(_trace):
        raise ValueError("exporter down")

    with caplog.at_level(logging.WARNING), tracing.trace("chat", listeners=[broken, seen.append]):
        pass

    assert len(seen) == 1 and "exporter down" not in caplog.text


def test_traced_decorator_wraps_a_function_in_a_span():
    @tracing.traced("rerank")
    def rerank(items):
        return list(reversed(items))

    with tracing.trace("chat") as active:
        assert rerank([1, 2]) == [2, 1]

    assert [stage["name"] for stage in active.summary()["stages"]] == ["rerank"]


def test_nested_traces_keep_the_outer_one():
    with tracing.trace("chat") as outer:
        with tracing.trace("inner") as inner, tracing.span("pack"):
            pass
        assert inner is outer

    assert [stage["name"] for stage in outer.summary()["stages"]] == ["pack"]


def test_metrics_count_stages_calls_tokens_and_cost_with_bounded_labels():
    metrics = Metrics()
    with tracing.trace("chat", price_input_per_mtok=1.0, price_output_per_mtok=1.0) as active:
        with tracing.span("verify"):
            tracing.record_llm("judge", model="m", prompt_tokens=100, completion_tokens=10, seconds=0.3)
        with tracing.span("made-up stage from a plugin"):
            pass
        tracing.record_llm("unexpected purpose", model="m", seconds=0.1)

    metrics.observe_trace(active)
    text = metrics.exposition()[0].decode()

    assert 'medtutor_stage_duration_seconds_count{stage="verify"} 1.0' in text
    assert 'medtutor_stage_duration_seconds_count{stage="other"} 1.0' in text
    assert 'medtutor_llm_calls_total{outcome="ok",purpose="judge"} 1.0' in text
    assert 'medtutor_llm_calls_total{outcome="ok",purpose="other"} 1.0' in text
    assert 'medtutor_llm_tokens_total{kind="prompt",purpose="judge"} 100.0' in text
    assert "medtutor_llm_cost_usd_total 0.00011" in text


# --- the chat path ------------------------------------------------------------------------------------------------


def _client(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    settings = index_settings(tmp_path, llm_price_input_per_mtok=1.0, llm_price_output_per_mtok=1.0)
    app = create_app(settings)
    return TestClient(app), app


def test_a_chat_answer_carries_its_trace_and_feeds_metrics_and_one_log_line(tmp_path, caplog):
    client, app = _client(tmp_path)
    document = "# Dot quy\n\nFAST gom meo mieng, yeu tay, noi kho va can goi cap cuu som."
    client.post("/ingest/file", files={"file": ("stroke.md", document.encode(), "text/markdown")})
    question = "FAST trong dot quy gom nhung dau hieu nao?"

    with caplog.at_level(logging.INFO, logger="medtutor.trace"):
        body = client.post("/chat", json={"question": question, "rag_mode": "hybrid"}).json()

    trace = body["trace"]
    names = [stage["name"] for stage in trace["stages"]]
    assert names[0] == "guardrails" and "retrieve.dense" in names and "retrieve.sparse" in names
    assert body["sources"] and {"relevance", "pack", "generate", "validate", "render"} <= set(names)
    assert body["validation"]["trace_id"] == trace["trace_id"]  # one ID links the answer, the log and the trace
    records = [record for record in caplog.records if record.name == "medtutor.trace"]
    assert len(records) == 1 and records[0].trace_id == trace["trace_id"]
    assert "dot quy" not in json.dumps(records[0].__dict__, default=str).lower()
    exposition = app.state.metrics.exposition()[0].decode()
    assert 'medtutor_stage_duration_seconds_count{stage="guardrails"} 1.0' in exposition


def test_an_emergency_question_is_traced_without_retrieval(tmp_path):
    client, _ = _client(tmp_path)

    body = client.post("/chat", json={"question": "Tôi bị đau ngực dữ dội và khó thở"}).json()

    assert [stage["name"] for stage in body["trace"]["stages"]] == ["guardrails"]
    assert body["trace"]["llm"]["calls"] == 0


def test_ollama_calls_report_their_tokens_to_the_trace():
    from app.llm.ollama_llm import OllamaLLM
    from tests.rag_helpers import make_result

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            draft = {"short_answer": "A.", "explanation": "", "claims": [{"text": "A.", "citation_ids": ["1"]}]}
            return {"message": {"content": json.dumps(draft)}, "prompt_eval_count": 321, "eval_count": 45}

    class Session:
        def post(self, url, **kwargs):
            return Response()

    with tracing.trace("chat") as active:
        OllamaLLM("http://ollama", model="m", session=Session()).generate_structured("Q?", [make_result("a", "x")])

    llm = active.summary()["llm"]
    assert llm["calls"] == 1 and llm["prompt_tokens"] == 321 and llm["completion_tokens"] == 45


def test_opentelemetry_export_nests_model_calls_under_their_stage_without_text():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from app.observability.otel import OtelTraceExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    exporter = OtelTraceExporter(provider.get_tracer("test"), provider_name="ollama")

    with tracing.trace("chat", listeners=[exporter.export], mode="hybrid"), tracing.span("verify", claims=2):
        tracing.record_llm("judge", model="qwen", prompt_tokens=50, completion_tokens=5, seconds=0.01)

    spans = {span.name: span for span in memory.get_finished_spans()}
    assert set(spans) == {"medtutor.chat", "verify", "llm.judge"}
    assert spans["llm.judge"].parent.span_id == spans["verify"].context.span_id
    assert spans["verify"].parent.span_id == spans["medtutor.chat"].context.span_id
    assert spans["llm.judge"].attributes["gen_ai.usage.input_tokens"] == 50
    assert spans["llm.judge"].attributes["gen_ai.request.model"] == "qwen"
    assert spans["medtutor.chat"].attributes["medtutor.mode"] == "hybrid"


def test_otel_listener_is_off_without_an_endpoint():
    from app.config import Settings
    from app.observability.otel import create_otel_listener

    assert create_otel_listener(Settings()) is None
