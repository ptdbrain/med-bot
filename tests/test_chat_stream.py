"""POST /chat/stream: progress events while answering, then the same validated answer /chat returns.

Only stage names and counts are streamed before the answer; the answer itself is sent once, after validation, so no
unchecked text ever reaches the reader.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.llm.base import LLMUnavailable
from app.llm.mock_llm import MockLLM
from app.main import create_app
from app.observability import tracing
from app.rag.service import RAGService
from tests.rag_helpers import index_settings

QUESTION = "FAST trong dot quy gom nhung dau hieu nao?"
DOCUMENT = "# Dot quy\n\nFAST gom meo mieng, yeu tay, noi kho va can goi cap cuu som."


def read_events(response) -> list[tuple[str, dict]]:
    events, kind, data = [], None, []
    for line in response.iter_lines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            kind = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data.append(line.split(":", 1)[1].strip())
        elif line == "" and kind:
            events.append((kind, json.loads("\n".join(data))))
            kind, data = None, []
    return events


def ingest(client) -> None:
    response = client.post("/ingest/file", files={"file": ("stroke.md", DOCUMENT.encode(), "text/markdown")})
    assert response.status_code == 200


def ingested_client(tmp_path, **overrides):
    app = create_app(index_settings(tmp_path, **overrides))
    client = TestClient(app)
    ingest(client)
    return client, app


def test_stage_events_arrive_before_one_final_answer_identical_to_chat(tmp_path):
    client, _ = ingested_client(tmp_path)

    with client.stream("POST", "/chat/stream", json={"question": QUESTION, "rag_mode": "hybrid"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        events = read_events(response)

    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result" and kinds.count("result") == 1
    stages = [data["stage"] for kind, data in events if kind == "stage" and data.get("phase") == "start"]
    assert stages[0] == "guardrails" and "retrieve.dense" in stages and "relevance" in stages
    assert {"pack", "generate", "validate", "render"} <= set(stages)
    result = events[-1][1]
    assert result["sources"] and result["validation"]["status"] in {"valid", "repaired"}
    plain = client.post("/chat", json={"question": QUESTION, "rag_mode": "hybrid"}).json()
    assert result["answer"] == plain["answer"] and len(result["sources"]) == len(plain["sources"])
    assert result["trace"]["trace_id"] != plain["trace"]["trace_id"]
    # Before the answer, nothing user-written travels: no question text in any progress event.
    assert all(QUESTION not in json.dumps(data, ensure_ascii=False) for kind, data in events if kind != "result")


def test_an_emergency_streams_the_guardrail_then_the_care_seeking_answer(tmp_path):
    client = TestClient(create_app(index_settings(tmp_path)))

    with client.stream("POST", "/chat/stream", json={"question": "Tôi bị đau ngực dữ dội và khó thở"}) as response:
        events = read_events(response)

    assert {data["stage"] for kind, data in events if kind == "stage"} == {"guardrails"}
    assert events[-1][0] == "result" and events[-1][1]["safety_warning"] == "emergency"


class DownLLM(MockLLM):
    def generate_structured(self, question, contexts, *, errors=None):
        raise LLMUnavailable("generator offline")


def test_an_unavailable_model_ends_the_stream_with_a_503_error_event_not_an_answer(tmp_path):
    settings = index_settings(tmp_path)
    service = RAGService(settings, llm=DownLLM())
    app = create_app(settings, rag_service=service)
    client = TestClient(app)
    ingest(client)

    with client.stream("POST", "/chat/stream", json={"question": QUESTION, "rag_mode": "hybrid"}) as response:
        events = read_events(response)

    assert events[-1][0] == "error" and events[-1][1]["status"] == 503
    assert not any(kind == "result" for kind, _ in events)
    assert 'medtutor_chat_outcomes_total{outcome="unavailable"} 1.0' in app.state.metrics.exposition()[0].decode()


def test_invalid_requests_are_refused_before_streaming(tmp_path):
    client = TestClient(create_app(index_settings(tmp_path)))

    assert client.post("/chat/stream", json={"question": "x", "top_k": 99}).status_code == 422


def test_trace_events_report_span_start_and_end_and_model_calls():
    seen = []
    with tracing.trace("chat", on_event=seen.append), tracing.span("verify", claims=2):
        tracing.record_llm("judge", model="m", seconds=0.01)

    assert seen[0] == {"stage": "verify", "phase": "start", "claims": 2}
    assert seen[1]["llm"] == "judge" and seen[1]["outcome"] == "ok"
    assert seen[2]["stage"] == "verify" and seen[2]["phase"] == "end" and seen[2]["status"] == "ok"
