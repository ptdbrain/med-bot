import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from app.agent.schemas import AgentRequest, AgentTrace
from app.agent.service import AgentService
from app.agent.session_store import AgentSessionStore
from app.config import Settings
from app.rag.service import RAGService


def make(tmp_path, **kwargs):
    rag = RAGService(Settings(data_dir=tmp_path, index_path=tmp_path / "v.json", metadata_db_path=tmp_path / "m.db"))
    store = AgentSessionStore(tmp_path / "agent.db")
    return rag, store, AgentService(rag, session_store=store, **kwargs)


def test_completed_idempotency_replays_answer_sources_after_restart(tmp_path):
    rag, store, agent = make(tmp_path)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    request = AgentRequest(question="Hemoglobin?", idempotency_key="same")
    first = agent.run(request)

    class Never:
        def plan(self, question):
            pytest.fail("completed replay must not plan again")

    again = AgentService(rag, session_store=AgentSessionStore(store.path), planner=Never()).run(request)
    assert again.answer == first.answer
    assert again.sources == first.sources
    assert again.trace.trace_id == first.trace.trace_id
    with pytest.raises(ValueError, match="idempotency"):
        agent.run(AgentRequest(question="Different request?", idempotency_key="same"))
    public = agent.get_response(first.trace.trace_id)
    assert "summary" not in json.dumps([r.observation for r in public.trace.tool_results])


def test_checkpoint_resume_does_not_repeat_successful_retrieval(tmp_path):
    rag, store, agent = make(tmp_path)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    request = AgentRequest(question="Hemoglobin?")
    plan = agent.planner.plan(request.question)
    source = rag.retrieve("Hemoglobin", rag_mode="hybrid")[0]
    from app.agent.schemas import ToolResult
    from app.agent.tools.retrieval_tools import source_from_result

    evidence = source_from_result(source, 2000)
    trace = AgentTrace.new(
        plan=plan,
        budget={
            "max_steps": 4,
            "max_tool_calls": 8,
            "max_context_tokens": 6000,
            "used_context_tokens": len(evidence.text.encode()),
            "max_duration_ms": 30000,
            "elapsed_ms": 1,
        },
    )
    trace.status = "interrupted"
    trace.completed_step_ids = ["retrieve"]
    trace.step_count = trace.tool_call_count = 1
    trace.evidence_ids = [evidence.chunk_id]
    trace.tool_results = [
        ToolResult(
            step_id="retrieve",
            tool_name="retrieve",
            ok=True,
            observation={"results": [evidence.model_dump()]},
            source_ids=[evidence.chunk_id],
        )
    ]
    store.save(trace, request=request)

    def never(*args, **kwargs):
        pytest.fail("completed retrieval was replayed")

    rag.retrieve = never
    result = AgentService(rag, session_store=AgentSessionStore(store.path)).resume(trace.trace_id)
    assert result.trace.status == "completed"
    assert result.sources
    assert result.trace.tool_call_count == 2
    assert result.trace.completed_step_ids == ["retrieve", "answer"]


def test_store_versions_are_round_trip_and_conflicts_are_detected(tmp_path):
    store = AgentSessionStore(tmp_path / "agent.db")
    trace = AgentTrace()
    store.save(trace)
    stale = store.get(trace.trace_id)
    assert stale.version == trace.version == 1
    store.save(trace, expected_version=1)
    with pytest.raises(ValueError, match="version"):
        store.save(stale, expected_version=1)


def test_cancel_during_running_tool_wins_over_late_result(tmp_path):
    rag, store, agent = make(tmp_path)
    release, entered = Event(), Event()

    def delayed(*args, **kwargs):
        entered.set()
        release.wait(3)
        return []

    rag.retrieve = delayed
    request = AgentRequest(question="Hemoglobin?", idempotency_key="cancel-test")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(agent.run, request)
        try:
            assert entered.wait(2)
            trace = store.get_by_idempotency("cancel-test")
            cancelled = agent.cancel_response(trace.trace_id)
            assert cancelled.trace.status == "cancelled"
            response = future.result(timeout=2)
            assert response.trace.status == "cancelled"
            assert agent.get_response(trace.trace_id).trace.status == "cancelled"
        finally:
            release.set()


def test_store_expiry_deletes_request_results_and_preferences(tmp_path):
    store = AgentSessionStore(tmp_path / "agent.db", retention_seconds=1)
    trace = AgentTrace(session_id="learner")
    store.save(trace, request=AgentRequest(question="Hemoglobin?"))
    store.remember_preferences("learner", {"preferred_style": "study_guide"})
    assert store.delete_expired(now=time.time() + 3) >= 1
    assert store.get(trace.trace_id) is None
    assert store.get_preferences("learner") == {}
