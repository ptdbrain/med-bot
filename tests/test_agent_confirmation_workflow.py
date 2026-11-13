import pytest

from app.agent.schemas import AgentRequest, ConfirmationRequest
from app.agent.service import AgentService
from app.agent.session_store import AgentSessionStore
from app.config import Settings
from app.rag.service import RAGService


def setup(tmp_path, enabled=True, clock=None):
    rag = RAGService(Settings(data_dir=tmp_path, index_path=tmp_path / "v", metadata_db_path=tmp_path / "m"))
    store = AgentSessionStore(tmp_path / "agent.db", clock=clock)

    class Ingest:
        def __init__(self):
            self.calls = []

        def ingest(self, url):
            self.calls.append(url)
            result = rag.ingest_url(url, b"<h1>Hemoglobin</h1><p>Hemoglobin carries oxygen.</p>")
            return {"doc_id": result.doc_id}

    adapter = Ingest()
    agent = AgentService(rag, session_store=store, external_adapter=adapter, external_ingestion_enabled=enabled)
    return rag, store, adapter, agent


def approval(response, approve=True):
    return ConfirmationRequest(
        token=response.pending_action.confirmation_token, plan_hash=response.pending_action.plan_hash, approve=approve
    )


def test_explicit_proposal_makes_no_external_call_until_single_use_approval(tmp_path):
    rag, _store, adapter, agent = setup(tmp_path)
    response = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/lesson")
    assert response.trace.status == "awaiting_confirmation"
    assert adapter.calls == [] and rag.list_documents() == []
    assert response.pending_action.url == "https://example.org/lesson"
    completed = agent.confirm(response.trace.trace_id, approval(response))
    assert completed.trace.status == "completed"
    assert len(adapter.calls) == 1 and completed.sources
    with pytest.raises(ValueError):
        agent.confirm(response.trace.trace_id, approval(response))
    assert len(adapter.calls) == 1


def test_denial_cancellation_and_disabled_execution_never_call_adapter(tmp_path):
    _, _, adapter, agent = setup(tmp_path, enabled=False)
    response = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/lesson")
    assert response.pending_action.enabled is False
    with pytest.raises(ValueError, match="disabled"):
        agent.confirm(response.trace.trace_id, approval(response))
    denied = agent.confirm(response.trace.trace_id, approval(response, False))
    assert denied.trace.status == "cancelled" and adapter.calls == []
    with pytest.raises(ValueError):
        agent.confirm(response.trace.trace_id, approval(response))


def test_confirmation_expiry_and_plan_mutation_are_rejected(tmp_path):
    now = [1000.0]
    _, store, adapter, agent = setup(tmp_path, clock=lambda: now[0])
    response = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/lesson")
    record = store.get_record(response.trace.trace_id)
    record.trace.plan.goal = "Changed goal"
    store.save(record.trace)
    with pytest.raises(ValueError):
        agent.confirm(response.trace.trace_id, approval(response))
    assert adapter.calls == []
    expired = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/other")
    now[0] = expired.pending_action.expires_at + 1
    with pytest.raises(ValueError, match="expired"):
        agent.confirm(expired.trace.trace_id, approval(expired))
    assert adapter.calls == []


def test_confirmation_survives_service_restart_and_does_not_replay_writes_on_resume(tmp_path):
    rag, store, adapter, agent = setup(tmp_path)
    pending = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/lesson")
    restarted = AgentService(
        rag, session_store=AgentSessionStore(store.path), external_adapter=adapter, external_ingestion_enabled=True
    )
    result = restarted.confirm(pending.trace.trace_id, approval(pending))
    assert result.sources and len(adapter.calls) == 1
    with pytest.raises(ValueError):
        restarted.resume(pending.trace.trace_id)
    assert len(adapter.calls) == 1


def test_uncertain_external_failure_is_never_automatically_replayed(tmp_path):
    _, _, adapter, agent = setup(tmp_path)

    def failed(url):
        adapter.calls.append(url)
        raise OSError("may have failed after indexing")

    adapter.ingest = failed
    pending = agent.propose_source(AgentRequest(question="Hemoglobin?"), "https://example.org/lesson")
    result = agent.confirm(pending.trace.trace_id, approval(pending))
    assert result.trace.status == "failed"
    with pytest.raises(ValueError, match="manual_review"):
        agent.resume(pending.trace.trace_id)
    assert len(adapter.calls) == 1


def test_emergency_precedes_proposal_or_memory(tmp_path):
    _, store, adapter, agent = setup(tmp_path)
    result = agent.propose_source(AgentRequest(question="Tôi bị đau ngực và khó thở"), "https://example.org/lesson")
    assert result.safety_warning == "emergency"
    assert result.pending_action is None and adapter.calls == []
    record = store.get_record(result.trace.trace_id)
    assert "đau ngực" not in record.request.question
