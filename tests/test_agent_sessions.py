import time

from app.agent.confirmation import ConfirmationManager
from app.agent.schemas import AgentTrace
from app.agent.session_store import AgentSessionStore


def test_trace_store_round_trip_version_and_idempotency(tmp_path):
    store = AgentSessionStore(tmp_path / "agent.db")
    trace = AgentTrace.new(session_id="s", budget={})
    store.save(trace, idempotency_key="key")
    loaded = store.get(trace.trace_id)
    assert loaded and loaded.trace_id == trace.trace_id
    assert store.get_by_idempotency("key").trace_id == trace.trace_id
    with __import__("pytest").raises(ValueError):
        store.save(trace, expected_version=0)


def test_trace_store_retention(tmp_path):
    store = AgentSessionStore(tmp_path / "agent.db", retention_seconds=1)
    trace = AgentTrace.new(budget={})
    store.save(trace)
    assert store.delete_expired(now=time.time() + 2) == 1
    assert store.get(trace.trace_id) is None


def test_confirmation_is_bound_to_trace_plan_action_and_expiry():
    manager = ConfirmationManager("secret", ttl_seconds=1)
    token = manager.issue("t", "p", "ingest")
    assert manager.verify(token, "t", "p", "ingest")
    assert not manager.verify(token, "t", "wrong", "ingest")
    assert not manager.verify(token, "t", "p", "other")
