"""The LangGraph engine must behave exactly like the native loop: same calls, same trace, same stops."""

from __future__ import annotations

import sys
import time

import pytest

from app.agent.engine import create_executor
from app.agent.planner import AgentPlanner
from app.agent.schemas import AgentPlan, AgentRequest, PlanStep, ToolResult
from app.agent.service import AgentService
from app.agent.session_store import AgentSessionStore, TraceConflict
from app.agent.tools.base import AgentTool
from app.agent.tools.registry import ToolRegistry
from app.config import Settings
from app.observability import tracing
from app.rag.service import RAGService
from app.retrieval.access_scope import document_scope

pytest.importorskip("langgraph")


def row(key, text="Hemoglobin carries oxygen."):
    return {"chunk_id": key, "text": text, "score": 1.0, "metadata": {"title": key}}


class ScriptedTool(AgentTool):
    """Returns what the scenario says, and records that it was called."""

    def __init__(self, name, calls, results=None, delay=0.0):
        self.name, self.calls, self.results, self.delay = name, calls, results or {}, delay

    def run(self, arguments, context):
        self.calls.append(context.step_id)
        time.sleep(self.delay)
        values = {"ok": True, "observation": {"results": []} if self.name == "retrieve" else {}}
        return ToolResult(step_id=context.step_id, **{**values, **self.results.get(context.step_id, {})})


def plan(*steps):
    return AgentPlan(
        goal="Hemoglobin?",
        answer_style="definition",
        steps=[
            PlanStep(
                id=name,
                tool=tool,
                arguments={"query": "Hemoglobin"} if tool == "retrieve" else {"question": "Hemoglobin?"},
                purpose="test",
                depends_on=list(depends),
            )
            for name, tool, depends in steps
        ],
    )


SIMPLE = plan(("a", "retrieve", ()), ("s", "summarize_evidence", ("a",)))
# Listed out of order: the engine has to follow the dependencies, not the list.
DIAMOND = plan(
    ("s", "summarize_evidence", ("a", "b")), ("b", "retrieve", ("a",)), ("a", "retrieve", ()), ("c", "retrieve", ("b",))
)
FOUND = {"a": {"observation": {"results": [row("c1")]}, "source_ids": ["c1"]}}
SCENARIOS = {
    "success": {"plan": SIMPLE, "results": FOUND},
    "dependencies": {"plan": DIAMOND, "results": FOUND},
    "tool_failure": {"plan": SIMPLE, "results": {"a": {"ok": False, "error_code": "injected"}}},
    "unlisted_evidence": {"plan": SIMPLE, "results": {"a": {"observation": {"results": [row("c1")]}}}},
    "unknown_evidence": {"plan": SIMPLE, "results": {**FOUND, "s": {"source_ids": ["forged"]}}},
    "blocked_by_budget": {"plan": SIMPLE, "request": {"max_tool_calls": 1}},
    "cycle": {"plan": plan(("a", "retrieve", ("b",)), ("b", "retrieve", ("a",)))},
    "unregistered_tool": {"plan": plan(("a", "search_documents", ()))},
    "timeout": {"plan": SIMPLE, "request": {"max_duration_seconds": 0.1}, "delay": 0.4},
    "cancelled_before": {"plan": SIMPLE, "cancel_after": 0},
    "cancelled_between": {"plan": SIMPLE, "results": FOUND, "cancel_after": 1},
}


def run(engine, scenario):
    calls, checkpoints = [], []
    tools = ToolRegistry(
        ScriptedTool(name, calls, scenario.get("results"), scenario.get("delay", 0.0))
        for name in ("retrieve", "summarize_evidence")
    )
    limit = scenario.get("cancel_after")
    try:
        trace = create_executor(engine, tools).run(
            scenario["plan"],
            request=AgentRequest(question="Hemoglobin?", **scenario.get("request", {})),
            on_checkpoint=lambda t: checkpoints.append((t.status, t.current_step_id, tuple(t.completed_step_ids))),
            is_cancelled=(lambda: len(calls) >= limit) if limit is not None else None,
        )
    finally:
        tools.close()
    seen = trace.model_dump(exclude={"trace_id", "created_at", "updated_at"})
    seen["budget"].pop("elapsed_ms", None)
    for result in seen["tool_results"]:
        result.pop("duration_ms")
    return {"calls": calls, "checkpoints": checkpoints, "trace": seen}


@pytest.mark.parametrize("name", SCENARIOS)
def test_both_engines_make_the_same_calls_checkpoints_and_trace(name):
    native, graph = run("native", SCENARIOS[name]), run("langgraph", SCENARIOS[name])

    assert graph == native
    expected = {"success": "completed", "dependencies": "completed", "timeout": "failed", "cycle": "blocked"}
    if name in expected:  # the scenario really exercises what its name says
        assert graph["trace"]["status"] == expected[name], graph["trace"]["errors"]
    if name.startswith("cancelled"):
        assert graph["trace"]["status"] == "cancelled"


def test_the_longest_allowed_plan_stays_inside_the_graph_limit():
    chain = [("s0", "retrieve", ())] + [(f"s{i}", "retrieve", (f"s{i - 1}",)) for i in range(1, 8)]
    result = run("langgraph", {"plan": plan(*chain), "request": {"max_steps": 8}})

    assert result["trace"]["status"] == "completed" and len(result["calls"]) == 8


def test_a_lost_lease_reaches_the_caller_instead_of_being_swallowed():
    tools = ToolRegistry([ScriptedTool("retrieve", []), ScriptedTool("summarize_evidence", [])])

    def lost(_trace):
        raise TraceConflict("trace_version_conflict")

    try:
        with pytest.raises(TraceConflict):
            create_executor("langgraph", tools).run(SIMPLE, on_checkpoint=lost)
    finally:
        tools.close()


def make_service(tmp_path, **overrides):
    settings = Settings(
        data_dir=tmp_path,
        index_path=tmp_path / "v.json",
        metadata_db_path=tmp_path / "m.db",
        agent_engine="langgraph",
        **overrides,
    )
    rag = RAGService(settings)
    return rag, AgentService(rag, session_store=AgentSessionStore(tmp_path / "agent.db"))


def test_the_service_uses_the_configured_engine_and_traces_the_run(tmp_path):
    rag, agent = make_service(tmp_path)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    finished = []
    rag.trace_listeners.append(finished.append)

    response = agent.run(AgentRequest(question="Hemoglobin?"))

    assert agent.executor.engine == "langgraph"
    assert response.trace.status == "completed" and response.sources
    (active,) = finished
    assert active.name == "agent" and active.attributes["engine"] == "langgraph"
    names = [span.name for span in active.spans]
    assert names.count("agent.tool") == 2 and {"agent.verify", "agent.compose"} <= set(names)
    assert active.scores == {"agent_completed": True, "answered": True}
    assert "emoglobin" not in str(active.summary())  # no question or document text
    assert tracing.current() is None


def test_tools_called_from_the_graph_keep_the_request_document_scope(tmp_path):
    rag, agent = make_service(tmp_path)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")

    with document_scope(frozenset()):  # this caller may see no document
        hidden = agent.run(AgentRequest(question="Hemoglobin?"))
    visible = agent.run(AgentRequest(question="Hemoglobin?"))

    assert hidden.sources == [] and hidden.trace.evidence_ids == []
    assert visible.sources


def test_langsmith_tracing_is_off_even_when_the_environment_turns_it_on(tmp_path, monkeypatch):
    from langsmith import utils

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    utils.get_env_var.cache_clear()
    seen = []

    class Probe(ScriptedTool):
        def run(self, arguments, context):
            seen.append(utils.tracing_is_enabled())
            return super().run(arguments, context)

    tools = ToolRegistry([Probe("retrieve", []), Probe("summarize_evidence", [])])
    try:
        assert utils.tracing_is_enabled()  # the environment does turn it on outside the graph
        create_executor("langgraph", tools).run(AgentPlanner().plan("Hemoglobin?"))
    finally:
        tools.close()
        monkeypatch.undo()
        utils.get_env_var.cache_clear()
    assert seen and not any(seen)


def test_an_unknown_engine_and_a_missing_dependency_are_clear_errors(monkeypatch):
    with pytest.raises(ValueError, match="agent_engine"):
        Settings(agent_engine="magic")
    with pytest.raises(ValueError, match="agent_engine"):
        create_executor("magic", None)
    monkeypatch.setitem(sys.modules, "langgraph.graph", None)
    with pytest.raises(RuntimeError, match="requirements-langgraph.txt"):
        create_executor("langgraph", None)


@pytest.mark.parametrize(
    ("settings", "name"),
    [
        ({"agent_engine": "langgraph"}, "agent_engine"),
        ({"langfuse_public_key": "pk-lf-x", "langfuse_secret_key": "sk-lf-private"}, "langfuse"),
    ],
)
def test_the_doctor_reports_a_feature_whose_package_is_missing(settings, name, monkeypatch):
    from app.runtime import doctor

    installed = {check.name: check for check in doctor._check_optional_packages(Settings(**settings))}
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda _name: None)
    missing = {check.name: check for check in doctor._check_optional_packages(Settings(**settings))}

    assert installed[name].status in {"ok", "not_checked"} and missing[name].status == "missing"
    assert "sk-lf-private" not in installed[name].message + missing[name].message
