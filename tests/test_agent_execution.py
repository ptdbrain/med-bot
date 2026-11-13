from app.agent.executor import AgentExecutor
from app.agent.planner import AgentPlanner
from app.agent.schemas import ToolResult
from app.agent.tools.base import AgentTool
from app.agent.tools.registry import ToolRegistry


class RecordingTool(AgentTool):
    def __init__(self, name, calls, fail=False):
        self.name, self.calls, self.fail = name, calls, fail

    def run(self, arguments, context):
        self.calls.append(self.name)
        return ToolResult(
            step_id=context.step_id,
            ok=not self.fail,
            observation={"results": []} if self.name == "retrieve" else {},
            error_code="injected_failure" if self.fail else None,
        )


def registry(calls, fail=False):
    return ToolRegistry([RecordingTool("retrieve", calls, fail), RecordingTool("summarize_evidence", calls)])


def test_simple_plan_executes_dependency_order():
    calls = []
    tools = registry(calls)
    try:
        trace = AgentExecutor(tools).run(AgentPlanner().plan("What is hypertension?"))
        assert trace.status == "completed"
        assert calls == ["retrieve", "summarize_evidence"]
        assert trace.tool_call_count == trace.step_count == 2
    finally:
        tools.close()


def test_comparison_plan_retrieves_distinct_topics_and_depends_on_both():
    plan = AgentPlanner().plan("So sánh FAST và tăng huyết áp từ nhiều nguồn")
    assert [step.tool for step in plan.steps] == ["retrieve", "retrieve", "compare_sources", "summarize_evidence"]
    assert [step.arguments["query"] for step in plan.steps[:2]] == ["FAST", "tăng huyết áp"]
    assert set(plan.steps[2].depends_on) == {"retrieve-a", "retrieve-b"}


def test_budget_stops_before_execution():
    calls = []
    tools = registry(calls)
    try:
        trace = AgentExecutor(tools).run(AgentPlanner().plan("Hemoglobin?"), max_tool_calls=1)
        assert trace.status == "blocked"
        assert calls == []
        assert trace.tool_call_count == 0
    finally:
        tools.close()


def test_failed_dependency_does_not_run_summary():
    calls = []
    tools = registry(calls, fail=True)
    try:
        trace = AgentExecutor(tools).run(AgentPlanner().plan("Hemoglobin?"))
        assert trace.status == "failed"
        assert trace.errors == ["injected_failure"]
        assert calls == ["retrieve"]
    finally:
        tools.close()
