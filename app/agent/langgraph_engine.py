"""The agent's plan execution as a LangGraph state graph (`AGENT_ENGINE=langgraph`, `requirements-langgraph.txt`).

    admit ──(blocked)──────────────► END
      └──► select ──(finished/stopped)──► END
             ▲  └──► call_tool ──(stopped)──► END
             └────────────┘

The graph owns the order of work only. Every rule (plan policy, budgets, cancellation, evidence admission, durable
checkpoints) stays in `PlanRun`, which the native loop uses too, and the session store remains the only checkpoint:
no LangGraph checkpointer is attached, so question and evidence text are not written to a second place. LangSmith
tracing is forced off for the same reason: a stray `LANGSMITH_TRACING=true` would upload the graph's inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from app.agent.executor import AgentExecutor, PlanRun


class GraphState(TypedDict, total=False):
    step: Any
    running: bool


@dataclass
class RunContext:
    run: PlanRun


def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.runtime import Runtime
    except ImportError as exc:
        raise RuntimeError("AGENT_ENGINE=langgraph needs `pip install -r requirements-langgraph.txt`") from exc

    def admit(state: GraphState, runtime: Runtime[RunContext]) -> GraphState:
        return {"running": runtime.context.run.start()}

    def select(state: GraphState, runtime: Runtime[RunContext]) -> GraphState:
        step = runtime.context.run.next_step()
        return {"step": step, "running": step is not None}

    def call_tool(state: GraphState, runtime: Runtime[RunContext]) -> GraphState:
        return {"running": runtime.context.run.execute(state["step"])}

    def after_admit(state: GraphState) -> Literal["select", "__end__"]:
        return "select" if state["running"] else END

    def after_select(state: GraphState) -> Literal["call_tool", "__end__"]:
        return "call_tool" if state["running"] else END

    def after_tool(state: GraphState) -> Literal["select", "__end__"]:
        return "select" if state["running"] else END

    graph = StateGraph(GraphState, context_schema=RunContext)
    graph.add_node("admit", admit)
    graph.add_node("select", select)
    graph.add_node("call_tool", call_tool)
    graph.add_edge(START, "admit")
    graph.add_conditional_edges("admit", after_admit)
    graph.add_conditional_edges("select", after_select)
    graph.add_conditional_edges("call_tool", after_tool)
    return graph.compile(name="medtutor-agent")


class LangGraphExecutor(AgentExecutor):
    engine = "langgraph"

    def __init__(self, registry):
        super().__init__(registry)
        self.graph = build_graph()  # compiled once; each run brings its own context

    def _drive(self, run: PlanRun) -> None:
        from langsmith import tracing_context

        # admit + (select + call_tool) per step + the last select, with room to spare. The plan's own budgets stop
        # a run long before this; it only bounds a bug in the graph.
        limit = 2 * len(run.plan.steps) + 8
        with tracing_context(enabled=False):
            self.graph.invoke({}, config={"recursion_limit": limit}, context=RunContext(run))
