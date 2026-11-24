"""Choose what drives a plan: the native loop, or the same steps as a LangGraph graph (AGENT_ENGINE)."""

from __future__ import annotations

from app.agent.executor import AgentExecutor

ENGINES = ("native", "langgraph")


def create_executor(name: str, registry) -> AgentExecutor:
    if name == "native":
        return AgentExecutor(registry)
    if name == "langgraph":
        from app.agent.langgraph_engine import LangGraphExecutor  # optional dependency

        return LangGraphExecutor(registry)
    raise ValueError(f"agent_engine must be one of {', '.join(ENGINES)} (got '{name}')")
