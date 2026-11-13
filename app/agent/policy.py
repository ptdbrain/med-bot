"""Validate the entire plan before any tool or provider is called."""

from __future__ import annotations

from pydantic import ValidationError

from app.agent.schemas import AgentPlan, AgentRequest
from app.agent.tools.base import INPUT_MODELS
from app.safety.medical_guardrails import MedicalGuardrails


class PolicyViolation(ValueError):
    pass


def validate_plan(plan: AgentPlan) -> AgentPlan:
    try:
        plan = AgentPlan.model_validate(plan.model_dump())
    except ValidationError as exc:
        raise PolicyViolation("invalid_plan_schema") from exc
    by_id = {step.id: step for step in plan.steps}
    if len(by_id) != len(plan.steps):
        raise PolicyViolation("duplicate step IDs")
    guard = MedicalGuardrails()
    if not guard.check(plan.goal).allowed:
        raise PolicyViolation("unsafe goal")
    state: dict[str, int] = {}
    for step in plan.steps:
        if step.tool not in INPUT_MODELS:
            raise PolicyViolation("unknown tool")
        try:
            arguments = INPUT_MODELS[step.tool].model_validate(step.arguments)
        except ValidationError as exc:
            raise PolicyViolation("invalid_tool_arguments") from exc
        for name in ("query", "question"):
            text = getattr(arguments, name, "")
            if text and not guard.check(text).allowed:
                raise PolicyViolation("unsafe tool arguments")
        if set(step.depends_on) - set(by_id):
            raise PolicyViolation("missing dependency")
        if len(set(step.depends_on)) != len(step.depends_on):
            raise PolicyViolation("duplicate dependencies")

    def visit(node: str):
        if state.get(node) == 1:
            raise PolicyViolation("cycle in plan dependencies")
        if state.get(node) == 2:
            return
        state[node] = 1
        for dependency in by_id[node].depends_on:
            visit(dependency)
        state[node] = 2

    for node in by_id:
        visit(node)
    return plan


def validate_request(request: AgentRequest, plan: AgentPlan) -> AgentPlan:
    plan = validate_plan(plan)
    if not MedicalGuardrails().check(request.question).allowed:
        raise PolicyViolation("unsafe request")
    if len(plan.steps) > request.max_steps:
        raise PolicyViolation("max_steps exceeded")
    if len(plan.steps) > request.max_tool_calls:
        raise PolicyViolation("max_tool_calls exceeded")
    return plan
