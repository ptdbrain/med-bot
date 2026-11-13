import pytest
from pydantic import ValidationError

from app.agent.policy import PolicyViolation, validate_plan, validate_request
from app.agent.schemas import AgentPlan, AgentRequest, PlanStep


def step(step_id="s1", tool="retrieve", deps=None):
    return PlanStep(id=step_id, tool=tool, arguments={"query": "heart"}, purpose="learn", depends_on=deps or [])


def test_request_rejects_invalid_budgets():
    with pytest.raises(ValidationError):
        AgentRequest(question="x", max_steps=9)
    with pytest.raises(ValidationError):
        AgentRequest(question="x", max_context_tokens=499)


def test_policy_rejects_unknown_tool_and_duplicate_ids():
    plan = AgentPlan(goal="learn", steps=[step(), step("s1", "retrieve")], answer_style="definition")
    with pytest.raises(PolicyViolation, match="duplicate"):
        validate_plan(plan)
    with pytest.raises(ValidationError):
        PlanStep(id="s1", tool="shell", arguments={}, purpose="x")


def test_policy_rejects_cycles_and_unsafe_goal():
    cyclic = AgentPlan(goal="learn", steps=[step("a", deps=["b"]), step("b", deps=["a"])], answer_style="definition")
    with pytest.raises(PolicyViolation, match="cycle"):
        validate_plan(cyclic)
    unsafe = AgentPlan(goal="diagnose my chest pain", steps=[step()], answer_style="definition")
    with pytest.raises(PolicyViolation, match="unsafe"):
        validate_plan(unsafe)


def test_policy_rejects_plan_over_request_limits():
    request = AgentRequest(question="x", max_steps=1, max_tool_calls=1)
    plan = AgentPlan(goal="learn", steps=[step(), step("s2")], answer_style="definition")
    with pytest.raises(PolicyViolation, match="max_steps"):
        validate_request(request, plan)
