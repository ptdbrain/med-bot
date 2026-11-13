from __future__ import annotations

import time

from pydantic import ValidationError

from app.agent.content import clipped_text, context_units
from app.agent.policy import PolicyViolation, validate_request
from app.agent.schemas import AgentPlan, AgentRequest, AgentTrace, EvidenceSource
from app.agent.state import ExecutionState


def _bound_arguments(step, state):
    inherited = list(dict.fromkeys(key for dependency in step.depends_on for key in state.step_sources[dependency]))
    arguments = dict(step.arguments)
    name = "source_ids" if step.tool == "compare_sources" else "evidence_ids"
    if step.tool in {"compare_sources", "summarize_evidence"}:
        requested = arguments.get(name) or inherited
        if set(requested) - set(inherited):
            raise PolicyViolation("evidence_outside_dependencies")
        arguments[name] = requested
    return arguments, inherited


def _admit_evidence(result, state, trace):
    admitted = []
    rows = result.observation.get("results", [])
    if not isinstance(rows, list):
        raise PolicyViolation("invalid_evidence_payload")
    for row in rows:
        source = EvidenceSource.model_validate(row)
        if source.chunk_id not in result.source_ids:
            raise PolicyViolation("unlisted_evidence")
        if source.chunk_id in state.evidence:
            previous = state.evidence[source.chunk_id]
            same_snapshot = (
                source.text == previous.text
                or (previous.truncated and source.text.startswith(previous.text))
                or (source.truncated and previous.text.startswith(source.text))
            )
            if not same_snapshot:
                raise PolicyViolation("evidence_conflict")
            admitted.append(state.evidence[source.chunk_id].model_dump())
            continue
        remaining = trace.budget["max_context_tokens"] - trace.budget["used_context_tokens"]
        text = clipped_text(source.text, remaining)
        if not text:
            continue
        source = source.model_copy(update={"text": text, "truncated": source.truncated or text != source.text})
        trace.budget["used_context_tokens"] += context_units(text)
        state.evidence[source.chunk_id] = source
        admitted.append(source.model_dump())
    result.observation["results"] = admitted
    result.source_ids = [source["chunk_id"] for source in admitted]
    trace.evidence_ids = list(state.evidence)


def restore_state(trace):
    state = ExecutionState()
    completed = set()
    steps = {step.id: step for step in trace.plan.steps}
    trace.budget["used_context_tokens"] = 0
    for result in trace.tool_results:
        if (
            not result.ok
            or result.step_id not in steps
            or result.step_id in completed
            or result.tool_name != steps[result.step_id].tool
            or not set(steps[result.step_id].depends_on) <= completed
        ):
            raise PolicyViolation("invalid_checkpoint")
        if result.tool_name == "retrieve":
            _admit_evidence(result, state, trace)
        else:
            _, inherited = _bound_arguments(steps[result.step_id], state)
            if set(result.source_ids) - set(inherited):
                raise PolicyViolation("invalid_checkpoint_sources")
        state.step_sources[result.step_id] = list(result.source_ids)
        completed.add(result.step_id)
    if set(trace.completed_step_ids) != completed or len(trace.completed_step_ids) != len(completed):
        raise PolicyViolation("invalid_completed_steps")
    if trace.step_count != len(completed) or trace.tool_call_count < trace.step_count:
        raise PolicyViolation("invalid_checkpoint_counters")
    return state, completed


class AgentExecutor:
    def __init__(self, registry):
        self.registry = registry

    def run(
        self,
        plan: AgentPlan,
        *,
        request: AgentRequest | None = None,
        session_id=None,
        max_tool_calls=8,
        max_steps=8,
        trace: AgentTrace | None = None,
        on_checkpoint=None,
        is_cancelled=None,
    ) -> AgentTrace:
        request = request or AgentRequest(
            question=plan.goal, session_id=session_id, max_tool_calls=max_tool_calls, max_steps=max_steps
        )
        trace = trace or AgentTrace.new(session_id=request.session_id, plan=plan)
        trace.plan = plan
        if not trace.budget:
            trace.budget = {
                "max_tool_calls": request.max_tool_calls,
                "max_steps": request.max_steps,
                "max_context_tokens": request.max_context_tokens,
                "used_context_tokens": 0,
                "max_duration_ms": int(request.max_duration_seconds * 1000),
                "elapsed_ms": 0,
            }
        try:
            plan = validate_request(request, plan)
            if {step.tool for step in plan.steps} - set(self.registry.names):
                raise PolicyViolation("tool_not_registered")
            state, completed = restore_state(trace)
        except (PolicyViolation, ValidationError, KeyError) as exc:
            trace.fail(str(exc) if isinstance(exc, PolicyViolation) else "invalid_checkpoint", blocked=True)
            if on_checkpoint:
                on_checkpoint(trace)
            return trace
        trace.status = "running"
        remaining = [step for step in plan.steps if step.id not in completed]
        elapsed_before = trace.budget.get("elapsed_ms", 0)
        started = time.monotonic()

        def checkpoint():
            trace.budget["elapsed_ms"] = elapsed_before + int((time.monotonic() - started) * 1000)
            if on_checkpoint:
                on_checkpoint(trace)

        while remaining:
            if is_cancelled and is_cancelled():
                trace.status = "cancelled"
                trace.current_step_id = None
                return trace
            seconds_left = (trace.budget["max_duration_ms"] - elapsed_before) / 1000 - (time.monotonic() - started)
            if seconds_left <= 0:
                trace.fail("agent_timeout")
                checkpoint()
                return trace
            if trace.tool_call_count >= request.max_tool_calls or trace.step_count >= request.max_steps:
                trace.fail("agent_budget_exhausted")
                checkpoint()
                return trace
            ready = next((step for step in remaining if set(step.depends_on) <= completed), None)
            if ready is None:
                trace.fail("plan_dependency_cycle")
                checkpoint()
                return trace
            remaining.remove(ready)
            try:
                arguments, inherited = _bound_arguments(ready, state)
                trace.tool_call_count += 1
                trace.current_step_id = ready.id
                checkpoint()  # Reserve the attempt durably before calling a provider.
                result = self.registry.invoke(
                    ready.tool,
                    ready.id,
                    arguments,
                    evidence=state.evidence,
                    timeout_seconds=seconds_left,
                    is_cancelled=is_cancelled,
                )
                if (is_cancelled and is_cancelled()) or result.error_code == "agent_cancelled":
                    trace.status = "cancelled"
                    trace.current_step_id = None
                    return trace
                if result.ok and ready.tool == "retrieve":
                    _admit_evidence(result, state, trace)
                elif result.ok and set(result.source_ids) - set(inherited):
                    raise PolicyViolation("tool_returned_unknown_evidence")
                trace.tool_results.append(result)
                trace.current_step_id = None
                if not result.ok:
                    trace.fail(result.error_code or "tool_failed")
                    checkpoint()
                    return trace
                trace.step_count += 1
                state.step_sources[ready.id] = list(result.source_ids)
                completed.add(ready.id)
                trace.completed_step_ids.append(ready.id)
                checkpoint()
                if trace.budget["elapsed_ms"] > trace.budget["max_duration_ms"]:
                    trace.fail("agent_timeout")
                    checkpoint()
                    return trace
            except (PolicyViolation, ValidationError):
                trace.fail("invalid_tool_evidence")
                trace.current_step_id = None
                checkpoint()
                return trace
        trace.complete()
        trace.current_step_id = None
        checkpoint()
        return trace
