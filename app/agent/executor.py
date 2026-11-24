"""Run a validated plan under budgets, with a durable checkpoint around every tool call.

`PlanRun` holds every rule (plan policy, budgets, cancellation, evidence admission, checkpoints) as small steps; an
engine only decides the order they are called in. `AgentExecutor` is the plain loop; `langgraph_engine.py` drives the
same steps as a LangGraph state graph, so both behave identically.
"""

from __future__ import annotations

import time

from pydantic import ValidationError

from app.agent.content import clipped_text, context_units
from app.agent.policy import PolicyViolation, validate_request
from app.agent.schemas import AgentPlan, AgentRequest, AgentTrace, EvidenceSource
from app.agent.state import ExecutionState
from app.observability import tracing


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


class PlanRun:
    """One execution of one plan. Call `start`, then `next_step` and `execute` in turn until one says stop."""

    def __init__(self, registry, plan, *, request, trace, on_checkpoint=None, is_cancelled=None):
        self.registry = registry
        self.plan = plan
        self.request = request
        self.trace = trace
        self.on_checkpoint = on_checkpoint
        self.is_cancelled = is_cancelled
        self.state = ExecutionState()
        self.completed: set[str] = set()
        self.remaining: list = []
        self._elapsed_before = 0
        self._started = time.monotonic()
        self._seconds_left = 0.0

    def start(self) -> bool:
        """Check the whole plan and restore earlier steps. False: the run is blocked and no tool may be called."""
        trace, request = self.trace, self.request
        trace.plan = self.plan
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
            self.plan = validate_request(request, self.plan)
            if {step.tool for step in self.plan.steps} - set(self.registry.names):
                raise PolicyViolation("tool_not_registered")
            self.state, self.completed = restore_state(trace)
        except (PolicyViolation, ValidationError, KeyError) as exc:
            trace.fail(str(exc) if isinstance(exc, PolicyViolation) else "invalid_checkpoint", blocked=True)
            if self.on_checkpoint:
                self.on_checkpoint(trace)
            return False
        trace.status = "running"
        self.remaining = [step for step in self.plan.steps if step.id not in self.completed]
        self._elapsed_before = trace.budget.get("elapsed_ms", 0)
        self._started = time.monotonic()
        return True

    def next_step(self):
        """The next step whose dependencies are done, or None when the run is over (the trace says how it ended)."""
        if not self.remaining:
            self.trace.complete()
            self.trace.current_step_id = None
            self._checkpoint()
            return None
        if self._cancelled():
            return self._cancel()
        elapsed = time.monotonic() - self._started
        self._seconds_left = (self.trace.budget["max_duration_ms"] - self._elapsed_before) / 1000 - elapsed
        if self._seconds_left <= 0:
            return self._stop("agent_timeout")
        if self.trace.tool_call_count >= self.request.max_tool_calls or self.trace.step_count >= self.request.max_steps:
            return self._stop("agent_budget_exhausted")
        ready = next((step for step in self.remaining if set(step.depends_on) <= self.completed), None)
        if ready is None:
            return self._stop("plan_dependency_cycle")
        self.remaining.remove(ready)
        return ready

    def execute(self, step) -> bool:
        """Call the step's tool and admit what it returned. False: the run is over."""
        try:
            arguments, inherited = _bound_arguments(step, self.state)
            self.trace.tool_call_count += 1
            self.trace.current_step_id = step.id
            self._checkpoint()  # Reserve the attempt durably before calling a provider.
            with tracing.span("agent.tool", tool=step.tool) as span:
                result = self.registry.invoke(
                    step.tool,
                    step.id,
                    arguments,
                    evidence=self.state.evidence,
                    timeout_seconds=self._seconds_left,
                    is_cancelled=self.is_cancelled,
                )
                if span is not None and not result.ok:
                    span.status = "error"
            if self._cancelled() or result.error_code == "agent_cancelled":
                self._cancel()
                return False
            return self._record(step, inherited, result)
        except (PolicyViolation, ValidationError):
            self.trace.fail("invalid_tool_evidence")
            self.trace.current_step_id = None
            self._checkpoint()
            return False

    def _record(self, step, inherited, result) -> bool:
        trace = self.trace
        if result.ok and step.tool == "retrieve":
            _admit_evidence(result, self.state, trace)
        elif result.ok and set(result.source_ids) - set(inherited):
            raise PolicyViolation("tool_returned_unknown_evidence")
        trace.tool_results.append(result)
        trace.current_step_id = None
        if not result.ok:
            self._stop(result.error_code or "tool_failed")
            return False
        trace.step_count += 1
        self.state.step_sources[step.id] = list(result.source_ids)
        self.completed.add(step.id)
        trace.completed_step_ids.append(step.id)
        self._checkpoint()
        if trace.budget["elapsed_ms"] > trace.budget["max_duration_ms"]:
            self._stop("agent_timeout")
            return False
        return True

    def _cancelled(self) -> bool:
        return bool(self.is_cancelled and self.is_cancelled())

    def _cancel(self) -> None:
        self.trace.status = "cancelled"
        self.trace.current_step_id = None

    def _stop(self, code: str) -> None:
        self.trace.fail(code)
        self._checkpoint()

    def _checkpoint(self) -> None:
        elapsed = int((time.monotonic() - self._started) * 1000)
        self.trace.budget["elapsed_ms"] = self._elapsed_before + elapsed
        if self.on_checkpoint:
            self.on_checkpoint(self.trace)


class AgentExecutor:
    """The default engine: a plain loop over the plan's steps."""

    engine = "native"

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
        self._drive(
            PlanRun(
                self.registry,
                plan,
                request=request,
                trace=trace,
                on_checkpoint=on_checkpoint,
                is_cancelled=is_cancelled,
            )
        )
        return trace

    def _drive(self, run: PlanRun) -> None:
        if not run.start():
            return
        while (step := run.next_step()) is not None:
            if not run.execute(step):
                return
