"""Per-request tracing: how long each stage took, which model calls were made, their tokens and estimated cost.

A trace lives in a context variable, so code deep in retrieval or an LLM adapter records into the current request
without being handed an object. Outside a trace every call is a no-op, which keeps scripts and tests unchanged.

Nothing user-written is recorded: span attributes are numbers and short identifiers chosen by the code (k, attempt,
claim count), and an exception is reduced to "error". Finished traces go to listeners (Prometheus metrics, one JSON
log line, an optional OpenTelemetry exporter); a failing listener is logged and never breaks the request.
"""

from __future__ import annotations

import functools
import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_current: ContextVar[Trace | None] = ContextVar("medtutor_trace", default=None)

# Bounded label values for metrics; anything else is reported as "other".
STAGES = frozenset(
    {
        "guardrails",
        "retrieve.dense",
        "retrieve.sparse",
        "retrieve.fuse",
        "rerank",
        "relevance",
        "sanitize",
        "pack",
        "generate",
        "validate",
        "verify",
        "render",
        "agent.tool",
        "agent.verify",
        "agent.compose",
    }
)
LLM_PURPOSES = frozenset({"generate", "generate_text", "judge"})
LLM_OUTCOMES = frozenset({"ok", "error", "timeout"})


@dataclass
class Span:
    name: str
    start_ns: int
    end_ns: int = 0
    status: str = "ok"
    attributes: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return max(0, self.end_ns - self.start_ns) / 1e9


@dataclass
class LlmCall:
    purpose: str
    model: str
    start_ns: int
    end_ns: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    outcome: str = "ok"

    @property
    def seconds(self) -> float:
        return max(0, self.end_ns - self.start_ns) / 1e9


@dataclass
class Trace:
    name: str
    trace_id: str
    start_ns: int
    attributes: dict = field(default_factory=dict)
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    end_ns: int = 0
    outcome: str = "ok"
    spans: list[Span] = field(default_factory=list)
    llm_calls: list[LlmCall] = field(default_factory=list)
    # Outcome signals for this request, named by the code: a bool, a number or a short status word.
    scores: dict[str, bool | float | str] = field(default_factory=dict)
    # Live progress (stage start/end, model calls) for a streaming response; numbers and stage names only.
    on_event: Callable[[dict], None] | None = None

    @property
    def seconds(self) -> float:
        return max(0, (self.end_ns or time.time_ns()) - self.start_ns) / 1e9

    def emit(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception as exc:  # noqa: BLE001 - a closed stream must not break the answer
            logger.warning("trace event listener failed: %s", type(exc).__name__)

    def score(self, name: str, value: bool | float | str) -> None:
        self.scores[name] = value

    def tokens(self) -> tuple[int, int]:
        prompt = sum(call.prompt_tokens or 0 for call in self.llm_calls)
        completion = sum(call.completion_tokens or 0 for call in self.llm_calls)
        return prompt, completion

    def cost_usd(self) -> float:
        prompt, completion = self.tokens()
        return (prompt * self.price_input_per_mtok + completion * self.price_output_per_mtok) / 1_000_000

    def summary(self) -> dict:
        prompt, completion = self.tokens()
        by_purpose: dict[str, dict] = {}
        for call in self.llm_calls:
            entry = by_purpose.setdefault(
                call.purpose, {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
            )
            entry["calls"] += 1
            entry["errors"] += call.outcome != "ok"
            entry["prompt_tokens"] += call.prompt_tokens or 0
            entry["completion_tokens"] += call.completion_tokens or 0
            entry["seconds"] = round(entry["seconds"] + call.seconds, 3)
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "attributes": dict(self.attributes),
            "outcome": self.outcome,
            "duration_ms": round(self.seconds * 1000, 1),
            "scores": dict(self.scores),
            "stages": [
                {
                    "name": span.name,
                    "ms": round(span.seconds * 1000, 1),
                    "status": span.status,
                    "attributes": dict(span.attributes),
                }
                for span in self.spans
            ],
            "llm": {
                "calls": len(self.llm_calls),
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost_usd": round(self.cost_usd(), 8),
                "by_purpose": by_purpose,
            },
        }


def current() -> Trace | None:
    return _current.get()


def current_trace_id() -> str | None:
    active = _current.get()
    return active.trace_id if active else None


@contextmanager
def trace(
    name: str,
    *,
    listeners: list[Callable[[Trace], None]] | None = None,
    on_event: Callable[[dict], None] | None = None,
    price_input_per_mtok: float = 0.0,
    price_output_per_mtok: float = 0.0,
    **attributes,
) -> Iterator[Trace]:
    """Start a trace, or join the one already running (a nested call never opens a second trace)."""
    active = _current.get()
    if active is not None:
        yield active
        return
    active = Trace(
        name,
        uuid.uuid4().hex,
        time.time_ns(),
        dict(attributes),
        price_input_per_mtok=price_input_per_mtok,
        price_output_per_mtok=price_output_per_mtok,
        on_event=on_event,
    )
    token = _current.set(active)
    try:
        yield active
    except BaseException:
        active.outcome = "error"
        raise
    finally:
        active.end_ns = time.time_ns()
        _current.reset(token)
        for listener in listeners or []:
            try:
                listener(active)
            except Exception as exc:  # noqa: BLE001 - an exporter must never turn a good answer into an error
                logger.warning("trace listener failed: %s", type(exc).__name__)


@contextmanager
def span(name: str, **attributes) -> Iterator[Span | None]:
    active = _current.get()
    if active is None:
        yield None
        return
    item = Span(name, time.time_ns(), attributes=dict(attributes))
    active.emit({"stage": name, "phase": "start", **item.attributes})
    try:
        yield item
    except BaseException:
        item.status = "error"
        raise
    finally:
        item.end_ns = time.time_ns()
        active.spans.append(item)
        active.emit({"stage": name, "phase": "end", "status": item.status, "ms": round(item.seconds * 1000, 1)})


def traced(name: str):
    """Decorator form of `span` for a function or method."""

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with span(name):
                return function(*args, **kwargs)

        return wrapper

    return decorate


def record_llm(
    purpose: str,
    *,
    model: str,
    seconds: float,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    outcome: str = "ok",
) -> None:
    """One model call. Adapters call this after each request; the end time is now and the start is derived."""
    active = _current.get()
    if active is None:
        return
    end = time.time_ns()
    call = LlmCall(
        purpose,
        model,
        end - int(max(0.0, seconds) * 1e9),
        end,
        _as_int(prompt_tokens),
        _as_int(completion_tokens),
        outcome,
    )
    active.llm_calls.append(call)
    active.emit({"llm": purpose, "phase": "end", "outcome": outcome, "ms": round(call.seconds * 1000, 1)})


def _as_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def log_trace(active: Trace) -> None:
    """One structured log line per traced request: numbers only, never the question or the answer."""
    summary = active.summary()
    logging.getLogger("medtutor.trace").info(
        "trace",
        extra={
            "trace_id": summary["trace_id"],
            "trace_name": summary["name"],
            "outcome": summary["outcome"],
            "duration_ms": summary["duration_ms"],
            "stages_ms": {stage["name"]: stage["ms"] for stage in summary["stages"]},
            "llm_calls": summary["llm"]["calls"],
            "prompt_tokens": summary["llm"]["prompt_tokens"],
            "completion_tokens": summary["llm"]["completion_tokens"],
            "cost_usd": summary["llm"]["cost_usd"],
            **{f"attr_{key}": value for key, value in summary["attributes"].items()},
        },
    )
