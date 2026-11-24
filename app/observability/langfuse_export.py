"""Optional Langfuse export of finished traces and their quality scores, through the official SDK.

Off unless `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set and `requirements-langfuse.txt` is installed. It
reuses the OpenTelemetry exporter and adds Langfuse's own attributes: observation types (agent, tool, retriever,
guardrail, evaluator, generation), model, token usage and cost. Scores (answered, validation status, claim support
rate ...) are attached to the trace. The Langfuse trace ID is the `trace_id` the API returned to the user.

Observation input and output are never set: no question, source or answer text leaves the service, and neither does
who asked. A slow or unreachable Langfuse costs nothing at request time (the SDK sends from background threads).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from contextvars import ContextVar

from app.observability.otel import OtelTraceExporter
from app.observability.tracing import LlmCall, Span, Trace

logger = logging.getLogger(__name__)

_TYPES = {
    "guardrails": "guardrail",
    "retrieve.dense": "retriever",
    "retrieve.sparse": "retriever",
    "validate": "evaluator",
    "verify": "evaluator",
    "agent.tool": "tool",
    "agent.verify": "evaluator",
}
_next_trace_id: ContextVar[int | None] = ContextVar("medtutor_langfuse_trace_id", default=None)
# The SDK keeps one client per public key and ignores later settings, so the provider it was given is kept with it.
_clients: dict[str, tuple] = {}
_lock = threading.Lock()


class LangfuseTraceExporter(OtelTraceExporter):
    def __init__(self, tracer, client, *, provider_name: str = "") -> None:
        super().__init__(tracer, provider_name=provider_name)
        self.client = client

    def export(self, finished: Trace) -> None:
        token = _next_trace_id.set(int(finished.trace_id, 16))
        try:
            super().export(finished)
        finally:
            _next_trace_id.reset(token)
        for name, value in finished.scores.items():
            kind = "BOOLEAN" if isinstance(value, bool) else "CATEGORICAL" if isinstance(value, str) else "NUMERIC"
            self.client.create_score(trace_id=finished.trace_id, name=name, value=value, data_type=kind)

    def root_attributes(self, finished: Trace) -> dict:
        return {
            "langfuse.trace.name": finished.name,
            "langfuse.observation.type": "agent" if finished.name == "agent" else "chain",
        }

    def stage_attributes(self, item: Span) -> dict:
        return {"langfuse.observation.type": _TYPES.get(item.name, "span")}

    def call_attributes(self, call: LlmCall, finished: Trace) -> dict:
        usage = {"input": call.prompt_tokens, "output": call.completion_tokens}
        usage = {key: value for key, value in usage.items() if value is not None}
        attributes = {"langfuse.observation.type": "generation", "langfuse.observation.model.name": call.model}
        if usage:
            attributes["langfuse.observation.usage_details"] = json.dumps(usage)
        prices = {"input": finished.price_input_per_mtok, "output": finished.price_output_per_mtok}
        if usage and any(prices.values()):
            cost = {key: round(value * prices[key] / 1_000_000, 10) for key, value in usage.items()}
            attributes["langfuse.observation.cost_details"] = json.dumps(cost)
        return attributes


def _client(settings, span_exporter=None):
    from langfuse import Langfuse
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import RandomIdGenerator, TracerProvider

    class TraceIds(RandomIdGenerator):
        """The root span of an exported trace takes the trace ID the API already returned."""

        def generate_trace_id(self) -> int:
            return _next_trace_id.get() or super().generate_trace_id()

    with _lock:
        if settings.langfuse_public_key not in _clients:
            # Its own provider (not the global one), so nothing else in the process is sent to Langfuse. The resource
            # is spelled out instead of detected: no host name or environment values.
            resource = Resource(
                {"service.name": settings.otel_service_name, "langfuse.environment": settings.langfuse_environment}
            )
            provider = TracerProvider(resource=resource, id_generator=TraceIds())
            client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                base_url=settings.langfuse_base_url,
                environment=settings.langfuse_environment,
                tracer_provider=provider,
                should_export_span=lambda span: True,  # only this exporter writes to the provider
                span_exporter=span_exporter,
            )
            _clients[settings.langfuse_public_key] = (client, provider)
        return _clients[settings.langfuse_public_key]


def create_langfuse_listener(settings, *, span_exporter=None) -> Callable[[Trace], None] | None:
    """A trace listener that sends to Langfuse, or None when it is off or the SDK is missing."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        client, provider = _client(settings, span_exporter)
    except ImportError:
        logger.warning("LANGFUSE_* keys are set but requirements-langfuse.txt is not installed; not exporting")
        return None
    return LangfuseTraceExporter(provider.get_tracer("medtutor"), client, provider_name=settings.llm_provider).export
