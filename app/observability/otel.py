"""Optional OpenTelemetry export of finished request traces over OTLP/HTTP (Phoenix, Langfuse, Jaeger, a collector).

Off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set and `requirements-otel.txt` is installed. A trace becomes one root
span with a child per stage; each model call is a child of the stage it ran in (generation, verification) and carries
the GenAI attributes (`gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`) that these tools read.
Only numbers and identifiers chosen by the code are exported: never the question, the sources or the answer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from app.observability.tracing import LlmCall, Span, Trace

logger = logging.getLogger(__name__)


def _attribute(value):
    return value if isinstance(value, (bool, int, float, str)) else str(value)


class OtelTraceExporter:
    def __init__(self, tracer, *, provider_name: str = "") -> None:
        self.tracer = tracer
        self.provider_name = provider_name

    def export(self, finished: Trace) -> None:
        from opentelemetry.trace import Status, StatusCode, set_span_in_context

        prompt, completion = finished.tokens()
        root = self.tracer.start_span(
            f"medtutor.{finished.name}",
            context=self.root_context(finished),
            start_time=finished.start_ns,
            attributes={
                "medtutor.trace_id": finished.trace_id,
                "medtutor.outcome": finished.outcome,
                "medtutor.llm.calls": len(finished.llm_calls),
                "gen_ai.usage.input_tokens": prompt,
                "gen_ai.usage.output_tokens": completion,
                "medtutor.cost_usd": round(finished.cost_usd(), 8),
                **{f"medtutor.{key}": _attribute(value) for key, value in finished.attributes.items()},
                **{f"medtutor.score.{key}": _attribute(value) for key, value in finished.scores.items()},
                **self.root_attributes(finished),
            },
        )
        if finished.outcome != "ok":
            root.set_status(Status(StatusCode.ERROR))
        root_context = set_span_in_context(root)
        stages = []
        for item in finished.spans:
            stage = self.tracer.start_span(
                item.name,
                context=root_context,
                start_time=item.start_ns,
                attributes={
                    **{f"medtutor.{key}": _attribute(value) for key, value in item.attributes.items()},
                    **self.stage_attributes(item),
                },
            )
            if item.status != "ok":
                stage.set_status(Status(StatusCode.ERROR))
            stages.append((item, stage))
        for call in finished.llm_calls:
            parent = _containing(stages, call.start_ns, call.end_ns)
            attributes = {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": call.model,
                "medtutor.llm.purpose": call.purpose,
                "medtutor.llm.outcome": call.outcome,
            }
            if self.provider_name:
                attributes["gen_ai.provider.name"] = self.provider_name
            if call.prompt_tokens is not None:
                attributes["gen_ai.usage.input_tokens"] = call.prompt_tokens
            if call.completion_tokens is not None:
                attributes["gen_ai.usage.output_tokens"] = call.completion_tokens
            span = self.tracer.start_span(
                f"llm.{call.purpose}",
                context=set_span_in_context(parent) if parent is not None else root_context,
                start_time=call.start_ns,
                attributes={**attributes, **self.call_attributes(call, finished)},
            )
            if call.outcome != "ok":
                span.set_status(Status(StatusCode.ERROR))
            span.end(end_time=call.end_ns)
        for item, stage in stages:
            stage.end(end_time=item.end_ns)
        root.end(end_time=finished.end_ns)

    # Hooks for a backend with its own vocabulary (langfuse_export.py).
    def root_context(self, finished: Trace):
        """The context the root span starts in: an empty one, so the trace never joins an unrelated active span."""
        from opentelemetry.context import Context

        return Context()

    def root_attributes(self, finished: Trace) -> dict:
        return {}

    def stage_attributes(self, item: Span) -> dict:
        return {}

    def call_attributes(self, call: LlmCall, finished: Trace) -> dict:
        return {}


def _containing(stages, start_ns: int, end_ns: int):
    """The shortest stage the call ended in, so a judge call sits under `verify`. The call's start is derived from a
    different clock (its measured duration), so only its end is compared."""
    best = None
    for item, stage in stages:
        shorter = best is None or (item.end_ns - item.start_ns) < (best[0].end_ns - best[0].start_ns)
        if item.start_ns <= end_ns <= item.end_ns and shorter:
            best = (item, stage)
    return best[1] if best else None


def create_otel_listener(settings) -> Callable[[Trace], None] | None:
    """A trace listener that exports over OTLP/HTTP, or None when export is off or the SDK is missing."""
    if not settings.otel_endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but requirements-otel.txt is not installed; not exporting")
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": settings.otel_service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{settings.otel_endpoint}/v1/traces")))
    exporter = OtelTraceExporter(provider.get_tracer("medtutor"), provider_name=settings.llm_provider)
    return exporter.export
