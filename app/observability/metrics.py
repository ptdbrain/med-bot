"""Prometheus metrics for one application instance (its own registry, so tests and reloads never clash).

Labels are bounded on purpose: the route is the matched template, never the raw path, so a scanner requesting
random URLs cannot grow the series.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

UNMATCHED = "<unmatched>"
LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 90, 180)


class _StateCollector:
    """Values read when Prometheus scrapes: queued jobs and index size are never stale counters."""

    def __init__(self) -> None:
        self._ingest_jobs = None
        self._rag_service = None

    def bind(self, ingest_jobs, rag_service) -> None:
        self._ingest_jobs = ingest_jobs
        self._rag_service = rag_service

    def collect(self):
        jobs = GaugeMetricFamily("medtutor_ingest_jobs", "Ingest jobs by state.", labels=["state"])
        if self._ingest_jobs is not None:
            for state, count in self._ingest_jobs.counts_by_state().items():
                jobs.add_metric([state], count)
        yield jobs
        chunks = GaugeMetricFamily("medtutor_index_chunks", "Chunks in the active index.")
        if self._rag_service is not None:
            chunks.add_metric([], self._rag_service.indexed_chunk_count)
        yield chunks


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "medtutor_http_requests", "HTTP requests.", ["method", "route", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "medtutor_http_request_duration_seconds",
            "HTTP request duration.",
            ["method", "route"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.auth_failures = Counter(
            "medtutor_auth_failures", "Requests that presented an invalid API key.", registry=self.registry
        )
        self.rate_limited = Counter(
            "medtutor_rate_limited", "Requests refused by a rate limit.", ["bucket"], registry=self.registry
        )
        self.chat_outcomes = Counter(
            "medtutor_chat_outcomes", "Chat answers by outcome.", ["outcome"], registry=self.registry
        )
        self.stage_duration = Histogram(
            "medtutor_stage_duration_seconds",
            "Time spent in one stage of answering (retrieval, reranking, generation, verification ...).",
            ["stage"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.llm_calls = Counter(
            "medtutor_llm_calls", "Model calls by purpose and outcome.", ["purpose", "outcome"], registry=self.registry
        )
        self.llm_duration = Histogram(
            "medtutor_llm_call_duration_seconds",
            "Duration of one model call.",
            ["purpose"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "medtutor_llm_tokens", "Tokens reported by the model.", ["purpose", "kind"], registry=self.registry
        )
        self.llm_cost = Counter(
            "medtutor_llm_cost_usd",
            "Estimated model cost from LLM_PRICE_INPUT_PER_MTOK / LLM_PRICE_OUTPUT_PER_MTOK (0 for a local model).",
            registry=self.registry,
        )
        self._state = _StateCollector()
        self.registry.register(self._state)

    def bind(self, ingest_jobs, rag_service) -> None:
        """Gauges read the job queue and the index at scrape time; they exist once the application is built."""
        self._state.bind(ingest_jobs, rag_service)

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(method, route).observe(seconds)

    def auth_failure(self) -> None:
        self.auth_failures.inc()

    def rate_limit_rejection(self, bucket: str) -> None:
        self.rate_limited.labels(bucket).inc()

    def chat_outcome(self, outcome: str) -> None:
        self.chat_outcomes.labels(outcome).inc()

    def observe_trace(self, trace) -> None:
        """Stage and model-call series from a finished trace; label values come from fixed sets only."""
        from app.observability.tracing import LLM_OUTCOMES, LLM_PURPOSES, STAGES

        for span in trace.spans:
            self.stage_duration.labels(span.name if span.name in STAGES else "other").observe(span.seconds)
        for call in trace.llm_calls:
            purpose = call.purpose if call.purpose in LLM_PURPOSES else "other"
            self.llm_calls.labels(purpose, call.outcome if call.outcome in LLM_OUTCOMES else "error").inc()
            self.llm_duration.labels(purpose).observe(call.seconds)
            if call.prompt_tokens:
                self.llm_tokens.labels(purpose, "prompt").inc(call.prompt_tokens)
            if call.completion_tokens:
                self.llm_tokens.labels(purpose, "completion").inc(call.completion_tokens)
        cost = trace.cost_usd()
        if cost > 0:
            self.llm_cost.inc(cost)

    def exposition(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
