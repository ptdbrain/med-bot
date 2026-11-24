"""Concurrent load test of the chat API: throughput, latency percentiles, error, timeout and rate-limit rates.

Each worker sends questions one after another, so `concurrency` is the number of requests in flight. With `stream`,
POST /chat/stream is used and the time to the first progress event is measured too (what a reader waits before
seeing anything). Questions come from the caller; no answer text is kept in the report, only outcomes and timings.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass, field

import httpx

INSUFFICIENT = "Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp."


@dataclass
class RequestResult:
    status: int | None
    seconds: float
    outcome: str  # answered | refused | failed | safety | rate_limited | timeout | connection_error | http_error
    first_event_seconds: float | None = None


@dataclass
class LoadConfig:
    base_url: str
    questions: list[str]
    concurrency: int = 2
    requests: int = 10
    rag_mode: str = "hybrid"
    top_k: int = 5
    timeout_seconds: float = 240.0
    stream: bool = False
    headers: dict = field(default_factory=dict)


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def answer_outcome(body: dict) -> str:
    if body.get("safety_warning"):
        return "safety"
    if (body.get("validation") or {}).get("status") == "failed":
        return "failed"
    if body.get("sources"):
        return "answered"
    return "refused" if INSUFFICIENT in (body.get("answer") or "") else "answered"


async def _one(client: httpx.AsyncClient, config: LoadConfig, question: str) -> RequestResult:
    payload = {"question": question, "rag_mode": config.rag_mode, "top_k": config.top_k}
    started = time.perf_counter()
    try:
        if not config.stream:
            response = await client.post("/chat", json=payload)
            elapsed = time.perf_counter() - started
            if response.status_code == 429:
                return RequestResult(429, elapsed, "rate_limited")
            if response.status_code != 200:
                return RequestResult(response.status_code, elapsed, "http_error")
            return RequestResult(200, elapsed, answer_outcome(response.json()))
        first_event = None
        async with client.stream("POST", "/chat/stream", json=payload) as response:
            if response.status_code != 200:
                await response.aread()
                outcome = "rate_limited" if response.status_code == 429 else "http_error"
                return RequestResult(response.status_code, time.perf_counter() - started, outcome)
            kind, outcome = None, "http_error"
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    kind = line.split(":", 1)[1].strip()
                    if first_event is None:
                        first_event = time.perf_counter() - started
                elif line.startswith("data:") and kind in {"result", "error"}:
                    data = json.loads(line.split(":", 1)[1])
                    outcome = answer_outcome(data) if kind == "result" else "http_error"
            return RequestResult(200, time.perf_counter() - started, outcome, first_event)
    except httpx.TimeoutException:
        return RequestResult(None, time.perf_counter() - started, "timeout")
    except httpx.TransportError:
        return RequestResult(None, time.perf_counter() - started, "connection_error")


async def run_load(config: LoadConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    if config.concurrency < 1 or config.requests < 1 or not config.questions:
        raise ValueError("concurrency, requests and questions must be positive / non-empty")
    queue: asyncio.Queue[str] = asyncio.Queue()
    for index in range(config.requests):
        queue.put_nowait(config.questions[index % len(config.questions)])
    results: list[RequestResult] = []
    in_flight = 0
    peak = 0

    async with httpx.AsyncClient(
        base_url=config.base_url.rstrip("/"),
        headers=config.headers,
        timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
        transport=transport,
    ) as client:

        async def worker() -> None:
            nonlocal in_flight, peak
            while True:
                try:
                    question = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                in_flight += 1
                peak = max(peak, in_flight)
                try:
                    results.append(await _one(client, config, question))
                finally:
                    in_flight -= 1

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(min(config.concurrency, config.requests))))
        wall = time.perf_counter() - started
    return summarize(results, wall, config, peak)


def summarize(results: list[RequestResult], wall_seconds: float, config: LoadConfig, peak: int) -> dict:
    outcomes = Counter(result.outcome for result in results)
    completed = [r for r in results if r.status == 200]
    latencies = [r.seconds for r in completed]
    first_events = [r.first_event_seconds for r in completed if r.first_event_seconds is not None]
    total = len(results)

    def rate(count: int) -> float:
        return round(count / total, 4) if total else 0.0

    errors = outcomes["http_error"] + outcomes["connection_error"] + outcomes["timeout"]
    return {
        "config": {
            "concurrency": config.concurrency,
            "requests": config.requests,
            "rag_mode": config.rag_mode,
            "top_k": config.top_k,
            "timeout_seconds": config.timeout_seconds,
            "endpoint": "/chat/stream" if config.stream else "/chat",
            "distinct_questions": len(set(config.questions)),
        },
        "peak_in_flight": peak,
        "wall_seconds": round(wall_seconds, 3),
        "throughput_rps": round(len(completed) / wall_seconds, 4) if wall_seconds > 0 else None,
        "outcomes": dict(sorted(outcomes.items())),
        "error_rate": rate(errors),
        "timeout_rate": rate(outcomes["timeout"]),
        "rate_limited_rate": rate(outcomes["rate_limited"]),
        "latency_seconds": {
            "p50": _round(percentile(latencies, 0.5)),
            "p95": _round(percentile(latencies, 0.95)),
            "p99": _round(percentile(latencies, 0.99)),
            "max": _round(max(latencies) if latencies else None),
        },
        "first_event_seconds": (
            {"p50": _round(percentile(first_events, 0.5)), "p95": _round(percentile(first_events, 0.95))}
            if config.stream
            else None
        ),
    }


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None
