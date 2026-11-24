"""Load-test runner: concurrency bound, outcome counting and rates, with a fake HTTP transport (no server)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.evaluation.load_test import LoadConfig, answer_outcome, percentile, run_load
from scripts.load_test import read_key

ANSWER = {"answer": "A [1]", "sources": [{"source_id": 1}], "validation": {"status": "valid"}}


def run(config, handler):
    return asyncio.run(run_load(config, transport=httpx.MockTransport(handler)))


def test_concurrency_is_the_number_of_requests_in_flight():
    in_flight = 0
    peak = 0

    async def handler(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return httpx.Response(200, json=ANSWER)

    report = run(LoadConfig("http://api", ["q1", "q2"], concurrency=3, requests=9), handler)

    assert peak == 3 and report["peak_in_flight"] == 3
    assert report["outcomes"] == {"answered": 9} and report["error_rate"] == 0.0
    assert report["throughput_rps"] > 0 and report["latency_seconds"]["p95"] is not None


def test_rate_limits_server_errors_and_timeouts_are_counted_separately():
    replies = iter(
        [
            httpx.Response(200, json=ANSWER),
            httpx.Response(429, json={"detail": "slow down"}),
            httpx.Response(503, json={"detail": "model down"}),
            "timeout",
        ]
    )

    def handler(request):
        reply = next(replies)
        if reply == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return reply

    report = run(LoadConfig("http://api", ["q"], concurrency=1, requests=4), handler)

    assert report["outcomes"] == {"answered": 1, "http_error": 1, "rate_limited": 1, "timeout": 1}
    assert report["error_rate"] == 0.5 and report["timeout_rate"] == 0.25 and report["rate_limited_rate"] == 0.25


def test_streaming_measures_the_time_to_the_first_event_and_reads_the_result():
    def handler(request):
        assert request.url.path == "/chat/stream"
        body = (
            'event: stage\ndata: {"stage": "guardrails", "phase": "start"}\n\n'
            f"event: result\ndata: {json.dumps(ANSWER)}\n\n"
        )
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    report = run(LoadConfig("http://api", ["q"], concurrency=1, requests=2, stream=True), handler)

    assert report["outcomes"] == {"answered": 2}
    assert report["first_event_seconds"]["p50"] is not None
    assert report["config"]["endpoint"] == "/chat/stream"


def test_the_request_carries_the_key_and_the_body_but_the_report_keeps_no_text():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={**ANSWER, "answer": "secret answer text"})

    report = run(
        LoadConfig("http://api", ["câu hỏi riêng"], requests=1, headers={"Authorization": "Bearer mt_x"}), handler
    )

    assert seen == {"auth": "Bearer mt_x", "body": {"question": "câu hỏi riêng", "rag_mode": "hybrid", "top_k": 5}}
    assert "câu hỏi riêng" not in json.dumps(report, ensure_ascii=False)
    assert "secret answer text" not in json.dumps(report)


def test_outcomes_and_percentiles():
    assert answer_outcome({"answer": "Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp."}) == "refused"
    assert answer_outcome({"safety_warning": "emergency"}) == "safety"
    assert answer_outcome({"validation": {"status": "failed"}}) == "failed"
    assert percentile([1, 2, 3, 4], 0.5) == 2.5 and percentile([], 0.5) is None


def test_invalid_configuration_is_refused():
    with pytest.raises(ValueError):
        run(LoadConfig("http://api", [], requests=1), lambda request: httpx.Response(200, json=ANSWER))


def test_the_key_is_read_from_a_file_with_a_header_line(tmp_path):
    path = tmp_path / "key.txt"
    path.write_text("Key for 'admin' (admin). It is shown only once:\nmt_AbC-123_x\n")

    assert read_key(path) == "mt_AbC-123_x"
