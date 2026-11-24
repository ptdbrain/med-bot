"""OpenAI-compatible generator: request shape, truncation, retries, and no secret in any message. Offline: a fake
session replaces the network, so no API key or account is needed."""

from __future__ import annotations

import json
import logging

import pytest
import requests

from app.config import Settings, redacted_settings
from app.llm.base import LLMUnavailable
from app.llm.factory import create_llm
from app.llm.openai_compatible_llm import OpenAICompatibleLLM
from app.runtime.doctor import _check_llm_api
from tests.rag_helpers import make_result

KEY = "sk-test-secret-123"
BASE = "https://api.example.org/v1"


class Response:
    def __init__(self, status: int, body=None, headers: dict | None = None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class FakeSession:
    """Replays outcomes (responses or exceptions) in order and records each request."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests: list[dict] = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def completion(content: str, finish: str = "stop", **extra) -> Response:
    message = {"role": "assistant", "content": content, **extra}
    return Response(
        200,
        {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        },
    )


def llm(session, **overrides) -> OpenAICompatibleLLM:
    options = {
        "base_url": BASE,
        "api_key": KEY,
        "model": "test-model",
        "max_output_tokens": 900,
        "session": session,
        "sleep": lambda _: None,
    }
    options.update(overrides)
    return OpenAICompatibleLLM(**options)


DRAFT = {"short_answer": "FAST.", "explanation": "", "claims": [{"text": "Méo miệng.", "citation_ids": ["1"]}]}


def test_structured_generation_sends_the_key_only_in_the_header_and_parses_the_draft():
    session = FakeSession(completion(json.dumps(DRAFT)))

    result = llm(session).generate_structured("FAST?", [make_result("a", "Méo miệng là dấu hiệu.")])

    request = session.requests[0]
    assert request["url"] == f"{BASE}/chat/completions"
    assert request["headers"]["Authorization"] == f"Bearer {KEY}"
    payload = request["json"]
    assert KEY not in json.dumps(payload)
    assert payload["model"] == "test-model" and payload["max_tokens"] == 900 and payload["temperature"] == 0.1
    assert payload["response_format"] == {"type": "json_object"}
    assert "short_answer" in payload["messages"][0]["content"]  # the schema is stated in the prompt
    assert result.draft.claims[0].citation_ids == ["1"] and result.finish_reason == "stop"
    assert result.usage == {"prompt_tokens": 11, "completion_tokens": 7}


def test_json_schema_format_is_sent_natively():
    session = FakeSession(completion(json.dumps(DRAFT)))

    llm(session, response_format="json_schema").generate_structured("FAST?", [make_result("a", "x")])

    payload = session.requests[0]["json"]
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["schema"]["required"] == ["short_answer", "claims"]
    assert "schema sau" not in payload["messages"][0]["content"]


def test_a_length_cut_off_is_reported_as_truncated():
    session = FakeSession(completion('{"short_answer": "FA', finish="length"))

    result = llm(session).generate_structured("FAST?", [make_result("a", "x")])

    assert result.finish_reason == "length" and result.draft is None


def test_fenced_json_and_think_blocks_are_unwrapped_and_reasoning_fields_are_dropped():
    fenced = "<think>chain</think>\n```json\n" + json.dumps(DRAFT) + "\n```"
    session = FakeSession(completion(fenced, reasoning_content="secret chain"))

    result = llm(session).generate_structured("FAST?", [make_result("a", "x")])

    assert result.draft is not None and result.draft.short_answer == "FAST."
    assert "secret chain" not in (result.raw_text or "") and "chain" not in (result.raw_text or "")


def test_authentication_failure_is_llm_unavailable_without_retry_or_the_key():
    session = FakeSession(Response(401, {"error": {"message": f"bad key {KEY}"}}))

    with pytest.raises(LLMUnavailable) as raised:
        llm(session).generate_structured("FAST?", [make_result("a", "x")])

    assert len(session.requests) == 1
    assert KEY not in str(raised.value) and "401" in str(raised.value)


def test_rate_limits_are_retried_with_a_capped_wait_then_succeed(caplog):
    waits: list[float] = []
    session = FakeSession(Response(429, {}, {"Retry-After": "999"}), Response(503, {}), completion(json.dumps(DRAFT)))

    with caplog.at_level(logging.DEBUG):
        result = llm(session, sleep=waits.append).generate_structured("FAST?", [make_result("a", "x")])

    assert result.draft is not None and len(session.requests) == 3
    assert waits == [10.0, 1.0]  # Retry-After is capped; the second wait is the default backoff
    assert KEY not in caplog.text


def test_the_retry_budget_is_bounded_and_ends_as_llm_unavailable():
    session = FakeSession(Response(429, {}), Response(429, {}), Response(429, {}))

    with pytest.raises(LLMUnavailable, match="429"):
        llm(session).generate_structured("FAST?", [make_result("a", "x")])

    assert len(session.requests) == 3


def test_timeouts_and_network_errors_while_generating_are_llm_unavailable():
    for outcome in (requests.Timeout("slow"), requests.ConnectionError(f"cannot reach {KEY}")):
        with pytest.raises(LLMUnavailable) as raised:
            llm(FakeSession(outcome)).generate_structured("FAST?", [make_result("a", "x")])
        assert KEY not in str(raised.value)


def test_a_judge_timeout_is_a_timeout_error_and_the_deadline_is_the_callers():
    session = FakeSession(requests.Timeout("slow"))

    with pytest.raises(TimeoutError):
        llm(session).judge_support("claim", [("1", "source")], timeout=7)

    assert session.requests[0]["timeout"] == 7


def test_the_support_judge_returns_a_verdict_and_rejects_malformed_output():
    verdict = {"verdict": "supported", "evidence_ids": ["1"], "reason": "stated"}
    session = FakeSession(completion(json.dumps(verdict)))

    assert llm(session).judge_support("claim", [("1", "source")], timeout=30) == verdict
    assert session.requests[0]["json"]["temperature"] == 0.0 and session.requests[0]["json"]["max_tokens"] == 256

    for content in ("not json", "[1, 2]"):
        with pytest.raises(ValueError):
            llm(FakeSession(completion(content))).judge_support("claim", [("1", "s")], timeout=30)


def test_responses_that_break_the_contract_are_llm_unavailable():
    for response in (Response(200, None), Response(200, {"choices": []}), Response(500, {})):
        with pytest.raises(LLMUnavailable):
            llm(FakeSession(response), max_retries=0).generate_structured("Q?", [make_result("a", "x")])


def test_the_key_never_shows_in_repr_or_in_the_redacted_settings():
    assert KEY not in repr(llm(FakeSession()))
    settings = Settings(llm_provider="openai-compatible", llm_api_key=KEY)
    assert KEY not in repr(settings) and redacted_settings(settings)["llm_api_key"] == "***"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"base_url": " "}, "LLM_API_BASE"),
        ({"api_key": ""}, "LLM_API_KEY"),
        ({"model": ""}, "LLM_API_MODEL"),
        ({"response_format": "xml"}, "response_format"),
        ({"max_output_tokens": 0}, "max_output_tokens"),
    ],
)
def test_incomplete_configuration_names_the_missing_variable(override, message):
    with pytest.raises(ValueError, match=message):
        llm(FakeSession(), **override)


def test_the_factory_builds_the_adapter_from_settings():
    settings = Settings(
        llm_provider="openai-compatible",
        llm_api_base=BASE,
        llm_api_key=KEY,
        llm_api_model="test-model",
        llm_api_response_format="json_schema",
    )

    adapter = create_llm(settings)

    assert isinstance(adapter, OpenAICompatibleLLM)
    assert adapter.max_output_tokens == settings.llm_output_reserve and adapter.response_format == "json_schema"
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        create_llm(Settings(llm_provider="openai-compatible", llm_api_base=BASE, llm_api_model="m"))


def test_the_answer_budget_reserves_room_for_the_schema_note_unless_it_is_sent_natively():
    plain = llm(FakeSession()).prompt_overhead("Q?")
    native = llm(FakeSession(), response_format="json_schema").prompt_overhead("Q?")

    assert len(plain) > len(native)


def test_doctor_reports_missing_variables_without_contacting_the_provider():
    missing = _check_llm_api(Settings(llm_provider="openai-compatible", llm_api_base=BASE))
    assert missing.status == "error" and "LLM_API_KEY" in missing.message and "LLM_API_MODEL" in missing.message
    ready = _check_llm_api(
        Settings(llm_provider="openai-compatible", llm_api_base=BASE, llm_api_key=KEY, llm_api_model="m")
    )
    assert ready.status == "not_checked" and KEY not in ready.message
