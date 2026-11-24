"""Generation through any server that speaks the OpenAI chat-completions format (OpenAI, Groq, OpenRouter, Gemini's
compatible endpoint, vLLM ...). It keeps the same structured-answer contract as the Ollama adapter.

What leaves the machine: the question and the retrieved source passages. The key is sent only in the
`Authorization` header; it never appears in an exception message, a log line or `repr`. Reasoning fields a server may
return are dropped and never reach the answer. A failure raises `LLMUnavailable`, so /chat answers HTTP 503 instead of
"not in the documents".
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

import requests

from app.llm.base import LLMProvider, LLMUnavailable
from app.llm.ollama_llm import (
    ANSWER_SCHEMA,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM_PROMPT,
    REPAIR_ALLOWANCE,
    STRUCTURED_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    HttpSession,
    _parse_draft,
    build_user_prompt,
    repair_note,
)
from app.observability import tracing
from app.rag.answer_validation import THINK_BLOCK
from app.schemas.answer import GenerationResult
from app.schemas.document import SearchResult

logger = logging.getLogger(__name__)

RESPONSE_FORMATS = ("json_object", "json_schema", "none")
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
AUTH_STATUSES = frozenset({401, 403})
MAX_RETRY_AFTER_SECONDS = 10.0


class OpenAICompatibleLLM(LLMProvider):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60,
        max_output_tokens: int = 1024,
        response_format: str = "json_object",
        max_retries: int = 2,
        session: HttpSession | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url.strip():
            raise ValueError("LLM_API_BASE is required for LLM_PROVIDER=openai-compatible")
        if not api_key:
            raise ValueError("LLM_API_KEY is required for LLM_PROVIDER=openai-compatible")
        if not model.strip():
            raise ValueError("LLM_API_MODEL is required for LLM_PROVIDER=openai-compatible")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if response_format not in RESPONSE_FORMATS:
            raise ValueError(f"response_format must be one of {', '.join(RESPONSE_FORMATS)}")
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.response_format = response_format
        self.max_retries = max(0, max_retries)
        self.session = session or requests.Session()
        self._sleep = sleep
        self._api_key = api_key

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatibleLLM({self.base_url!r}, model={self.model!r})"

    # -- transport -----------------------------------------------------------------------------------------------

    def _post(self, payload: dict, *, timeout: float) -> dict:
        """POST /chat/completions with bounded retries. Only the status and the attempt are ever reported."""
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(url, json=payload, headers=headers, timeout=timeout)
            except requests.Timeout as exc:
                raise TimeoutError(f"{self.model}: request timed out after {timeout}s") from exc
            except requests.RequestException as exc:
                raise LLMUnavailable(f"{self.model}: API unreachable ({type(exc).__name__})") from exc
            status = response.status_code
            if status in AUTH_STATUSES:
                raise LLMUnavailable(f"{self.model}: authentication failed (HTTP {status}); check LLM_API_KEY")
            if status in RETRYABLE_STATUSES and attempt < self.max_retries:
                delay = _retry_delay(response.headers, attempt)
                logger.warning("llm api status=%s attempt=%d retry_in=%.1fs", status, attempt + 1, delay)
                self._sleep(delay)
                continue
            if status != 200:
                raise LLMUnavailable(f"{self.model}: API answered HTTP {status}")
            try:
                body = response.json()
            except ValueError as exc:
                raise LLMUnavailable(f"{self.model}: API response is not JSON") from exc
            if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
                raise LLMUnavailable(f"{self.model}: API response has no choices")
            return body
        raise LLMUnavailable(f"{self.model}: API unavailable")  # pragma: no cover - the loop always returns or raises

    def _generation_request(
        self, messages: list[dict], schema: dict | None, *, max_tokens: int, temperature: float, purpose: str
    ) -> dict:
        """A timeout while writing the answer is an outage (HTTP 503), not a verdict; only the judge reports it as one."""
        try:
            return self._request(
                messages,
                schema,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=self.timeout_seconds,
                purpose=purpose,
            )
        except TimeoutError as exc:
            raise LLMUnavailable(str(exc)) from exc

    def _request(
        self,
        messages: list[dict],
        schema: dict | None,
        *,
        max_tokens: int,
        temperature: float,
        timeout: float,
        purpose: str = "generate",
    ) -> dict:
        started = time.perf_counter()
        try:
            body = self._build_and_post(
                messages, schema, max_tokens=max_tokens, temperature=temperature, timeout=timeout
            )
        except TimeoutError:
            tracing.record_llm(purpose, model=self.model, seconds=time.perf_counter() - started, outcome="timeout")
            raise
        except LLMUnavailable:
            tracing.record_llm(purpose, model=self.model, seconds=time.perf_counter() - started, outcome="error")
            raise
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        tracing.record_llm(
            purpose,
            model=self.model,
            seconds=time.perf_counter() - started,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        return body

    def _build_and_post(
        self, messages: list[dict], schema: dict | None, *, max_tokens: int, temperature: float, timeout: float
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if schema is not None:
            if self.response_format == "json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "medtutor_output", "schema": schema, "strict": False},
                }
            else:
                if self.response_format == "json_object":
                    payload["response_format"] = {"type": "json_object"}
                # The server cannot enforce the shape, so the prompt states it.
                messages[0] = {**messages[0], "content": messages[0]["content"] + _schema_note(schema)}
        return self._post(payload, timeout=timeout)

    # -- LLMProvider ---------------------------------------------------------------------------------------------

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, contexts)},
        ]
        body = self._generation_request(
            messages, None, max_tokens=self.max_output_tokens, temperature=0.1, purpose="generate_text"
        )
        content = _strip_reasoning(_message_content(body))
        if not content:
            raise RuntimeError(f"Model '{self.model}' returned no content.")
        return content

    def generate_structured(
        self, question: str, contexts: list[SearchResult], *, errors: list[str] | None = None
    ) -> GenerationResult:
        messages = [
            {"role": "system", "content": STRUCTURED_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, contexts) + repair_note(errors)},
        ]
        body = self._generation_request(
            messages, ANSWER_SCHEMA, max_tokens=self.max_output_tokens, temperature=0.1, purpose="generate"
        )
        content = _strip_reasoning(_message_content(body))
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        usage = {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens")}
        return GenerationResult(_parse_draft(_json_text(content)) if content else None, _finish(body), usage, content)

    def judge_support(self, claim: str, evidence: list[tuple[str, str]], *, timeout: float) -> dict:
        """Timeout -> TimeoutError; unreachable -> LLMUnavailable; unparsable output -> ValueError (the verifier maps
        these to unknown or a stage error)."""
        sources = "\n\n".join(f"[{source_id}]\n{text}" for source_id, text in evidence)
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Nguồn:\n{sources}\n\nNhận định: {claim}"},
        ]
        body = self._request(messages, JUDGE_SCHEMA, max_tokens=256, temperature=0.0, timeout=timeout, purpose="judge")
        data = json.loads(_json_text(_strip_reasoning(_message_content(body))))  # JSONDecodeError is a ValueError
        if not isinstance(data, dict):
            raise ValueError("support judge returned a non-object")  # noqa: TRY004 - malformed output
        return data

    def prompt_overhead(self, question: str) -> str:
        longest = max(SYSTEM_PROMPT, STRUCTURED_SYSTEM_PROMPT, key=len)
        schema = _schema_note(ANSWER_SCHEMA) if self.response_format != "json_schema" else ""
        return longest + schema + "\n" + build_user_prompt(question, []) + REPAIR_ALLOWANCE


def _retry_delay(headers, attempt: int) -> float:
    raw = (headers or {}).get("Retry-After")
    try:
        delay = float(raw) if raw is not None else 0.5 * (2**attempt)
    except (TypeError, ValueError):
        delay = 0.5 * (2**attempt)
    return max(0.0, min(delay, MAX_RETRY_AFTER_SECONDS))


def _schema_note(schema: dict) -> str:
    return "\n\nChỉ trả về một đối tượng JSON hợp lệ, đúng schema sau, không thêm chữ nào khác:\n" + json.dumps(
        schema, ensure_ascii=False
    )


def _message_content(body: dict) -> str:
    message = (body["choices"][0] or {}).get("message") or {}
    return str(message.get("content") or "").strip()  # `reasoning_content` and similar fields are ignored


def _strip_reasoning(content: str) -> str:
    return THINK_BLOCK.sub("", content).strip()


def _json_text(content: str) -> str:
    """Models sometimes wrap JSON in a markdown fence; remove only that wrapper, never rewrite the JSON itself."""
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def _finish(body: dict) -> str:
    reason = str((body["choices"][0] or {}).get("finish_reason") or "stop")
    if reason == "length":
        return "length"
    return "stop" if reason in {"stop", "end_turn"} else "error"
