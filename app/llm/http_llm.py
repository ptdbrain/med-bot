"""Generation through the /v1 gateway with the same structured-answer contract as Ollama.

The request carries messages, a JSON schema and a maximum output length; the response's `content` is parsed into a
draft. Reasoning/thinking fields a gateway may return are dropped and never reach the answer or the logs. Gateway
failures (after the transport's bounded retries) raise `LLMUnavailable` so /chat answers HTTP 503 instead of
"not in the documents".
"""

from __future__ import annotations

import json
import time

from app.llm.base import LLMProvider, LLMUnavailable
from app.llm.ollama_llm import (
    ANSWER_SCHEMA,
    JUDGE_SCHEMA,
    JUDGE_SYSTEM_PROMPT,
    REPAIR_ALLOWANCE,
    STRUCTURED_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    _parse_draft,
    build_user_prompt,
    repair_note,
)
from app.observability import tracing
from app.providers.http_transport import HttpTransport, ProviderError, ProviderTimeout, require_fingerprint
from app.schemas.answer import GenerationResult
from app.schemas.document import SearchResult


class HttpLLM(LLMProvider):
    def __init__(self, transport: HttpTransport, *, model_fingerprint: str, max_output_tokens: int = 1024) -> None:
        if not model_fingerprint:
            raise ValueError("LLM_HTTP_FINGERPRINT is required for LLM_PROVIDER=http")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        self.transport = transport.with_stage("llm")
        self.model = model_fingerprint
        self.max_output_tokens = max_output_tokens

    def _post(
        self,
        messages: list[dict],
        schema: dict | None,
        *,
        max_output_tokens: int,
        read_timeout=None,
        purpose: str = "generate",
    ) -> dict:
        started = time.perf_counter()
        try:
            body = self._send(messages, schema, max_output_tokens=max_output_tokens, read_timeout=read_timeout)
        except ProviderTimeout:
            tracing.record_llm(purpose, model=self.model, seconds=time.perf_counter() - started, outcome="timeout")
            raise
        except ProviderError:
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

    def _send(self, messages: list[dict], schema: dict | None, *, max_output_tokens: int, read_timeout=None) -> dict:
        payload = {
            "messages": messages,
            "schema": schema,
            "max_output_tokens": max_output_tokens,
            "temperature": 0.1 if schema is not JUDGE_SCHEMA else 0.0,
        }
        body = self.transport.post_json("/v1/generate", payload, read_timeout=read_timeout)
        require_fingerprint(body, self.model, stage=self.transport.stage)
        return body

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, contexts)},
        ]
        try:
            body = self._post(messages, None, max_output_tokens=self.max_output_tokens, purpose="generate_text")
        except ProviderError as exc:
            raise LLMUnavailable(f"Hosted generator '{self.model}' failed: {exc}") from exc
        return str(body.get("content") or "").strip()

    def generate_structured(
        self, question: str, contexts: list[SearchResult], *, errors: list[str] | None = None
    ) -> GenerationResult:
        messages = [
            {"role": "system", "content": STRUCTURED_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, contexts) + repair_note(errors)},
        ]
        try:
            body = self._post(messages, ANSWER_SCHEMA, max_output_tokens=self.max_output_tokens)
        except ProviderError as exc:
            raise LLMUnavailable(f"Hosted generator '{self.model}' failed: {exc}") from exc
        content = str(body.get("content") or "").strip()
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        usage = {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens")}
        finish = str(body.get("finish_reason") or "stop")
        return GenerationResult(_parse_draft(content) if content else None, finish, usage, content)

    def judge_support(self, claim: str, evidence: list[tuple[str, str]], *, timeout: float) -> dict:
        sources = "\n\n".join(f"[{source_id}]\n{text}" for source_id, text in evidence)
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Nguồn:\n{sources}\n\nNhận định: {claim}"},
        ]
        try:
            body = self._post(messages, JUDGE_SCHEMA, max_output_tokens=256, read_timeout=timeout, purpose="judge")
        except ProviderTimeout as exc:
            raise TimeoutError(str(exc)) from exc
        except ProviderError as exc:
            raise LLMUnavailable(f"Hosted support judge '{self.model}' failed: {exc}") from exc
        data = json.loads(str(body.get("content") or ""))  # json.JSONDecodeError is a ValueError
        if not isinstance(data, dict):
            raise ValueError("support judge returned a non-object")  # noqa: TRY004 - malformed output
        return data

    def prompt_overhead(self, question: str) -> str:
        longest = max(SYSTEM_PROMPT, STRUCTURED_SYSTEM_PROMPT, key=len)
        return longest + "\n" + build_user_prompt(question, []) + REPAIR_ALLOWANCE
