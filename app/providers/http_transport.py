"""JSON-over-HTTP transport for the /v1 inference gateway.

Timeouts: (connect, read) per attempt, bounded by a total deadline. Retries: at most `max_retries` (2) and only
for 429/503, waiting `Retry-After` (seconds or HTTP date) capped at `retry_after_cap`, or a short backoff; never
for authentication failures, timeouts or other statuses. A cancellation callback ends retries. Logs carry only
the stage, status, attempt and latency — never the token, the payload or the response body.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from email.utils import parsedate_to_datetime

import requests

logger = logging.getLogger(__name__)
RETRYABLE_STATUSES = frozenset({429, 503})


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUSES


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, stage: str, status: int | None = None) -> None:
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.status = status


class ProviderAuthError(ProviderError):
    """401/403: wrong or missing token. Not retried."""


class ProviderTimeout(ProviderError):
    """A request or the total deadline timed out."""


class ProviderUnavailable(ProviderError):
    """The gateway could not be reached."""


class ProviderProtocolError(ProviderError):
    """The response broke the contract (not JSON, missing fields, wrong shape, count, dimension, fingerprint)."""


class ProviderCancelled(ProviderError):
    """The caller cancelled while waiting to retry."""


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class HttpTransport:
    def __init__(
        self,
        base_url: str,
        *,
        stage: str,
        token: str | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 60.0,
        deadline_seconds: float = 120.0,
        max_retries: int = 2,
        retry_after_cap: float = 10.0,
        session=None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("GATEWAY_URL is required for HTTP providers")
        self.base_url = base_url.rstrip("/")
        self.stage = stage
        self._token = token
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.deadline_seconds = deadline_seconds
        self.max_retries = max_retries
        self.retry_after_cap = retry_after_cap
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self.cancelled = cancelled

    def __repr__(self) -> str:  # never show the token
        return f"HttpTransport({self.base_url!r}, stage={self.stage!r})"

    @classmethod
    def from_settings(cls, settings, *, stage: str, **overrides) -> HttpTransport:
        if not settings.gateway_url:
            raise ValueError(f"GATEWAY_URL is required for the {stage} stage (provider 'http').")
        options = {
            "token": settings.gateway_token or None,
            "connect_timeout": settings.http_connect_timeout_seconds,
            "read_timeout": settings.http_read_timeout_seconds,
            "deadline_seconds": settings.http_deadline_seconds,
            "max_retries": settings.http_max_retries,
            "retry_after_cap": settings.http_retry_after_cap_seconds,
            **overrides,
        }
        return cls(settings.gateway_url, stage=stage, **options)

    def with_stage(self, stage: str) -> HttpTransport:
        clone = object.__new__(HttpTransport)
        clone.__dict__.update(self.__dict__)
        clone.stage = stage
        return clone

    def post_json(
        self, path: str, payload: dict, *, read_timeout: float | None = None, idempotent: bool = True
    ) -> dict:
        request_id = uuid.uuid4().hex
        headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        started = self.clock()
        attempt = 0
        while True:
            attempt += 1
            remaining = self.deadline_seconds - (self.clock() - started)
            if remaining <= 0:
                raise ProviderTimeout("deadline exceeded", stage=self.stage)
            timeout = (self.connect_timeout, max(0.1, min(read_timeout or self.read_timeout, remaining)))
            sent = self.clock()
            try:
                response = self.session.post(self.base_url + path, json=payload, headers=headers, timeout=timeout)
            except requests.Timeout as exc:
                self._log(path, "timeout", attempt, sent)
                raise ProviderTimeout("request timed out", stage=self.stage) from exc
            except (requests.ConnectionError, OSError) as exc:
                self._log(path, "unreachable", attempt, sent)
                raise ProviderUnavailable(f"gateway unreachable ({type(exc).__name__})", stage=self.stage) from exc
            status = int(response.status_code)
            self._log(path, status, attempt, sent)
            if status in {401, 403}:
                raise ProviderAuthError(f"authentication failed (HTTP {status})", stage=self.stage, status=status)
            if is_retryable_status(status) and idempotent and attempt <= self.max_retries:
                wait = _retry_after(response.headers.get("Retry-After"))
                wait = min(self.retry_after_cap, wait if wait is not None else 0.5 * 2 ** (attempt - 1))
                if self.clock() - started + wait >= self.deadline_seconds:
                    raise ProviderTimeout("deadline would pass before the retry", stage=self.stage, status=status)
                if self.cancelled is not None and self.cancelled():
                    raise ProviderCancelled("cancelled before retry", stage=self.stage, status=status)
                self.sleep(wait)
                continue
            if status >= 400:
                raise ProviderError(f"HTTP {status}", stage=self.stage, status=status)
            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderProtocolError("response is not JSON", stage=self.stage, status=status) from exc
            if not isinstance(body, dict) or not body.get("request_id"):
                raise ProviderProtocolError("response has no request_id", stage=self.stage, status=status)
            return body

    def _log(self, path: str, status, attempt: int, sent: float) -> None:
        latency_ms = int((self.clock() - sent) * 1000)
        logger.info(
            "provider stage=%s path=%s status=%s attempt=%d latency_ms=%d",
            self.stage,
            path,
            status,
            attempt,
            latency_ms,
        )


def require_fingerprint(body: dict, expected: str, *, stage: str) -> None:
    actual = body.get("model_fingerprint")
    if actual != expected:
        raise ProviderProtocolError(
            f"model fingerprint '{actual}' does not match the declared '{expected}'", stage=stage
        )
