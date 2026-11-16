"""Measures every HTTP request and writes one access-log line: method, route template, status, duration, key ID.

The path parameters, query string and body are never logged: a question can sit in any of them.
"""

from __future__ import annotations

import logging
import time

from app.observability.metrics import UNMATCHED, Metrics

access_logger = logging.getLogger("medtutor.access")
QUIET_ROUTES = frozenset({"/health"})  # polled by the container healthcheck and the web app


class ObservabilityMiddleware:
    def __init__(self, app, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500  # what the client gets if the application raises before answering

        async def capture(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            elapsed = time.perf_counter() - started
            route = getattr(scope.get("route"), "path", None) or UNMATCHED
            method = scope["method"]
            self.metrics.observe_request(method, route, status, elapsed)
            if not (route in QUIET_ROUTES and status == 200):
                state = scope.get("state", {})
                principal = state.get("principal")
                access_logger.info(
                    "request",
                    extra={
                        "method": method,
                        "route": route,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 1),
                        "key_id": principal.key_id if principal else "-",
                        "request_id": state.get("request_id", "-"),
                    },
                )
