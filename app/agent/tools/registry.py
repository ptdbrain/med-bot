"""Allow-listed read-only calls with bounded concurrency and late-result isolation."""

from __future__ import annotations

import contextvars
import json
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import BoundedSemaphore, Event

from app.agent.content import redact_value
from app.agent.schemas import EvidenceSource, ToolResult
from app.agent.tools.base import INPUT_MODELS, AgentTool


class ToolRegistry:
    def __init__(self, tools: Iterable[AgentTool] = (), max_workers: int = 4):
        self._tools = {}
        for tool in tools:
            if tool.side_effect or tool.name not in INPUT_MODELS:
                raise ValueError("agent registry only accepts allow-listed read-only tools")
            if tool.name in self._tools:
                raise ValueError("duplicate tool")
            if tool.timeout_seconds <= 0:
                raise ValueError("tool timeout must be positive")
            self._tools[tool.name] = tool
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="study-agent")
        self._slots = BoundedSemaphore(max_workers)

    def get(self, name):
        return self._tools[name]

    @property
    def names(self):
        return tuple(self._tools)

    def invoke(
        self, name: str, step_id: str, arguments: dict, *, evidence=None, timeout_seconds=None, is_cancelled=None
    ) -> ToolResult:
        tool = self.get(name)
        if not self._slots.acquire(blocking=False):
            return ToolResult(step_id=step_id, tool_name=name, ok=False, error_code="tool_capacity_exceeded")
        started = time.monotonic()
        snapshot = {
            key: EvidenceSource.model_validate(value.model_dump()).model_copy(deep=True)
            for key, value in (evidence or {}).items()
        }
        abandoned = Event()
        try:
            # The worker thread inherits the request's context (document access scope, trace, snapshot pin).
            future = self._pool.submit(
                contextvars.copy_context().run, tool.invoke, step_id, dict(arguments), snapshot, abandoned.is_set
            )
        except (RuntimeError, OSError, ValueError, TypeError, KeyError):
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        try:
            deadline = time.monotonic() + min(tool.timeout_seconds, timeout_seconds or tool.timeout_seconds)
            while True:
                if is_cancelled and is_cancelled():
                    abandoned.set()
                    future.cancel()
                    return ToolResult(step_id=step_id, tool_name=name, ok=False, error_code="agent_cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                try:
                    result = future.result(timeout=min(0.05, remaining))
                    break
                except TimeoutError:
                    if future.done():
                        raise
                    if time.monotonic() >= deadline:
                        raise
            result = ToolResult.model_validate(redact_value(result.model_dump()))
            if result.step_id != step_id:
                raise ValueError("mismatched step result")
            result.tool_name = name
            if len(json.dumps(result.observation, ensure_ascii=False)) > tool.max_result_chars:
                return ToolResult(step_id=step_id, tool_name=name, ok=False, error_code="tool_output_too_large")
        except TimeoutError:
            abandoned.set()
            future.cancel()
            result = ToolResult(step_id=step_id, tool_name=name, ok=False, error_code="tool_timeout")
        except (RuntimeError, OSError, ValueError, TypeError, KeyError):
            result = ToolResult(step_id=step_id, tool_name=name, ok=False, error_code="tool_failed")
        result.duration_ms = max(0, int((time.monotonic() - started) * 1000))
        return result

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
