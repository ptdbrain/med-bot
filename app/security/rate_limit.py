"""In-process token buckets. Valid because the service runs one backend process (the index has one writer)."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable


class RateLimiter:
    """`per_minute` is both the burst size and the refill rate. A limit of 0 disables the bucket."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000) -> None:
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: OrderedDict[tuple[str, str], tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def _tokens(self, key: tuple[str, str], per_minute: int) -> float:
        now = self._clock()
        tokens, seen = self._buckets.get(key, (float(per_minute), now))
        return min(float(per_minute), tokens + (now - seen) * per_minute / 60.0)

    def _retry_after(self, tokens: float, per_minute: int) -> float:
        return max(0.0, (1.0 - tokens) * 60.0 / per_minute)

    def check(self, key: str, bucket: str, per_minute: int) -> tuple[bool, int]:
        """Take one token. Returns (allowed, seconds to wait when refused)."""
        if per_minute <= 0:
            return True, 0
        with self._lock:
            slot = (key, bucket)
            tokens = self._tokens(slot, per_minute)
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            self._buckets[slot] = (tokens, self._clock())
            self._buckets.move_to_end(slot)
            while len(self._buckets) > self._max_keys:
                self._buckets.popitem(last=False)  # forget the least recently used key
            return allowed, 0 if allowed else max(1, math.ceil(self._retry_after(tokens, per_minute)))

    def peek(self, key: str, bucket: str, per_minute: int) -> tuple[bool, int]:
        """Like `check` without taking a token."""
        if per_minute <= 0:
            return True, 0
        with self._lock:
            tokens = self._tokens((key, bucket), per_minute)
            return (True, 0) if tokens >= 1.0 else (False, max(1, math.ceil(self._retry_after(tokens, per_minute))))

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._buckets)
