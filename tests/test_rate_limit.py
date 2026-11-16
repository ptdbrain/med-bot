"""Token-bucket limiter: per key and bucket, refilled by an injectable clock."""

from __future__ import annotations

from app.security.rate_limit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_requests_beyond_the_limit_are_refused_with_a_retry_delay():
    clock = Clock()
    limiter = RateLimiter(clock=clock)

    results = [limiter.check("alice", "chat", per_minute=3) for _ in range(4)]

    assert [allowed for allowed, _ in results] == [True, True, True, False]
    assert 0 < results[3][1] <= 20  # one token per 20 s at 3/min


def test_tokens_come_back_over_time():
    clock = Clock()
    limiter = RateLimiter(clock=clock)
    for _ in range(2):
        limiter.check("alice", "chat", per_minute=2)
    assert limiter.check("alice", "chat", per_minute=2)[0] is False

    clock.now += 31  # a little over one refill interval (30 s)

    assert limiter.check("alice", "chat", per_minute=2)[0] is True
    assert limiter.check("alice", "chat", per_minute=2)[0] is False


def test_keys_and_buckets_are_independent():
    limiter = RateLimiter(clock=Clock())
    limiter.check("alice", "chat", per_minute=1)

    assert limiter.check("alice", "chat", per_minute=1)[0] is False
    assert limiter.check("bob", "chat", per_minute=1)[0] is True
    assert limiter.check("alice", "ingest", per_minute=1)[0] is True


def test_a_zero_limit_disables_the_bucket_and_idle_keys_are_forgotten():
    clock = Clock()
    limiter = RateLimiter(clock=clock, max_keys=50)

    assert all(limiter.check("alice", "chat", per_minute=0)[0] for _ in range(100))
    for index in range(200):
        limiter.check(f"client-{index}", "chat", per_minute=5)

    assert limiter.tracked_keys() <= 50
