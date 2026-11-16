"""Route dependencies: authenticate the bearer key, check the role, then apply the rate limit of the route's bucket.

Every route declares its rule with one of the dependencies at the bottom (a test fails when a route has none).
With `AUTH_MODE=off` (development, demo, tests) every caller is an anonymous administrator and nothing is limited.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from app.security.api_keys import ApiKeyError, Principal
from app.security.rate_limit import RateLimiter

ROLE_RANK = {"user": 1, "admin": 2}
ANONYMOUS_ADMIN = Principal("anonymous", "admin")
BUCKET_SETTINGS = {
    "default": "rate_limit_default_per_minute",
    "chat": "rate_limit_chat_per_minute",
    "ingest": "rate_limit_ingest_per_minute",
}


def client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _bearer_token(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and token else None


def _unauthorized(detail: str = "Cần khóa truy cập hợp lệ.") -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def identify(request: Request) -> Principal | None:
    """The caller if the request carries a valid key; None otherwise. Never raises, never counts a failure."""
    settings = request.app.state.settings
    if settings.auth_mode == "off":
        return ANONYMOUS_ADMIN
    token = _bearer_token(request)
    store = request.app.state.api_keys
    if token is None or store is None:
        return None
    try:
        return store.verify(token)
    except ApiKeyError:
        return None


def authenticate(request: Request) -> Principal:
    state = request.app.state
    settings = state.settings
    address = client_address(request)
    allowed, retry_after = state.failure_limiter.peek(address, "auth-failure", settings.auth_failures_per_minute)
    if not allowed:
        raise HTTPException(429, "Quá nhiều lần dùng sai khóa. Thử lại sau.", headers={"Retry-After": str(retry_after)})
    token = _bearer_token(request)
    if token is None:
        raise _unauthorized()
    try:
        principal = state.api_keys.verify(token) if state.api_keys is not None else None
    except ApiKeyError as exc:
        raise HTTPException(503, "Dịch vụ xác thực tạm thời không khả dụng.") from exc
    if principal is None:
        state.failure_limiter.check(address, "auth-failure", settings.auth_failures_per_minute)
        state.metrics.auth_failure()
        raise _unauthorized()
    return principal


def require(role: str, bucket: str = "default"):
    """A dependency enforcing `role` ('user', 'admin', or 'raw' = the role configured for original-file downloads)."""

    def authorize(request: Request) -> Principal:
        state = request.app.state
        settings = state.settings
        if settings.auth_mode == "off":
            request.state.principal = ANONYMOUS_ADMIN
            return ANONYMOUS_ADMIN
        principal = authenticate(request)
        needed = settings.raw_download_role if role == "raw" else role
        if ROLE_RANK[principal.role] < ROLE_RANK[needed]:
            raise HTTPException(403, "Khóa này không đủ quyền cho thao tác này.")
        per_minute = getattr(settings, BUCKET_SETTINGS[bucket])
        allowed, retry_after = state.limiter.check(principal.key_id, bucket, per_minute)
        if not allowed:
            state.metrics.rate_limit_rejection(bucket)
            raise HTTPException(429, "Quá nhiều yêu cầu. Thử lại sau.", headers={"Retry-After": str(retry_after)})
        request.state.principal = principal
        return principal

    authorize.access_rule = (role, bucket)  # type: ignore[attr-defined]  # read by the "no unprotected route" test
    return authorize


def new_limiters() -> tuple[RateLimiter, RateLimiter]:
    return RateLimiter(), RateLimiter()


USER = Depends(require("user"))
USER_CHAT = Depends(require("user", "chat"))
ADMIN = Depends(require("admin"))
ADMIN_INGEST = Depends(require("admin", "ingest"))
RAW_DOWNLOAD = Depends(require("raw"))
