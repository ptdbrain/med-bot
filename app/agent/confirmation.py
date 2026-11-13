"""Signed approval envelopes; durable action state enforces single use."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


class ConfirmationManager:
    def __init__(self, secret: str, ttl_seconds: int = 300, clock=None):
        if not secret:
            raise ValueError("confirmation secret must not be empty")
        self.secret = secret.encode()
        self.ttl_seconds = ttl_seconds
        self.clock = clock or time.time

    def issue(self, trace_id: str, plan_hash: str, action: str, *, expires_at=None) -> str:
        payload = {
            "trace_id": trace_id,
            "plan_hash": plan_hash,
            "action": action,
            "exp": self.clock() + self.ttl_seconds if expires_at is None else expires_at,
        }
        encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
        signature = hmac.new(self.secret, encoded.encode(), hashlib.sha256).hexdigest()
        return f"{encoded}.{signature}"

    def verify(self, token: str, trace_id: str, plan_hash: str, action: str) -> bool:
        try:
            encoded, signature = token.split(".", 1)
            expected = hmac.new(self.secret, encoded.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                return False
            payload = json.loads(base64.urlsafe_b64decode(encoded + "=" * ((-len(encoded)) % 4)))
            return (
                isinstance(payload, dict)
                and payload.get("trace_id") == trace_id
                and payload.get("plan_hash") == plan_hash
                and payload.get("action") == action
                and isinstance(payload.get("exp"), (int, float))
                and payload["exp"] > self.clock()
            )
        except (ValueError, TypeError, UnicodeDecodeError):
            return False
