"""Hosted (HTTP) providers for the project's versioned /v1 inference gateway."""

from __future__ import annotations

HTTP_STAGES = (
    ("llm", "llm_provider"),
    ("embedding", "embedding_provider"),
    ("reranker", "reranker_provider"),
    ("ocr", "ocr_provider"),
)


def outbound_stages(settings) -> list[str]:
    """Stages configured to call the gateway; empty means the profile makes no outbound inference calls."""
    return [stage for stage, field in HTTP_STAGES if str(getattr(settings, field)).strip().lower() == "http"]
