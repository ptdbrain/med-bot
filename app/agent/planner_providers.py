"""Optional structured planner provider; it can only return validated JSON plans."""

from __future__ import annotations

import requests


class OllamaPlanProvider:
    def __init__(self, base_url: str, model: str, timeout_seconds: int = 30):
        self.base_url, self.model, self.timeout_seconds = base_url.rstrip("/"), model, timeout_seconds

    def generate_plan(self, question: str, schema: dict) -> str:
        prompt = (
            "Return only JSON matching this schema. Use only read-only tools: "
            + str(schema)
            + "\nQuestion: "
            + question
        )
        response = requests.post(
            self.base_url + "/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "format": schema,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        content = body.get("response")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("structured planner returned no content")
        return content
