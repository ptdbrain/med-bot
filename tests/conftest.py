"""Keep every test away from the real `data/` directory.

`app.main` builds an application with default settings when it is imported, and default settings point at
`data/` in the working directory. Pointing `DATA_DIR` at a throwaway directory before any test module is
imported means no test can open or change the real index, raw files or agent sessions.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

_ISOLATED_DATA = Path(tempfile.mkdtemp(prefix="medtutor-test-data-"))
os.environ["DATA_DIR"] = str(_ISOLATED_DATA)
os.environ.pop("DENSE_INDEX_PATH", None)
# No test may export traces: a developer's own keys or collector must not receive test runs.
for _name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OTEL_EXPORTER_OTLP_ENDPOINT", "AGENT_ENGINE"):
    os.environ.pop(_name, None)


@pytest.fixture(autouse=True)
def _agent_engine(monkeypatch):
    """`TEST_AGENT_ENGINE=langgraph pytest -k agent` runs the whole agent suite on the other engine."""
    engine = os.environ.get("TEST_AGENT_ENGINE")
    if engine:
        from app.agent.engine import create_executor

        monkeypatch.setattr("app.agent.service.create_executor", lambda _name, tools: create_executor(engine, tools))


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_ISOLATED_DATA, ignore_errors=True)
