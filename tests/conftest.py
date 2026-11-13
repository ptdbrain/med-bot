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

_ISOLATED_DATA = Path(tempfile.mkdtemp(prefix="medtutor-test-data-"))
os.environ["DATA_DIR"] = str(_ISOLATED_DATA)
os.environ.pop("DENSE_INDEX_PATH", None)


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_ISOLATED_DATA, ignore_errors=True)
