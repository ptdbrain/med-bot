"""Point `data/raw/<name>` at the active revision's raw file, as recorded in the publish transaction.

Revision raw files (`data/raw/.revisions/<revision>/<name>`) are kept for rollback, so they are copied into
place, never moved. Rows from the v1 schema point at temporary staging files, which are moved as before.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


def activate_raw_files(metadata) -> None:
    with metadata.write_lock:
        pending = metadata.pending_raw_activations()
        latest = {item["target_path"]: item["staged_path"] for item in pending}
        retained = metadata.raw_paths()
        for item in pending:
            staged = Path(item["staged_path"])
            target = Path(item["target_path"])
            keep_source = item["staged_path"] in retained
            try:
                current = latest[item["target_path"]] == item["staged_path"]
                if not current or metadata.get_document(item["doc_id"]) is None:
                    if not keep_source:
                        staged.unlink(missing_ok=True)
                elif staged.exists():
                    _place(staged, target, keep_source)
                elif not target.exists():
                    raise OSError("Both the revision raw file and the active raw file are missing; re-upload required")
                # A crash after placing the file but before acknowledgement only repeats the copy.
                metadata.acknowledge_raw_activation(item["staged_path"])
            except OSError:
                logger.warning("Raw activation deferred for %s; revision raw file retained", target, exc_info=True)


def _place(source: Path, target: Path, keep_source: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not keep_source:
        source.replace(target)
        return
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
