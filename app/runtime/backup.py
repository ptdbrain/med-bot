"""Backups of the index: SQLite is the source of truth, so a backup is its snapshots plus the raw source files.

- SQLite files are copied with the online backup API (consistent even while the service runs); a service that is
  publishing a revision during the copy leaves at worst a few vectors the dense snapshot lacks, which
  `scripts.reindex_vectors --resume` refills.
- Qdrant is not backed up: its vectors are rebuilt from SQLite with `reindex_vectors`.
- Staged uploads, logs and reports are not part of an index. Learner sessions (agent traces hold the questions that
  were asked) are left out unless asked for.
- A backup is written to a hidden folder, hashed, and only then renamed, so a half-written one never looks complete.
- A restore verifies the backup first and moves aside whatever it replaces; it never deletes it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

BACKUP_PREFIX = "medtutor-backup-"
MANIFEST = "MANIFEST.json"
SQLITE_FILES = ("metadata.db", "ingest_jobs.db")
SESSIONS_FILE = "agent_sessions.db"
DENSE_FILE = "dense_vectors.db"
PLAIN_FILES = ("vector_store.json",)  # the memory store, only used by the demo profile


class RestoreRefused(RuntimeError):
    """The restore would overwrite a live index, or the backup is damaged."""


@dataclass(frozen=True)
class BackupReport:
    path: str
    files: int
    bytes: int
    verified: bool
    removed: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_sqlite(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    reader, writer = sqlite3.connect(source), sqlite3.connect(target)
    try:
        reader.backup(writer)
    finally:
        writer.close()
        reader.close()


def _integrity_problem(path: Path) -> str | None:
    try:
        with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as database:
            result = database.execute("PRAGMA integrity_check").fetchone()
    except sqlite3.Error as exc:
        return f"{path.name}: not a readable SQLite database ({type(exc).__name__})"
    return None if result and result[0] == "ok" else f"{path.name}: SQLite integrity check failed"


def verify_backup(backup: Path) -> list[str]:
    """Problems found (empty = the backup matches its manifest and its databases are sound)."""
    backup = Path(backup)
    try:
        manifest = json.loads((backup / MANIFEST).read_text(encoding="utf-8"))
        files = manifest["files"]
    except (OSError, ValueError, KeyError) as exc:
        return [f"manifest unreadable ({type(exc).__name__})"]
    problems = []
    for relative, expected in sorted(files.items()):
        path = backup / relative
        if not path.is_file():
            problems.append(f"{relative}: missing")
        elif _sha256(path) != expected["sha256"]:
            problems.append(f"{relative}: hash differs from the manifest")
        elif relative.endswith(".db") and (problem := _integrity_problem(path)):
            problems.append(problem)
    return problems


def _manifest_entries(staging: Path) -> dict[str, dict]:
    return {
        path.relative_to(staging).as_posix(): {"sha256": _sha256(path), "size": path.stat().st_size}
        for path in sorted(staging.rglob("*"))
        if path.is_file() and path.name != MANIFEST
    }


def _retain(destination: Path, keep: int) -> list[str]:
    complete = sorted(
        path.name
        for path in destination.iterdir()
        if path.is_dir() and path.name.startswith(BACKUP_PREFIX) and (path / MANIFEST).is_file()
    )
    removed = complete[:-keep] if keep > 0 else []
    for name in removed:
        shutil.rmtree(destination / name)
    return removed


def create_backup(
    data_dir: Path,
    destination: Path,
    *,
    include_raw: bool = True,
    include_sessions: bool = False,
    keep: int = 7,
    dense_path: Path | None = None,
    now: datetime | None = None,
) -> BackupReport:
    data_dir, destination = Path(data_dir), Path(destination)
    name = BACKUP_PREFIX + (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    final, staging = destination / name, destination / f".{name}.partial"
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    shutil.rmtree(staging, ignore_errors=True)
    indexes = data_dir / "indexes"

    snapshots = {file: indexes / file for file in SQLITE_FILES}
    snapshots[DENSE_FILE] = dense_path or indexes / DENSE_FILE
    if include_sessions:
        snapshots[SESSIONS_FILE] = indexes / SESSIONS_FILE
    try:
        for file, source in snapshots.items():
            if source.is_file():
                _snapshot_sqlite(source, staging / "indexes" / file)
        for file in PLAIN_FILES:
            if (indexes / file).is_file():
                (staging / "indexes").mkdir(parents=True, exist_ok=True)
                shutil.copy2(indexes / file, staging / "indexes" / file)
        if include_raw and (data_dir / "raw").is_dir():
            shutil.copytree(data_dir / "raw", staging / "raw")
        staging.mkdir(parents=True, exist_ok=True)
        entries = _manifest_entries(staging)
        (staging / MANIFEST).write_text(
            json.dumps({"created_at": (now or datetime.now(UTC)).isoformat(), "files": entries}, indent=2),
            encoding="utf-8",
        )
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    verified = not verify_backup(final)
    removed = _retain(destination, keep) if verified else []  # never trade an older good backup for a bad new one
    return BackupReport(str(final), len(entries), sum(e["size"] for e in entries.values()), verified, removed)


def restore_backup(
    backup: Path,
    data_dir: Path,
    *,
    replace: bool = False,
    dense_path: Path | None = None,
    now: datetime | None = None,
) -> None:
    backup, data_dir = Path(backup), Path(data_dir)
    problems = verify_backup(backup)
    if problems:
        raise RestoreRefused("The backup is damaged, nothing was restored: " + "; ".join(problems))
    live = (data_dir / "indexes" / "metadata.db").exists() or (data_dir / "raw").exists()
    if live and not replace:
        raise RestoreRefused(f"{data_dir} already holds an index; pass replace=True to move it aside and restore")
    data_dir.mkdir(parents=True, exist_ok=True)
    if live:
        aside = data_dir / f"replaced-by-restore-{(now or datetime.now(UTC)).strftime('%Y%m%dT%H%M%SZ')}"
        aside.mkdir()
        for part in ("indexes", "raw"):
            if (data_dir / part).exists():
                shutil.move(str(data_dir / part), str(aside / part))
        if dense_path is not None and dense_path.is_file():
            (aside / "indexes").mkdir(exist_ok=True)
            shutil.move(str(dense_path), str(aside / "indexes" / DENSE_FILE))
    if (backup / "indexes").is_dir():
        shutil.copytree(backup / "indexes", data_dir / "indexes")
        if dense_path is not None and (data_dir / "indexes" / DENSE_FILE).is_file():
            dense_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(data_dir / "indexes" / DENSE_FILE), str(dense_path))
    if (backup / "raw").is_dir():
        shutil.copytree(backup / "raw", data_dir / "raw")
