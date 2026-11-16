"""Backups: consistent SQLite snapshots plus raw files, hashed and verified; restores never delete what they replace."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.runtime.backup import RestoreRefused, create_backup, restore_backup, verify_backup


def make_data(root: Path) -> Path:
    data = root / "data"
    (data / "indexes").mkdir(parents=True)
    for name in ("metadata.db", "dense_vectors.db", "ingest_jobs.db", "agent_sessions.db"):
        with sqlite3.connect(data / "indexes" / name) as db:
            db.execute("CREATE TABLE t (v TEXT)")
            db.execute("INSERT INTO t VALUES (?)", (f"row-of-{name}",))
    (data / "raw" / ".revisions" / "rev1").mkdir(parents=True)
    (data / "raw" / ".revisions" / "rev1" / "doc.md").write_text("# Hemoglobin", encoding="utf-8")
    (data / "raw" / "doc.md").write_text("# Hemoglobin", encoding="utf-8")
    (data / "jobs" / "job1").mkdir(parents=True)
    (data / "jobs" / "job1" / "upload.pdf").write_bytes(b"staged upload")
    (data / "logs").mkdir()
    (data / "logs" / "backend.log").write_text("log", encoding="utf-8")
    return data


def stamp(minute: int) -> datetime:
    return datetime(2026, 11, 16, 10, minute, 0, tzinfo=UTC)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_backup_holds_snapshots_raw_files_and_a_manifest_with_hashes(tmp_path):
    data = make_data(tmp_path)

    report = create_backup(data, tmp_path / "backups", now=stamp(0))

    backup = Path(report.path)
    assert backup.name == "medtutor-backup-20261116T100000Z"
    manifest = json.loads((backup / "MANIFEST.json").read_text(encoding="utf-8"))
    assert {"indexes/metadata.db", "indexes/dense_vectors.db", "indexes/ingest_jobs.db"} <= manifest["files"].keys()
    assert "raw/.revisions/rev1/doc.md" in manifest["files"] and "raw/doc.md" in manifest["files"]
    assert manifest["files"]["raw/doc.md"]["sha256"] == sha(backup / "raw" / "doc.md")
    with sqlite3.connect(backup / "indexes" / "metadata.db") as db:
        assert db.execute("SELECT v FROM t").fetchone() == ("row-of-metadata.db",)
    assert report.verified is True


def test_staged_uploads_logs_and_learner_sessions_are_left_out_by_default(tmp_path):
    data = make_data(tmp_path)

    backup = Path(create_backup(data, tmp_path / "backups", now=stamp(0)).path)

    assert not (backup / "jobs").exists() and not (backup / "logs").exists()
    assert not (backup / "indexes" / "agent_sessions.db").exists()
    included = Path(create_backup(data, tmp_path / "with-sessions", now=stamp(1), include_sessions=True).path)
    assert (included / "indexes" / "agent_sessions.db").exists()


def test_a_missing_optional_file_is_skipped_and_raw_can_be_excluded(tmp_path):
    data = make_data(tmp_path)
    (data / "indexes" / "dense_vectors.db").unlink()

    backup = Path(create_backup(data, tmp_path / "backups", include_raw=False, now=stamp(0)).path)

    assert not (backup / "indexes" / "dense_vectors.db").exists() and not (backup / "raw").exists()
    assert (backup / "indexes" / "metadata.db").exists()


def test_only_the_newest_backups_are_kept(tmp_path):
    data = make_data(tmp_path)
    destination = tmp_path / "backups"
    (destination / "unrelated-folder").mkdir(parents=True)

    for minute in range(4):
        create_backup(data, destination, keep=2, now=stamp(minute))

    names = sorted(path.name for path in destination.iterdir())
    assert names == [
        "medtutor-backup-20261116T100200Z",
        "medtutor-backup-20261116T100300Z",
        "unrelated-folder",
    ]


def test_verification_catches_a_changed_file_and_a_missing_one(tmp_path):
    data = make_data(tmp_path)
    backup = Path(create_backup(data, tmp_path / "backups", now=stamp(0)).path)
    assert verify_backup(backup) == []

    (backup / "raw" / "doc.md").write_text("tampered", encoding="utf-8")
    (backup / "indexes" / "ingest_jobs.db").unlink()

    problems = verify_backup(backup)
    assert any("raw/doc.md" in problem and "hash" in problem for problem in problems)
    assert any("ingest_jobs.db" in problem and "missing" in problem for problem in problems)


def test_a_restore_reproduces_the_data_and_keeps_what_it_replaces(tmp_path):
    data = make_data(tmp_path)
    backup = Path(create_backup(data, tmp_path / "backups", now=stamp(0)).path)
    target = tmp_path / "restored"
    target.mkdir()

    restore_backup(backup, target, now=stamp(5))

    assert sha(target / "indexes" / "metadata.db") == sha(backup / "indexes" / "metadata.db")
    assert (target / "raw" / "doc.md").read_text(encoding="utf-8") == "# Hemoglobin"

    with pytest.raises(RestoreRefused):
        restore_backup(backup, target, now=stamp(6))  # would overwrite a live index

    (target / "indexes" / "metadata.db").write_bytes(b"later work")
    restore_backup(backup, target, replace=True, now=stamp(7))
    aside = target / "replaced-by-restore-20261116T100700Z"
    assert (aside / "indexes" / "metadata.db").read_bytes() == b"later work"  # nothing was deleted
    assert sha(target / "indexes" / "metadata.db") == sha(backup / "indexes" / "metadata.db")


def test_a_damaged_backup_is_never_restored(tmp_path):
    data = make_data(tmp_path)
    backup = Path(create_backup(data, tmp_path / "backups", now=stamp(0)).path)
    (backup / "indexes" / "metadata.db").write_bytes(b"corrupt")
    target = tmp_path / "restored"
    target.mkdir()

    with pytest.raises(RestoreRefused) as error:
        restore_backup(backup, target)

    assert "metadata.db" in str(error.value)
    assert not (target / "indexes").exists()


def test_the_dense_index_may_live_outside_the_data_directory(tmp_path):
    data = make_data(tmp_path)
    elsewhere = tmp_path / "vectors" / "dense.db"
    elsewhere.parent.mkdir()
    (data / "indexes" / "dense_vectors.db").rename(elsewhere)

    backup = Path(create_backup(data, tmp_path / "backups", dense_path=elsewhere, now=stamp(0)).path)

    assert (backup / "indexes" / "dense_vectors.db").exists()


def test_the_cli_backs_up_verifies_and_restores(tmp_path, capsys, monkeypatch):
    from scripts import backup_index, restore_index

    data = make_data(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.delenv("DENSE_INDEX_PATH", raising=False)

    assert backup_index.main(["--dest", str(tmp_path / "out"), "--keep", "3"]) == 0
    printed = capsys.readouterr().out
    backup = next(Path(line.split()[-1]) for line in printed.splitlines() if "backup written" in line)
    assert "verified" in printed and backup.is_dir()

    target = tmp_path / "restored"
    assert restore_index.main([str(backup), "--data-dir", str(target)]) == 0
    assert (target / "indexes" / "metadata.db").exists()
    assert restore_index.main([str(backup), "--data-dir", str(target)]) == 1  # refuses to overwrite a live index
    assert "already holds an index" in capsys.readouterr().err


def test_restoring_with_the_default_dense_location_leaves_the_file_in_place(tmp_path):
    data = make_data(tmp_path)
    backup = Path(create_backup(data, tmp_path / "backups", now=stamp(0)).path)
    target = tmp_path / "restored"
    default_dense = target / "indexes" / "dense_vectors.db"

    restore_backup(backup, target, dense_path=default_dense, now=stamp(1))
    restore_backup(backup, target, replace=True, dense_path=default_dense, now=stamp(2))

    assert sha(default_dense) == sha(backup / "indexes" / "dense_vectors.db")
    assert (target / "replaced-by-restore-20261116T100200Z" / "indexes" / "dense_vectors.db").exists()
