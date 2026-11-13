"""Remove the demo index so the demo corpus can be ingested again. Never touches a real-model index.

    python -m scripts.reset_demo_data --data-dir data/processed/demo --yes

Refuses unless the index under `--data-dir` (default: DATA_DIR) was built with lexical vectors (the demo
profile) and `--yes` is given. Raw uploads and ingest jobs are kept; only index files are removed. For a real
index use `scripts.migrate_index` (rebuild/rollback/gc) instead.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

INDEX_FILES = ("vector_store.json", "metadata.db", "metadata.db-wal", "metadata.db-shm")


def index_embedding(metadata_db: Path) -> str | None:
    """The active generation's embedding fingerprint, read-only; None for a v1 or empty index."""
    try:
        with closing(sqlite3.connect(f"file:{metadata_db.resolve().as_posix()}?mode=ro", uri=True)) as connection:
            row = connection.execute("SELECT manifest_json FROM index_generations WHERE state = 'active'").fetchone()
    except sqlite3.Error:
        return None
    return json.loads(row[0]).get("embedding_fingerprint") if row else None


def reset(data_dir: Path, *, confirm: bool) -> list[Path]:
    from app.retrieval.index_manifest import LEXICAL_EMBEDDING

    indexes = data_dir / "indexes"
    metadata_db = indexes / "metadata.db"
    if metadata_db.exists():
        embedding = index_embedding(metadata_db)
        if embedding != LEXICAL_EMBEDDING:
            raise SystemExit(
                f"Refusing: {metadata_db} is not a demo (lexical) index (embedding: {embedding or 'unknown/v1'}). "
                "Use scripts.migrate_index for real indexes."
            )
    targets = [indexes / name for name in INDEX_FILES if (indexes / name).exists()]
    if not confirm:
        raise SystemExit(f"Would remove {[str(p) for p in targets]}; pass --yes to confirm.")
    for path in targets:
        path.unlink()
    return targets


def main(argv: list[str] | None = None) -> int:
    from app.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--yes", action="store_true", help="Confirm the removal")
    args = parser.parse_args(argv)
    removed = reset(args.data_dir or get_settings().data_dir, confirm=args.yes)
    for path in removed:
        print(f"removed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
