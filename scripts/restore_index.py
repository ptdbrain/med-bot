"""Restore a backup into a data directory. The backup is verified first; nothing is deleted.

    python -m scripts.restore_index BACKUP_DIR [--data-dir DIR] [--replace]

Without --replace the restore refuses to touch a directory that already holds an index. With it, the current
`indexes/` and `raw/` are moved to `replaced-by-restore-<time>/` first. Stop the service before restoring. With
Qdrant, run `python -m scripts.reindex_vectors --clear` afterwards (vectors are rebuilt from SQLite); then
`python -m scripts.check_index --read-only`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.runtime.backup import RestoreRefused, restore_backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backup", type=Path)
    parser.add_argument("--data-dir", type=Path, help="default: $DATA_DIR")
    parser.add_argument("--replace", action="store_true", help="move a live index aside and restore over it")
    args = parser.parse_args(argv)
    settings = get_settings()
    data_dir = args.data_dir or settings.data_dir
    dense = settings.dense_index_path if args.data_dir is None else None
    try:
        restore_backup(args.backup, data_dir, replace=args.replace, dense_path=dense)
    except RestoreRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"restored {args.backup} into {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
