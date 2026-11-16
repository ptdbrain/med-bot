"""Back up the index (SQLite snapshots + raw files) into a timestamped, hashed folder and verify it.

    python -m scripts.backup_index --dest /app/data/backups [--keep 7] [--no-raw] [--include-sessions]

The data directory comes from $DATA_DIR (and $DENSE_INDEX_PATH) like every other command. A backup on the same
disk protects against mistakes, not disk loss: copy the folder off the host. Backups contain the corpus and are
as sensitive as it is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.runtime.backup import create_backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, required=True, help="folder that holds the backups")
    parser.add_argument("--keep", type=int, default=7, help="keep this many newest backups (default 7)")
    parser.add_argument("--no-raw", action="store_true", help="skip data/raw (SQLite only)")
    parser.add_argument(
        "--include-sessions", action="store_true", help="also save agent sessions (they hold questions)"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    report = create_backup(
        settings.data_dir,
        args.dest,
        include_raw=not args.no_raw,
        include_sessions=args.include_sessions,
        keep=args.keep,
        dense_path=settings.dense_index_path,
    )
    print(f"backup written to {report.path}")
    print(f"{report.files} files, {report.bytes} bytes, {'verified' if report.verified else 'NOT VERIFIED'}")
    for name in report.removed:
        print(f"removed old backup {name}")
    return 0 if report.verified else 1


if __name__ == "__main__":
    sys.exit(main())
