"""Print a compact audit of an NLP JSONL dataset and optional split manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from app.nlp_lab.data import load_records, normalized_text, validate_splits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    records = load_records(args.dataset)
    print(f"records: {len(records)}")
    print(f"labels: {dict(Counter(r.label for r in records))}")
    print(f"groups: {len({r.group_id for r in records})}")
    lengths = [len(normalized_text(r.text).split()) for r in records]
    print(f"tokens: min={min(lengths)} mean={sum(lengths)/len(lengths):.2f} max={max(lengths)}")
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        validate_splits(records, manifest)
        print("split sizes:", {name: len(ids) for name, ids in manifest.items()})
        print("split validation: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
