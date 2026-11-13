"""Validate the evaluation manifest and cases; exit 1 on any error.

    python -m scripts.validate_eval_dataset --corpus evaluation/corpus/manifest.json --cases evaluation/cases [--json]
    python -m scripts.validate_eval_dataset --corpus ... --cases ... --write-manifest   # refresh digests/spans/pages

Labels without `reviewed_by` are drafts: the dataset can be valid while the review gate stays open.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.evaluation.dataset import (
    dataset_summary,
    distribution_errors,
    load_cases,
    resolve_manifest,
    validate_cases,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory the manifest's source paths are relative to")
    parser.add_argument("--write-manifest", action="store_true", help="Recompute digests, spans and pages first")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    manifest = json.loads(args.corpus.read_text(encoding="utf-8"))
    if args.write_manifest:
        manifest = resolve_manifest(manifest, args.root)
        args.corpus.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        cases = load_cases(args.cases)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    errors = validate_manifest(manifest, args.root) + validate_cases(cases, manifest) + distribution_errors(cases)
    summary = dataset_summary(cases)
    review_gate = "PASS" if summary["reviewed"] == summary["total"] and summary["total"] else "OPEN"
    report = {"errors": errors, "summary": summary, "review_gate": review_gate}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for error in errors:
            print(f"error: {error}")
        print(f"cases: {summary['total']} {summary['by_split']}; unaccented {summary['unaccented']}")
        print(f"reviewed labels: {summary['reviewed']}/{summary['total']} (review gate {review_gate})")
        print("valid" if not errors else f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
