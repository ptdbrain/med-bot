"""Fail when a benchmark report is worse than the committed baseline.

    python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev \
        --output /tmp/rag-dev.json --report-only
    python -m scripts.check_regression --report /tmp/rag-dev.json \
        --baseline config/benchmarks/baselines/rag-quality-dev.json

Exit 0: no regression (improvements are listed; update the baseline deliberately with --write-baseline after a
reviewed change). Exit 1: a regression, or numbers that are not comparable (other dataset, corpus text or
denominator; a system that did not run). Exit 2: no baseline yet. Only the dev split belongs in CI: the test
split is run once per frozen configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from app.evaluation.regression import compare, summarize

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="JSON written by scripts.run_benchmark")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.0, help="allowed drop in a rate (default 0: exact)")
    parser.add_argument("--write-baseline", action="store_true", help="replace the baseline with this report")
    args = parser.parse_args(argv)

    current = summarize(json.loads(args.report.read_text(encoding="utf-8")))
    if args.write_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline written: {args.baseline} ({len(current['systems'])} systems)")
        return 0
    if not args.baseline.exists():
        print(f"no baseline at {args.baseline}; create one with --write-baseline after reviewing the report")
        return 2

    result = compare(current, json.loads(args.baseline.read_text(encoding="utf-8")), tolerance=args.tolerance)
    for note in result.get("notes", []):
        print(f"note            {note}")
    for problem in result["problems"]:
        print(f"NOT COMPARABLE  {problem}")
    for item in result["regressions"]:
        print(f"REGRESSION      {item['system']} {item['metric']}: {item['baseline']} -> {item['current']}")
    for item in result["improvements"]:
        print(f"improved        {item['system']} {item['metric']}: {item['baseline']} -> {item['current']}")
    if result["problems"] or result["regressions"]:
        return 1
    note = " (update the baseline on purpose with --write-baseline)" if result["improvements"] else ""
    print(f"no regression against {args.baseline}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
