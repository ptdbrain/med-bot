"""Run isolated deterministic retrieval comparisons without network providers."""

import argparse
import json
from pathlib import Path

from app.evaluation.benchmark import run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["naive", "hybrid", "rerank", "parent_child", "multi_query", "corrective", "agentic"],
        default=["naive", "hybrid"],
    )
    parser.add_argument("--variants", nargs="+", choices=["plain", "contextual"], default=["plain"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    try:
        report = run_comparison(args.dataset, args.split, args.modes, args.variants, args.top_k)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(report['runs'])} runs to {args.output}")


if __name__ == "__main__":
    main()
