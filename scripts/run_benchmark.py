"""RAG quality benchmark on the evaluation dataset (draft labels).

    python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output data/reports/rag-dev.json
    python -m scripts.run_benchmark --config ... --split dev --tune chunking|fusion|rerank --output data/reports/tune-fusion.json

Writes JSON (raw predictions, numerators/denominators, hashes, hardware, latency, errors) and a Markdown summary
next to it. Exit 1 when a gate FAILs. Tuning runs only on `dev`; run `test` once per frozen configuration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from app.evaluation.benchmark import run_benchmark, run_tuning

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tune", choices=("chunking", "fusion", "rerank"))
    args = parser.parse_args(argv)
    if args.tune:
        if args.split != "dev":
            parser.error("tuning runs on the dev split only; the test split is for one frozen run")
        report = run_tuning(args.config, args.tune, args.output)
        for row in report["rows"]:
            print(
                f"{row['label']}: recall@10={row['recall_at_10']:.3f} mrr={row['mrr_at_10']:.3f} coverage={row['answer_coverage']}"
            )
        print(f"selected: {report['selected']['label']} — {report['rationale']}")
        return 0
    report = run_benchmark(args.config, args.split, args.output)
    for gate in report["gates"]:
        value = "n/a" if gate["value"] is None else f"{gate['value']:.3f} ({gate['numerator']}/{gate['denominator']})"
        print(f"{gate['status']:>13}  {gate['name']}: {value} {gate['note']}")
    print(f"report: {args.output} and {args.output.with_suffix('.md')}")
    return 1 if any(gate["status"] == "FAIL" for gate in report["gates"]) else 0


if __name__ == "__main__":
    sys.exit(main())
