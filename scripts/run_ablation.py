"""Ablation study on the dev split: one benchmark process per system, then a comparison with the reference.

    python -m scripts.run_ablation --config config/benchmarks/rag-ablation-ollama.json \
        --output-dir data/reports/ablation [--only no_reranker,no_bm25] [--skip-existing]

Each row runs `scripts.run_benchmark` in its own process (BGE-M3, the cross-encoder and the generator are loaded
and released per row), writes `<name>.json`, and `ablation.json` / `ablation.md` combine them. `--skip-existing`
reuses rows already written (resume after an interruption). Dev only: the test split is one run per frozen
configuration.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run_row(config: dict, system: dict, output: Path) -> int:
    single = {
        **config,
        "systems": [system],
        "primary_system": system["name"],
        "baselines": [],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(single, handle, ensure_ascii=False)
        path = Path(handle.name)
    try:
        command = [
            sys.executable,
            "-m",
            "scripts.run_benchmark",
            "--config",
            str(path),
            "--split",
            "dev",
            "--output",
            str(output),
            "--report-only",
        ]
        return subprocess.call(command)
    finally:
        path.unlink(missing_ok=True)


def main(argv: list[str] | None = None, *, runner=run_row) -> int:
    from app.evaluation.ablation import compare_systems, markdown

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated system names to (re)run; others are read if present")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    reference = config.get("reference_system", config["systems"][0]["name"])
    only = set(args.only.split(",")) if args.only else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for system in config["systems"]:
        output = args.output_dir / f"{system['name']}.json"
        if only is not None and system["name"] not in only:
            continue
        if args.skip_existing and output.exists():
            print(f"{system['name']}: kept existing {output}")
            continue
        print(f"{system['name']}: running", flush=True)
        if runner(config, system, output) != 0 or not output.exists():
            print(f"{system['name']}: benchmark failed", file=sys.stderr)
            return 1

    reports = {}
    for system in config["systems"]:
        path = args.output_dir / f"{system['name']}.json"
        if path.exists():
            reports[system["name"]] = json.loads(path.read_text(encoding="utf-8"))
    notes = {system["name"]: system.get("ablates", "") for system in config["systems"]}
    comparison = compare_systems(reports, reference, notes)
    (args.output_dir / "ablation.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n")
    table = markdown(comparison)
    (args.output_dir / "ablation.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
