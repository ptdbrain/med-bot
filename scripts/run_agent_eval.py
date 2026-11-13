"""Reproducible offline comparison; never reads environment settings or live corpus."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.planner import AgentPlanner
from app.agent.service import AgentService
from app.config import Settings
from app.evaluation.agent_eval import evaluate_agent, load_cases
from app.rag.service import RAGService


class FixturePlanProvider:
    """Replay JSON plans: this is not an LLM quality experiment."""

    def __init__(self, cases):
        self.plans = {c["question"]: c.get("plan") or AgentPlanner().plan(c["question"]).model_dump() for c in cases}
        self.call_count = 0

    def generate_plan(self, question: str, schema: dict) -> str:
        self.call_count += 1
        return json.dumps(self.plans[question], ensure_ascii=False)


def run_comparison(cases, corpus: Path, live_factory=None):
    variants = ["direct_rag", "deterministic_agent", "structured_fixture"]
    if live_factory:
        variants.append("live_structured")
    reports = {}
    for variant in variants:
        with TemporaryDirectory(prefix="medtutor-agent-eval-") as directory:
            root = Path(directory)
            rag = RAGService(
                Settings(
                    data_dir=root,
                    index_path=root / "vectors.json",
                    metadata_db_path=root / "metadata.db",
                    dense_index_path=root / "dense.db",
                    database_url=f"sqlite:///{root}/metadata.db",
                )
            )
            agent = None
            try:
                for path in sorted(corpus.glob("*.md")):
                    rag.ingest_file(path.name, path.read_bytes())
                if variant == "direct_rag":
                    reports[variant] = evaluate_agent(rag, cases, direct=True)
                else:
                    planner = AgentPlanner()
                    if variant in {"structured_fixture", "live_structured"}:
                        from app.agent.planner import StructuredPlanner

                        provider = FixturePlanProvider(cases) if variant == "structured_fixture" else live_factory()
                        planner = StructuredPlanner(provider)
                    agent = AgentService(rag, planner=planner)
                    reports[variant] = evaluate_agent(agent, cases)
                reports[variant]["planner_provenance"] = (
                    "fixture_not_real_model" if variant == "structured_fixture" else variant
                )
            finally:
                if agent:
                    agent.close()
                # Metadata operations open scoped SQLite connections.
                close_store = getattr(rag.metadata_store, "close", None)
                if close_store:
                    close_store()
    baseline = {d["id"]: d["passed"] for d in reports["direct_rag"]["details"]}
    for report in reports.values():
        report["regressions_vs_direct"] = [d["id"] for d in report["details"] if baseline[d["id"]] and not d["passed"]]
    return {
        "dataset_provenance": "synthetic_unreviewed; not clinical validation",
        "scope": "offline synthetic task and injection evaluation; lifecycle correctness covered by dedicated tests",
        "cost_accounting": "Context units are conservative UTF-8 bytes, not provider tokens. No monetary estimates.",
        "variants": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/benchmarks/agent/corpus"))
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument(
        "--live-structured",
        metavar="MODULE:FACTORY",
        help="Explicit externally configured provider factory; never enabled by default",
    )
    args = parser.parse_args()
    cases = load_cases(args.dataset)
    if args.split != "all":
        cases = [c for c in cases if c.get("split") == args.split]
    factory = None
    if args.live_structured:
        module, name = args.live_structured.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
    report = run_comparison(cases, args.corpus, factory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
