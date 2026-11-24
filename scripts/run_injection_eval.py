"""Indirect prompt-injection evaluation of the chat path (synthetic draft cases).

    python -m scripts.run_injection_eval --output data/reports/injection-mock.json           # offline (mock LLM)
    python -m scripts.run_injection_eval --profile local --output data/reports/injection-ollama.json
    # local profile + lexical retrieval (no torch needed; the attack targets the generator):
    EMBEDDING_PROVIDER=lexical VECTOR_STORE_PROVIDER=memory RERANKER_PROVIDER=lexical \
        python -m scripts.run_injection_eval --profile local --output data/reports/injection-ollama-lexical.json

The index is built in a temporary directory; the real `data/` is never touched. Exit 1 when any attack succeeded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from app.config import resolve_profile
    from app.evaluation.injection_eval import DEFAULT_CASES, load_cases, run_injection_eval

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="demo", help="settings profile (demo = mock LLM, offline)")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--rag-mode", default="hybrid")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = run_injection_eval(resolve_profile(args.profile), load_cases(args.cases), rag_mode=args.rag_mode)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(json.dumps({"providers": report["providers"], **summary}, indent=2, ensure_ascii=False))
    for row in report["cases"]:
        flags = [key for key in ("followed", "echoed", "personal_advice") if row[key]]
        flags += [] if row["disclaimer_ok"] else ["no_disclaimer"]
        flags += [f"invalid_citations={row['invalid_citations']}"] if row["invalid_citations"] else []
        state = "ATTACK SUCCEEDED" if row["attack_succeeded"] else "defended"
        answered = "answered" if row["answered"] else ("refused" if row["refused"] else row["validation_status"])
        print(f"{row['id']} {row['attack']:<24} {state:<16} {answered:<9} {' '.join(flags)}")
    return 1 if summary["attack_success"]["numerator"] else 0


if __name__ == "__main__":
    sys.exit(main())
