"""Concurrent load test of POST /chat (or /chat/stream) against a running API.

    python -m scripts.load_test --base-url http://127.0.0.1:8000 --concurrency 4 --requests 40 \
        --questions evaluation/load/questions.txt --output data/reports/load.json
    # behind the proxy, with a key (read from a file, never printed) and the public host name:
    python -m scripts.load_test --base-url http://127.0.0.1:8080 --host-header api.example.org \
        --key-file ~/.config/medtutor/admin-key.txt --concurrency 2 --requests 6 --stream

Each request counts against the chat rate limit of its key: keep `requests` under RATE_LIMIT_CHAT_PER_MINUTE or
expect `rate_limited` outcomes. Exit 1 when any request errored or timed out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

DEFAULT_QUESTIONS = [
    "FAST trong đột quỵ gồm những dấu hiệu nào?",
    "Tăng huyết áp được định nghĩa thế nào?",
    "Insulin có vai trò gì trong chuyển hóa glucose?",
]


def read_key(path: Path) -> str:
    """The first `mt_...` token in the file (the key file may hold a header line)."""
    match = re.search(r"mt_[A-Za-z0-9_-]+", path.expanduser().read_text(encoding="utf-8"))
    if not match:
        raise SystemExit(f"no API key found in {path}")
    return match.group(0)


def main(argv: list[str] | None = None) -> int:
    from app.evaluation.load_test import LoadConfig, run_load

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--questions", type=Path, help="one question per line (default: three built-in questions)")
    parser.add_argument("--rag-mode", default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=240.0, help="per-request timeout in seconds")
    parser.add_argument("--stream", action="store_true", help="use /chat/stream and measure time to first event")
    parser.add_argument("--key-file", type=Path, help="file holding an API key (mt_...)")
    parser.add_argument("--host-header", help="Host header to send (when the proxy checks ALLOWED_HOSTS)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    questions = DEFAULT_QUESTIONS
    if args.questions:
        questions = [line.strip() for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    headers = {}
    if args.key_file:
        headers["Authorization"] = f"Bearer {read_key(args.key_file)}"
    if args.host_header:
        headers["Host"] = args.host_header
    config = LoadConfig(
        base_url=args.base_url,
        questions=questions,
        concurrency=args.concurrency,
        requests=args.requests,
        rag_mode=args.rag_mode,
        top_k=args.top_k,
        timeout_seconds=args.timeout,
        stream=args.stream,
        headers=headers,
    )
    report = asyncio.run(run_load(config))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if report["error_rate"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
