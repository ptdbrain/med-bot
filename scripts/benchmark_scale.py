"""Corpus-scale benchmark on synthetic chunks (latency, memory, BM25 rebuilds), not a retrieval-quality test.

    python -m scripts.benchmark_scale --chunks 10000 --output data/reports/scale-10k.json
    python -m scripts.benchmark_scale --chunks 50000 --output data/reports/scale-50k.json

Every chunk is a distinct synthetic record (its own code, numbers and wording; nothing is duplicated), ingested
as Markdown documents of `--per-document` sections through the normal pipeline with the configured profile
(demo by default: lexical vectors, BM25, lexical rerank, mock generator). It measures ingest time, peak RSS,
cold and warm retrieval latency (hybrid and rerank, ≥30 warm queries each), answer latency, and how many times
the BM25 index was built while answering queries (expected: once per index epoch, never per request). The
synthetic hit rate is reported only to show the queries reach their records.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

TOPICS = ("enzym", "thụ thể", "kênh ion", "hormone", "protein vận chuyển", "chất dẫn truyền")
ORGANS = ("gan", "thận", "tim", "phổi", "ruột", "xương", "não", "tụy")


def synthetic_section(index: int) -> str:
    rng = random.Random(index)
    code = f"ZQ-{index:05d}"
    topic, organ = rng.choice(TOPICS), rng.choice(ORGANS)
    value = f"{rng.randint(1, 999)},{rng.randint(0, 9)}"
    return (
        f"## Bản ghi {code}\n\n"
        f"{code} là một {topic} giả lập ở {organ}, dùng để kiểm thử hiệu năng. "
        f"Giá trị tham chiếu của {code} là {value} đơn vị; chu kỳ đo {rng.randint(2, 48)} giờ."
    )


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def percentile(values: list[float], quantile: float) -> float | None:
    from app.evaluation.metrics import percentile as _percentile

    value = _percentile(values, quantile)
    return round(value, 2) if value is not None else None


def run_scale(chunks: int, output: Path, *, per_document: int = 1000, queries: int = 40, profile: str = "demo") -> dict:
    from dataclasses import replace

    from app.config import resolve_profile
    from app.rag.service import RAGService
    from app.retrieval import active_store

    root = Path(tempfile.gettempdir()) / "medtutor-scale-run"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    builds = {"count": 0}
    original = active_store.BM25Store

    class CountingBM25(original):
        def __init__(self, *args, **kwargs):
            builds["count"] += 1
            super().__init__(*args, **kwargs)

    try:
        settings = replace(resolve_profile(profile, {"DATA_DIR": str(root)}), ingest_worker_enabled=False)
        service = RAGService(settings)
        rss_start = peak_rss_mb()
        started = time.perf_counter()
        for first in range(0, chunks, per_document):
            sections = [synthetic_section(i) for i in range(first, min(chunks, first + per_document))]
            body = f"# Bộ dữ liệu tổng hợp {first // per_document:04d}\n\n" + "\n\n".join(sections)
            service.ingest_file(f"synthetic_{first // per_document:04d}.md", body.encode("utf-8"))
        ingest_seconds = time.perf_counter() - started
        indexed = service.indexed_chunk_count
        rss_ingest = peak_rss_mb()

        rng = random.Random(7)
        targets = [rng.randrange(chunks) for _ in range(queries + 3)]
        questions = [f"Giá trị tham chiếu của ZQ-{index:05d} là bao nhiêu?" for index in targets]
        active_store.BM25Store = CountingBM25
        results = {}
        for mode in ("hybrid", "rerank"):
            times, hits, cold = [], 0, None
            for position, (index, question) in enumerate(zip(targets, questions, strict=True)):
                timed = time.perf_counter()
                found = service.retrieve(question, top_k=5, rag_mode=mode)
                elapsed = (time.perf_counter() - timed) * 1000
                if position == 0:
                    cold = round(elapsed, 2)
                if position < 3:
                    continue
                times.append(elapsed)
                hits += any(f"ZQ-{index:05d}" in result.chunk.text for result in found)
            results[mode] = {
                "cold_ms": cold,
                "warm_runs": len(times),
                "p50_ms": percentile(times, 0.5),
                "p95_ms": percentile(times, 0.95),
                "synthetic_hit_at_5": f"{hits}/{len(times)}",
            }
        answer_times = []
        for question in questions[3:]:
            timed = time.perf_counter()
            service.chat(question, rag_mode="rerank", top_k=5)
            answer_times.append((time.perf_counter() - timed) * 1000)
        report = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "profile": profile,
            "providers": {
                "embedding": settings.embedding_provider,
                "vector_store": settings.vector_store_provider,
                "reranker": settings.reranker_provider,
                "llm": settings.llm_provider,
            },
            "chunks_requested": chunks,
            "chunks_indexed": indexed,
            "documents": -(-chunks // per_document),
            "ingest_seconds": round(ingest_seconds, 2),
            "peak_rss_mb": {"start": rss_start, "after_ingest": rss_ingest, "end": peak_rss_mb()},
            "retrieval": results,
            "answer": {
                "runs": len(answer_times),
                "p50_ms": percentile(answer_times, 0.5),
                "p95_ms": percentile(answer_times, 0.95),
            },
            "bm25_builds_during_queries": builds["count"],
            "bm25_note": "one build per index epoch is expected (the first query after ingest); more means per-request rebuilds",
            "targets": {
                "warm_retrieval_rerank_p95_ms": 15000,
                "answer_p95_ms": 90000,
                "request_timeout_s": 180,
            },
        }
    finally:
        active_store.BM25Store = original
        shutil.rmtree(root, ignore_errors=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", type=int, default=10000)
    parser.add_argument("--per-document", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--profile", default="demo")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_scale(
        args.chunks, args.output, per_document=args.per_document, queries=args.queries, profile=args.profile
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "chunks_indexed",
                    "ingest_seconds",
                    "peak_rss_mb",
                    "retrieval",
                    "answer",
                    "bm25_builds_during_queries",
                )
            },
            ensure_ascii=False,
        )
    )
    rerank_p95 = report["retrieval"]["rerank"]["p95_ms"] or 0
    within = (
        rerank_p95 <= report["targets"]["warm_retrieval_rerank_p95_ms"] and report["bm25_builds_during_queries"] <= 1
    )
    return 0 if within else 1


if __name__ == "__main__":
    raise SystemExit(main())
