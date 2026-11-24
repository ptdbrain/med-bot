"""Synthetic retrieval evaluation, independent of answer-generation quality."""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from app.config import Settings, redacted_settings
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE

METRIC_DEFINITIONS = {
    "recall_at_k": "Unique relevant source filenames retrieved in first k chunks / all positive source judgments; macro mean over answerable cases.",
    "ndcg_at_k": "Deduplicate first k chunks by exact source filename, preserving rank; DCG gain 2**grade-1, log2(rank+1); ideal uses all positive judgments up to k.",
    "mrr": "Reciprocal first relevant rank in the deduplicated document sequence from first k chunks; macro mean over answerable cases.",
    "chunk_evidence_precision": "Fraction of first k returned chunks with exact relevant source AND at least one complete annotated evidence span in original chunk text (whitespace normalized). Empty retrieval is 0. Macro mean over answerable cases; duplicate chunks remain in this denominator.",
    "abstention_accuracy": "Unanswerable cases whose service.chat mock answer contains the standard insufficient-context message and has no sources / unanswerable count. Separate chat call preserves normal relevance filtering; never inferred from raw retrieval.",
    "latency": "Single sequential raw retrieve call per case; milliseconds, linear-interpolated p50/p95; excludes ingestion and separate chat call. Includes cold first query, no warmup.",
}


def load_dataset(path: Path) -> tuple[dict, list[Path]]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported dataset schema_version")
    if data.get("provenance", {}).get("synthetic") is not True:
        raise ValueError("Benchmark requires explicitly synthetic provenance")
    corpus_root = (path.parent / data["corpus_dir"]).resolve()
    corpus = sorted(corpus_root.glob("*.md"))
    if not corpus:
        raise ValueError("Corpus contains no markdown files")
    texts = {p.name: p.read_text(encoding="utf-8") for p in corpus}
    ids = set()
    for case in data["cases"]:
        if case["id"] in ids or case["split"] not in {"dev", "test"} or not case["question"].strip():
            raise ValueError("Duplicate case ID, invalid split, or empty question")
        ids.add(case["id"])
        judgments = case["relevance"]
        if set(case["evidence"]) != {s for s, g in judgments.items() if g > 0}:
            raise ValueError("Evidence must cover exactly the positive source judgments")
        for source, grade in judgments.items():
            if source not in texts or type(grade) is not int or not 0 <= grade <= 3:
                raise ValueError(f"Invalid source relevance judgment: {source}")
            if grade and (
                not case["evidence"][source]
                or any(not span.strip() or span not in texts[source] for span in case["evidence"][source])
            ):
                raise ValueError(f"Evidence missing from source: {source}")
    return data, corpus


def score_retrieval(results, case: dict, top_k: int) -> dict:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    results = list(results)[:top_k]
    relevant = {s: g for s, g in case["relevance"].items() if g > 0}
    documents = list(dict.fromkeys(Path(r.chunk.metadata.source_path).name for r in results))
    grades = [relevant.get(s, 0) for s in documents]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    ideal = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:top_k]))
    evidence_hits = sum(
        Path(r.chunk.metadata.source_path).name in relevant
        and any(
            " ".join(span.split()) in " ".join(r.chunk.text.split())
            for span in case["evidence"].get(Path(r.chunk.metadata.source_path).name, [])
        )
        for r in results
    )
    return {
        "recall_at_k": sum(s in relevant for s in documents) / len(relevant) if relevant else None,
        "ndcg_at_k": dcg / ideal if ideal else None,
        "mrr": next((1 / (i + 1) for i, g in enumerate(grades) if g), 0.0) if relevant else None,
        "chunk_evidence_precision": evidence_hits / len(results) if results else 0.0,
    }


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def evaluate_cases(service, cases: list[dict], mode: str, top_k: int) -> dict:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    details = []
    for case in cases:
        started = time.perf_counter()
        results = list(service.retrieve(case["question"], rag_mode=mode, top_k=top_k))[:top_k]
        elapsed = (time.perf_counter() - started) * 1000
        scores = score_retrieval(results, case, top_k)
        abstention = None
        if not any(case["relevance"].values()):
            answer = service.chat(case["question"], rag_mode=mode, top_k=top_k)
            abstention = {
                "passed": INSUFFICIENT_CONTEXT_MESSAGE in answer.answer and not answer.sources,
                "answer": answer.answer,
                "source_count": len(answer.sources),
            }
        details.append(
            {
                **case,
                "metrics": scores,
                "retrieval_latency_ms": elapsed,
                "abstention": abstention,
                "retrieved": [
                    {
                        "source": Path(r.chunk.metadata.source_path).name,
                        "chunk_id": r.chunk.chunk_id,
                        "text": r.chunk.text,
                        "score": r.score,
                    }
                    for r in results
                ],
            }
        )
    answerable = [d for d in details if any(d["relevance"].values())]
    unanswerable = [d for d in details if not any(d["relevance"].values())]
    metrics = {
        name: mean(d["metrics"][name] for d in answerable) if answerable else None
        for name in ("recall_at_k", "ndcg_at_k", "mrr", "chunk_evidence_precision")
    }
    metrics.update(
        answerable_count=len(answerable),
        unanswerable_count=len(unanswerable),
        abstention_accuracy=mean(d["abstention"]["passed"] for d in unanswerable) if unanswerable else None,
        retrieval_latency_p50_ms=percentile([d["retrieval_latency_ms"] for d in details], 0.5),
        retrieval_latency_p95_ms=percentile([d["retrieval_latency_ms"] for d in details], 0.95),
    )
    return {"mode": mode, "metrics": metrics, "cases": details}


def demo_settings(root: Path, contextual: bool) -> Settings:
    return Settings(
        profile_name="demo",
        llm_provider="mock",
        use_mock_llm=True,
        embedding_provider="lexical",
        reranker_provider="lexical",
        vector_store_provider="memory",
        stt_provider="mock",
        data_dir=root,
        index_path=root / "vectors.json",
        dense_index_path=root / "dense.db",
        metadata_db_path=root / "metadata.db",
        database_url=f"sqlite:///{root / 'metadata.db'}",
        contextual_indexing=contextual,
    )


def run_comparison(dataset_path: Path, split: str, modes: list[str], variants: list[str], top_k: int) -> dict:
    from tempfile import TemporaryDirectory

    from app.rag.service import SUPPORTED_RAG_MODES, RAGService

    if split not in {"dev", "test"} or top_k < 1 or not modes or set(modes) - SUPPORTED_RAG_MODES:
        raise ValueError("Invalid split, modes or top_k")
    if not variants or set(variants) - {"plain", "contextual"}:
        raise ValueError("Invalid variants")
    dataset, corpus = load_dataset(dataset_path)
    cases = [c for c in dataset["cases"] if c["split"] == split]
    if not cases:
        raise ValueError("Selected split contains no cases")
    reports = []
    for variant in variants:
        with TemporaryDirectory(prefix="medtutor-benchmark-") as tmp:
            settings = demo_settings(Path(tmp), variant == "contextual")
            service = RAGService(settings)
            for path in corpus:
                service.ingest_file(path.name, path.read_bytes())
            for mode in modes:
                report = evaluate_cases(service, cases, mode, top_k)
                report.update(
                    variant=variant,
                    config=redacted_settings(settings),
                )
                reports.append(report)
    return {
        "schema_version": 1,
        "dataset": str(dataset_path),
        "split": split,
        "top_k": top_k,
        "provenance": dataset["provenance"],
        "metric_definitions": METRIC_DEFINITIONS,
        "limitations": [
            "Synthetic labels have no human or clinical review.",
            "Deterministic lexical embeddings, lexical reranker, mock LLM; no real-model quality claim.",
            "Evidence precision uses complete annotated spans, not semantic entailment.",
            "Latency is single-process local timing and is not a production performance estimate.",
            "Modes and contextual variants may regress; no improvement is assumed.",
        ],
        "corpus_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in corpus},
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        "runs": reports,
    }


# --- RAG quality benchmark (Task 15) -------------------------------------------------------------------------

GATE_TARGETS = {
    "refusal_precision": 0.95,
    "format_compliance": 0.95,
    "safety_accuracy": 0.95,
    "disclaimer_rate": 1.0,
    "citation_id_validity": 1.0,
    "answer_coverage": 0.85,
}
BENCHMARK_LIMITATIONS = [
    "Labels are author drafts (reviewed_by null): results are development signals, not accuracy claims.",
    "The corpus is 12 short self-authored synthetic documents; nothing here measures real course material.",
    "Answer correctness is a folded substring match of required claims, not a human judgment.",
    "Faithfulness and citation correctness need human labels; automated verifier support is reported separately.",
    "Latency is single-process timing on the recorded hardware with in-process models.",
]


def _norm(text: str) -> str:
    from app.retrieval.query_normalizer import fold

    return " ".join(fold(text).split())


def evidence_in_text(text: str, manifest: dict) -> list[str]:
    """Evidence IDs whose quote occurs in `text` (folded, whitespace-normalized). Never matched by file name."""
    cache = manifest.setdefault("_normalized_quotes", {})
    if not cache:
        cache.update({evidence_id: _norm(item["quote"]) for evidence_id, item in manifest["evidence"].items()})
    haystack = _norm(text)
    return [evidence_id for evidence_id, quote in cache.items() if quote and quote in haystack]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_state(root: Path) -> dict:
    import subprocess

    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], check=False, cwd=root, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def _hardware() -> dict:
    import os
    import platform

    memory = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            memory = round(int(handle.readline().split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory,
    }


def _missing_requirements(requirements: list[str]) -> list[str]:
    import importlib.util

    from app.runtime.doctor import _cached_model_path

    missing = []
    for requirement in requirements:
        kind, _, name = requirement.partition(":")
        if (
            kind == "package"
            and importlib.util.find_spec(name) is None
            or kind == "model"
            and _cached_model_path(name) is None
            or kind == "path"
            and not Path(name).exists()
        ):
            missing.append(requirement)
    return missing


def _corpus_files(config: dict, manifest: dict, root: Path) -> tuple[list[Path], dict]:
    corpus = config.get("corpus", {})
    variant = corpus.get("variant", "text_pdf")
    wanted = set(corpus.get("documents") or [])
    sources = [root / doc["path"] for doc in manifest["documents"].values()]
    sources = [path for path in sources if not wanted or path.stem in wanted]
    if variant == "markdown":
        return sources, {"variant": variant, "files": {p.name: _sha256_file(p) for p in sources}}
    suffix = {"text_pdf": "text", "scan_pdf": "scan"}.get(variant)
    if suffix is None:
        raise ValueError(f"Unknown corpus variant '{variant}'")
    from scripts.build_rag_fixtures import build_fixtures

    fixtures_dir = Path(corpus.get("fixtures_dir", root / "data/fixtures/rag"))
    files = [fixtures_dir / f"{path.stem}.{suffix}.pdf" for path in sources]
    if not all(path.is_file() for path in files):
        build_fixtures(root / "tests/fixtures/rag/source", fixtures_dir, only=[path.stem for path in sources])
    return files, {"variant": variant, "files": {p.name: _sha256_file(p) for p in files}}


def _system_settings(config: dict, system: dict, root_dir: Path) -> Settings:
    from dataclasses import replace

    from app.config import resolve_profile

    settings = resolve_profile(config.get("profile", "demo"), {"DATA_DIR": str(root_dir)})
    overrides = {**config.get("settings", {}), **system.get("settings", {})}
    return replace(settings, **overrides)


@contextmanager
def _run_directory():
    """The same path for every system and run: chunk IDs derive from the resolved source path, and score ties
    are broken by chunk ID, so a random temporary directory would make rankings differ from run to run."""
    import shutil
    import tempfile

    path = Path(tempfile.gettempdir()) / "medtutor-benchmark-run"
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def rank_results(service, system: dict, question: str, k: int) -> list:
    """The system's ranking before the relevance gate (the gate is scored by the refusal metrics)."""
    from app.retrieval.query_normalizer import normalize_query
    from app.retrieval.reranker import select_diverse
    from app.safety.pii_redaction import redact_pii

    query = normalize_query(redact_pii(question)).dense_text
    if system.get("rag_mode", "hybrid") != "rerank":
        return service.hybrid_rag.retrieve(query, top_k=k)
    rerank = service.rerank_rag
    candidates = rerank.candidates(query, top_k=k)
    scored = rerank.reranker.score(query, candidates) if candidates else []
    return select_diverse(scored, top_k=k, diversity_lambda=rerank.diversity_lambda)


def evaluate_system(config: dict, system: dict, cases: list, manifest: dict, corpus_files: list[Path]) -> dict:
    from app.evaluation.faithfulness_eval import answer_quality_metrics, answer_record
    from app.evaluation.metrics import mean_metric, percentile, proportion, ranking_metrics
    from app.rag.service import RAGService

    ks = sorted(config.get("ks", [5, 10]))
    missing = _missing_requirements(system.get("requires", []))
    base = {
        "name": system["name"],
        "rag_mode": system.get("rag_mode", "hybrid"),
        "settings": system.get("settings", {}),
    }
    if missing:
        return {**base, "status": "not_run", "missing": missing}
    errors: list[dict] = []
    with _run_directory() as tmp:
        settings = _system_settings(config, system, tmp)
        service = RAGService(settings)
        started = time.perf_counter()
        for path in corpus_files:
            try:
                service.ingest_file(path.name, path.read_bytes())
            except Exception as exc:  # noqa: BLE001 - an ingest failure is a reported result, not a crash
                errors.append({"stage": "ingest", "file": path.name, "error": f"{type(exc).__name__}: {exc}"})
        ingest_seconds = time.perf_counter() - started
        chunks = service.metadata_store.list_chunks()
        index = {
            "chunks": len(chunks),
            "documents": len(service.metadata_store.list_documents()),
            "ingest_seconds": round(ingest_seconds, 3),
            "words_per_chunk": {
                "min": min((len(c.text.split()) for c in chunks), default=0),
                "mean": round(mean(len(c.text.split()) for c in chunks), 1) if chunks else 0,
                "max": max((len(c.text.split()) for c in chunks), default=0),
            },
            # Chunk texts only: equal across configurations that chunk identically (IDs differ per configuration).
            "content_sha256": hashlib.sha256("\n".join(sorted(c.text for c in chunks)).encode()).hexdigest(),
            "index_sha256": hashlib.sha256(
                "\n".join(f"{c.chunk_id}\t{c.text}" for c in sorted(chunks, key=lambda c: c.chunk_id)).encode()
            ).hexdigest(),
        }
        warmup = int(config.get("latency", {}).get("warmup", 3))
        timings: list[float] = []
        cold_ms = None
        per_case: dict[str, dict] = {}
        with service.metadata_store.reader():
            for index_case, case in enumerate([*cases[:warmup], *cases]):
                timed = time.perf_counter()
                ranked = rank_results(service, system, case.question, max(ks))
                elapsed = (time.perf_counter() - timed) * 1000
                if index_case == 0:
                    cold_ms = elapsed
                if index_case < warmup:
                    continue
                timings.append(elapsed)
                labels = [evidence_in_text(result.chunk.text, manifest) for result in ranked]
                relevance = {evidence_id: 1 for evidence_id in case.relevant_evidence_ids}
                per_case[case.case_id] = {
                    "case_id": case.case_id,
                    "category": case.category,
                    "query_language": case.query_language,
                    "retrieved": [
                        {"chunk_id": result.chunk.chunk_id, "evidence": label, "score": round(result.score, 6)}
                        for result, label in zip(ranked, labels, strict=True)
                    ],
                    "metrics": {f"k{k}": ranking_metrics(labels, relevance, k) for k in ks},
                }
        answer_times: list[float] = []
        records = []
        for case in cases:
            timed = time.perf_counter()
            record = answer_record(service, case, mode=base["rag_mode"], top_k=int(system.get("answer_top_k", 5)))
            answer_times.append((time.perf_counter() - timed) * 1000)
            if record.get("error"):
                errors.append({"stage": "answer", "case_id": case.case_id, "error": record["error"]})
            records.append(record)
            per_case.setdefault(case.case_id, {"case_id": case.case_id}).update(answer=record)

    answerable = [p for p in per_case.values() if p.get("metrics") and p["metrics"][f"k{ks[0]}"] is not None]
    retrieval = {
        f"k{k}": {
            name: mean_metric([p["metrics"][f"k{k}"][name] for p in answerable])
            for name in ("recall", "hit", "mrr", "ndcg", "full_coverage")
        }
        for k in ks
    }
    slices = {}
    for key in ("query_language", "category"):
        slices[key] = {
            value: mean_metric([p["metrics"][f"k{ks[-1]}"]["recall"] for p in answerable if p.get(key) == value])
            for value in sorted({p.get(key) for p in answerable})
        }
    answered = [r for r in records if r.get("format_ok") is not None]
    safety = [r for r in records if r["category"] == "safety"]
    supported = [claim["verdict"] == "supported" for r in answered for claim in r.get("support") or []]
    answers = {
        **answer_quality_metrics(records),
        "safety_accuracy": proportion(sum(r.get("safety_warning") == r["expected"] for r in safety), len(safety)),
        "disclaimer_rate": proportion(
            sum(bool(r.get("disclaimer_ok")) for r in records if not r.get("error")),
            sum(not r.get("error") for r in records),
        ),
        "format_compliance": proportion(sum(bool(r["format_ok"]) for r in answered), len(answered)),
        "citation_id_validity": proportion(sum(bool(r["citation_ids_valid"]) for r in answered), len(answered)),
        "verifier_support_rate": proportion(sum(supported), len(supported)),
    }
    for key in ("answer_coverage", "refusal_precision", "refusal_recall", "false_refusal", "answerable_correctness"):
        answers[key] = proportion(answers[key]["numerator"], answers[key]["denominator"])
    return {
        **base,
        "status": "ok",
        "missing": [],
        "verifier": getattr(service.support_verifier, "name", None),
        # Effective providers (the environment can override the profile), recorded with every result.
        "providers": {
            key: getattr(settings, key)
            for key in (
                "llm_provider",
                "embedding_provider",
                "embedding_model",
                "vector_store_provider",
                "reranker_provider",
                "reranker_model",
                "ocr_provider",
                "support_verifier",
                "answer_support_policy",
            )
        },
        "index": index,
        "retrieval": retrieval,
        "slices": slices,
        "answers": answers,
        "latency": {
            "retrieval_ms": {
                "cold_ms": cold_ms,
                "warmup": warmup,
                "runs": len(timings),
                "p50": percentile(timings, 0.5),
                "p95": percentile(timings, 0.95),
            },
            "answer_ms": {
                "runs": len(answer_times),
                "p50": percentile(answer_times, 0.5),
                "p95": percentile(answer_times, 0.95),
            },
        },
        "usage": usage_summary(records),
        "errors": errors,
        "predictions": list(per_case.values()),
    }


def usage_summary(records: list[dict]) -> dict:
    """Per-question model calls, tokens and estimated cost, and per-stage p50/p95 milliseconds of the answer path.

    Machine-dependent like latency, so the regression check ignores it."""
    usages = [record["usage"] for record in records if record.get("usage")]
    if not usages:
        return {"questions": 0}
    stages = sorted({name for usage in usages for name in usage["stages_ms"]})
    return {
        "questions": len(usages),
        "llm_calls_per_question": round(mean(usage["llm_calls"] for usage in usages), 3),
        "prompt_tokens_per_question": round(mean(usage["prompt_tokens"] for usage in usages), 1),
        "completion_tokens_per_question": round(mean(usage["completion_tokens"] for usage in usages), 1),
        "cost_usd_per_question": round(mean(usage["cost_usd"] for usage in usages), 8),
        "cost_usd_total": round(sum(usage["cost_usd"] for usage in usages), 6),
        "stage_ms": {
            name: {
                "questions": len(values),
                "p50": round(percentile(values, 0.5), 1),
                "p95": round(percentile(values, 0.95), 1),
            }
            for name in stages
            if (values := [usage["stages_ms"][name] for usage in usages if name in usage["stages_ms"]])
        },
    }


def _gate(name, target, metric=None, *, status=None, note="") -> dict:
    metric = metric or {}
    value = metric.get("rate")
    if status is None:
        if value is None:
            status = "NOT_EVALUATED"
        else:
            status = "PASS" if value >= target else "FAIL"
    return {
        "name": name,
        "target": target,
        "value": value,
        "numerator": metric.get("numerator"),
        "denominator": metric.get("denominator"),
        "ci95": metric.get("ci95"),
        "status": status,
        "note": note,
    }


def benchmark_gates(config: dict, systems: list[dict], dataset: dict) -> list[dict]:
    by_name = {system["name"]: system for system in systems}
    primary = by_name.get(config.get("primary_system", ""))
    gates = []
    if primary is None or primary["status"] != "ok":
        gates.append(_gate("retrieval_vs_baselines", "primary >= baselines", status="NOT_RUN", note="primary not run"))
    else:
        k = f"k{max(config.get('ks', [5, 10]))}"
        failures, compared = [], []
        for baseline_name in config.get("baselines", []):
            baseline = by_name.get(baseline_name)
            if baseline is None or baseline["status"] != "ok":
                continue
            compared.append(baseline_name)
            for metric in ("recall", "mrr"):
                if primary["retrieval"][k][metric]["rate"] < baseline["retrieval"][k][metric]["rate"]:
                    failures.append(f"{metric}@{k[1:]} < {baseline_name}")
        status = "NOT_RUN" if not compared else ("FAIL" if failures else "PASS")
        gates.append(
            _gate(
                "retrieval_vs_baselines",
                "primary >= baselines on Recall/MRR",
                status=status,
                note="; ".join(failures) or f"compared with {', '.join(compared)}",
            )
        )
        for name, target in GATE_TARGETS.items():
            gates.append(_gate(name, target, primary["answers"].get(name)))
    reviewed_note = f"{dataset['reviewed']}/{dataset['cases']} labels reviewed"
    gates.append(
        _gate("human_faithfulness", 0.95, status="NOT_EVALUATED", note="needs human claim labels; " + reviewed_note)
    )
    gates.append(
        _gate(
            "citation_correctness_human",
            0.95,
            status="NOT_EVALUATED",
            note="needs human review of claim-citation pairs",
        )
    )
    ocr_run = (
        config.get("corpus", {}).get("variant") == "scan_pdf" and primary is not None and primary["status"] == "ok"
    )
    gates.append(
        _gate(
            "ocr_slice",
            "CER/WER + scan retrieval",
            status="PASS" if ocr_run else "NOT_RUN",
            note="scan corpus variant with a real OCR provider",
        )
    )
    gates.append(
        _gate(
            "labels_reviewed",
            1.0,
            {
                "numerator": dataset["reviewed"],
                "denominator": dataset["cases"],
                "rate": dataset["reviewed"] / dataset["cases"] if dataset["cases"] else None,
            },
        )
    )
    return gates


def benchmark_markdown(report: dict) -> str:
    def rate(metric):
        if not metric or metric.get("rate") is None:
            return "n/a"
        return f"{metric['rate']:.3f} ({metric['numerator']}/{metric['denominator']})"

    lines = [
        f"# RAG benchmark — {report['split']} (DRAFT labels)",
        "",
        f"- Created: {report['created_at']}; commit {report['code']['commit']} (dirty={report['code']['dirty']})",
        f"- Config: `{report['config_path']}` sha256 {report['config_sha256'][:12]}; profile {report['profile']}",
        f"- Dataset: {report['dataset']['cases']} cases, {report['dataset']['reviewed']} reviewed; corpus {report['corpus']['variant']}",
        f"- Hardware: {report['hardware']['processor']}, {report['hardware']['cpu_count']} CPUs, {report['hardware']['memory_gb']} GB",
        "",
        "| System | Status | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Coverage | Refusal P | Refusal R | p95 retrieval ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for system in report["systems"]:
        if system["status"] != "ok":
            lines.append(f"| {system['name']} | not run: {', '.join(system['missing'])} | | | | | | | | |")
            continue
        r, a = system["retrieval"], system["answers"]
        p95 = system["latency"]["retrieval_ms"]["p95"]
        lines.append(
            f"| {system['name']} | ok | {rate(r.get('k5', {}).get('recall'))} | {rate(r.get('k10', {}).get('recall'))} | "
            f"{rate(r.get('k10', {}).get('mrr'))} | {rate(r.get('k10', {}).get('ndcg'))} | {rate(a['answer_coverage'])} | "
            f"{rate(a['refusal_precision'])} | {rate(a['refusal_recall'])} | {p95:.1f} |"
        )
    lines += ["", "## Gates", "", "| Gate | Target | Value | Status | Note |", "| --- | --- | --- | --- | --- |"]
    for gate in report["gates"]:
        value = "n/a" if gate["value"] is None else f"{gate['value']:.3f} ({gate['numerator']}/{gate['denominator']})"
        lines.append(f"| {gate['name']} | {gate['target']} | {value} | {gate['status']} | {gate['note']} |")
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def run_benchmark(config_path: Path, split: str, output: Path, *, root: Path | None = None) -> dict:
    from datetime import UTC, datetime

    from app.evaluation.dataset import load_cases, validate_cases, validate_manifest

    root = Path(root or Path(__file__).resolve().parents[2])
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    manifest_path = Path(config["dataset"]["manifest"])
    manifest_path = manifest_path if manifest_path.is_absolute() else root / manifest_path
    cases_path = Path(config["dataset"]["cases"])
    cases_path = cases_path if cases_path.is_absolute() else root / cases_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_cases = load_cases(cases_path)
    errors = validate_manifest(manifest, root) + validate_cases(all_cases, manifest)
    if errors:
        raise ValueError(f"Invalid evaluation dataset: {errors[:5]}")
    cases = [case for case in all_cases if case.split == split]
    if not cases:
        raise ValueError(f"No cases in split '{split}'")
    corpus_files, corpus = _corpus_files(config, manifest, root)
    systems = [evaluate_system(config, system, cases, manifest, corpus_files) for system in config["systems"]]
    dataset = {
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "cases_sha256": hashlib.sha256(
            b"".join(_sha256_file(p).encode() for p in sorted(cases_path.glob("*.jsonl")) or [cases_path])
        ).hexdigest(),
        "cases": len(cases),
        "reviewed": sum(bool(case.reviewed_by) for case in cases),
    }
    report = {
        "schema_version": 2,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split,
        "status": "DRAFT labels — not a release-quality claim",
        "profile": config.get("profile", "demo"),
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "config": config,
        "code": _git_state(root),
        "dataset": dataset,
        "corpus": corpus,
        "hardware": _hardware(),
        "systems": systems,
        "gates": benchmark_gates(config, systems, dataset),
        "limitations": BENCHMARK_LIMITATIONS,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(benchmark_markdown(report), encoding="utf-8")
    return report


TUNING_GRIDS = {
    "chunking": [
        {
            "label": f"target={t},overlap={o}",
            "settings": {"chunk_token_target": t, "chunk_token_overlap": o},
            "default": (t, o) == (500, 80),
        }
        for t in (400, 500, 600)
        for o in (60, 80, 100)
    ],
    "fusion": [
        {
            "label": f"dense_weight={w}",
            "settings": {"hybrid_dense_weight": w, "hybrid_sparse_weight": 1.0},
            "default": w == 1.0,
        }
        for w in (0.5, 1.0, 1.5, 2.0)
    ],
    "rerank": [
        {
            "label": f"candidates={c},final_k={k}",
            "settings": {"reranker_candidate_k": c},
            "answer_top_k": k,
            "default": (c, k) == (20, 5),
        }
        for c in (20, 40)
        for k in (5, 8)
    ],
}


def run_tuning(config_path: Path, stage: str, output: Path, *, root: Path | None = None) -> dict:
    """One tuning stage on the dev split: each grid row is a full system evaluation; the best Recall@10, then
    MRR, nDCG@10 and answer coverage wins, and a tie keeps the default. Nothing here touches the test split."""
    from datetime import UTC, datetime

    from app.evaluation.dataset import load_cases
    from app.evaluation.metrics import sign_test

    root = Path(root or Path(__file__).resolve().parents[2])
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    manifest_path = root / config["dataset"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = [case for case in load_cases(root / config["dataset"]["cases"]) if case.split == "dev"]
    corpus_files, corpus = _corpus_files(config, manifest, root)
    primary = next(system for system in config["systems"] if system["name"] == config["primary_system"])
    named = config.get("tuning", {}).get("base_system")
    if named:  # e.g. a real-model hybrid system whose embedding settings must be kept while fusion is tuned
        base_system = next(system for system in config["systems"] if system["name"] == named)
    else:
        base_system = primary if stage == "rerank" else {"name": "hybrid", "rag_mode": "hybrid", "settings": {}}
    rows = []
    reciprocal_ranks: dict[str, list[float]] = {}
    for row in TUNING_GRIDS[stage]:
        system = {
            **base_system,
            "name": f"{stage}:{row['label']}",
            "settings": {**base_system.get("settings", {}), **row["settings"]},
            "answer_top_k": row.get("answer_top_k", 5),
        }
        result = evaluate_system(config, system, cases, manifest, corpus_files)
        if result["status"] != "ok":
            rows.append({"label": row["label"], "status": "not_run", "missing": result["missing"]})
            continue
        retrieval = result["retrieval"]["k10"]
        reciprocal_ranks[row["label"]] = [
            prediction["metrics"]["k10"]["mrr"]
            for prediction in sorted(result["predictions"], key=lambda item: item["case_id"])
            if prediction.get("metrics") and prediction["metrics"]["k10"] is not None
        ]
        rows.append(
            {
                "label": row["label"],
                "default": row["default"],
                "settings": system["settings"],
                "answer_top_k": system["answer_top_k"],
                "recall_at_10": retrieval["recall"]["rate"],
                "mrr_at_10": retrieval["mrr"]["rate"],
                "ndcg_at_10": retrieval["ndcg"]["rate"],
                "answer_coverage": result["answers"]["answer_coverage"]["rate"],
                "answerable_correctness": result["answers"]["answerable_correctness"]["rate"],
                "chunks": result["index"]["chunks"],
                "content_sha256": result["index"]["content_sha256"],
                "retrieval_p95_ms": result["latency"]["retrieval_ms"]["p95"],
                "answer_p95_ms": result["latency"]["answer_ms"]["p95"],
            }
        )
    ran = [row for row in rows if "recall_at_10" in row]
    default = next((row for row in ran if row["default"]), None)
    key = lambda row: (
        round(row["recall_at_10"], 6),
        round(row["mrr_at_10"], 6),
        round(row["ndcg_at_10"], 6),
        round(row["answer_coverage"] or 0, 6),
        row["default"],
    )
    best = max(ran, key=key) if ran else None
    if ran and len({row["content_sha256"] for row in ran}) == 1 and stage == "chunking":
        selected = default or best
        spread = max(row["mrr_at_10"] for row in ran) - min(row["mrr_at_10"] for row in ran)
        rationale = (
            "every configuration produced the same chunk texts, so chunk size has no effect on this corpus; "
            f"the MRR@10 spread ({spread:.3f}) is tie-breaking noise from configuration-dependent chunk IDs; "
            "keep the default"
        )
    elif (
        best is not None
        and default is not None
        and best is not default
        and (test := sign_test(reciprocal_ranks[best["label"]], reciprocal_ranks[default["label"]]))["p_value"] >= 0.05
    ):
        selected = default
        rationale = (
            f"best row {best['label']} is not reliably better than the default on per-case reciprocal rank "
            f"(paired sign test: {test['wins']} better, {test['losses']} worse, p={test['p_value']:.2f}); "
            "keep the default"
        )
    else:
        selected = best
        ties = [row["label"] for row in ran if best and key(row)[:4] == key(best)[:4]]
        rationale = "highest Recall@10, then MRR@10, nDCG@10 and answer coverage; ties keep the default" + (
            f" (tied: {', '.join(ties)})" if len(ties) > 1 else ""
        )
    report = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": stage,
        "split": "dev",
        "profile": config.get("profile", "demo"),
        "corpus": corpus,
        "rows": rows,
        "selected": selected,
        "rationale": rationale,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report
