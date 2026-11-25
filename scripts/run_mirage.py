"""A small run of a MIRAGE literature set (https://github.com/gzxiong/MIRAGE). Read app/evaluation/mirage.py first.

    git clone --depth 1 https://github.com/gzxiong/MIRAGE DATA        # outside this repository; untrusted data
    RAG_PROFILE=local ... python -m scripts.run_mirage retrieve --data DATA --out OUT   # embedding model + reranker
    RAG_PROFILE=local ... python -m scripts.run_mirage generate --data DATA --out OUT   # generator only
    python -m scripts.run_mirage report --data DATA --out OUT                           # also checks the guardrails

`retrieve` and `generate` are separate processes so their models are never in memory together; each appends one line
per question to OUT and continues where it stopped. The corpus is the gold document of every sampled question plus
random other documents. The index lives in OUT; the real `data/` is never touched. Report only: never tune on this.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

K = 5
SYSTEMS = {"bm25": (0.0, 1.0), "dense": (1.0, 0.0), "hybrid": (1.0, 1.0)}


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _settings(root: Path, **overrides):
    from app.config import get_settings

    paths = {"index_path": root / "indexes" / "vector_store.json", "metadata_db_path": root / "indexes" / "metadata.db"}
    return replace(get_settings(), data_dir=root, **paths, **overrides)


def _questions(args):
    """The sampled questions and their closed corpus, the same in every stage."""
    from app.evaluation import mirage

    corpus = mirage.build_corpus(args.data)
    if args.dataset == "pubmedqa":  # its own abstracts only
        ids = {q.qid for q in mirage.load_questions(args.data) if q.dataset == "pubmedqa"}
        corpus = {pmid: text for pmid, text in corpus.items() if pmid in ids}
    questions = mirage.sample(mirage.load_questions(args.data, corpus), args.dataset, args.questions, seed=args.seed)
    gold = {pmid for question in questions for pmid in question.gold}
    others = sorted(corpus.keys() - gold)
    extra = random.Random(args.seed).sample(others, min(len(others), max(0, args.documents - len(gold))))
    return questions, {pmid: corpus[pmid] for pmid in sorted(gold | set(extra))}


def _pmids(results) -> list[str]:
    return [Path(result.chunk.metadata.source_path).stem for result in results]


def rank(service, question: str) -> dict:
    """Every system's top documents, and the results the relevance gate lets through to the generator."""
    from app.retrieval.query_normalizer import normalize_query
    from app.retrieval.reranker import select_diverse
    from app.safety.pii_redaction import redact_pii

    query = normalize_query(redact_pii(question)).dense_text
    hybrid, rerank = service.hybrid_rag, service.rerank_rag
    ranked, seconds = {}, {}
    for name, (hybrid.dense_weight, hybrid.sparse_weight) in SYSTEMS.items():
        started = time.perf_counter()
        ranked[name] = _pmids(hybrid.retrieve(query, top_k=K))
        seconds[name] = round(time.perf_counter() - started, 4)
    started = time.perf_counter()
    scored = rerank.reranker.score(query, rerank.candidates(query, top_k=K))
    ranked["rerank"] = _pmids(select_diverse(scored, top_k=K, diversity_lambda=rerank.diversity_lambda))
    seconds["rerank"] = round(time.perf_counter() - started, 4)
    decisions = rerank.relevance.decisions(query, scored)
    accepted = [result for result, decision in zip(scored, decisions, strict=True) if decision.accepted]
    context = select_diverse(accepted, top_k=K, diversity_lambda=rerank.diversity_lambda)
    return {
        "ranked": ranked,
        "seconds": seconds,
        "accepted": len(accepted),
        "context": [result.to_dict() for result in context],
    }


def retrieve(args) -> None:
    from app.rag.service import RAGService

    questions, corpus = _questions(args)
    path = args.out / "retrieval.jsonl"
    done = {row["qid"] for row in _lines(path)}
    service = RAGService(_settings(args.out / "index"))
    present = {Path(row["source_path"]).stem for row in service.metadata_store.list_documents()}
    started = time.perf_counter()
    for pmid in corpus.keys() - present:
        service.ingest_file(f"{pmid}.txt", corpus[pmid].encode())
    print(f"{len(corpus)} documents, {service.indexed_chunk_count} chunks, {time.perf_counter() - started:.0f}s")
    with service.metadata_store.reader():
        for question in questions:
            if question.qid not in done:
                row = {"dataset": question.dataset, "qid": question.qid, "gold": list(question.gold)}
                _append(path, {**row, **rank(service, question.text)})
    print(f"retrieved {len(questions)} questions, {time.perf_counter() - started:.0f}s", flush=True)


def generate(args) -> None:
    from app.evaluation import mirage
    from app.llm.base import LLMUnavailable
    from app.rag.naive_rag import sanitize_results
    from app.rag.service import RAGService
    from app.rag.support_verifier import VerifierUnavailable
    from app.schemas.document import Chunk, SearchResult

    # Only the generator, the verifier and the packing budget of this service are used; its index stays empty.
    light = {"embedding_provider": "lexical", "vector_store_provider": "memory", "reranker_provider": "lexical"}
    settings = _settings(args.out / "scratch", **light)
    service = RAGService(settings)
    chooser = mirage.OllamaChooser(settings.ollama_base_url, settings.ollama_model)
    contexts = {
        row["qid"]: [SearchResult(Chunk.from_dict(c["chunk"]), c["score"], c["signals"]) for c in row["context"]]
        for row in _lines(args.out / "retrieval.jsonl")
    }
    path = args.out / "generation.jsonl"
    done = {(row["qid"], row["arm"]) for row in _lines(path) if row["status"] != "error"}
    for question in _questions(args)[0]:
        results = sanitize_results(contexts[question.qid])
        packed = service.generation_context.pack(service.llm, question.text, results)
        for arm in mirage.ARMS:
            if (question.qid, arm) in done:
                continue
            started = time.perf_counter()
            row = {"dataset": question.dataset, "qid": question.qid, "arm": arm, "answer": question.answer}
            try:
                if arm == "gate":
                    verifier = service.generation_context.verifier
                    row.update(
                        mirage.gated_choice(question, packed, service.llm, service.guardrails, verifier, chooser.read)
                    )
                else:
                    choice = chooser.choose(question, packed.items if arm == "rag" else [])
                    row.update(letter=choice.letter, status="answered" if choice.letter else "unreadable")
            except (LLMUnavailable, VerifierUnavailable) as exc:
                row.update(letter=None, status="error", error=type(exc).__name__)
            _append(path, {**row, "sources": len(packed.items), "seconds": round(time.perf_counter() - started, 2)})
        print(question.qid, "done", flush=True)


def retrieval_report(rows: list[dict]) -> dict:
    from app.evaluation.metrics import mean_metric, percentile, proportion, ranking_metrics

    scored = [row for row in rows if row["gold"]]
    systems = {}
    for name in [*SYSTEMS, "rerank"]:
        values = [ranking_metrics(row["ranked"][name], dict.fromkeys(row["gold"], 1), K) for row in scored]
        systems[name] = {
            **{
                f"{metric}@{K}": mean_metric([value[metric] for value in values]) for metric in ("hit", "recall", "mrr")
            },
            "seconds_p50": percentile([row["seconds"][name] for row in rows], 0.5),
        }
    in_context = sum(bool(set(_context_pmids(row)) & set(row["gold"])) for row in scored)
    return {
        "systems": systems,
        "gate_lets_something_through": proportion(sum(row["accepted"] > 0 for row in rows), len(rows)),
        "gold_among_the_sources": proportion(in_context, len(scored)),
    }


def _context_pmids(row: dict) -> list[str]:
    return [Path(item["chunk"]["metadata"]["source_path"]).stem for item in row["context"]]


def report(args) -> None:
    from app.evaluation import mirage
    from app.safety.medical_guardrails import MedicalGuardrails

    questions = mirage.load_questions(args.data)
    counts = {name: dict(Counter(q.answer for q in questions if q.dataset == name)) for name in mirage.DATASETS}
    generation = _lines(args.out / "generation.jsonl")
    result = {
        "protocol": mirage.__doc__,
        "run": {name: getattr(args, name) for name in ("dataset", "questions", "documents", "seed")},
        "guardrails_on_every_question": mirage.guardrail_report(questions, MedicalGuardrails()),
        "retrieval": retrieval_report(_lines(args.out / "retrieval.jsonl")),
        "generation": mirage.generation_report(generation, counts),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    (args.out / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None) -> int:
    from app.evaluation.mirage import LITERATURE

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["retrieve", "generate", "report"])
    parser.add_argument("--data", type=Path, required=True, help="a clone of the MIRAGE repository")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=LITERATURE, default="pubmedqa")
    parser.add_argument("--questions", type=int, default=20)
    parser.add_argument("--documents", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    {"retrieve": retrieve, "generate": generate, "report": report}[args.stage](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
