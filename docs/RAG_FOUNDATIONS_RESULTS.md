# RAG foundations results — 2026-10-26

## Method

11 synthetic educational documents; 40 AI-authored, explicitly unreviewed queries.
Dev has 25 queries (22 answerable, 3 unanswerable), test has 15 (12 answerable, 3 unanswerable).
IDs are disjoint; topics and corpus are shared. This is not a clinically validated or unseen-topic benchmark.

Each configuration uses an isolated temporary memory index, lexical retrieval/reranking,
and a mock LLM only for abstention checks. No real embedding or LLM model was loaded.
All seven modes were compared at top-k 5 with contextual indexing off and on.
Full configuration, hashes, case outputs and metric definitions are in the linked JSON reports.

## Measured retrieval results

All positive grades (1–3) count toward document Recall@5. Document MRR/nDCG deduplicate
source filenames from the first five chunks. Evidence precision checks complete annotated
spans in returned chunk text; it is not semantic entailment. Raw retrieval precision and
filtered chat behavior are different measurements.

| Split | Mode | Recall@5 | nDCG@5 | MRR | Evidence precision | Abstention | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | naive | 1.000 | 0.952 | 0.943 | 0.230 | 0.000 | 0.784 | 0.836 |
| dev | hybrid | 1.000 | 0.953 | 0.939 | 0.230 | 0.000 | 1.508 | 1.867 |
| dev | rerank | 1.000 | 0.933 | 0.924 | 0.230 | 0.000 | 7.557 | 7.828 |
| dev | parent_child | 1.000 | 0.953 | 0.939 | 0.230 | 0.000 | 2.276 | 2.375 |
| dev | multi_query | 1.000 | 0.920 | 0.894 | 0.227 | 0.000 | 4.601 | 5.773 |
| dev | corrective | 1.000 | 0.959 | 0.947 | 0.302 | 0.000 | 1.686 | 2.430 |
| dev | agentic | 1.000 | 0.956 | 0.943 | 0.230 | 0.000 | 0.792 | 1.404 |
| test | naive | 1.000 | 0.963 | 0.958 | 0.261 | 0.000 | 0.832 | 0.906 |
| test | hybrid | 1.000 | 0.963 | 0.958 | 0.261 | 0.000 | 1.544 | 1.750 |
| test | rerank | 1.000 | 0.944 | 0.917 | 0.261 | 0.000 | 7.860 | 8.068 |
| test | parent_child | 1.000 | 0.963 | 0.958 | 0.261 | 0.000 | 2.328 | 2.560 |
| test | multi_query | 1.000 | 0.944 | 0.917 | 0.250 | 0.000 | 4.775 | 4.962 |
| test | corrective | 1.000 | 0.963 | 0.958 | 0.274 | 0.000 | 1.767 | 1.884 |
| test | agentic | 1.000 | 0.963 | 0.958 | 0.261 | 0.000 | 0.834 | 1.570 |

## Interpretation

- Contextual indexing did not improve these aggregate retrieval metrics. The corpus is short;
  it is weak evidence about enrichment for long sections. The experiment remains off by default.
- Multi-query and rerank do not uniformly improve ranking. Keep the simpler baseline available
  and choose modes from measured task requirements.
- Near-topic unanswerable questions expose false positives in the lexical relevance gate.
  The benchmark records failed abstention, rather than treating retrieved citations as proof.
- A stricter lexical-coverage experiment was rejected because it also rejected supported
  paraphrases. Its results are not reported as the shipped behavior. More reviewed labels
  and a calibrated relevance/answerability policy are needed before claiming this is solved.
- High Recall@5 on 11 documents is expected; the low evidence precision is a useful warning
  that top-k often includes distractors. No end-to-end medical accuracy claim follows.
- Timings are one sequential local run, including the first query, without warmup; they are
  not a concurrency or production latency estimate.

## Verification and recovery

- Full backend suite: **171 passed, 1 skipped**, four subtests passed. The skipped
  learning MVP module was removed earlier; one upstream TestClient warning remains.
- Ruff passed with the existing executable/shebang rule `EXE002` excluded.
- Optional exact-tokenizer smoke: `cl100k_base`, 15 Unicode chunks, at most 30 tokens
  each under a 32-token limit. This validates this tokenizer adapter, not any LLM.
- Independent review found source collisions, table-cell word concatenation and raw
  rename recovery gaps; all three have RED→GREEN regression coverage and fixes.

The implementation adds regression coverage for source replacement, partial vector writes,
metadata failures, crash-prepared vectors, deferred vector cleanup, stale readers, empty
revisions, multimodal raw preservation, URL/upload collisions and raw activation recovery.
It also covers structured parsing, exact section offsets, token limits and metric arithmetic.

Prepared/stale vectors are hidden by SQLite-backed active filtering. Raw activation is journaled
in the metadata transaction; rename failures retain staged bytes and retry on startup or a later
ingest. These local recovery mechanisms require one writer process per index and do not claim
distributed atomicity. Legacy source records are reconciled on re-ingest, without modifying the
live corpus automatically.

## Reproduce

See [benchmark instructions](../data/benchmarks/rag_foundations/README.md), or run the comparison commands below from the repository root:

```bash
python -m scripts.compare_rag --dataset data/benchmarks/rag_foundations/dataset.json \
  --split dev --modes naive hybrid rerank parent_child multi_query corrective agentic \
  --variants plain contextual --top-k 5 --output /tmp/rag-dev.json
python -m scripts.compare_rag --dataset data/benchmarks/rag_foundations/dataset.json \
  --split test --modes naive hybrid rerank parent_child multi_query corrective agentic \
  --variants plain contextual --top-k 5 --output /tmp/rag-test.json
```

Full reports: [dev](evaluation/rag-foundations-dev.json), [test](evaluation/rag-foundations-test.json).
