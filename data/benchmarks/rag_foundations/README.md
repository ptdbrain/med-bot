# Synthetic retrieval benchmark

This fixture contains 11 short synthetic educational documents and 40 queries
(25 dev, 15 test). All text and labels are generated and **unreviewed**; they are
software evaluation examples, not validated medical material. No patient data,
treatment instructions, real model calls, or human-reviewed labels are used.

`dataset.json` schema version 1:

- `provenance`: synthetic/review flags, authorship, intended use and labeling policy.
- `corpus_dir`: directory of UTF-8 Markdown sources, resolved relative to dataset.
- `cases`: each has a globally unique `id`, `split` (`dev` or `test`), Vietnamese
  `question`, `tags`, `relevance` mapping exact source filenames to integer grades
  (0 irrelevant, 1 marginal, 2 useful, 3 directly supporting), and `evidence`
  mapping every positive source to one or more verbatim supporting spans.
- Sources omitted from a case are irrelevant under this closed-corpus annotation.
  Unanswerable cases have empty relevance/evidence mappings. Corpus evidence is
  validated before any index is built. Dev/test IDs are disjoint; the same shared
  corpus supports both splits. This is a query split, not a held-out topic split.

Run from repository root:

```sh
python -m scripts.compare_rag \
  --dataset data/benchmarks/rag_foundations/dataset.json \
  --split dev --modes naive hybrid rerank parent_child multi_query corrective agentic \
  --top-k 5 --variants plain contextual --output /tmp/rag-comparison.json
```

Each variant ingests the same alphabetically ordered corpus into an isolated
temporary index with explicit mock/lexical demo settings, independent of process
environment provider or data-directory variables. Every mode gets identical
queries and top-k. Temporary indexes are deleted; output includes configuration,
corpus/dataset SHA-256 hashes, metric definitions, and detailed per-case outputs.

Document metrics deduplicate exact source filenames from the first k returned
chunks. Recall divides by all relevant source judgments; nDCG uses gain
`2**grade - 1` and an ideal ranking built from **all** positive judgments. MRR
uses rank in that deduplicated sequence. Evidence precision counts returned
chunks whose relevant source and full annotated evidence span match; whitespace
is normalized. It cannot detect semantic entailment or partial-span support.
Answerable metrics are macro averages. Unanswerable cases have a separate
abstention denominator, tested by an additional normal `service.chat` call with
the mock LLM; raw retrieval alone never determines abstention. Missing populations
produce JSON null rather than a fabricated perfect score.

Latency p50/p95 use linear interpolation over one sequential raw retrieval call
per case, including the first cold query and excluding ingestion and the separate
chat call. These are local timings, not production performance estimates. The
small fixture exercises accents, no accents, abbreviations, paraphrases,
multi-source questions, lexical distractors and near-topic unanswerable queries.
It cannot establish clinical accuracy or real embedding/reranker quality. Report
regressions alongside gains; no mode or contextual variant is assumed to win.
