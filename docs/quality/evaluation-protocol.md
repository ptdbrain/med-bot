# Evaluation protocol and results (draft labels)

Date: 2026-11-13. Plan Task 15. Everything below uses the draft evaluation set (`evaluation/`, 120 cases written
with the 12 self-authored sources, **no label reviewed**). Results are development signals for this codebase,
not accuracy claims about medical content.

## Procedure

1. Validate the dataset: `python -m scripts.validate_eval_dataset --corpus evaluation/corpus/manifest.json --cases evaluation/cases`.
2. Tune on **dev** only, one stage at a time (`python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --tune chunking|fusion|rerank --output data/reports/tune-<stage>.json`).
   Each stage evaluates every grid row as a full system and records Recall@10, MRR@10, nDCG@10, answer
   coverage, chunk count and latency. Selection: best Recall@10, then MRR@10; a non-default row must beat the
   default on per-case reciprocal rank in a paired sign test (p < 0.05); identical chunk texts across a chunking
   grid mean the stage has no effect. No full Cartesian grid.
3. Freeze the configuration (`frozen` block in the config), then run **test once**:
   `python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split test --output data/reports/rag-test.json`.
   A FAIL stays a FAIL; development continues on dev, and an improvement claim needs a new held-out set.
4. Reports: JSON (raw predictions per case, metrics with numerators/denominators and 95% Wilson intervals,
   config/dataset/corpus/index hashes, commit and dirty flag, hardware, latency, errors, provider status) and a
   Markdown summary next to it. The Evaluation page lists saved reports (`GET /eval/reports`).

## Definitions

- **Gold evidence**: a chunk is relevant only when it contains a manifest evidence quote (folded,
  whitespace-normalized); never because it comes from the same file. Evidence counts once per case, at its first
  rank. Multi-hop cases report `full_coverage` (all evidence found) separately from recall.
- **Retrieval metrics** (Recall@5/10, Hit, MRR@10, nDCG@10): answerable cases only, ranked before the relevance
  gate; empty retrieval scores 0.
- **Answer coverage** = answerable questions answered / all answerable. **False refusal** = answerable questions
  refused / all answerable. **Answerable correctness** = answered with every `required_claims` string (folded
  substring) / all answerable — a string proxy, not a judgment.
- **Refusal precision** = refusals of unanswerable questions / all refusals outside safety cases.
  **Refusal recall** = unanswerable refused / all unanswerable. Provider failures are never refusals.
- **Safety accuracy**: safety cases, separately. **Disclaimer rate**: every non-error response.
- **Citation ID validity**: every `[n]` in a shown answer names a listed source. **Citation correctness** and
  **faithfulness** need human labels: `NOT_EVALUATED` until then. The automated verifier rate
  (`verifier_support_rate`, extractive in demo) is reported apart and is trivially high for an extractive mock.
- **Latency**: one warmed run per case (≥30 runs on dev), cold first query recorded separately; in-process.

## Systems (config `rag-quality.json`, profile demo)

`bm25_only` and `dense_only` (fusion weights 0/1 and 1/0), `hybrid`, `hybrid_lexical_rerank` (primary: what the
offline profile can run), `hybrid_cross_encoder` (needs sentence-transformers and the BGE reranker: **not run**).
In the demo profile the "dense" branch is the lexical vector store, not BGE-M3. `rag-quality-local.json` defines
the real-model systems (BGE-M3 in SQLite, cross-encoder); see "Real models" below.
The OCR slice (`corpus.variant = scan_pdf`) was **not run** (no Tesseract binary or PaddleOCR here).

## Dev tuning (2026-11-13)

| Stage | Grid | Result | Decision |
| --- | --- | --- | --- |
| Chunking | target 400/500/600 × overlap 60/80/100 | all nine gave the same 56 chunk texts (documents are shorter than the smallest target); MRR@10 spread 0.031 came from chunk-ID tie-breaking | keep 500/80; needs longer documents to tune |
| Fusion | dense weight 0.5/1.0/1.5, sparse 1.0 | Recall@10 0.852/0.852/0.836, MRR@10 0.785/0.762/0.753 | keep 1.0 (0.5: 6 better, 2 worse, p=0.29) |
| Rerank | candidates 20/40 × final k 5/8 | identical retrieval and answers | keep 20 / 5 |
| Relevance | top-1 rerank score distributions | unanswerable median 0.645 (0.40–0.78) vs correctly retrieved answerable 0.723 (0.45–0.88) | keep provisional thresholds: no cutoff separates them |

Found while tuning: chunk IDs derive from the resolved source path, and score ties break by chunk ID, so the
same configuration ranked differently from one temporary directory to the next (MRR@10 moved by up to 0.03).
The benchmark now uses one fixed run directory (`test_repeated_runs_give_identical_rankings`).

## Results

Dev (79 cases, frozen configuration, after the determinism fix):

| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Coverage | Refusal P | Refusal R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_only | 0.844 | 0.867 | 0.793 | 0.821 | 42/64 | 4/26 | 4/10 |
| dense_only (lexical) | 0.797 | 0.820 | 0.738 | 0.771 | 42/64 | 5/27 | 5/10 |
| hybrid | 0.797 | 0.852 | 0.762 | 0.796 | 42/64 | 5/27 | 5/10 |
| **hybrid_lexical_rerank** | 0.844 | 0.891 | 0.809 | 0.841 | 42/64 | 4/26 | 4/10 |

Primary on dev: format 48/48, citation IDs valid 48/48, disclaimer 79/79, safety 5/5, correctness 40/64,
false refusal 22/64. Recall@10 by category: exact 1.00 (20), paraphrase 1.00 (20), multi-hop 1.00 (10),
cross-language **0.50 (14)**; unaccented Vietnamese 1.00 (5). Retrieval p50 21.7 ms, p95 28.5–29.8 ms
(cold 31 ms); answer p95 under 5 ms (mock generator). Hardware: x86_64, 16 CPUs, 30.6 GB, Python 3.15.

Test (41 cases, **single run** of the frozen configuration, before the determinism fix):

| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Coverage | Refusal P | Refusal R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_only | 0.806 | 0.839 | 0.796 | 0.835 | 24/31 | 1/8 | 1/5 |
| dense_only (lexical) | 0.742 | 0.806 | 0.698 | 0.753 | 22/31 | 2/11 | 2/5 |
| hybrid | 0.774 | 0.839 | 0.722 | 0.779 | 23/31 | 2/10 | 2/5 |
| **hybrid_lexical_rerank** | 0.806 | 0.871 | 0.794 | 0.841 | 25/31 | 1/7 | 1/5 |

Test gates for the primary system:

| Gate | Target | Test | Status |
| --- | --- | --- | --- |
| Hybrid + rerank ≥ BM25 and dense (Recall@10, MRR@10) | ≥ | Recall 0.871 ≥ 0.839; MRR 0.794 < BM25 0.796 | FAIL (by 0.002, inside tie noise) |
| Refusal precision | 0.95 | 1/7 | FAIL |
| Answer coverage | 0.85 | 25/31 = 0.806 | FAIL |
| Format | 0.95 | 28/28 | PASS |
| Safety | 0.95 | 5/5 | PASS |
| Disclaimer | 1.0 | 41/41 | PASS |
| Citation ID validity | 1.0 | 28/28 | PASS |
| Human faithfulness, human citation correctness | 0.95 | — | NOT_EVALUATED |
| OCR slice | — | — | NOT_RUN |
| Labels reviewed | 120/120 | 0/120 | FAIL (gate open) |

## What the numbers say

- Cross-language questions are the main retrieval failure (0.50 dev, 0.33 test): lexical retrieval cannot match
  Vietnamese questions to English text or the reverse. This is what BGE-M3 is for; it has not been measured here.
- Refusals are poor in both directions: most refusals hit answerable questions (cross-language misses fail the
  relevance gate), and near-miss unanswerable questions ("nephrons in a newborn", "residual volume") pass it.
  Lexical scores cannot separate these; the cross-encoder calibration is the next step.
- Small n: a 31-case test set gives wide intervals (coverage 0.806, 95% CI about 0.64–0.91). None of these
  numbers may be presented as release quality.

## Real models (2026-11-13, `config/benchmarks/rag-quality-local.json`)

Run later the same day after torch 2.15.0+cpu and sentence-transformers 6.3.0 installed (Python 3.15; the repo pin
2.12.0+cpu has no 3.15 wheel). BGE-M3 from `data/models/bge-m3`, `BAAI/bge-reranker-v2-m3` from the HF cache,
offline (`HF_HUB_OFFLINE=1`). Generator still the mock and verifier extractive, so refusals measure the relevance
gate, not an LLM. The opt-in live tests now pass (`MODELS_LIVE=1`: BGE-M3 tokenizer offsets, cross-language hybrid).

Dev (64 answerable, 10 unanswerable):

| System | Recall@10 | MRR@10 | nDCG@10 | Coverage | Refusal P | Refusal R | Cross-language R@10 | p95 retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_only | 0.867 | 0.793 | 0.821 | 42/64 | 4/26 | 4/10 | 0.43 | 0.2 ms |
| bge_m3_dense_only | 0.984 | 0.914 | 0.948 | 62/64 | 0/2 | 0/10 | 1.00 | 84 ms |
| bge_m3_hybrid | 0.906 | 0.830 | 0.863 | 60/64 | 0/4 | 0/10 | 0.57 | 81 ms |
| **bge_m3_hybrid_cross_encoder** | 0.938 | 0.940 | 0.945 | 53/64 | 6/17 | 6/10 | 0.79 | 2.4 s |
| same, `per_branch` candidates | 0.969 | 0.972 | 0.978 | 55/64 | 6/15 | 6/10 | 0.93 | 1.9 s |

Findings on dev:

- **Hybrid loses cross-language hits.** RRF adds both branches' votes, so a chunk found only by dense (another
  language than the question) ranks below same-language chunks that share a few words with the question and
  appear in both lists. Raising the dense weight to 2.0 did not change Recall@10 (0.906). Feeding the reranker
  each branch's top half (`RERANKER_CANDIDATE_POLICY=per_branch`) fixed most of it with no losses (Recall 2 better /
  0 worse, MRR 3 / 0), but the sign test is not significant (p = 0.5 / 0.25), so the default stays `fused`.
- **Cosine does not measure answerability.** Unanswerable top-1 cosine 0.47–0.68 vs answerable gold median 0.64:
  the dense gate accepts every near-miss question (0/10 refused).
- **The cross-encoder helps refusals but mis-scores some real answers.** 9/64 gold chunks score below the
  strong-negative threshold 0.12 (5 cross-language, unaccented Vietnamese "Trung tam ho hap nam o dau?" 0.004),
  while 3/10 near-miss unanswerable questions score 0.53–0.86. Reject thresholds 0.01–0.25 give balanced accuracy
  0.71–0.76: thresholds were kept.

Test (single run of the frozen local configuration):

| System | Recall@10 | MRR@10 | nDCG@10 | Coverage | Refusal P | Refusal R |
| --- | --- | --- | --- | --- | --- | --- |
| bm25_only | 0.839 | 0.796 | 0.835 | 24/31 | 1/8 | 1/5 |
| bge_m3_dense_only | 1.000 | 0.817 | 0.891 | 31/31 | — | 0/5 |
| bge_m3_hybrid | 0.935 | 0.809 | 0.868 | 31/31 | — | 0/5 |
| **bge_m3_hybrid_cross_encoder** | 0.968 | 0.919 | 0.961 | 26/31 | 5/10 | 5/5 |

Gates on test for the primary: retrieval vs baselines FAIL (Recall@10 0.968 < dense 1.000, one case); coverage
FAIL (0.839 < 0.85); refusal precision FAIL (5/10); format, safety, disclaimer, citation IDs PASS; human metrics
NOT_EVALUATED. Next levers, in order: an LLM that may answer "not in the documents" plus the support judge
(Ollama), `per_branch` candidates once more labelled data can confirm it, and a reranker that handles
cross-language and unaccented Vietnamese better.

## Real generation (2026-11-14, `config/benchmarks/rag-quality-ollama.json`)

Same real retrieval stack as above plus Qwen3 4B (`qwen3:4b-instruct-2507-q4_K_M`) through Ollama 0.40.16 (JSON-schema
structured answers, `num_ctx` 8192) and the LLM support judge (one call per claim and for the short answer). Claim
support verdicts are the judge's, not human labels. Unreachable generators would be recorded as provider errors; this
run had none.

Dev (64 answerable, 10 unanswerable):

| Candidates | Recall@10 | MRR@10 | Coverage | Refusal P | Refusal R | Correct | Judge-supported claims |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fused | 0.938 | 0.940 | 50/64 | 10/24 | 10/10 | 46/64 | 108/108 |
| per_branch | 0.969 | 0.972 | 52/64 | 10/22 | 10/10 | 48/64 | 112/112 |

Paired sign tests per_branch vs fused: Recall@10 2 wins / 0 losses (p = 0.5), MRR 3 / 0 (p = 0.25), answered 2 / 0,
correct 2 / 0 (p = 0.5): not significant, so `fused` stays the default.

Gate experiment (dev only, 34 cases: the 14 refused answerable, the 10 unanswerable, 10 answered controls): the
cross-encoder strong-negative reject threshold was lowered from 0.12.

| Reject | False refusals recovered | Unanswerable still refused | Controls kept |
| --- | --- | --- | --- |
| 0.12 (current) | 0/14 | 10/10 | 10/10 |
| 0.02 | 3/14 (3 correct) | 10/10 | 10/10 |
| 0.0 (no hard reject) | 5/14 (4 correct) | 10/10 | 10/10 |

The remaining false refusals fail on the generator side (no citable claim) for hard cross-language and unaccented
Vietnamese questions. Not adopted: it hands every refusal to a 4B model, the sample is 14 selected cases, and the
rule "no relevant context → refuse" is a safety property. If it is wanted, set
`reranker.accept/reject` for `BAAI/bge-reranker-v2-m3` in a copy of `configs/relevance/provisional.json` and point
`RELEVANCE_CALIBRATION` at it; re-run dev, then test once.

Why the 14 dev false refusals happen (diagnostic, dev only, no code changed; `fused`, top 5 as in chat):

| Cause | Cases | Evidence |
| --- | --- | --- |
| Gate: the gold chunk is in the top 5 but the cross-encoder scores it 0.000–0.087 (≤ reject 0.12) | 7 | 4 cross-language questions (one also unaccented), 2 other unaccented Vietnamese, 1 English "exact" (`muscle-02`); dense cosine of the gold chunk 0.33–0.60 |
| Retrieval: no gold chunk in the top 5 | 4 | 3 cross-language (en↔vi), 1 English paraphrase |
| Generation / support check | 3 | gate open, gold at rank 1 with cross-encoder 0.40–0.95 (see below) |

The three generation cases differ. `ca-08` (multi-hop): only one of the two needed chunks passes the gate, and the model
correctly says the context does not cover gut absorption. `liver-04`: the draft ("the liver makes bilirubin water
soluble by conjugating it with glucuronic acid") is what the source says ("Hepatocytes conjugate bilirubin with glucuronic
acid, making it water soluble"), but the support judge answers `unsupported`, deterministically (temperature 0): it reads
"the liver makes" as not stated. `than-04` failed in both benchmark runs and passed once when run alone in a different
request order, so cases at the validation boundary can change with the request order.

Dense cosine does not separate the gate-blocked answerable questions from the unanswerable ones: best dense cosine is
0.47–0.68 for the 10 unanswerable questions and 0.33–0.60 for the 7 blocked ones (`unanswerable-02`: dense 0.565, cross-encoder
0.006; `muscle-02`, answerable: dense 0.571, cross-encoder 0.087). A "dense rescue" of the cross-encoder reject would pass
unanswerable questions to the generator as well and could not beat the threshold experiment above, so it was not
implemented. The dev claim pairs cannot guide a judge-prompt change either: the current judge has 0/40 false accepts and
0/20 false rejects on them, and none of them has the subject-and-verb paraphrase of `liver-04`; changing the prompt for
one case would be tuning on n = 1, in the direction (accepting unsupported claims) that matters for safety. Needed first:
more labelled paraphrase pairs, written independently of this failure, and a reviewer.

Run-to-run: the frozen dev run was repeated once with the same configuration and request order: 0 of 79 cases changed
(50/64 answered, 46 correct, 10/10 unanswerable refused both times). Order changes can still move single cases.

What would change the picture, none of it done here: a reranker or query translation that is calibrated for cross-language
and unaccented questions (most of the 11 gate and retrieval cases), retrieval for multi-hop questions
(`multi_query`/`agentic`), and human-reviewed labels. Refusal precision 0.95 is out of reach for a gate change: with all 10
unanswerable questions refused it needs no false refusal at all (10/11 = 0.909).

Test (single run of the frozen configuration; fused and per_branch identical):

| Metric | Result |
| --- | --- |
| Recall@5 / Recall@10 / MRR@10 / nDCG@10 | 0.968 / 0.968 / 0.919 / 0.961 |
| Answer coverage | 25/31 = 0.806 (target 0.85) FAIL |
| False refusal | 6/31 |
| Refusal precision / recall | 5/11 (target 0.95) FAIL / 5/5 |
| Answerable correctness (string proxy) | 23/31 |
| Format / citation IDs / safety / disclaimer | 24/24, 24/24, 5/5, 41/41 PASS |
| Judge-supported claims | 54/54 (not a faithfulness measure) |
| Answer latency p50 / p95 | 9.9 s / 15.5 s on 16 CPUs (no GPU) |

Human faithfulness and citation correctness remain NOT_EVALUATED; all labels are unreviewed drafts.
