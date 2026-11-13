# Cross-encoder scores and relevance gate (Task 10) — design

Date: 2026-11-13. Scope: Task 10 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md` (spec 6.3–6.4).
The user asked to continue the plan directly; there was no separate spec review.

## Problems found in the baseline

- sentence-transformers applies a sigmoid to one-label cross-encoders by default; the adapter applied a second
  sigmoid, squeezing every score into about [0.5, 0.73], above the 0.45 acceptance threshold.
- The cross-encoder overwrote the dense cosine (`semantic_score`).
- The gate accepted a chunk that shared one word with the question; document titles (file names) counted.
- Diversity selection ran before the relevance filter, so irrelevant chunks could take result slots.

## Decisions

1. `normalize_logit` (logistic, clamped) is applied once to raw logits; the adapter passes an identity
   activation (`activation_fn` in sentence-transformers 4, `activation_fct` in 3). Output must be one finite
   number per pair; anything else raises `RerankerUnavailable`. Signals: `reranker_logit`, `reranker_score`; the
   dense `semantic_score` is untouched.
2. Pair budget `RERANKER_MAX_TOKENS` (512) counted with the reranker's tokenizer (lexical approximation
   otherwise): the passage (title + section + chunk) is cut, the query kept; `reranker_truncated` marks it.
3. Failure → HTTP 503 from `/chat` and `/retrieve` unless `RERANKER_FALLBACK=lexical` (lexical scores, marked
   `reranker_fallback`).
4. `RelevancePolicy.evaluate(query, result) -> RelevanceDecision(chunk_id, accepted, reasons, scores)`: reranker
   accept / strong-negative reject → dense accept → entity anchor (codes, ions, acronyms) or coverage ≥ 0.5 of topic
   words in chunk text or section heading. Function words and question scaffolding are not topic words; titles
   and paths are not evidence. Missing-score policy `lexical` or `reject`.
5. Thresholds per model in `configs/relevance/provisional.json`; unknown models use the defaults and add the
   reason `uncalibrated_model`; every decision carries `calibration_status` (`provisional` until Task 15).
6. Rerank mode: `score()` all candidates → relevance → `select_diverse` (merge near-identical chunks by 3-token
   shingle Jaccard ≥ 0.8, keeping every other source in `duplicate_sources`; then MMR on nonnegative relevance).
   Snapshot chunks are copied, never mutated.
7. One policy per service, shared by every mode and the agent's retrieve tool; `/retrieve` returns each result's
   decision, the policy and, in rerank mode, rejected candidates.

## Results (dev split only; draft labels, not a release claim)

- Backend suite 552 passed, 4 skipped. `compare_rag --split dev` (lexical demo stack): Recall@5 is 1.000 in
  naive, hybrid, rerank and parent-child; abstention on the 3 unanswerable cases is 0.667 and rerank evidence
  precision 0.664. The earlier results recorded in `docs/RAG_FOUNDATIONS_RESULTS.md` (an older commit, before
  Tasks 6–10, so not an isolated Task 10 comparison) show 0.000 and 0.230; the evidence-precision gain comes from
  dropping irrelevant chunks before the diversity selection. None of the 22 answerable dev questions lost its relevant cited source in filtered chat (all four
  modes).
- Still accepted: "ECG có bao nhiêu điện cực trong thiết bị của hãng Sao Mộc?" — the acronym ECG anchors ECG notes
  although the question asks about a fictional manufacturer. A lexical gate cannot tell; it needs a
  cross-encoder, answer verification (Task 13) and calibrated thresholds (Task 15).
- Not run: the live comparison of the lexical reranker with BGE-reranker (latency, RAM) — torch could not be
  installed over this network. Fake-model tests cover the logit handling.
