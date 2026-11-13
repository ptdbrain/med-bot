# Claim support, shared repair and faithfulness measurement (Task 13) — design

Date: 2026-11-13. Scope: Task 13 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`.
The user asked to finish the whole plan; there was no separate spec review.

## Decisions

1. `app/rag/support_verifier.py`: `ClaimSupport(claim_id, verdict, evidence_ids, reason_code, flags)`,
   `supported_answer(results, strict)`. A verifier gets one claim at a time with only the sources it cites
   (`cited_evidence`); it never retrieves. `unknown` never counts as supported.
   - `ExtractiveVerifier` (offline default, mock generator): `supported` only when the normalized claim is a
     quote of a cited source; otherwise `unknown` (`not_verbatim`, `not_in_cited_source`, `too_short`). It never
     says `unsupported`.
   - `LLMSupportVerifier` (default for Ollama): `OllamaLLM.judge_support` with a JSON schema, temperature 0, per
     claim, `SUPPORT_VERIFIER_TIMEOUT_SECONDS` (60) each, at most `SUPPORT_MAX_CLAIMS` (8). Timeout → `unknown`
     (`verifier_timeout`); unreachable → `VerifierUnavailable` (HTTP 503, stage `support_verification`);
     unparsable → `unknown` (`verifier_malformed`).
   - `suspicion_flags`: number, unit, negation and entity differences are reported as flags; they never change a
     verdict.
2. The short answer is verified as a claim (`short-answer`) against its own citations or, without any, those of
   the claims. Policy `ANSWER_SUPPORT_POLICY=strict` (default): every claim and the short answer supported;
   `lenient`: none unsupported. `SUPPORT_VERIFIER=auto|extractive|llm|none`.
3. One repair budget for format, citation and support errors. The repair is either dropping failing claims (when
   the short answer and at least one claim pass; no new generation, no new sources) or one more generation with the
   error codes and the same context. After that: the insufficient-context answer, except when every failing claim
   failed because the verifier timed out — then HTTP 503 (stage error, not "not in the documents").
4. `validation.support` = {verifier, policy, status, claims[], supported, total}; `validation.dropped_claims`.
5. Mock generator: quotes contiguous sentences from one block of each source (never stitched across headings or
   table rules), so offline answers pass the extractive check.
6. Measurement (`app/evaluation/faithfulness_eval.py`): `evaluate_verifier` (false accept, false reject, unknown
   with numerators/denominators, slices, confusion, disagreements, rubric, review status) and
   `answer_quality_metrics` (coverage, false refusal, correctness, faithfulness with unknown in the denominator,
   refusal precision/recall; provider errors never count as refusals). `answer_eval` adds `claim_support_rate`
   (omitted when nothing was verified).
7. Claim pairs: `evaluation/claims/dev.jsonl` (60) and `test.jsonl` (30), 30/30/30 supported/contradicted/
   insufficient, Vietnamese and English claims, cross-language pairs, perturbations number/unit/negation/subject/
   added fact. Author drafts: `reviewed_by: null`.

## Results (dev only; draft labels)

- Backend suite 624 passed, 4 skipped.
- Extractive verifier on 60 dev pairs: false accept 0/40, false reject 14/20 (every paraphrase and translation),
  unknown 54/60. It is safe and nearly useless for non-quoted claims; it fits the extractive mock only.
- Demo pipeline (lexical embeddings, mock generator, extractive verifier) on the 79 dev cases, hybrid mode:
  coverage 42/64, false refusal 22/64 (13 cross-language, 6 paraphrase, 1 unaccented cross-language, 2 others:
  lexical retrieval cannot match across languages), correctness 40/64, faithfulness 117/117 (trivial for an
  extractive generator), refusal precision 5/27, refusal recall 5/10.
- Not run: the LLM judge against a live Ollama model (no Ollama here); human review of the claim pairs. The
  human-audited support rate in the gate is therefore not available.
