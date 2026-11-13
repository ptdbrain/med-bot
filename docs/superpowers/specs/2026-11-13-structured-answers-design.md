# Structured answers and citation IDs (Task 12) — design

Date: 2026-11-13. Scope: Task 12 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md` (spec 7).
The user asked to continue the plan directly; there was no separate spec review.

## Decisions

1. Draft contract (`app/schemas/answer.py`): `AnswerDraft(short_answer, explanation, claims: [CitedClaim(text,
   citation_ids)])`, `GenerationResult(draft | None, finish_reason, usage, raw_text)`.
2. Providers: `LLMProvider.generate_structured` (default adapter parses the legacy text `generate()`); the mock
   drafts one cited claim per source; Ollama sends a JSON schema in `format`, parses with `json.loads` plus a shape
   check, maps `done_reason`, and treats thinking-only output as empty.
3. `validate_generation`: `truncated`, `empty_content`, `reasoning_only`, `malformed_output`,
   `invalid_citation:<ids>`, `no_citation`, `personal_treatment_advice`. `validate_citations(text, allowed)` returns
   the invalid IDs.
4. `AnswerService.answer(question, packed)`: generate → validate → at most one repair with the errors and the same
   context → `render_answer` (sections, sources from the packed source map, `MEDICAL_DISCLAIMER`) or the controlled
   insufficient-context response (no sources, `validation.status=failed`, trace ID logged without content).
   `generate_grounded` routes every mode through it.
5. Anti-forgery: document `[n]` labels become `(n)` in prompts and mock drafts; citations come only from the model
   output and must be packed IDs. The structured system prompt states that sources are data.
6. API (additive): `validation`; `sources` = cited sources under their packed IDs; `retrieved_chunks` = the packed
   context. The web answer view maps `[n]` to sources by `source_id`.

## Results

- A generator outage (`LLMUnavailable`) is not a validation failure: `/chat` returns 503 (found in self-review).
- Backend suite 592 passed, 4 skipped; web 40 tests, lint and build pass.
- Sample corpus (`app/evaluation/eval_dataset.json`, draft smoke set): citation rate, format compliance, disclaimer
  rate, insufficient-context accuracy and safety accuracy all 1.000; 3 answers `valid`, 3 stopped earlier
  (guardrail or no context).
- Not run: Ollama structured output against a live model (no Ollama here); the schema and parsing are covered by
  fake-session tests.
