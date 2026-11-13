# Context budget, parent-child and multi-query (Task 11) — design

Date: 2026-11-13. Scope: Task 11 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`.
The user asked to continue the plan directly; there was no separate spec review.

## Problems found in the baseline

- No request-level token budget: every selected chunk went to the generator, and Ollama received no `num_ctx`,
  so its smaller default window cut long prompts silently (from the start, where the system prompt is).
- Parent sections were expanded before the relevance filter and bounded by one total for all parents, counted
  with the embedding tokenizer.
- Multi-query added generic prefixes ("giải thích y khoa …") instead of splitting a comparison; corrective
  rewrites appended " y khoa".

## Decisions

1. `GenerationContext` (`app/rag/context_builder.py`): budget = `LLM_CONTEXT_WINDOW` (8192) − `LLM_OUTPUT_RESERVE`
   (1024) − `LLM_CONTEXT_SAFETY_MARGIN` (128) − `llm.prompt_overhead(question)`. `ContextBuilder.pack` counts each
   source as `source_header` + text (the exact text the Ollama prompt uses), trims an item that does not fit to a
   window around its matched child when at least 48 tokens remain, otherwise omits it. Numbers 1..n are assigned
   after packing. `PackedContext` carries items, token count, budget, counter name, `exact`, `upper_bound`,
   omitted IDs and a source map (revision, page, page label, quote, truncation, `score_scope`).
2. Generator counter (`LLM_TOKEN_COUNTER`): `auto` = UTF-8 bytes for real generators (guaranteed upper bound for
   byte-level BPE; loose for Vietnamese) and lexical for the mock; `hf:<model>` exact; `tiktoken[:enc]`, `lexical`.
3. Ollama receives `num_ctx = LLM_CONTEXT_WINDOW`; the doctor reads the model's context length with `/api/show`
   and reports an error when the window exceeds it.
4. Parent-child: relevance on children, then expansion, then `window_around` per parent
   (`PARENT_CONTEXT_MAX_TOKENS` around the matched child, words never split); `matched_child_id` is recorded.
5. Multi-query: `QueryExpander` returns the original plus at most 3 verbatim spans (comparison sides matched on the
   folded text, or separate questions). A result counts as relevant for the original question or for the variant
   that found it; each sub-question's best accepted result goes first.
6. Corrective: the rewrite drops scaffolding words but keeps entities, numbers and negation; no retry when nothing
   changes; `max_retrievals = 2`.
7. Chat output: sources gain `source_id`, `revision_id`, `quote`; `context` describes the packed input.

## Results (dev split only; draft labels)

- Backend suite 573 passed, 4 skipped.
- `compare_rag --split dev`, all 7 modes: Recall@5 1.000, abstention 0.667 (unchanged from Task 10), evidence
  precision for parent-child 0.664 (relevance now runs on children inside `retrieve`), corrective 0.680. None of
  the 22 answerable questions lost its relevant cited source in any mode.
- The dev comparison question (RBC vs WBC) cites both sides in multi-query mode (it also adds two weaker sources).
- With the mock LLM the lexical budget is about 7,000 tokens and does not constrain the sample corpus. With Ollama
  and the byte bound, roughly 2–3 Vietnamese chunks of 500 tokens fit in 8192; use an exact `hf:` counter or a
  larger window to fit more.
- Not run: a live Ollama generation with the new `num_ctx` (no Ollama in this environment).
