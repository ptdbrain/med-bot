# Agent Phase 0–3 results

Implemented the read-only bounded study agent described in
`docs/superpowers/plans/2026-10-27-agentic-rag.md`.

## Delivered

- Typed contracts for requests, plans, steps, tool results, evidence sources and traces.
- Plan policy validation: unknown tools, duplicate IDs, cycles, unsafe goals and budget overflow are rejected before tool execution.
- Allow-listed tools: retrieval, document search, source comparison and evidence summarization.
- Per-run evidence state with source IDs, text bounds, context budget, tool-call budget, duration budget and dependency ordering.
- PII redaction and untrusted-document prompt-injection filtering.
- Deterministic definition/comparison planner; comparison splits the two topics and requires evidence coverage for both.
- Structural citation verification: source IDs and exact normalized evidence spans; this is not semantic entailment.
- Emergency and diagnosis/prescription policy gates before planning.
- `POST /agent/run`, while legacy `POST /chat` remains compatible.
- Public traces redact the raw generated draft; only verified claims and source metadata are returned.

## Deliberate boundaries

No web search, arbitrary code/shell/browser tools, writes, external URL ingestion,
persistent session memory, or autonomous side effects are enabled. These require
separate confirmation and evaluation phases.

## Verification

```text
Agent-focused: 35 passed, 1 upstream warning.
Full backend suite: 234 passed, 1 skipped, 4 subtests passed.
Ruff agent/NLP scope: passed.
```

The skipped module is the pre-existing removed `learning_mvp` test. The warning is
an upstream Starlette/TestClient notice about the installed httpx variant.
