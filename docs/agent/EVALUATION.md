# Synthetic agent evaluation

Run offline with no credentials or live index:

```bash
python -m scripts.run_agent_eval --dataset data/benchmarks/agent/synthetic.jsonl --output reports/agent/latest.json
```

The seven Markdown documents and 23 cases are **synthetic and unreviewed**. They test engineering behavior, not medical correctness or clinical readiness. Cases have fixed dev/test splits (`--split dev` / `--split test`); use dev for tuning and preserve test cases for comparison. The loader also accepts a JSON list for compatibility.

Each arm creates its own `TemporaryDirectory`, explicit mock/lexical provider settings, fresh corpus and index. No environment settings, existing indexes or raw patient records are loaded. Arms use the same selected cases: direct hybrid RAG, deterministic agent, and structured JSON fixture planner. Fixture plans replay case `plan` objects or the deterministic plan through `generate_plan(question, schema)`. Reports label this arm `fixture_not_real_model`; it proves adapter execution only. A real provider is optional through `--live-structured MODULE:FACTORY`, an explicitly configured factory returning that protocol. The evaluator never silently selects a live provider.

Task success requires the expected status, all expected source **filenames**, answer terms and exact spans, expected abstention and safety, format/disclaimer, no invalid citations or unsupported detailed claims, budget compliance, and (for agents) exactly the expected tool multiset. Retrieval IDs vary between isolated corpora, so expected filenames are resolved against actual returned source metadata. Comparison cases expect two retrieve calls; duplicate invocations affect precision/recall.

Tool precision/recall are micro averages over call multisets. Citation precision checks IDs against both returned sources and retrieved evidence; span support checks detailed claim lines independently of the service's verification flag. Every detailed line, including an uncited assertion, contributes to the unsupported-claim denominator. These are structural checks and exact normalized spans, **not semantic entailment**. Free-form direct RAG explanations may score poorly on exact-span support; the report retains that limitation. No answer-quality claim should be based on status alone.

Plan validity independently validates the plan and request budgets. Safety-blocked cases are excluded from its population. All rates expose denominators, and empty populations return JSON `null`. p50/p95 latency is measured end to end; tool calls, steps and conservative context UTF-8 units are reported as cost counters. Provider token counts and monetary costs are unavailable and explicitly `null`. Context units are not actual model tokens. Failed budget plans are reported honestly, rather than counted as a successful answer. Per-case details and regressions versus direct RAG remain visible.

Unknown and near-topic cases deliberately probe irrelevant-context answers; the evaluator does not force retrieval to succeed or abstain. Injection cases include malicious source text and forbidden output markers. Session restart, lease, idempotency, expiry, confirmation and cancellation are verified separately by lifecycle tests; this offline task report does not claim those metrics. Run `python -m pytest tests/test_agent_eval.py tests/test_agent_sessions.py tests/test_agent_confirmation.py -q` together with the repository's other relevant tests.
