# Agent lifecycle contract — implementation agreement

The user authorized all remaining phases of the agent roadmap. Keep the original scope: durable checkpoints/resume, optimistic concurrency/idempotency/retention, confirmation gating, management API and trace UI, structured logging and comparative agent evaluation. Existing RAG/NLP and medical safety stay intact. No commit/publish requested.

## Response (additive to Phase 0–3)

`AgentRunResponse`: answer, sources, safety_warning, verification_method, trace, pending_action (nullable).
`trace`: trace_id, session_id, version (integer), status (`planned`, `running`, `interrupted`, `awaiting_confirmation`, `completed`, `blocked`, `failed`, `cancelled`), plan, tool_results, evidence_ids, budget, errors, step_count, tool_call_count, completed_step_ids, current_step_id, created_at/updated_at/expires_at (Unix seconds).
`pending_action`: action_id, kind=`ingest_url`, url, reason, scope, plan_hash, expires_at, confirmation_token, enabled (boolean). Tokens must never be logged.
Tool results retain step_id/tool_name/ok/observation/source_ids/error_code/duration_ms. Public observations NEVER include an unverified LLM draft.

## API

- POST `/agent/run`: existing request + idempotency_key; read-only by default; synchronous full response. UI makes a UUID key per user action and reuses it only for retry.
- GET `/agent/{trace_id}`: saved public response; 404 if absent/expired.
- POST `/agent/{trace_id}/resume`: resume interrupted read-only steps using durable successful results; 409 while actively leased or terminal/not resumable.
- POST `/agent/{trace_id}/cancel`: cancel planned/running/awaiting/interrupted; terminal responses remain stable.
- POST `/agent/source-proposals`: request `{url, request: AgentRequest}` creates awaiting_confirmation without network/index changes. Only an explicitly supplied URL can create a proposal; document content cannot request writes.
- POST `/agent/{trace_id}/confirm`: `{token, plan_hash, approve: boolean}`; rejection cancels; approval validates and consumes the single-use token then calls an external ingestion adapter ONLY if enabled. Enabled by `AGENT_EXTERNAL_INGESTION_ENABLED=false` default. Separate workflow; the read-only tool registry still rejects side effects.
- GET `/agent/capabilities`: enabled workflows, local retention, read-only tool names, planner kind; no secrets.
- Optional request preferences are user-opted-in learning style/language, not raw medical history. Never store blocked question text.

## Failure/concurrency invariants

SQLite is authoritative. One trace ID survives create/executor/checkpoints/finalization. Version CAS + execution lease prevents concurrent replay. Successful completed steps are never called again on resume. An in-flight READ interrupted by a crash may be retried, charged to the existing tool budget. Side-effect attempts are marked durably BEFORE invocation; uncertain outcomes require new human review, never automatic replay. Cancelled state wins against late worker completion. Idempotency binds the request fingerprint and replays the same saved answer/sources, not a placeholder. Retention removes requests/results/confirmation state and learning preferences. Emergency check precedes planner, tool, memory reads and external fetch.

## Validation

Typed tool args, plan/dependency policy, context budgets and source proof stay enforced. External fetch is through a bounded provider adapter: public HTTP(S), DNS/address checks, redirect checks, size/type/time limits, provenance; default tests inject fetchers and never access network. External workflow is opt-in and cannot be enabled by request fields.

`max_context_tokens` currently conservatively accounts UTF-8 bytes for unique evidence; disclose this and do not claim exact provider token usage. Timeout discards late read-only results; it does not claim to kill an already running provider call, but the answer step makes no further model call once its caller stopped waiting (`ToolContext.is_abandoned`, 2026-11-24).

UI: dedicated `/agent` workspace using existing design tokens/components, task form, load trace, poll running state, plan/tool/evidence/budget panels, explicit confirmation/deny, resume/cancel. Keep `/chat` unchanged. Show failure/abstention/status honestly; do not present raw draft or chain-of-thought.

Evaluation: isolated temporary corpus, explicitly synthetic/unreviewed cases, same split for direct RAG/deterministic agent/structured planner fixture; optional live structured-provider arm when configured. Measure actual expected answer/source/safety/abstention, per-call tool multiset precision/recall, citation+span proof, budget violations, latency/cost counters and lifecycle/injection robustness. A fixture is not evidence of a real model's quality.
