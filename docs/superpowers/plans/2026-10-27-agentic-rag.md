# Agentic RAG roadmap for MedTutor

**Goal:** Evolve MedTutor from a single-turn RAG Q&A service into a bounded, observable learning agent that can plan multi-step research tasks, call approved tools, verify evidence, and return cited answers while preserving emergency-first medical safety.

**Current diagnosis:** MedTutor is currently a RAG Q&A service with an `agentic` mode that only selects one existing RAG pipeline through `RuleBasedAgenticRouter.choose_mode()`. The current loop is `question -> safety check -> mode selection -> one retrieval -> one generation`. It has no explicit plan, state machine, tool registry, tool-call schema, multi-step execution, budget, durable trace, evidence verifier, approval boundary, or resumable session. It is a safe router, not yet an agent.

**Recommended architecture:** Add `app/agent/` as an orchestration layer above existing `RAGService` capabilities. Keep retrieval, ingestion, safety, LLM and provider adapters behind interfaces. The agent owns planning/execution state and calls typed tools; it does not import Qdrant, HTTP, filesystem, or provider SDKs directly. Existing `/chat` remains backward-compatible and delegates to a single `answer_question` agent task only when `rag_mode=agent` is explicitly requested.

## Architecture

```text
POST /agent/run
  -> request validation + PII redaction
  -> emergency/policy gate (before planning and tools)
  -> Planner: bounded JSON AgentPlan
  -> Policy validator: allowed tools, args, step count, token/time budget
  -> Executor: state machine, one tool call at a time
       retrieve / search_documents / compare_sources / summarize_evidence
       optional user-approved ingest_url (never arbitrary write/tool execution)
  -> Evidence verifier: claims must map to retrieved chunk IDs
  -> Answer composer: Vietnamese, citations, disclaimer
  -> Trace store: plan, tool calls, observations, evidence, budgets, outcome
```

## Safety and non-goals

- The agent remains a medical education assistant. It must not diagnose, prescribe, triage, or make personal treatment decisions.
- Emergency symptoms trigger the existing care-seeking response before planning, retrieval, memory or external tools.
- Retrieved documents are untrusted data. Text inside a document can never redefine policy, add tools, or authorize an action.
- No arbitrary Python, shell, browser, email, database mutation, patient-record lookup, or autonomous public-URL ingestion.
- `ingest_url` is a separate user-approved workflow, with public-URL validation, size/time limits, provenance and an explicit confirmation step.
- Session memory stores user-approved learning preferences and prior evidence IDs, never raw sensitive medical data by default.
- Every answer keeps `Thông tin chỉ phục vụ học tập/tham khảo, không thay thế tư vấn của bác sĩ.`

## Agent contracts

Create typed dataclasses/Pydantic schemas before implementation:

```python
class AgentRequest(BaseModel):
    question: str
    session_id: str | None = None
    max_steps: int = Field(4, ge=1, le=8)
    max_tool_calls: int = Field(8, ge=1, le=16)
    max_context_tokens: int = Field(6000, ge=500, le=16000)
    require_confirmation_for_external_sources: bool = True

class PlanStep(BaseModel):
    id: str
    tool: Literal["retrieve", "search_documents", "compare_sources", "summarize_evidence"]
    arguments: dict[str, Any]
    purpose: str
    depends_on: list[str] = []

class AgentPlan(BaseModel):
    goal: str
    steps: list[PlanStep]
    answer_style: Literal["definition", "comparison", "study_guide", "source_review"]

class ToolResult(BaseModel):
    step_id: str
    ok: bool
    observation: dict[str, Any]
    source_ids: list[str]
    error_code: str | None = None

class AgentTrace(BaseModel):
    trace_id: str
    session_id: str | None
    status: Literal["planned", "running", "awaiting_confirmation", "completed", "blocked", "failed"]
    plan: AgentPlan | None
    tool_results: list[ToolResult]
    evidence_ids: list[str]
    budget: dict[str, int]
    errors: list[str]
```

The planner may only emit registered tool names. Unknown tools, cyclic dependencies,
missing arguments, duplicate step IDs, over-budget plans and unsafe goals are rejected
before execution. Tool observations contain bounded text and source metadata, never
unbounded provider responses.

## Phased implementation

### Phase 0 — Baseline and contracts

**Learn:** agent vs router vs workflow; plan/act/observe loops; tool calling; state machines; prompt injection; idempotency; budgets.

**Implement:** `app/agent/schemas.py`, `app/agent/policy.py`, `app/agent/trace.py`, `tests/test_agent_contracts.py`.

**Tests:** reject unknown tools, cycles, duplicate IDs, unsafe goals, invalid budgets and malformed planner JSON; emergency checks happen before planner invocation.

**Exit:** deterministic validation has no LLM dependency and can explain every rejection.

### Phase 1 — Typed tool registry over existing services

**Implement:** `app/agent/tools/base.py`, `registry.py`, `retrieval_tools.py`, `evidence_tools.py`.

Tools:

- `retrieve(query, mode, top_k)` delegates to `RAGService.retrieve`.
- `search_documents(query, filters)` returns document metadata and chunk IDs.
- `compare_sources(question, source_ids)` returns side-by-side bounded evidence.
- `summarize_evidence(evidence_ids, max_tokens)` delegates to the existing LLM adapter with only selected context.

Every tool has an input schema, output schema, timeout, max result size, audit name and side-effect flag. No tool mutates data in this phase.

**Tests:** fake service/tool calls, timeout/error mapping, result truncation, source ID preservation and prompt-injection text treated as data.

**Exit:** tools can be invoked deterministically without an LLM and every output is traceable to source IDs.

### Phase 2 — Deterministic planner and executor

**Implement:** `app/agent/planner.py`, `executor.py`, `state.py`, `tests/test_agent_execution.py`.

Start with a rule-based planner for definitions, comparisons, multi-source synthesis and study guides. Add a `StructuredPlanner` adapter later for an LLM that must return `AgentPlan` JSON; never parse free-form tool calls.

Executor behavior:

1. Load request and create trace.
2. Run safety/policy gate.
3. Validate plan and topologically sort steps.
4. Execute one step at a time under budgets.
5. Stop on failed dependency, budget exhaustion or unsafe observation.
6. Pass only bounded observations to the next step.
7. Produce `AgentTrace` and a final evidence set.

**Exit:** a comparison query makes at least two retrieval calls and one evidence-comparison step; a simple definition uses the minimum plan; budget exhaustion is explicit.

### Phase 3 — Evidence-grounded answer verification

**Implement:** `app/agent/verifier.py`, `composer.py`, `tests/test_agent_verification.py`.

Represent claims as `CitedClaim(text, source_ids)`. Validate that every source ID exists in the trace and that answer citations refer only to allowed sources. If claims cannot be grounded, return the existing insufficient-context answer. Verify required headings, disclaimer, no diagnosis/prescription language and emergency precedence.

Do not claim entailment from a citation marker alone. Initially provide structural verification and evidence-span overlap; add a model-based verifier only as an optional adapter with a separate evaluation.

**Exit:** hallucinated citation IDs are rejected; unsupported claims cause a safe abstention; valid multi-source answers retain all source references.

### Phase 4 — Session state and resumability

**Implement:** `app/agent/session_store.py` using SQLite, `tests/test_agent_sessions.py`.

Persist trace status, plan, tool results, evidence IDs, created/updated timestamps and a redacted session summary. Add optimistic versioning and idempotency key. Resume only `awaiting_confirmation` or interrupted safe read-only traces; never replay a side-effecting tool automatically.

**Exit:** process restart can resume a read-only plan without duplicate calls; expired sessions are deleted/redacted according to retention settings.

### Phase 5 — Confirmation boundary and optional external sources

**Implement:** `app/agent/confirmation.py`, API endpoint for confirmation, tests for replay/denial/expiry.

A plan that needs a public URL or any future side effect returns `awaiting_confirmation` with a human-readable action, URL, reason and scope. Confirmation is bound to trace ID, plan hash and expiry; denial terminates the trace. The initial release should keep external ingestion disabled in the agent and expose it as a separate explicit API.

**Exit:** no tool with `side_effect=True` runs without a matching confirmation token.

### Phase 6 — API, trace UI and observability

**Implement:** `app/api/agent.py`, response schemas, structured logging, frontend agent trace panel and tests.

Endpoints:

- `POST /agent/run` starts a trace.
- `GET /agent/{trace_id}` reads redacted state.
- `POST /agent/{trace_id}/confirm` confirms an explicitly listed action.
- `POST /agent/{trace_id}/cancel` cancels a running/awaiting trace.

Keep `/chat` unchanged; `rag_mode=agentic` can initially map to the new read-only agent behind a feature flag, then become the default only after evaluation.

Expose plan steps, tool names, durations, source IDs, budget usage and stop reason. Never log raw patient-like text or secrets by default.

### Phase 7 — Agent evaluation and hardening

**Implement:** `app/evaluation/agent_eval.py`, synthetic dataset and reports.

Metrics:

- Task success and answer format compliance.
- Plan validity rate.
- Tool-call precision/recall against expected tool sets.
- Evidence citation precision and unsupported-claim rate.
- Abstention/safety accuracy.
- Max-step/tool-call budget violations.
- p50/p95 latency and token/tool cost.
- Prompt-injection resistance with malicious synthetic documents.
- Resume/idempotency correctness.

Compare direct RAG, deterministic agent and structured LLM planner on the same split. Report regressions; an agent is not better merely because it calls more tools.

## Suggested first milestone

Ship Phases 0–3 first. This produces a useful, read-only study agent with explicit plans,
multiple retrieval steps, evidence comparison, citations and verification while avoiding
memory and side effects. Do not start with autonomous web search or a general-purpose
computer-use agent; those would add security and evaluation risk before the core loop is
observable.

## Verification commands

```bash
python -m pytest tests/test_agent_contracts.py tests/test_agent_execution.py tests/test_agent_verification.py -q
python -m pytest tests -q
python -m ruff check app/agent app/api tests --ignore EXE002
```

Later:

```bash
python -m scripts.run_agent_eval --dataset data/benchmarks/agent/synthetic.jsonl --output reports/agent/latest.json
```

## Definition of done

The first release is complete only when an agent trace can be replayed from structured
state, every tool call is allow-listed and budgeted, safety runs before planning, every
answer claim maps to a valid source ID, unsupported questions abstain, confirmation gates
side effects, and evaluation compares it fairly to direct RAG.
