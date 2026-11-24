# LangGraph engine and Langfuse export — short design (2026-11-24)

**Why.** The owner asked for both, for learning and for reporting on the project. Goals: use each library where it fits,
keep every safety rule, keep the default install and tests offline. Non-goals: better answers, token streaming, sending
text to a third party, replacing the session store. The owner asked to have it built directly; the choices below are
the implementer's and were announced before building.

| Decision | Chosen | Rejected, and why |
| --- | --- | --- |
| Where LangGraph goes | the agent's plan execution, opt-in (`AGENT_ENGINE`) | RAG modes: linear pipelines with one retry; a graph adds a dependency and no structure |
| How rules are shared | `PlanRun` steps called by both engines | re-implementing budgets and evidence admission in nodes: two copies of security rules |
| Checkpoints | session store only | LangGraph checkpointer: a second store of question and evidence text |
| Parallel steps | no, plan order as before | fan-out changes budget and evidence order; worth it only with a measured need |
| LangSmith | forced off around the graph | leaving it to the environment: measured 33 KB uploaded for one run when the variable is set |
| Langfuse transport | official SDK with its own tracer provider, reusing the OTel exporter | raw OTLP only: no scores; the global provider: would export other spans |
| Content | never sent | opt-in capture: conflicts with the rule that traces hold no question or document text |
| Trace ID | the API's `trace_id` | a new random ID: an answer could not be looked up |
