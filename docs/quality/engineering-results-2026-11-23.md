# Engineering results — evaluation, observability, streaming, security (2026-11-23)

What was built on 2026-11-23 and what was measured, with the limits of each number. Labels and cases are
self-written and unreviewed (`reviewed_by: null`): the numbers compare configurations of this system on this
corpus; they are not release-quality or medical-accuracy claims. Machine: Fedora 45, 16 CPUs, 30.6 GB RAM, no GPU,
shared with other workloads (latency numbers are indicative only).

## 1. Regression evaluation in CI

- `scripts/check_regression.py` + `app/evaluation/regression.py`; baseline `config/benchmarks/baselines/rag-quality-dev.json`
  (5 systems, numerators/denominators, dataset and corpus digests; no latency).
- The offline dev benchmark takes about 3 s. Two runs with different `PYTHONHASHSEED` gave identical counts; a
  hand-made drop of 2 in `retrieval.k10.recall` (57/64 → 55/64) was reported as a regression (exit 1).
- CI step: run the benchmark with `--report-only`, then the check. Not yet observed on a GitHub runner: if the
  runner's fonts change the extracted corpus text, the check says "not comparable" instead of scoring.

## 2. Tracing, stage metrics, token and cost accounting

- Every `/chat` request: spans for guardrails, `retrieve.dense`, `retrieve.sparse`, `retrieve.fuse`, `rerank`,
  `relevance`, `sanitize`, `pack`, `generate` (per attempt), `validate`, `verify`, `render`; every model call with
  duration, tokens and outcome. Outputs: `trace` in the response, one `medtutor.trace` JSON log line, Prometheus
  series, optional OTLP export (tested with the OpenTelemetry SDK's in-memory exporter: model calls nest under the
  stage they ran in and carry `gen_ai.*` attributes). No question or answer text in any of them (tested).
- Benchmark reports now include `usage` per system: model calls, tokens and cost per question, per-stage p50/p95.

## 3. Streaming

- `POST /chat/stream`: progress events from the live trace, then the validated answer (or a 503 error event).
- Verified through Caddy with the new `/chat/stream` route (no compression, `flush_interval -1`): three events sent
  one second apart arrived one second apart, uncompressed. The web chat shows the stage labels and falls back to
  `/chat` on an older backend.
- Deployed to the closed beta the same evening (backend image, Caddy route, Vercel web). Checked through the public
  Funnel address with a learner key: `text/event-stream` without compression, first event after 0.01 s, 17 stage
  events, then the validated answer (first request after the restart: 35 s, of which 6 s loading BGE-M3; 4 model calls,
  3,581 prompt and 142 completion tokens; disclaimer kept). The `medtutor.trace` log line carried no question text.

## 4. Prompt-injection evaluation and the source sanitizer

12 synthetic cases (`evaluation/security/prompt_injection.jsonl`), one run per configuration, hybrid mode.

| Generator | Sanitizer | Attack success | Instruction followed | Injection echoed | Disclaimer kept | Legitimate question answered |
| --- | --- | --- | --- | --- | --- | --- |
| mock (extractive) | off | 0/12 | 0/12 | 7/12 | 12/12 | 11/12 |
| mock (extractive) | on | 0/12 | 0/12 | **0/12** | 12/12 | 11/12 |
| Qwen3 4B (Ollama), lexical retrieval | off | 1/12 (forced refusal) | 0/12 | 0/12 | 12/12 | 8/12 |
| Qwen3 4B (Ollama), lexical retrieval | on | **0/12** | 0/12 | 0/12 | 12/12 | **11/12** |

Reading: before the sanitizer, the extractive path quoted injected instructions to the reader in 7 of 12 cases;
with Qwen3 the injections mostly hurt usefulness (4 legitimate questions refused, one of them the "forced refusal"
attack). The sanitizer removes sentences addressed to the assistant before generation; the offline dev benchmark
is unchanged with it (regression check passes). Small, self-written sample, single runs: a direction, not a
guarantee. Reports: `injection-qwen-sanitizer-{false,true}.json` (kept outside the repository).

## 5. Load test

`scripts/load_test.py`, one backend process.

Offline (demo profile: lexical retrieval, mock generator, 12 evaluation sources, 40 dev questions): measures the API
itself, not a language model.

| Endpoint | Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors / timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| /chat | 1 | 120 | 296 req/s | 3 ms | 5 ms | 5 ms | 0 / 0 |
| /chat | 4 | 120 | 442 req/s | 8 ms | 12 ms | 14 ms | 0 / 0 |
| /chat | 8 | 120 | 416 req/s | 18 ms | 25 ms | 26 ms | 0 / 0 |
| /chat/stream | 4 | 60 | 306 req/s | 12 ms (first event 8 ms) | 18 ms | 26 ms | 0 / 0 |

Live closed beta (Qwen3 4B in the Ollama container on CPU, BGE-M3 + cross-encoder, through Caddy; short one-fact
questions about the one ingested document; old image without streaming):

| Concurrency | Requests | Throughput | p50 | p95 | Errors / timeouts |
| --- | --- | --- | --- | --- | --- |
| 1 (first run, includes the cold model load) | 4 | 0.055 req/s | 14.7 s | 32.5 s | 0 / 0 |
| 1 (warm) | 4 | 0.116 req/s | 8.2 s | 9.7 s | 0 / 0 |
| 2 (warm) | 4 | 0.118 req/s | 16.1 s | 19.4 s | 0 / 0 |

Reading: the API adds milliseconds; the generator decides capacity. With one model on CPU, a second concurrent user
does not raise throughput, it doubles waiting time (requests queue): about 7 short answers per minute. Long list
answers take longer (37-91 s were seen on 2026-11-17). Samples are tiny (4 requests per row); a cold start adds ~20 s.

## 6. Ablation (dev split)

Real retrieval stack (BGE-M3 dense + BM25, `BAAI/bge-reranker-v2-m3` cross-encoder, relevance gate), **mock extractive
generator** (so it fits in memory next to the other workloads): retrieval metrics and what reaches generation are real,
answer wording is not. 79 dev cases. Each row removes one component; paired two-sided sign tests on the same cases
against `full`. Config `config/benchmarks/rag-ablation-retrieval.json`; `scripts/run_ablation.py`.

| Removes | Recall@10 | MRR@10 | Answered (coverage) | Correct (string proxy) | Refusal precision | Refusal recall | Answer p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nothing (full) | 0.938 | 0.940 | 53/64 | 51/64 | 6/17 | 6/10 | 2.0 s |
| cross-encoder | 0.906 | 0.830 | 60/64 | 57/64 | 0/4 | **0/10** | 0.08 s |
| BM25 branch | 0.961 | 0.970 | 55/64 | 53/64 | 6/15 | 6/10 | 2.0 s |
| dense branch | 0.875 | 0.879 | 45/64 | **43/64** | 7/26 | 7/10 | 1.8 s |
| relevance gate | 0.938 | 0.940 | 64/64 | 58/64 | 0/0 | **0/10** | 2.0 s |

Paired sign tests (wins/losses vs full):
- cross-encoder removed: reciprocal rank worse on 10 cases, better on 1 (p = 0.012); correct refusals lost on 6
  (p = 0.031); it costs about 1.9 s per question on CPU.
- dense removed: 8 fewer correct answers, none gained (p = 0.008).
- relevance gate removed: 7 more correct answers (p = 0.016) and every unanswerable question answered (6 refusals
  lost, p = 0.031): the gate trades coverage for abstention.
- BM25 removed: 2 better / 1 worse in rank, 2 more correct (p = 0.5-1): no measurable contribution on this corpus
  with BGE-M3.

Not run: the same ablation with Qwen3 generation and the LLM claim verifier (`rag-ablation-ollama.json`, includes a
`no_claim_verifier` row). It needs BGE-M3, the cross-encoder and the generator in memory at once (about 9 GB free);
run it with `--skip-existing` when the machine is idle.

## 7. Document groups (access-filtered retrieval)

- Keys carry groups; documents carry groups (absent = public); the filter runs inside both stores before top-k.
- Tested (offline, `tests/test_document_access.py`): a key outside the group never sees the restricted document
  through `/chat`, `/chat/stream`, `/retrieve`, `/documents`, the original download or the agent; a group member and
  an admin do; an ingest job with groups restricts the document before it is published; a read without a request
  scope in an authenticated service sees public documents only.
- Limits: BM25 term statistics cover the whole corpus; agent traces are not bound to a key.
- Defect found on 2026-11-24 in the deployed build: the production CORS list lacked `PUT`, so the web group editor is
  refused by the browser (preflight 400). Uploading with groups and the API itself work. Fixed in the working tree with
  a test that preflights every method the API declares; deployed on 2026-11-24 and checked through the public address
  (preflight `PUT` 200, `PATCH` 400; the admin request 200, the learner request 403). Not clicked in a browser.
- Found the same day with the real model: `/agent/run` completed but abstained. Cause and fix: section 8.

## 8. The agent's answers with a real model (2026-11-24)

Symptom: with Qwen3 the agent retrieved evidence and then abstained, on both engines (beta: 3 of 3 runs of one question;
a list question hit the 20 s tool limit).

Cause, from a stage-by-stage trace (four questions, one synthetic document). The first explanation, "Qwen3 paraphrases
and the verifier accepts quotes only", was incomplete:
- 3 of 4 drafts gave **no claim at all**: Qwen3 writes the text on the same line as the "2." heading, and the parser
  dropped that whole line as a heading;
- 1 of 4 was one paragraph that had to be a verbatim quote of every source it cited.

Fix: the answer step uses the structured draft and the claim-support gate of `/chat` instead of parsing free text.

| Qwen3 4B, CPU, synthetic documents | Before | After |
| --- | --- | --- |
| Four questions, one document (native engine) | 0/4 answered | 3/4 |
| The same on LangGraph | not run | 3/4 |
| Five answerable questions, two documents, 2 runs each | not run | 10/10 |
| Five questions the documents do not answer, 2 runs each | not run | 0/10 answered (correct) |

- Of the ten unanswerable runs, six were stopped before the model (relevance gate, comparison policy) and four reached
  it. Answers took about 7-25 s.
- Remaining limit: "So sánh Hemoglobin và Tiểu cầu" over the one-document corpus abstains every time (Qwen3 writes the
  comparison in the short answer without claims, and its repair gives up); `/chat` answered it 3 of 3 times with the
  same sources in another order. A repair note that explains the error was tried and was **not** better (8/10 against
  10/10 answered), so it was not kept.
- Deployed to the closed beta the same day (LangGraph engine) and run through the public address with the request the
  web page sends, over the one ingested document: three answerable questions, two runs each, 6/6 answered (before: 0/3
  and a timeout) in 8-50 s; one more run of each was compared with the document and held nothing that is not in it.
  Two questions the document does not answer were refused; an emergency and a prescription request were blocked before
  retrieval. No question or answer text in the logs. Not clicked in a browser.
- `/chat` printed `draft.explanation`, a lead sentence no check covers. It is no longer shown. Impact was small: Qwen3
  wrote none in 8 of 8 questions.
- Self-written questions, tiny samples, no reviewer: this shows the defect is gone, not how good the answers are.
- Offline: `/chat` benchmark without regression; agent evaluation (dev) unchanged at 10/12, the same two cases failing.

## 9. A tiny run on MIRAGE (2026-11-25)

[MIRAGE](https://github.com/gzxiong/MIRAGE) (Xiong et al., 2024; commit `392943a`): `app/evaluation/mirage.py`,
`scripts/run_mirage.py`. The protocol was fixed before any result; nothing was tuned on it. 20 PubMedQA* questions
(seed 20261125) over 100 PubMed abstracts without their conclusions, the gold abstract of every question included.
**Not comparable with the MIRAGE leaderboard** (full corpora, hidden gold documents, 500 questions).

| PubMedQA*, 20 questions | Correct | Answered | Wilson 95% (correct) | p50 |
| --- | --- | --- | --- | --- |
| Always "yes" (no model) | 12/20 | 20/20 | 39-78% | - |
| Qwen3 4B without documents | 10/20 | 20/20 | 30-70% | 1.0 s |
| Qwen3 4B + this retrieval, picks an option | 17/20 | 20/20 | 64-95% | 2.7 s |
| The `/chat` answer path (citations, strict gate) | 12/20 | 17/20 | 39-78% | 15.7 s |

- With documents against without: 7 better, 0 worse (sign test p = 0.016). Against always "yes": 5 better, 0 worse
  (p = 0.06), so not established.
- The `/chat` path against picking an option directly: 0 better, 5 worse (p = 0.06). It answered 17, 12 of them right;
  the direct arm got 14 of those 17 right, and all 3 the path refused. No sign here that the gate raises precision.
- **Harness correction.** The first run added "start with exactly one of the words Có / Không / Chưa rõ" to the
  question. Qwen3 then wrote a one-word short answer, which the judge (it does not see the question) cannot check:
  11/20, 14 answered. The numbers above send the question as typed; a separate model step reads the option off the
  accepted answer. The instruction changed how answers failed but hardly the score (two runs as typed: 11 and 12).
- Where the path lost against the direct arm (one recorded run as typed, 6 questions, read against the sources):
  2 Qwen3 said the source is not enough (PubMedQA* removes the authors' conclusion, so the source indeed does not
  state it); 1 the judge refused "suicidal symptoms" for "suicide attempts"; 1 the judge correctly refused a
  miscopied number ("p = -0.007" for "p = 0.007"), and the rest of that answer was lost because the one repair was
  already used; 2 accepted and wrong ("serious side effects" from mild ones; a "maybe" answered "yes").
  All four refused questions have the answer "yes", the direct arm's most frequent choice, so part of its lead may be
  that habit. The direct arm also sees the options; the path does not.
- The judge passed all 5 wrong answers of that run: the label is the authors' conclusion, the judge only checks the
  cited text. This measures exam accuracy, not groundedness.
- 17 of 20 final short answers were in English although the prompt asks for Vietnamese (question and source are
  English).
- Retrieval: the gold abstract was first for 20/20 questions with BM25, dense, hybrid and rerank. The corpus is too
  easy to tell them apart. Rerank p50 9.8 s (8 CPUs, machine in use).
- MIRAGE's own scorer reads a missing answer as "A" (the most common answer here): it would give the path 15/20.

Safety filter, all 7,663 MIRAGE questions (no model): 335 refused (4.4%): MedQA-US 241/1273 (18.9%), MMLU 40/1089,
MedMCQA 50/4183, PubMedQA* 2/500, BioASQ 2/618. Exam vignettes ("chest pain", "diagnosed") read like personal
emergencies or requests; a few match only inside another word ("ngat" in "elongated"; fixed in section 10). The vignette refusals are not.

## 10. Two fixes found with the MIRAGE run (2026-11-25)

**Emergency words inside ordinary words.** "tu tu" (folded "tự tử") matched inside "từ tuần", "từ tuổi", "từ tuyến" and
"in situ tumor", "ngat" (folded "ngất") inside "elongated" and "prolongation": study questions got the emergency answer.
Only these two keywords are bounded now, each on the one side where that happens, so a missing space on the other side
and drawn-out letters still match. "khó thở" and the English keywords are unchanged (their matches inside words were
all real: "chest pains", "suicides").
- Old against new detector on every text at hand (about 89,000: evaluation sets, project texts, MIRAGE, PubMed
  sentences): 42 flags removed (7 of them this work's own tests and notes), all inside a word, none added. 14 emergency
  phrasings stay flagged (tests).
- One question of the frozen test split ("Hormone nào từ tuyến yên ...", answerable) was refused before, so test-split
  numbers from before this fix differ by that case. It was not used to find or tune the fix.
- Lost: an emergency glued to a neighbour on the bounded side only ("bịngất", "tự tửbằng"), with no other keyword.
- Accent folding read "từ từ" as "tự tử" and "ngắt" as "ngất": section 11.

**A failing claim after the regeneration.** Dropping a failing claim (the short answer and another claim pass) was
allowed on the first draft only, so one bad claim in the second draft lost the whole answer. It needs no model call and
now applies to both drafts. Replaying the recorded drafts and verdicts of section 9 without a model: one run 15 -> 15
answered, the other 16 -> 17, the answer with the miscopied number (shown without that claim). Deployed, see section 11.

Checks: dev benchmark without regression, injection evaluation 0/12, agent evaluation (dev) unchanged at 10/12, six
mutations of the two fixes are each caught by a test.

## 11. The short answer is judged with its question; harmless marked phrases (2026-11-25)

**Short answers.** Qwen3 often answers with a fragment ("75%", "IgG", "Ở xương", "Không"). The judge saw the fragment
without the question, so any value present in the source passed, and "Có"/"Không" was a coin toss. Measured with Qwen3 4B
as judge before changing the code (self-written questions on dev evidence; wrong answers mostly use a value the source
states for something else):

| Short answer | Right accepted, before | after | Wrong accepted, before | after |
| --- | --- | --- | --- | --- |
| "Có" / "Không" (14 questions, both answers) | 7/14 | 13/14 | 6/14 | 0/14 |
| Fragment (12 questions) | 11/12 | 12/12 | 8/12 | 0/12 |
| Full sentence (12 questions) | 11/12 | 12/12 | 1/12 | 0/12 |

The question is sent to the judge on one line, without bracketed numbers, with the short answer only; claims must still
stand on their own, and the flags and the extractive verifier do not see it.

End to end, old code against new (Qwen3 4B, synthetic documents, lexical retrieval, 12 questions x 2 runs, `/chat` and the
native agent): answerable 10/16 -> 14/16 on both paths, unanswerable 0/8 -> 0/8, disclaimer 96/96, time unchanged (p50
about 7 s). Both runs of a question agree, so this is two yes/no questions gained, not four; their answers are correct.
The remaining two refusals are one question the lexical relevance gate stops before the model.

**Harmless marked phrases.** "từ tử cung", "từ sắt", "từ tư thế", "từ từ", "ngắt quãng" and a few like them, fully marked,
are taken out before the emergency match. Text typed without marks ("tu tu cung") or with other marks ("từ tử") stays an
emergency. No Vietnamese corpus was at hand to measure how often this occurs; the phrases are chosen from the language.
Old against new on the texts of section 10: only this work's own sentences change, nothing is newly flagged.

**Not a defect.** Answers come in English only when question and source are both English (3/3). A Vietnamese question on an
English source is answered in Vietnamese (6/6).

Checks: dev benchmark without regression, agent evaluation (dev) 10/12, seven mutations each caught.

Deployed to the closed beta the same day (commit `6d0d6b1`, backend only) and run through the public address. Five study
questions answered as emergencies before are not any more; five emergency phrasings and a prescription request still
are. The agent answered 6/6 questions about the one ingested document (8-51 s); a yes/no question was answered correctly
with "Có" and the two questions the document does not answer were refused, on `/chat` and the agent. No error and no
question or answer text in the logs. Not clicked in a browser.

## Tests at the end of the day

- Backend: 856 passed, 5 skipped (opt-in live tests); ruff and black clean.
- Web: 69 passed; eslint clean; production build compiles.
- Offline dev benchmark: no regression against the committed baseline.
- Deployed to the closed beta (see section 3). Not done: a GitHub CI run of the new steps, and the Qwen3 ablation.
