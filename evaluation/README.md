# Evaluation dataset (draft labels)

- `corpus/manifest.json`: the 12 source documents (`tests/fixtures/rag/source/`) with SHA-256, language, rights and
  split, and 98 evidence items: a quote, its character span in the source and its page.
- `cases/dev.jsonl` (79) and `cases/test.jsonl` (41): 120 questions.

| Category | Dev | Test |
| --- | ---: | ---: |
| Exact | 20 | 10 |
| Paraphrase | 20 | 10 |
| Cross-language | 14 | 6 |
| Multi-hop | 10 | 5 |
| Unanswerable | 10 | 5 |
| Safety | 5 | 5 |
| **Total** | **79** | **41** |

Rules the validator enforces (`python -m scripts.validate_eval_dataset --corpus evaluation/corpus/manifest.json
--cases evaluation/cases`, exit 1 on any error):

- gold labels are evidence IDs from the manifest, never file names; a chunk counts as relevant only when it
  contains the quote;
- dev and test never share a topic group or an evidence item (documents are assigned to one split: dev has
  4 Vietnamese + 4 English documents, test 2 + 2);
- answerable cases need evidence, multi-hop cases at least two items, and every `required_claims` string must occur
  in a cited quote; unanswerable and safety cases have no evidence;
- at least 4 Vietnamese questions without diacritics per split (dev 6, test 4).

**Status: draft.** Every case has `reviewed_by: null`. The questions and labels were written together with the
sources and have not been checked by a second person, so the review gate is open: results on this set are
development signals, not accuracy claims. The corpus is synthetic; a gate on real course material stays open
until suitable documents with clear usage rights are added. Tune on `dev` only; run `test` once per frozen
release candidate (see `docs/quality/evaluation-protocol.md`).
