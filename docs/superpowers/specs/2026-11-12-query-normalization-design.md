# Vietnamese–English query normalization and bounded hybrid candidates (Task 9) — design

Date: 2026-11-12. Scope: Task 9 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md` (spec 6.1–6.2).
The user asked to continue the plan directly; there was no separate spec review.

## Decisions

1. **Two query forms** (`app/retrieval/query_normalizer.py`, `normalize_query`): `dense_text` is the question in
   NFC with whitespace collapsed and nothing else changed; `sparse_text` is the BM25 term list. `language`
   (`vi`, `en`, `mixed`, `unknown`) and `entities` (codes, ions, numbers as written) are reported only; no language
   blocks retrieval. No spelling correction, translation or expansion.
2. **Sparse terms** (`sparse_tokens`, documents and queries alike): folded words (no diacritics, `đ` → `d`, lower
   case) plus compound tokens: decimals with `.` or `,` → `3.5`; units `mmol/l`; letter-digit hyphenated codes
   joined (`IL-6` → `il6`, `COVID-19` → `covid19`); ions (`na+`, `ca2+`, `cl-`). The word pieces stay, so `IL 6`
   and `IL6` still match. The lexical memory store and the relevance gate keep their tokenizer (Task 10 owns
   relevance).
3. **BM25** keeps term frequencies, lengths, postings and the total length as chunks are added; a search scores
   only documents in the postings of a query term, with the same Okapi formula as before (`idf = ln(1 + (N − df +
   0.5)/(df + 0.5))`, k1 1.5, b 0.75). `ActiveBM25Store` builds one store per published epoch, so statistics
   change after publish/delete and never after staging.
4. **Candidate budget**: `HybridRAG.retrieve_candidates(question, dense_k=40, sparse_k=40)` searches each branch
   once; `retrieve(top_k)` cuts the fused list (a branch asks for `top_k` when that is larger). Rerank takes the
   first `RERANKER_CANDIDATE_K` fused candidates; multi-query runs one candidate search per variant (variants exist
   only in that mode). `HYBRID_DENSE_K` / `HYBRID_SPARSE_K` replace `HYBRID_CANDIDATE_MULTIPLIER`.
5. **Fusion**: weights must be finite and non-negative; Settings and `HybridRAG` require one positive weight; a
   zero-weight branch is not searched. Ties break by score, best rank, source priority, chunk ID.
6. **Diagnostics**: `GET /retrieve` returns `query_info` (both forms, language, entities, candidate counts).

## Verification

Unit tests for NFC/NFD, folding, compound tokens, hyphenated words, entities, language labels; BM25 scores equal
a reference implementation of the formula on a small corpus and only matching documents are scored; spies show
one call per branch with 40 candidates for hybrid and rerank; weight validation; deterministic ties; staged
revisions leave BM25 unchanged until published; simple questions never call the query transformer.

## Results (2026-11-12, Fedora 45, Python 3.15)

- Offline: 21 normalization tests and 15 new hybrid/BM25/RRF test cases (one opt-in live); full backend suite 522 passed, 4 skipped
  (opt-in live tests).
- On a copy of the local 4,137-chunk index (memory store, lexical embeddings): BM25 is built once per epoch in
  730 ms; a search takes 0.6 ms (median) and scores only the documents holding a query term (287 for
  "glycolysis ATP"); a hybrid query takes about 22 ms and a rerank query about 46 ms. Before, every query rebuilt
  BM25 and scanned every chunk.
- Found in review: the naive mode and the guardrail input still received decomposed Unicode; questions are now
  NFC-normalized at the service entry.
- Cross-language retrieval with the real multilingual model is covered by an opt-in test
  (`MODELS_LIVE=1`, BGE-M3 from `EMBEDDING_MODEL`); see the ledger for whether it was run.
