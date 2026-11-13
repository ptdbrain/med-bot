# Versioned ingest, publication, rollback and index compatibility (Task 7) — design

Date: 2026-11-12. Scope: Task 7 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`, on top of the
token chunker (Task 6). The user asked to continue the plan directly; there was no separate written-spec review.

## Goals

- A failed or interrupted ingest never changes what queries see: the previous revision stays active and complete.
- Revisions are immutable; publishing switches one pointer per document in one SQLite transaction; the previous
  revision is kept for rollback and removed later by garbage collection.
- A query reads one consistent snapshot (one epoch): dense, BM25 and parent expansion never mix revisions.
- An index built with one embedding model cannot be queried with another (same dimension included).
- Existing `metadata.db` files are migrated with a backup; vector points of existing chunks are reused.

## Decisions

1. **Identity.** `document_key` is the existing `source_key` (stable per file path or URL). The API `doc_id` stays
   revision-specific (existing contract, tested) and is the `revision_id`:
   `{source_type}-{short_hash(source_key, content_revision, index_fingerprint, raw_sha256)}` where `index_fingerprint`
   covers the chunker (unit, sizes, tokenizer name and revision, chunker version) and contextual indexing, and the
   raw bytes count because the raw file belongs to the revision (a corrected image with the same OCR text is new). The pipeline derives
   it; loader or caller IDs are replaced. Chunk and parent IDs already derive from `doc_id`, so two revisions never
   share a vector point. Identical content with identical settings is the same revision: re-ingest is a no-op
   (`status="unchanged"`) that only re-adds vectors missing from the store.
2. **Schema v2** (`metadata.db`): `revisions` (state `staged|ready|published|superseded|deleted|failed`,
   activation/deactivation epochs, raw path, chunk count, vector digest, index fingerprint), `revision_chunks`,
   `revision_parents`, `active_documents` (one revision per `document_key`), `index_state` (schema version, corpus
   epoch), `index_generations`, `ingest_journal`; `url_sources`, `vector_cleanup` and `raw_activations` stay.
   `documents`, `chunks` and `parent_sections` become read-only views of the active revisions.
3. **Migration** v1 → v2 runs only on request (`scripts.migrate_index migrate`); the service refuses a v1 database
   with `IndexMigrationRequired`. The migration first writes a SQLite backup copy
   (`metadata.db.v1-backup-<UTC time>`), then runs in one transaction. Each legacy document becomes a published revision with
   `revision_id = doc_id` (so its chunk IDs and vector points stay valid) and `document_key` = its `source_key`, or
   one computed from its source path. Two legacy documents with the same key are not merged: the newest keeps the
   key, the others get `<key>#legacy-<doc_id>` and are reported. Migrating a v2 database does nothing.
   `scripts.migrate_index migrate --dry-run` prints the mapping, conflicts and counts without writing.
4. **Publication** (`app/retrieval/publication.py`, `IndexPublisher`): `stage` writes the revision raw file
   (`data/raw/.revisions/<revision_id>/<name>`) and, in one transaction, the revision rows (`staged`); `index`
   upserts vectors in batches; `verify` checks that every chunk ID is in the vector store (when the store can list
   IDs) and stores a digest of chunk IDs and indexed text (`ready`); `publish(document_key, revision_id,
   expected_previous)` is a compare-and-swap in a `BEGIN IMMEDIATE` transaction that moves the pointer, marks the
   previous revision `superseded`, increments the epoch, records the raw activation and moves `url_sources`. A lost
   CAS raises `PublishConflict`; the loser's revision is purged later and the winner's data is never touched. Any
   failure before the pointer moves marks the revision `failed`; the previous revision is untouched.
5. **Readers.** `metadata_store.reader()` pins the current epoch (context variable) and returns a snapshot (active
   chunks by ID, loaded once per epoch and cached). `ActiveVectorStore` keeps only candidates in the snapshot and
   asks for more until top-k is filled or the store is exhausted; `ActiveBM25Store` rebuilds only when the epoch
   changes; parent expansion reads parents of the child's own revision. `RAGService.chat`/`retrieve` pin once per
   request. Readers no longer take the writer lock.
6. **Retention, rollback and GC.** `INDEX_REVISION_RETENTION` (default 1) superseded revisions are kept per
   document. `rollback` re-publishes the newest retained revision (or a named one) with the same CAS and restores
   its raw file. GC purges superseded revisions beyond retention, deleted documents and never-published revisions,
   but never a revision that a running in-process reader pinned while it was active. GC runs after publish,
   rollback and delete, and at startup. There is no wall-clock grace period: GC only runs on writes and at startup,
   so a time-based grace would keep deleted documents' raw files and vectors indefinitely.
7. **Delete** is a tombstone: the pointer is removed and the epoch increases in one transaction; GC then deletes
   vectors, rows and raw files.
8. **Manifest and generations** (`app/retrieval/index_manifest.py`). `IndexManifest(schema_version,
   embedding_fingerprint, chunker_fingerprint, extraction_fingerprint, vector_dimension)`; `require_compatible`
   raises for a different schema, embedding model or dimension; chunker/extraction differences are advisory notes
   (each revision records its own fingerprint). The active generation's manifest is checked when the service starts:
   an incompatible configuration refuses to start and names `scripts.migrate_index rebuild`. Generation 1 uses the
   configured collection/paths; generation `k > 1` adds `__g<k>` (Qdrant) or `.g<k>` (files). A database without a
   generation gets one from the current settings (`assumed=true` when it already holds revisions).
9. **CLI** `python -m scripts.migrate_index`: `status`, `migrate [--dry-run]`, `rebuild [--resume] [--batch-size]`
   (a new generation for the current settings; resume skips points only when that generation's manifest matches),
   `activate <generation>` (refuses unless every active chunk has a vector; needs a service restart), `rollback
   <doc_id> [--to <revision>]`, `gc`. `--json` everywhere.
10. **Recovery.** `IndexPublisher.recover()` at startup purges abandoned `staged/ready/failed` revisions, retries
    vector deletions and raw activations, removes orphan revision raw directories and returns a `RecoveryReport`.
11. **Checks.** `scripts.check_index` compares active chunk IDs with vector IDs (missing = failure, orphan = failure,
    vectors of retained revisions reported separately); `scripts.doctor` reports the schema and manifest
    compatibility read-only; `scripts.reindex_vectors` repairs the active generation and refuses an incompatible
    manifest.
12. **API (additive).** `IngestResult` adds `revision_id`, `document_key`, `status`, `previous_revision_id`, `epoch`;
    document rows add `document_key`, `revision_id`, `published_at`. No rollback route yet (Task 8 owns the UI).

## Not in scope

Durable ingest jobs and resuming a partly extracted document (Task 8), Qdrant aliases or server-side revision
filters, several writer processes per index, PostgreSQL, a rollback UI.

## Verification

Offline tests with the memory, SQLite-dense and an in-process fake Qdrant HTTP server: failures at embedding, at the
second upsert batch, at the metadata commit and a simulated crash between each stage keep the previous revision
readable; restart recovers; retry does not duplicate points; a CAS loser cannot delete the winner; concurrent readers
during publishes never see a mix of revisions or a stale one after publish returns; rollback, retention and pinned
GC; delete tombstones; v1 migration with backup and idempotency (also on a copy of the local `metadata.db`); the
manifest rejects a different model of the same dimension. A live Qdrant run is opt-in (`QDRANT_LIVE=1`).

## Results (2026-11-12, Fedora 45, Python 3.15)

- Offline: 44 publication tests (memory, SQLite dense and an in-process Qdrant fake), 10 compatibility tests, 2
  new Qdrant store tests, 2 health tests; existing revision/document tests updated where they encoded v1
  behaviour (doc_id kept across chunk settings, caller-chosen IDs, immediate deletion of the previous revision,
  `UPDATE documents`). Full backend suite: 462 passed, 3 skipped (opt-in live tests).
- Live Qdrant 1.9.2 (`QDRANT_LIVE=1`, throwaway container): all Qdrant cases pass (failure at embedding, second
  batch, metadata commit; crash at each stage with restart; concurrent readers; rollback; delete) plus the
  end-to-end live test. It found an older bug: `delete_chunks` sent `wait=True`, which Qdrant rejects (HTTP 400),
  so stale vectors were never deleted on Qdrant; fixed and the fake now rejects it too.
- A copy of the local 6-document, 4,137-chunk v1 index: dry run wrote nothing; migration took 0.15 s and reused
  every vector (`check_index`: 4,137/4,137 before and after); service start 0.4 s. Warm query latency (memory
  store): naive 19 ms, hybrid 84 ms, parent-child 83 ms. The previous code reloaded all chunks, rebuilt BM25 and
  reloaded the memory store on every query (about 820 ms of that work per hybrid query).
- Incident during development: before migration was made explicit, the first full test run imported `app.main`,
  whose module-level `create_app()` opened the real `data/indexes/metadata.db` and migrated it (after a backup).
  The original was restored byte-for-byte and the backup removed; migration is now explicit and
  `tests/conftest.py` points `DATA_DIR` at a temporary directory for every test.
- Not measured: several writer processes, large corpora on Qdrant, rollback through a UI.
