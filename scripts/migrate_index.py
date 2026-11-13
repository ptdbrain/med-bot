"""Index schema migration, embedding generations, rollback and garbage collection.

    python -m scripts.migrate_index status [--json]
    python -m scripts.migrate_index migrate --dry-run      # v1 -> v2 mapping, conflicts, counts; writes nothing
    python -m scripts.migrate_index migrate                # backup copy, then migrate (the service refuses v1)
    python -m scripts.migrate_index rebuild [--resume] [--batch-size N]   # new generation for the current settings
    python -m scripts.migrate_index activate <generation>  # verify every active chunk has a vector, then switch
    python -m scripts.migrate_index rollback <doc_id|document_key> [--to <revision_id>]
    python -m scripts.migrate_index gc

Settings come from the environment and `RAG_PROFILE`, like the service. After `activate`, restart the service
with the settings the generation was built with.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.config import Settings, get_settings
from app.embeddings.factory import create_embedding_provider
from app.retrieval.active_store import ActiveVectorStore
from app.retrieval.factory import create_vector_store
from app.retrieval.index_manifest import (
    IndexCompatibilityError,
    build_manifest,
    generation_settings,
    manifest_notes,
    require_compatible,
    store_embedding,
)
from app.retrieval.index_schema import plan_v1_migration, schema_version
from app.retrieval.metadata_store import SQLiteMetadataStore
from app.retrieval.publication import IndexPublisher

_DEFAULT = object()


def plan_migration(db_path: Path) -> dict:
    """Read-only preview of the v1 -> v2 migration (the database file is opened read-only)."""
    if not db_path.exists():
        return {"schema_version": 0, "documents": 0, "chunks": 0, "parents": 0, "mapping": [], "conflicts": []}
    with closing(sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)) as connection:
        version = schema_version(connection)
        if version == 1:
            return plan_v1_migration(connection)
        documents = connection.execute("SELECT COUNT(*) FROM active_documents").fetchone()[0] if version else 0
    return {"schema_version": version, "documents": documents, "mapping": [], "conflicts": [], "migrated": True}


def migrate_database(db_path: Path) -> dict:
    """Convert a v1 database to v2 after a backup copy; a v2 database is left as it is."""
    store = SQLiteMetadataStore(db_path, migrate=True)
    return store.migration_report or {"schema_version": 2, "migrated": False, "detail": "already v2"}


def _embedding(settings: Settings, embedding_provider):
    provider = create_embedding_provider(settings) if embedding_provider is _DEFAULT else embedding_provider
    return store_embedding(settings, provider), provider


def _present(store, chunk_ids: list[str]) -> set[str]:
    lister = getattr(store, "existing_chunk_ids", None)
    if callable(lister):
        try:
            return set(lister(chunk_ids)) & set(chunk_ids)
        except TypeError:
            return set(lister()) & set(chunk_ids)
    raise RuntimeError("This vector store cannot list its IDs, so a generation cannot be verified.")


def rebuild_generation(
    settings: Settings,
    embedding_provider=_DEFAULT,
    *,
    batch_size: int = 64,
    resume: bool = False,
    progress=None,
) -> dict:
    """Embed the chunks of every active and retained revision into a new generation's namespace.

    `resume` continues the newest generation being built, skipping vectors it already holds, and only when that
    generation was started with the same manifest.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    metadata = SQLiteMetadataStore(settings.metadata_db_path)
    used, provider = _embedding(settings, embedding_provider)
    manifest = build_manifest(settings, used)
    building = metadata.building_generation()
    if resume and building is not None:
        if building.manifest != manifest:
            raise ValueError(
                f"Generation {building.number} is being built with another manifest "
                f"({building.manifest.embedding_fingerprint}); run rebuild without --resume to start a new one."
            )
        generation = building
    else:
        if building is not None:
            metadata.mark_generation(building.number, "abandoned")
        generation = metadata.create_generation(manifest)
    target = generation_settings(settings, generation.number)
    store = create_vector_store(target, provider)
    if generation is not building:
        clear = getattr(store, "clear", None)
        if callable(clear):
            clear()  # a fresh namespace; never the active generation's
    chunks = metadata.generation_chunks()
    ids = [chunk.chunk_id for chunk in chunks]
    present = _present(store, ids) if generation is building else set()
    pending = [chunk for chunk in chunks if chunk.chunk_id not in present]
    for start in range(0, len(pending), batch_size):
        store.add_chunks(pending[start : start + batch_size])
        if progress is not None:
            progress(min(start + batch_size, len(pending)), len(pending))
    stored = _present(store, ids)
    report = {
        "generation": generation.number,
        "namespace": _namespace(target),
        "chunks": len(ids),
        "vectors": len(stored),
        "embedded": len(pending),
        "missing": len(set(ids) - stored),
        "manifest": manifest.to_dict(),
    }
    metadata.journal(None, None, "rebuild", "ok", json.dumps({k: v for k, v in report.items() if k != "manifest"}))
    return report


def activate_generation(settings: Settings, generation: int, embedding_provider=_DEFAULT) -> dict:
    metadata = SQLiteMetadataStore(settings.metadata_db_path)
    target = next((item for item in metadata.generations() if item.number == generation), None)
    if target is None or target.state != "building":
        raise ValueError(f"Generation {generation} is not a built generation.")
    used, provider = _embedding(settings, embedding_provider)
    if target.manifest != build_manifest(settings, used):
        raise ValueError(
            f"The current settings do not match the manifest generation {generation} was built with; "
            "activate it with those settings."
        )
    store = create_vector_store(generation_settings(settings, generation), provider)
    with metadata.write_lock:
        epoch = metadata.activate_generation(generation, missing=lambda ids: set(ids) - _present(store, ids))
    return {"generation": generation, "epoch": epoch, "restart_required": True}


def _publisher(settings: Settings, embedding_provider=_DEFAULT) -> IndexPublisher:
    metadata = SQLiteMetadataStore(settings.metadata_db_path)
    used, provider = _embedding(settings, embedding_provider)
    generation = metadata.ensure_generation(build_manifest(settings, used))
    require_compatible(generation.manifest, build_manifest(settings, used))
    store = create_vector_store(generation_settings(settings, generation.number), provider)
    return IndexPublisher(
        metadata,
        ActiveVectorStore(store, metadata, generation.number),
        raw_root=settings.data_dir / "raw" / ".revisions",
        retention=settings.index_revision_retention,
        batch_size=settings.dense_write_batch_size,
    )


def index_status(settings: Settings) -> dict:
    metadata = SQLiteMetadataStore(settings.metadata_db_path)
    active = metadata.active_generation()
    requested = build_manifest(settings)
    compatibility = {"compatible": True, "notes": []}
    if active is not None:
        try:
            require_compatible(active.manifest, requested)
            compatibility["notes"] = manifest_notes(active.manifest, requested)
        except IndexCompatibilityError as exc:
            compatibility = {"compatible": False, "error": str(exc)}
    return {
        "schema_version": 2,
        "epoch": metadata.epoch(),
        "migration": metadata.migration_report
        and {key: metadata.migration_report[key] for key in ("documents", "chunks", "conflicts", "backup")},
        "generations": [
            {"generation": item.number, "state": item.state, "assumed": item.assumed, **item.manifest.to_dict()}
            for item in metadata.generations()
        ],
        "compatibility": compatibility,
        "documents": len(metadata.list_documents()),
        "revisions": dict(Counter(metadata.revision_states().values())),
        "pending_vector_deletions": len(metadata.pending_vector_deletions()),
        "pending_raw_activations": len(metadata.pending_raw_activations()),
        "journal": metadata.journal_entries(10),
    }


def _namespace(settings: Settings) -> str:
    provider = settings.vector_store_provider.strip().lower()
    if provider == "qdrant":
        return f"qdrant:{settings.qdrant_collection}"
    if provider in {"sqlite-dense", "dense-local"}:
        return str(settings.dense_index_path)
    return str(settings.index_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    migrate = commands.add_parser("migrate")
    migrate.add_argument("--dry-run", action="store_true")
    rebuild = commands.add_parser("rebuild")
    rebuild.add_argument("--resume", action="store_true")
    rebuild.add_argument("--batch-size", type=int, default=64)
    activate = commands.add_parser("activate")
    activate.add_argument("generation", type=int)
    rollback = commands.add_parser("rollback")
    rollback.add_argument("target", help="active doc_id or document_key")
    rollback.add_argument("--to", dest="to_revision")
    commands.add_parser("gc")
    args = parser.parse_args(argv)
    settings = get_settings()

    try:
        if args.command == "status":
            result = index_status(settings)
        elif args.command == "migrate" and args.dry_run:
            result = plan_migration(settings.metadata_db_path)
        elif args.command == "migrate":
            result = migrate_database(settings.metadata_db_path)
        elif args.command == "rebuild":
            progress = None if args.json else (lambda done, total: print(f"embedded {done}/{total}", flush=True))
            result = rebuild_generation(settings, batch_size=args.batch_size, resume=args.resume, progress=progress)
        elif args.command == "activate":
            result = activate_generation(settings, args.generation)
        elif args.command == "rollback":
            outcome = _publisher(settings).rollback(args.target, args.to_revision)
            result = {key: getattr(outcome, key) for key in outcome.__dataclass_fields__}
        else:
            result = {"purged_revisions": _publisher(settings).collect_garbage()}
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False) if args.json else f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
