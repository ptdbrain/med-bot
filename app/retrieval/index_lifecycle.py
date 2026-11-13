"""Retry deferred vector deletes without removing vectors that a stored revision still owns."""

import logging

from app.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def cleanup_vectors(metadata, store: VectorStore) -> None:
    with metadata.write_lock:
        pending = metadata.pending_vector_deletions()
        if not pending:
            return
        # A purged revision may have been staged again with the same chunk IDs; those vectors are needed.
        known = metadata.known_chunk_ids()
        unowned = [key for key in pending if key not in known]
        try:
            if unowned:
                store.delete_chunks(unowned)
            metadata.acknowledge_vector_deletions(pending)
        except Exception:
            # SQLite remains authoritative: readers never return vectors of inactive revisions. Retried later.
            logger.warning("Vector cleanup deferred; inactive vectors stay hidden", exc_info=True)
