"""Regression tests for the code-review findings of 2026-11-14."""

from __future__ import annotations

import asyncio
import sqlite3
from io import BytesIO
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests.rag_helpers import index_settings, make_result


def test_parent_windows_are_measured_in_chunk_tokens_not_generator_bytes(tmp_path):
    from dataclasses import replace

    from app.ingestion.tokenization import ByteUpperBoundCounter
    from app.rag.service import RAGService

    settings = replace(index_settings(tmp_path), llm_token_counter="bytes")
    service = RAGService(settings)

    assert isinstance(service.generation_counter, ByteUpperBoundCounter)
    assert not isinstance(service.parent_child_rag.token_counter, ByteUpperBoundCounter)


def test_async_upload_routes_run_blocking_ingest_off_the_event_loop(tmp_path):
    from app.main import create_app

    app = create_app(index_settings(tmp_path, ingest_worker_enabled=False))
    seen = {}

    def fake_ingest(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return app.state.rag_service.__class__.ingest_file(app.state.rag_service, *args, **kwargs)

    with patch.object(app.state.rag_service, "ingest_file", side_effect=fake_ingest):
        response = TestClient(app).post(
            "/ingest/file", files={"file": ("a.md", b"Hemoglobin carries oxygen.", "text/markdown")}
        )

    assert response.status_code == 200 and seen == {"on_loop": False}


def test_parent_window_is_anchored_on_the_matched_rows_not_a_repeated_table_caption():
    from app.retrieval.context_budget import anchor_span

    rows = [f"| Row {i} | value {i} |" for i in range(60)]
    parent = "Table 3. Reference values\n| Name | Value |\n" + "\n".join(rows)
    child = "Table 3. Reference values\n| Name | Value |\n" + "\n".join(rows[40:46])

    start, end = anchor_span(parent, child)

    assert parent[start:end].endswith(rows[45]) and "Row 40" in parent[start:end]
    assert anchor_span("unrelated parent text", "missing child") == (0, 0)


def test_a_racing_idempotent_upload_returns_the_existing_job(tmp_path):
    from app.jobs.ingest_jobs import IngestJobStore, enqueue_upload

    store = IngestJobStore(tmp_path / "jobs.db")
    first = enqueue_upload(
        store,
        jobs_dir=tmp_path / "jobs",
        max_bytes=10_000,
        kind="document",
        filename="a.md",
        stream=BytesIO(b"# A\n\ntext"),
        idempotency_key="key-1",
    )
    # The second request passed the route's find_by_key check before the first insert committed, so its own
    # insert hits the UNIQUE index on the key.
    second = enqueue_upload(
        store,
        jobs_dir=tmp_path / "jobs",
        max_bytes=10_000,
        kind="document",
        filename="a.md",
        stream=BytesIO(b"# A\n\ntext"),
        idempotency_key="key-1",
    )

    assert second["job_id"] == first["job_id"]
    assert sorted(p.name for p in (tmp_path / "jobs").iterdir()) == [first["job_id"]]  # no orphan staging dir
    with pytest.raises(sqlite3.IntegrityError):
        store.create(kind="document", filename="b.md", payload_path="x", sha256="0", size=1, job_id=first["job_id"])


def test_model_scores_decide_even_when_the_question_has_no_topic_words():
    from app.retrieval.relevance import RelevancePolicy

    policy = RelevancePolicy.default()
    accepted = policy.evaluate("Nó là gì?", make_result("c1", "Hemoglobin", signals={"reranker_score": 0.95}))
    rejected = policy.evaluate("Nó là gì?", make_result("c2", "Hemoglobin"))

    assert accepted.accepted and "reranker_accept" in accepted.reasons
    assert not rejected.accepted and "no_query_terms" in rejected.reasons


def test_prompt_overhead_reserves_room_for_the_repair_note():
    from app.llm.ollama_llm import OllamaLLM, repair_note

    llm = OllamaLLM("http://ollama.test")
    errors = [f"invalid_citation:{'9' * 30}"] * 20 + ["unverified_claim:claim-12"] * 20

    note = repair_note(errors)

    assert len(note) <= 600  # capped, so a worst-case repair stays inside the reserved overhead
    assert llm.prompt_overhead("Q?").endswith(repair_note(["x" * 60] * 8)) or len(llm.prompt_overhead("Q?")) > len(note)


def test_cached_ocr_blocks_get_ids_of_the_page_they_are_used_on(tmp_path):
    from app.ingestion.ocr.cache import CachingOCRProvider
    from app.ingestion.ocr.mock import MockOCRProvider

    provider = CachingOCRProvider(MockOCRProvider(), tmp_path)
    provider.recognize(b"same image", page_number=3)
    cached = provider.recognize(b"same image", page_number=7)

    assert all(block.page_number == 7 and block.block_id.startswith("p7-") for block in cached.blocks)


def test_generator_content_failures_stay_controlled_and_not_implemented_is_unavailable():
    from app.llm.base import LLMProvider, LLMUnavailable
    from app.rag.answer_service import structured_generation

    class EmptyAnswer(LLMProvider):
        def generate(self, question, contexts):
            raise RuntimeError("empty answer")

    class Placeholder(LLMProvider):
        def generate(self, question, contexts):
            raise NotImplementedError("not configured")

    result = structured_generation(EmptyAnswer(), "Q?", [make_result("a", "x")], None)
    assert result.draft is None and result.finish_reason == "error"
    with pytest.raises(LLMUnavailable):
        structured_generation(Placeholder(), "Q?", [make_result("a", "x")], None)


def test_query_side_relevance_work_is_cached_per_question():
    from app.retrieval import relevance

    relevance._query_features.cache_clear()
    policy = relevance.RelevancePolicy.default()
    for index in range(20):
        policy.evaluate("Hemoglobin carries oxygen?", make_result(f"c{index}", "Hemoglobin carries oxygen."))

    assert relevance._query_features.cache_info().misses == 1
