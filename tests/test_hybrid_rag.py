from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import pytest

from app.config import Settings
from app.rag.hybrid_rag import HybridRAG
from app.rag.rag_fusion import reciprocal_rank_fusion
from app.rag.rerank_rag import RerankRAG
from app.rag.service import RAGService
from app.retrieval.bm25_store import BM25Store
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.document import Chunk, ChunkMetadata, SearchResult


def _chunk(chunk_id: str, text: str, title: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            doc_id=title,
            source_path=f"data/sample/{title}.md",
            source_type="md",
            title=title,
            created_at="2026-06-06T00:00:00Z",
            hash=chunk_id,
        ),
    )


class HybridRagTest(unittest.TestCase):
    def test_rrf_excludes_disabled_branch_results_and_signals(self) -> None:
        disabled = _chunk("disabled", "Enzyme catalysis", "biochemistry")
        shared = _chunk("shared", "Glossary", "glossary")
        results = reciprocal_rank_fusion(
            [
                [SearchResult(disabled, 0.9), SearchResult(shared, 0.8, {"semantic_score": 0.8})],
                [SearchResult(shared, 2.0)],
            ],
            weights=[0.0, 1.0],
            source_names=["dense", "sparse"],
        )

        self.assertEqual([result.chunk.chunk_id for result in results], ["shared"])
        self.assertNotIn("semantic_score", results[0].signals)
        self.assertNotIn("dense_rank", results[0].signals)

    def test_rrf_returns_no_evidence_when_all_branches_disabled(self) -> None:
        result = SearchResult(_chunk("chunk", "Enzyme catalysis", "biochemistry"), 0.9)
        self.assertEqual(reciprocal_rank_fusion([[result]], weights=[0.0]), [])

    def test_bm25_ranks_specific_term_above_generic_text(self) -> None:
        store = BM25Store()
        store.add_chunks(
            [
                _chunk("generic-0", "Tai lieu hoc tap ve cac chi so y te.", "generic"),
                _chunk("lab-0", "Hemoglobin van chuyen oxy trong hong cau.", "blood_tests"),
            ]
        )

        results = store.search("hemoglobin oxy", top_k=2)

        self.assertEqual(results[0].chunk.chunk_id, "lab-0")
        self.assertGreater(results[0].score, 0)

    def test_bm25_downweights_repeated_common_terms(self) -> None:
        store = BM25Store()
        store.add_chunks(
            [
                _chunk("generic-0", " ".join(["medical"] * 20), "generic"),
                _chunk("specific-0", "hemoglobin oxygen transport", "blood_tests"),
                _chunk("other-0", "medical education reference", "other"),
            ]
        )

        results = store.search("hemoglobin medical", top_k=3)

        self.assertEqual(results[0].chunk.chunk_id, "specific-0")

    def test_rrf_merges_duplicate_chunks_and_returns_fusion_score(self) -> None:
        stroke = _chunk("stroke-0", "FAST dot quy", "stroke")
        lab = _chunk("lab-0", "Hemoglobin", "blood_tests")

        results = reciprocal_rank_fusion(
            [
                [SearchResult(stroke, 0.9), SearchResult(lab, 0.5)],
                [SearchResult(lab, 5.0), SearchResult(stroke, 2.0)],
            ],
            k=60,
        )

        self.assertEqual({result.chunk.chunk_id for result in results}, {"stroke-0", "lab-0"})
        self.assertTrue(all(0 < result.score < 1 for result in results))

    def test_weighted_rrf_can_prioritize_dense_semantic_ranking(self) -> None:
        semantic = _chunk("semantic-0", "Enzyme catalysis", "biochemistry")
        lexical = _chunk("lexical-0", "Metabolism glossary", "glossary")

        results = reciprocal_rank_fusion(
            [
                [
                    SearchResult(semantic, 0.82, {"semantic_score": 0.82}),
                    SearchResult(lexical, 0.70, {"semantic_score": 0.70}),
                ],
                [
                    SearchResult(lexical, 8.0),
                    SearchResult(semantic, 2.0),
                ],
            ],
            k=10,
            weights=[2.0, 1.0],
            source_names=["dense", "sparse"],
        )

        self.assertEqual(results[0].chunk.chunk_id, "semantic-0")
        self.assertEqual(results[0].signals["dense_rank"], 1.0)
        self.assertEqual(results[0].signals["sparse_rank"], 2.0)
        self.assertEqual(results[0].signals["semantic_score"], 0.82)

    def test_rrf_equal_scores_preserve_configured_source_priority(self) -> None:
        dense = _chunk("z-dense", "Semantic result", "dense")
        sparse = _chunk("a-sparse", "Keyword result", "sparse")

        results = reciprocal_rank_fusion(
            [
                [SearchResult(dense, 0.75)],
                [SearchResult(sparse, 8.0)],
            ],
            source_names=["dense", "sparse"],
        )

        self.assertEqual(results[0].chunk.chunk_id, "z-dense")

    def test_service_hybrid_mode_returns_grounded_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                data_dir=root,
                index_path=root / "indexes" / "vector_store.json",
                metadata_db_path=root / "indexes" / "metadata.db",
            )
            service = RAGService(settings)
            service.ingest_file(
                "blood_tests.md",
                (
                    "# Hemoglobin\n\n" "Hemoglobin phản ánh khả năng vận chuyển oxy của hồng cầu trong xét nghiệm máu."
                ).encode(),
            )

            result = service.chat("Hemoglobin có vai trò gì?", rag_mode="hybrid", top_k=3)

        self.assertEqual(result.mode_used, "hybrid")
        self.assertTrue(result.sources)
        self.assertIn("blood_tests.md", result.sources[0]["source_path"])
        self.assertIn("Thông tin chỉ phục vụ học tập/tham khảo", result.answer)

    def test_service_rebuilds_bm25_from_persisted_vector_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                data_dir=root,
                index_path=root / "indexes" / "vector_store.json",
                metadata_db_path=root / "indexes" / "metadata.db",
            )
            writer = RAGService(settings)
            writer.ingest_file("stroke.md", b"# FAST\n\nFAST gom face arm speech time.")

            restarted = RAGService(settings)
            result = restarted.chat("FAST gồm gì?", rag_mode="hybrid", top_k=2)

        self.assertTrue(result.sources)
        self.assertEqual(result.mode_used, "hybrid")


if __name__ == "__main__":
    unittest.main()


# --- Task 9: candidate budget, BM25 postings, normalization through the branches --------------------------


class SpyStore:
    """Records every branch call; returns fixed results."""

    def __init__(self, results=None) -> None:
        self.calls: list[tuple[str, int]] = []
        self.results = results or []

    def search(self, query, top_k=5, min_score=None):
        self.calls.append((query, top_k))
        return list(self.results[:top_k])


def _hybrid(dense=None, sparse=None, **kwargs) -> HybridRAG:
    return HybridRAG(dense or SpyStore(), sparse or SpyStore(), llm=None, guardrails=MedicalGuardrails(), **kwargs)


def test_each_branch_is_called_once_with_forty_candidates():
    dense, sparse = SpyStore(), SpyStore()
    hybrid = _hybrid(dense, sparse)

    hybrid.retrieve("Hemoglobin là gì?", top_k=5)

    assert dense.calls == [("Hemoglobin là gì?", 40)]
    assert [top_k for _, top_k in sparse.calls] == [40]


def test_rerank_uses_the_fused_candidates_without_nested_multipliers():
    dense, sparse = SpyStore(), SpyStore()
    hybrid = _hybrid(dense, sparse)

    class Reranker:
        def rerank(self, question, candidates, top_k=5):
            self.seen = len(candidates)
            return candidates[:top_k]

    reranker = Reranker()
    RerankRAG(hybrid, reranker, llm=None, guardrails=MedicalGuardrails(), candidate_k=20).retrieve("FAST", top_k=5)

    assert dense.calls == [("FAST", 40)]
    assert len(sparse.calls) == 1 and sparse.calls[0][1] == 40


def test_branch_with_zero_weight_is_not_queried_and_large_top_k_widens_the_pool():
    dense, sparse = SpyStore(), SpyStore()
    hybrid = _hybrid(dense, sparse, dense_weight=0.0)

    hybrid.retrieve("FAST", top_k=60)

    assert dense.calls == []
    assert sparse.calls[0][1] == 60


@pytest.mark.parametrize("weights", [(0.0, 0.0), (-1.0, 1.0), (math.nan, 1.0), (math.inf, 1.0)])
def test_invalid_branch_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        _hybrid(dense_weight=weights[0], sparse_weight=weights[1])
    with pytest.raises(ValueError):
        Settings(hybrid_dense_weight=weights[0], hybrid_sparse_weight=weights[1])


def test_rrf_rejects_non_finite_weights_and_breaks_ties_deterministically():
    a, b, c = (_chunk(key, key, "t") for key in ("a", "b", "c"))
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[SearchResult(a, 1.0)]], weights=[math.nan])

    # b and c tie on score; b holds the better rank, so it wins whatever the input order.
    first = reciprocal_rank_fusion([[SearchResult(c, 1), SearchResult(b, 1)], [SearchResult(b, 1), SearchResult(c, 1)]])
    second = reciprocal_rank_fusion(
        [[SearchResult(b, 1), SearchResult(c, 1)], [SearchResult(c, 1), SearchResult(b, 1)]]
    )
    assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second] == ["b", "c"]


def _reference_bm25(documents: dict[str, list[str]], query_terms: set[str], k1=1.5, b=0.75) -> dict[str, float]:
    total = len(documents)
    average = sum(len(tokens) for tokens in documents.values()) / total
    scores = {}
    for key, tokens in documents.items():
        score = 0.0
        for term in query_terms:
            tf = tokens.count(term)
            if not tf:
                continue
            df = sum(1 for other in documents.values() if term in other)
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tokens) / average))
        if score > 0:
            scores[key] = round(score, 6)
    return scores


def test_bm25_postings_match_the_reference_formula_and_skip_unrelated_documents():
    from app.retrieval.query_normalizer import sparse_tokens
    from app.retrieval.vector_store import chunk_search_text

    chunks = [
        _chunk("k", "Kali máu tham chiếu 3,5 - 5,0 mmol/L.", "lab"),
        _chunk("n", "Natri máu tham chiếu 135 - 145 mmol/L; Na+ giảm khi ...", "lab"),
        _chunk("i", "IL-6 tăng trong phản ứng viêm cấp.", "immunology"),
        _chunk("g", "Glycolysis converts glucose to pyruvate.", "biochemistry"),
    ]
    store = BM25Store()
    store.add_chunks(chunks)
    documents = {chunk.chunk_id: sparse_tokens(chunk_search_text(chunk)) for chunk in chunks}

    for query in ("kali 3.5 mmol/l", "Na+ máu", "IL6 viêm", "glucose pyruvate"):
        expected = _reference_bm25(documents, set(sparse_tokens(query)))
        got = {result.chunk.chunk_id: result.score for result in store.search(query, top_k=10)}
        assert got == expected, query
    assert store.scored_documents("glucose") == 1


def test_bm25_finds_accented_text_from_plain_or_decomposed_queries():
    import unicodedata

    store = BM25Store()
    store.add_chunks(
        [_chunk("dtd", "Đái tháo đường type 2: HbA1c ≥ 6,5%.", "endocrine"), _chunk("x", "Hen phế quản.", "lung")]
    )

    assert store.search("dai thao duong", top_k=1)[0].chunk.chunk_id == "dtd"
    assert store.search(unicodedata.normalize("NFD", "đái tháo đường"), top_k=1)[0].chunk.chunk_id == "dtd"
    assert store.search("HbA1c 6.5", top_k=1)[0].chunk.chunk_id == "dtd"


def test_cross_language_evidence_from_the_dense_branch_reaches_the_candidates():
    english = SearchResult(_chunk("en", "Hemoglobin carries oxygen in red blood cells.", "blood"), 0.81)
    dense = SpyStore([english])
    sparse = SpyStore([])  # no shared words with the Vietnamese question
    hybrid = _hybrid(dense, sparse)

    candidates = hybrid.retrieve_candidates("Huyết sắc tố vận chuyển gì?")

    assert [result.chunk.chunk_id for result in candidates] == ["en"]
    assert candidates[0].signals["dense_rank"] == 1.0
    assert dense.calls[0][0] == "Huyết sắc tố vận chuyển gì?"


def test_staged_revisions_do_not_change_bm25_until_published(tmp_path):
    from tests.rag_helpers import index_settings

    service = RAGService(index_settings(tmp_path))
    service.ingest_file("notes.md", b"Alphaenzyme old marker.")
    prepared = service.pipeline.prepare_file("notes.md", b"Betaenzyme new marker.")
    publisher = service.pipeline.publisher
    revision = publisher.stage(prepared.document, prepared.chunks, prepared.parents, raw_content=prepared.raw)
    publisher.index(revision)
    publisher.verify(revision)

    assert not service.bm25_store.search("Betaenzyme", top_k=3)
    publisher.publish(prepared.document.metadata["source_key"], revision, service.list_documents()[0]["doc_id"])
    assert service.bm25_store.search("Betaenzyme", top_k=3)


def test_simple_questions_do_not_trigger_query_rewriting(tmp_path):
    from unittest.mock import patch

    from tests.rag_helpers import index_settings

    service = RAGService(index_settings(tmp_path))
    service.ingest_file("notes.md", b"Hemoglobin carries oxygen.")
    with (
        patch.object(service.query_transformer, "expand") as expand,
        patch.object(service.query_transformer, "rewrite") as rewrite,
    ):
        for mode in ("naive", "hybrid", "rerank", "parent_child", "agentic"):
            service.chat("Hemoglobin là gì?", rag_mode=mode)

    expand.assert_not_called()
    rewrite.assert_not_called()


def test_retrieve_api_reports_the_normalized_query_and_candidate_budget(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    client = TestClient(create_app(index_settings(tmp_path, ingest_worker_enabled=False)))
    response = client.get("/retrieve", params={"query": "IL-6 không tăng", "rag_mode": "rerank", "top_k": 3}).json()

    info = response["query_info"]
    assert info["dense_text"] == "IL-6 không tăng"
    assert "il6" in info["sparse_text"].split() and "khong" in info["sparse_text"].split()
    assert info["entities"] == ["IL-6"]
    assert info["dense_k"] == 40 and info["sparse_k"] == 40 and info["rerank_candidates"] == 20


@pytest.mark.skipif(
    __import__("os").getenv("MODELS_LIVE") != "1", reason="set MODELS_LIVE=1 with BGE-M3 available (EMBEDDING_MODEL)"
)
def test_live_exact_unaccented_and_cross_language_evidence_reach_the_candidates(tmp_path):
    import os

    from app.embeddings.sentence_transformer import SentenceTransformerEmbedding
    from tests.rag_helpers import index_settings

    model = os.getenv("EMBEDDING_MODEL", "data/models/bge-m3")
    settings = index_settings(tmp_path, vector_store_provider="sqlite-dense", embedding_dimension=1024)
    embedding = SentenceTransformerEmbedding(model, local_files_only=True, batch_size=4)
    service = RAGService(settings, embedding_provider=embedding)
    documents = {
        "hemoglobin.md": "# Hemoglobin\n\nHemoglobin in red blood cells carries oxygen from the lungs to the tissues.",
        "potassium.md": "# Potassium\n\nThe sample reference range for serum potassium is 3.5-5.0 mmol/L.",
        "diabetes.md": "# Đái tháo đường\n\nĐái tháo đường type 2 được chẩn đoán khi HbA1c ≥ 6,5% (ví dụ học tập).",
        "asthma.md": "# Hen phế quản\n\nHen phế quản là bệnh viêm mạn tính đường thở.",
    }
    ids = {name: service.ingest_file(name, text.encode()).doc_id for name, text in documents.items()}

    def candidate_docs(question: str) -> list[str]:
        return [result.chunk.metadata.doc_id for result in service.hybrid_rag.retrieve_candidates(question)[:3]]

    assert ids["diabetes.md"] in candidate_docs("HbA1c 6.5%")  # exact entity
    assert ids["diabetes.md"] in candidate_docs("dai thao duong type 2")  # no diacritics
    assert ids["hemoglobin.md"] in candidate_docs("Huyết sắc tố vận chuyển chất gì?")  # Vietnamese -> English
    assert ids["potassium.md"] in candidate_docs("Kali máu bình thường là bao nhiêu?")  # Vietnamese -> English
