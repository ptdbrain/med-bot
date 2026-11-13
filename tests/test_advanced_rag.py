from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.agentic_router import RuleBasedAgenticRouter
from app.rag.corrective_rag import CorrectiveRAG
from app.rag.multi_query_rag import MultiQueryRAG
from app.rag.parent_child_rag import ParentChildRAG
from app.rag.rerank_rag import RerankRAG
from app.rag.service import RAGService
from app.retrieval.metadata_store import SQLiteMetadataStore
from app.retrieval.reranker import CrossEncoderReranker, LexicalReranker
from app.safety.medical_guardrails import MedicalGuardrails
from app.safety.policy import MEDICAL_DISCLAIMER
from app.schemas.document import Chunk, ChunkMetadata, Document, SearchResult
from tests.rag_helpers import publish_chunks


def _chunk(
    chunk_id: str,
    text: str,
    *,
    section: str = "FAST",
    parent_id: str = "stroke-fast",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            doc_id="stroke",
            source_path="data/sample/stroke.md",
            source_type="md",
            title="Đột quỵ",
            created_at="2026-06-12T00:00:00Z",
            hash=chunk_id,
            section_title=section,
            parent_id=parent_id,
        ),
    )


class RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[SearchResult]]] = []

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        self.calls.append((question, contexts))
        return "Câu trả lời có căn cứ [1]."


class RecordingRetriever:
    def __init__(self, results_by_query: dict[str, list[SearchResult]]) -> None:
        self.results_by_query = results_by_query
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        self.calls.append((query, top_k))
        return self.results_by_query.get(query, [])[:top_k]


class AlwaysReturnsVectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        deleted = set(chunk_ids)
        self.chunks = [chunk for chunk in self.chunks if chunk.chunk_id not in deleted]

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        return [SearchResult(chunk=chunk, score=0.9) for chunk in self.chunks[:top_k]]


class RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        self.calls.append((query, len(results), top_k))
        return list(reversed(results))[:top_k]


class FakeTransformer:
    def __init__(self, expanded: list[str], rewritten: str = "") -> None:
        self.expanded = expanded
        self.rewritten = rewritten

    def expand(self, query: str) -> list[str]:
        return self.expanded

    def rewrite(self, query: str) -> str:
        return self.rewritten


class FakeParentStore:
    def __init__(self, expanded: list[SearchResult]) -> None:
        self.expanded = expanded
        self.calls: list[tuple[list[SearchResult], int]] = []

    def expand_parent_results(
        self,
        child_results: list[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        self.calls.append((child_results, top_k))
        return self.expanded[:top_k]


class AdvancedRagTests(unittest.TestCase):
    def test_parent_child_preserves_cross_language_evidence_for_generation(self) -> None:
        question = "Chất xúc tác sinh học là gì?"
        child = _chunk("enzyme", "Enzymes lower activation energy.", section="Biochemistry")
        child.metadata.title = "Biochemistry"
        child.metadata.source_path = "data/raw/book.md"
        result = SearchResult(child, 0.82, {"semantic_score": 0.82, "dense_rank": 1.0})
        llm = RecordingLLM()
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteMetadataStore(Path(tmp) / "metadata.db")
            publish_chunks(store, Document("stroke", "Biochemistry", "data/raw/book.md", "md", child.text), [child])
            rag = ParentChildRAG(RecordingRetriever({question: [result]}), store, llm, MedicalGuardrails())
            output = rag.answer(question, top_k=1)

        self.assertEqual(len(output.results), 1)
        self.assertIn("[1]", output.answer)
        self.assertIn(MEDICAL_DISCLAIMER, output.answer)
        self.assertEqual(output.results[0].signals["semantic_score"], 0.82)

    def setUp(self) -> None:
        self.guardrails = MedicalGuardrails()
        self.first = SearchResult(_chunk("stroke-1", "FAST gồm Face và Arm."), 0.8)
        self.second = SearchResult(_chunk("stroke-2", "Speech và Time hoàn thiện FAST."), 0.7)

    def test_rerank_retrieves_twenty_candidates_before_returning_top_k(self) -> None:
        retriever = RecordingRetriever({"FAST là gì?": [self.first, self.second]})
        reranker = RecordingReranker()
        llm = RecordingLLM()
        rag = RerankRAG(retriever, reranker, llm, self.guardrails)

        output = rag.answer("FAST là gì?", top_k=1)

        self.assertEqual(retriever.calls, [("FAST là gì?", 20)])
        self.assertEqual(reranker.calls, [("FAST là gì?", 2, 1)])
        self.assertEqual(output.results[0].chunk.chunk_id, "stroke-2")
        self.assertIn(MEDICAL_DISCLAIMER, output.answer)

    def test_parent_child_generates_from_expanded_parent_section(self) -> None:
        child_retriever = RecordingRetriever({"FAST": [self.first]})
        parent = SearchResult(
            _chunk(
                "parent-stroke-fast",
                "FAST gồm Face, Arm, Speech và Time. Cần gọi cấp cứu ngay.",
            ),
            0.8,
        )
        parent_store = FakeParentStore([parent])
        llm = RecordingLLM()
        rag = ParentChildRAG(child_retriever, parent_store, llm, self.guardrails)

        output = rag.answer("FAST", top_k=2)

        self.assertEqual(output.results, [parent])
        self.assertEqual(llm.calls[0][1], [parent])
        self.assertEqual(parent_store.calls[0][0], [self.first])

    def test_multi_query_fuses_results_from_all_unique_queries(self) -> None:
        retriever = RecordingRetriever(
            {
                "FAST": [self.first],
                "dấu hiệu đột quỵ": [self.second, self.first],
            }
        )
        transformer = FakeTransformer(["FAST", "dấu hiệu đột quỵ", "FAST"])
        rag = MultiQueryRAG(
            retriever,
            transformer,
            RecordingLLM(),
            self.guardrails,
        )

        results = rag.retrieve("Giải thích FAST", top_k=2)

        self.assertEqual(
            retriever.calls,
            [("FAST", 8), ("dấu hiệu đột quỵ", 8)],
        )
        self.assertEqual(
            {result.chunk.chunk_id for result in results},
            {"stroke-1", "stroke-2"},
        )

    def test_corrective_rewrites_once_when_initial_context_is_irrelevant(self) -> None:
        irrelevant = SearchResult(
            _chunk("lab-1", "Hemoglobin vận chuyển oxy.", section="Hemoglobin"),
            0.9,
        )
        retriever = RecordingRetriever(
            {
                "FAST?": [irrelevant],
                "FAST đột quỵ": [self.first],
            }
        )
        rag = CorrectiveRAG(
            retriever,
            FakeTransformer([], rewritten="FAST đột quỵ"),
            RecordingLLM(),
            self.guardrails,
        )

        output = rag.answer("FAST?", top_k=1)

        self.assertEqual(
            retriever.calls,
            [("FAST?", 1), ("FAST đột quỵ", 1)],
        )
        self.assertEqual(output.results, [self.first])

    def test_corrective_reports_insufficient_context_after_failed_retry(self) -> None:
        rag = CorrectiveRAG(
            RecordingRetriever({}),
            FakeTransformer([], rewritten="không có"),
            RecordingLLM(),
            self.guardrails,
        )

        output = rag.answer("Nội dung ngoài tài liệu", top_k=2)

        self.assertEqual(output.results, [])
        self.assertIn(INSUFFICIENT_CONTEXT_MESSAGE, output.answer)
        self.assertIn(MEDICAL_DISCLAIMER, output.answer)

    def test_service_supports_all_declared_rag_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                Settings(
                    data_dir=root,
                    index_path=root / "indexes" / "vectors.json",
                    metadata_db_path=root / "indexes" / "metadata.db",
                )
            )
            service.ingest_file(
                "stroke.md",
                "# FAST\n\nFAST gồm Face, Arm, Speech và Time.".encode(),
            )

            results = {
                mode: service.chat("FAST là gì?", rag_mode=mode, top_k=2)
                for mode in (
                    "naive",
                    "hybrid",
                    "rerank",
                    "parent_child",
                    "multi_query",
                    "corrective",
                    "agentic",
                )
            }

        self.assertTrue(all(result.sources for result in results.values()))
        self.assertEqual(set(results), {result.mode_used for result in results.values()})

    def test_service_agentic_mode_keeps_emergency_routing_before_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                Settings(
                    data_dir=root,
                    index_path=root / "indexes" / "vectors.json",
                    metadata_db_path=root / "indexes" / "metadata.db",
                )
            )

            result = service.chat(
                "Tôi đang đau ngực và khó thở, phải làm gì?",
                rag_mode="agentic",
            )

        self.assertEqual(result.mode_used, "agentic")
        self.assertEqual(result.safety_warning, "emergency")
        self.assertEqual(result.sources, [])

    def test_agentic_router_treats_stroke_comparison_as_educational_query(self) -> None:
        mode = RuleBasedAgenticRouter().choose_mode("So sánh FAST trong đột quỵ từ nhiều nguồn")

        self.assertEqual(mode, "multi_query")

    def test_service_agentic_retrieve_supports_educational_stroke_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                Settings(
                    data_dir=root,
                    index_path=root / "indexes" / "vectors.json",
                    metadata_db_path=root / "indexes" / "metadata.db",
                )
            )
            service.ingest_file(
                "stroke.md",
                "# FAST\n\nFAST gồm Face, Arm, Speech và Time.".encode(),
            )

            results = service.retrieve(
                "So sánh FAST trong đột quỵ từ nhiều nguồn",
                rag_mode="agentic",
                top_k=1,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.metadata.title, "stroke")

    def test_all_rag_modes_reject_unrelated_dense_results_before_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = RAGService(
                Settings(
                    data_dir=root,
                    index_path=root / "indexes" / "vectors.json",
                    metadata_db_path=root / "indexes" / "metadata.db",
                ),
                vector_store=AlwaysReturnsVectorStore(),
            )
            service.ingest_file(
                "stroke.md",
                (
                    "# FAST\n\nFAST gồm Face, Arm, Speech và Time. "
                    "Hoạt động thể chất phù hợp hỗ trợ sức khỏe và giáo dục y khoa."
                ).encode(),
            )

            results = {
                mode: service.chat(
                    "Insulin hoạt động thế nào?",
                    rag_mode=mode,
                    top_k=2,
                )
                for mode in (
                    "naive",
                    "hybrid",
                    "rerank",
                    "parent_child",
                    "multi_query",
                    "corrective",
                    "agentic",
                )
            }

        self.assertTrue(all(not result.sources for result in results.values()))
        self.assertTrue(all(INSUFFICIENT_CONTEXT_MESSAGE in result.answer for result in results.values()))

    def test_lexical_reranker_remains_usable_as_default(self) -> None:
        reranked = LexicalReranker().rerank(
            "FAST Face Arm",
            [self.second, self.first],
            top_k=1,
        )

        self.assertEqual(reranked[0].chunk.chunk_id, "stroke-1")

    def test_lexical_reranker_rewards_topic_coverage_not_generic_overlap(self) -> None:
        generic = SearchResult(
            _chunk(
                "generic",
                "Metabolism is an important subject with many clinical roles.",
                section="Overview",
            ),
            0.9,
        )
        specific = SearchResult(
            _chunk(
                "specific",
                "Enzyme kinetics explains how enzymes regulate metabolic reactions.",
                section="Enzyme kinetics",
            ),
            0.6,
        )

        reranked = LexicalReranker().rerank(
            "enzyme kinetics metabolic reactions",
            [generic, specific],
            top_k=2,
        )

        self.assertEqual(reranked[0].chunk.chunk_id, "specific")
        self.assertGreater(
            reranked[0].signals["lexical_coverage"],
            reranked[1].signals["lexical_coverage"],
        )

    def test_lexical_reranker_uses_dense_signal_for_cross_language_query(self) -> None:
        semantic = SearchResult(
            _chunk(
                "semantic",
                "Enzymes regulate metabolic reactions in cells.",
                section="Enzyme kinetics",
            ),
            0.45,
            {"semantic_score": 0.82, "dense_rank": 1.0},
        )
        lexical = SearchResult(
            _chunk(
                "lexical",
                "Chất xúc tác sinh học là một mục từ trong bảng thuật ngữ.",
                section="Glossary",
            ),
            0.9,
            {"semantic_score": 0.70, "dense_rank": 20.0},
        )

        reranked = LexicalReranker().rerank(
            "Chất xúc tác sinh học điều hòa phản ứng trong tế bào",
            [lexical, semantic],
            top_k=2,
        )

        self.assertEqual(reranked[0].chunk.chunk_id, "semantic")
        self.assertEqual(reranked[0].signals["semantic_component"], 0.82)
        self.assertEqual(reranked[0].signals["dense_rank_component"], 1.0)

    def test_lexical_reranker_diversifies_near_duplicate_chunks(self) -> None:
        first = SearchResult(
            _chunk("enzyme-1", "Enzyme activity depends on pH and temperature."),
            0.9,
        )
        duplicate = SearchResult(
            _chunk("enzyme-2", "Enzyme activity depends on temperature and pH."),
            0.89,
        )
        complementary = SearchResult(
            _chunk("enzyme-3", "Competitive inhibitors increase apparent Km."),
            0.75,
        )

        reranked = LexicalReranker(diversity_lambda=0.55).rerank(
            "enzyme activity inhibitors",
            [first, duplicate, complementary],
            top_k=2,
        )

        self.assertEqual(
            {result.chunk.chunk_id for result in reranked},
            {"enzyme-1", "enzyme-3"},
        )

    def test_cross_encoder_reranker_uses_adapter_and_exposes_semantic_score(self) -> None:
        class FakeCrossEncoder:
            def predict(self, pairs, **kwargs):
                assert len(pairs) == 2
                return [-2.0, 3.0]

        reranker = CrossEncoderReranker(
            model_name="fake",
            model=FakeCrossEncoder(),
        )
        reranked = reranker.rerank(
            "enzyme regulation",
            [self.first, self.second],
            top_k=1,
        )

        self.assertEqual(reranked[0].chunk.chunk_id, "stroke-2")
        # The cross-encoder adds its own normalized score; the dense cosine (`semantic_score`) is not overwritten.
        self.assertGreater(reranked[0].signals["reranker_score"], 0.9)
        self.assertNotIn("semantic_score", reranked[0].signals)


if __name__ == "__main__":
    unittest.main()


def _scoring_reranker(scores: dict[str, float]):
    class ScoringReranker:
        def score(self, query, results):
            rescored = [
                SearchResult(
                    result.chunk,
                    scores[result.chunk.chunk_id],
                    {**result.signals, "reranker_score": scores[result.chunk.chunk_id]},
                )
                for result in results
            ]
            return sorted(rescored, key=lambda item: item.score, reverse=True)

        def rerank(self, query, results, top_k=5):  # pragma: no cover - the RAG uses score()
            raise AssertionError("rerank() must not run before the relevance filter")

    return ScoringReranker()


def test_rerank_filters_relevance_before_diversity_and_never_calls_the_llm_without_evidence():
    from app.rag.rerank_rag import RerankRAG

    irrelevant = SearchResult(_chunk("bones", "Bones provide structural support."), 0.9)
    first = SearchResult(_chunk("enzyme-1", "Enzyme activity depends on pH and temperature."), 0.8)
    duplicate = SearchResult(_chunk("enzyme-2", "Enzyme activity depends on pH and temperature."), 0.7)
    other = SearchResult(_chunk("enzyme-3", "Competitive inhibitors raise the apparent Km of an enzyme."), 0.6)
    retriever = RecordingRetriever({"enzyme activity": [irrelevant, first, duplicate, other]})
    reranker = _scoring_reranker({"bones": 0.05, "enzyme-1": 0.95, "enzyme-2": 0.94, "enzyme-3": 0.7})
    llm = RecordingLLM()
    rag = RerankRAG(retriever, reranker, llm, MedicalGuardrails())

    results = rag.retrieve("enzyme activity", top_k=2)

    assert [result.chunk.chunk_id for result in results] == ["enzyme-1", "enzyme-3"]
    duplicates = results[0].chunk.metadata.extra["duplicate_sources"]
    assert [item["chunk_id"] for item in duplicates] == ["enzyme-2"]
    assert "duplicate_sources" not in first.chunk.metadata.extra  # shared snapshot chunks are not mutated

    empty = RerankRAG(
        RecordingRetriever({"insulin": [irrelevant]}), _scoring_reranker({"bones": 0.03}), llm, MedicalGuardrails()
    ).answer("insulin", top_k=2)
    assert empty.results == [] and llm.calls == []
    assert INSUFFICIENT_CONTEXT_MESSAGE in empty.answer


def test_rerank_handles_zero_top_k_and_no_candidates():
    from app.rag.rerank_rag import RerankRAG

    rag = RerankRAG(RecordingRetriever({}), _scoring_reranker({}), RecordingLLM(), MedicalGuardrails())

    assert rag.retrieve("enzyme", top_k=0) == []
    assert rag.retrieve("enzyme", top_k=3) == []


def test_retrieve_api_explains_relevance_decisions(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    client = TestClient(create_app(index_settings(tmp_path, ingest_worker_enabled=False)))
    client.post(
        "/ingest/file", files={"file": ("a.md", b"# Hemoglobin\n\nHemoglobin carries oxygen.", "text/markdown")}
    )
    client.post(
        "/ingest/file", files={"file": ("b.md", b"# Bones\n\nBones provide structural support.", "text/markdown")}
    )

    payload = client.get("/retrieve", params={"query": "Hemoglobin carries oxygen", "rag_mode": "hybrid"}).json()

    decisions = {item["chunk_id"]: item["relevance"] for item in payload["results"]}
    assert all(set(decision) == {"accepted", "reasons", "scores"} for decision in decisions.values())
    assert any(decision["accepted"] for decision in decisions.values())
    assert payload["relevance"]["calibration_status"] == "provisional"


# --- Task 11: query expansion, comparison coverage, corrective rewrite ----------------------------------------


def test_expander_keeps_the_original_and_splits_comparisons_into_verbatim_sides():
    from app.retrieval.query_transform import QueryExpander

    expander = QueryExpander()
    question = "So sánh dấu hiệu đột quỵ FAST và nguy cơ tim mạch của tăng huyết áp"

    assert expander.expand(question) == [
        question,
        "dấu hiệu đột quỵ FAST",
        "nguy cơ tim mạch của tăng huyết áp",
    ]
    assert expander.expand("Hemoglobin là gì?") == ["Hemoglobin là gì?"]
    assert expander.expand("Phân biệt insulin nhanh với insulin không tác dụng kéo dài") == [
        "Phân biệt insulin nhanh với insulin không tác dụng kéo dài",
        "insulin nhanh",
        "insulin không tác dụng kéo dài",
    ]
    many = expander.expand("HbA1c là gì? Na+ bình thường bao nhiêu? IL-6 tăng khi nào? Kali 3,5 mmol/L có thấp không?")
    assert len(many) == 4 and many[1] == "HbA1c là gì?"
    assert expander.expand("Compare insulin and glucagon") == ["Compare insulin and glucagon", "insulin", "glucagon"]
    assert expander.expand("   ") == []


def test_multi_query_comparison_cites_evidence_for_both_sides(tmp_path):
    from tests.rag_helpers import index_settings

    service = RAGService(index_settings(tmp_path))
    for index in range(4):
        service.ingest_file(
            f"fast{index}.md",
            f"# FAST {index}\n\nDấu hiệu đột quỵ FAST gồm méo miệng, yếu tay, nói khó ({index}).".encode(),
        )
    service.ingest_file("htn.md", "# Tăng huyết áp\n\nTăng huyết áp làm tăng nguy cơ tim mạch.".encode())

    result = service.chat(
        "So sánh dấu hiệu đột quỵ FAST và nguy cơ tim mạch của tăng huyết áp", rag_mode="multi_query", top_k=3
    )

    sources = {source["title"] for source in result.sources}
    assert "htn" in sources and any(title.startswith("fast") for title in sources)


def test_corrective_rewrite_keeps_entities_numbers_and_negation():
    from app.retrieval.query_transform import RuleBasedQueryTransformer

    transformer = RuleBasedQueryTransformer()

    assert transformer.rewrite("Cho tôi hỏi HbA1c không tăng nghĩa là gì?") == "HbA1c không tăng"
    assert transformer.rewrite("Kali 3,5 mmol/L có thấp không?") == "Kali 3,5 mmol/L thấp không"
    assert transformer.rewrite("insulin glucagon") == ""  # nothing to drop: no retry


def test_corrective_retrieves_at_most_twice():
    from app.rag.corrective_rag import CorrectiveRAG

    retriever = RecordingRetriever({})
    rag = CorrectiveRAG(retriever, FakeTransformer([], rewritten="FAST đột quỵ"), RecordingLLM(), MedicalGuardrails())

    rag.answer("Cho tôi biết FAST?", top_k=2)

    assert len(retriever.calls) <= rag.max_retrievals == 2


def test_expander_recognizes_comparisons_written_without_diacritics():
    from app.retrieval.query_transform import QueryExpander

    question = "So sanh dau hieu dot quy FAST va nguy co tim mach cua tang huyet ap."

    assert QueryExpander().expand(question) == [
        question,
        "dau hieu dot quy FAST",
        "nguy co tim mach cua tang huyet ap",
    ]
    assert QueryExpander().expand("Sự khác biệt giữa insulin và glucagon?")[1:] == ["insulin", "glucagon"]


def test_per_branch_candidates_let_the_reranker_see_each_branchs_best_hit():
    """A cross-language hit ranked first by dense only must reach the reranker even when same-language
    lexical matches (counted by both branches) fill the fused top of the list."""
    from app.rag.rerank_rag import RerankRAG
    from app.retrieval.reranker import LexicalReranker
    from app.safety.medical_guardrails import MedicalGuardrails
    from tests.rag_helpers import make_result

    fused = [
        make_result(f"en{i}", f"english {i}", signals={"dense_rank": float(i + 1), "sparse_rank": float(i)})
        for i in range(1, 30)
    ]
    cross_language = make_result("vi1", "tiếng Việt", signals={"dense_rank": 1.0})
    fused.insert(25, cross_language)  # fused rank 26: outside a fused top-20 cut

    class Retriever:
        def retrieve_candidates(self, question):
            return list(fused)

    fused_policy = RerankRAG(Retriever(), LexicalReranker(), None, MedicalGuardrails(), candidate_k=20)
    per_branch = RerankRAG(
        Retriever(), LexicalReranker(), None, MedicalGuardrails(), candidate_k=20, candidate_policy="per_branch"
    )

    assert "vi1" not in [r.chunk.chunk_id for r in fused_policy.candidates("q", top_k=5)]
    chosen = [r.chunk.chunk_id for r in per_branch.candidates("q", top_k=5)]
    assert "vi1" in chosen and len(chosen) <= 20
    # Fused order is kept among the chosen candidates.
    assert chosen.index("en1") < chosen.index("vi1")
