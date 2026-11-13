import pytest
from fastapi.testclient import TestClient

from app.agent.schemas import AgentRequest
from app.agent.service import AgentService
from app.config import Settings
from app.main import create_app
from app.rag.service import RAGService
from app.safety.policy import MEDICAL_DISCLAIMER


def service(tmp_path):
    return RAGService(Settings(data_dir=tmp_path, index_path=tmp_path / "v.json", metadata_db_path=tmp_path / "m.db"))


def test_agent_answers_with_real_retrieved_sources_and_verified_claims(tmp_path):
    rag = service(tmp_path)
    rag.ingest_file("blood.md", "# Hemoglobin\n\nHemoglobin vận chuyển oxy trong hồng cầu.".encode())
    response = AgentService(rag).run(AgentRequest(question="Hemoglobin có vai trò gì?"))
    assert response.trace.status == "completed"
    assert response.sources
    assert "Hemoglobin vận chuyển oxy" in response.answer
    assert MEDICAL_DISCLAIMER in response.answer
    assert response.trace.tool_call_count == 2
    assert response.trace.budget["used_context_tokens"] <= response.trace.budget["max_context_tokens"]


def test_emergency_precedes_planner_and_tools(tmp_path):
    class NeverPlanner:
        def plan(self, question):
            pytest.fail("planner must not run for emergency")

    response = AgentService(service(tmp_path), planner=NeverPlanner()).run(
        AgentRequest(question="Tôi bị đau ngực và khó thở")
    )
    assert response.safety_warning == "emergency"
    assert response.trace.status == "blocked"
    assert response.trace.tool_results == []
    assert "cấp cứu" in response.answer


def test_comparison_uses_two_queries_then_compare_and_summarize(tmp_path):
    rag = service(tmp_path)
    rag.ingest_file("blood.md", b"# Hemoglobin\n\nHemoglobin carries oxygen.")
    rag.ingest_file("cells.md", b"# Platelets\n\nPlatelets form a clot.")
    response = AgentService(rag).run(AgentRequest(question="So sánh Hemoglobin và Platelets"))
    assert response.trace.status == "completed"
    assert len(response.trace.tool_results) == 4
    assert {source.title for source in response.sources} == {"blood", "cells"}
    assert "Hemoglobin" in response.answer and "Platelets" in response.answer


def test_invalid_budget_stops_before_any_tool(tmp_path):
    response = AgentService(service(tmp_path)).run(AgentRequest(question="Hemoglobin là gì?", max_tool_calls=1))
    assert response.trace.status == "blocked"
    assert response.trace.tool_call_count == 0
    assert not response.sources


def test_empty_context_abstains_and_has_no_sources(tmp_path):
    response = AgentService(service(tmp_path)).run(AgentRequest(question="Hemoglobin là gì?"))
    assert response.trace.status == "completed"
    assert not response.sources
    assert "Tôi chưa tìm thấy" in response.answer
    assert MEDICAL_DISCLAIMER in response.answer


def test_no_cross_run_evidence_leakage(tmp_path):
    rag = service(tmp_path)
    doc = rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    agent = AgentService(rag)
    first = agent.run(AgentRequest(question="Hemoglobin?"))
    rag.delete_document(doc.doc_id)
    second = agent.run(AgentRequest(question="Hemoglobin?"))
    assert first.sources
    assert second.sources == []
    assert second.trace.evidence_ids == []
    assert first.trace.trace_id != second.trace.trace_id


def test_agent_endpoint_and_legacy_chat_work_independently(tmp_path):
    settings = Settings(data_dir=tmp_path, index_path=tmp_path / "v.json", metadata_db_path=tmp_path / "m.db")
    client = TestClient(create_app(settings))
    client.post("/ingest/file", files={"file": ("blood.md", b"Hemoglobin carries oxygen.", "text/markdown")})
    result = client.post("/agent/run", json={"question": "Hemoglobin?"})
    assert result.status_code == 200
    assert result.json()["trace"]["status"] == "completed"
    assert result.json()["sources"]
    assert client.post("/chat", json={"question": "Hemoglobin?"}).status_code == 200
    assert client.post("/agent/run", json={"question": "   "}).status_code == 422
    assert client.post("/agent/run", json={"question": "q", "tools": ["shell"]}).status_code == 422


def test_pii_is_removed_from_trace_before_planning(tmp_path):
    response = AgentService(service(tmp_path)).run(AgentRequest(question="Hemoglobin? email student@example.com"))
    assert "student@example.com" not in response.model_dump_json()


def test_comparison_with_one_missing_topic_abstains(tmp_path):
    rag = service(tmp_path)
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    response = AgentService(rag).run(AgentRequest(question="So sánh Hemoglobin và Zebracofactor"))
    assert response.sources == []
    assert "Tôi chưa tìm thấy" in response.answer


def test_repeated_evidence_with_small_context_budget_stays_bounded(tmp_path):
    rag = service(tmp_path)
    rag.ingest_file("blood.md", ("# Hemoglobin\n\n" + "Hemoglobin carries oxygen in red blood cells. " * 60).encode())
    response = AgentService(rag).run(AgentRequest(question="So sánh Hemoglobin và Hemoglobin", max_context_tokens=500))
    assert response.trace.status == "completed"
    assert response.trace.budget["used_context_tokens"] <= 500


def test_unknown_llm_citations_abstain_and_raw_draft_is_not_exposed(tmp_path):
    class BadLLM:
        def generate(self, question, contexts):
            return "2. Giải thích chi tiết\nVitamin D cures insomnia [999]\n3. Nguồn đã dùng"

    rag = service(tmp_path)
    rag.llm = BadLLM()
    rag.ingest_file("blood.md", b"Hemoglobin carries oxygen.")
    response = AgentService(rag).run(AgentRequest(question="Hemoglobin?"))
    assert response.sources == []
    assert "Tôi chưa tìm thấy" in response.answer
    assert "cures insomnia" not in response.model_dump_json()
    assert "draft_verification_failed" in response.trace.errors
