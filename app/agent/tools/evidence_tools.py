from __future__ import annotations

from app.agent.schemas import ToolResult
from app.agent.tools.base import AgentTool
from app.retrieval.relevance import meaningful_query_terms


class CompareSourcesTool(AgentTool):
    name = "compare_sources"

    def run(self, arguments, context):
        ids = list(dict.fromkeys(arguments["source_ids"]))
        if set(ids) - set(context.evidence):
            return ToolResult(step_id=context.step_id, tool_name=self.name, ok=False, error_code="unknown_evidence")
        question = arguments.get("question", "")
        question = __import__("re").sub(r"^(?:so sánh|so sanh|compare)\s+", "", question, flags=__import__("re").I)
        question = __import__("re").sub(
            r"\s+(?:và|va|với|voi|and|versus|vs\.?)\s+", " ", question, flags=__import__("re").I
        )
        query_terms = meaningful_query_terms(question)
        evidence_terms = (
            set().union(*(meaningful_query_terms(context.evidence[key].text) for key in ids)) if ids else set()
        )
        if query_terms and not query_terms.issubset(evidence_terms):
            return ToolResult(
                step_id=context.step_id, tool_name=self.name, ok=False, error_code="insufficient_comparison_evidence"
            )
        terms = {key: meaningful_query_terms(context.evidence[key].text) for key in ids}
        common = sorted(set.intersection(*terms.values()))[:20] if terms else []
        rows = [
            {
                "chunk_id": key,
                "title": context.evidence[key].metadata.title,
                "excerpt": context.evidence[key].text[:600],
            }
            for key in ids
        ]
        return ToolResult(
            step_id=context.step_id,
            tool_name=self.name,
            ok=True,
            source_ids=ids,
            observation={
                "sources": rows,
                "shared_terms": common,
                "method": "source excerpts and lexical overlap, not clinical comparison",
            },
        )


class SummarizeEvidenceTool(AgentTool):
    name = "summarize_evidence"
    timeout_seconds = 20.0

    def __init__(self, llm):
        self.llm = llm

    def run(self, arguments, context):
        ids = list(dict.fromkeys(arguments["evidence_ids"]))
        if set(ids) - set(context.evidence):
            return ToolResult(step_id=context.step_id, tool_name=self.name, ok=False, error_code="unknown_evidence")
        if not ids:
            return ToolResult(
                step_id=context.step_id,
                tool_name=self.name,
                ok=True,
                observation={"summary": "", "ordered_source_ids": []},
            )
        selected = [context.evidence[key].to_search_result() for key in ids]
        answer = self.llm.generate(arguments["question"], selected)
        return ToolResult(
            step_id=context.step_id,
            tool_name=self.name,
            ok=True,
            source_ids=ids,
            observation={
                "summary": str(answer)[: min(context.max_result_chars, arguments["max_tokens"] * 4)],
                "ordered_source_ids": ids,
            },
        )
