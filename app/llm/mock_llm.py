from __future__ import annotations

from app.llm.base import LLMProvider
from app.safety.policy import MEDICAL_DISCLAIMER
from app.schemas.answer import AnswerDraft, CitedClaim, GenerationResult
from app.schemas.document import SearchResult

INSUFFICIENT_CONTEXT_MESSAGE = "Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp."


class MockLLM(LLMProvider):
    """Deterministic offline answer generator for portfolio demo and tests."""

    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return (
                f"{INSUFFICIENT_CONTEXT_MESSAGE}\n\n"
                "Nguồn đã dùng: Không có nguồn phù hợp.\n\n"
                f"Cảnh báo y tế: {MEDICAL_DISCLAIMER}"
            )

        source_lines: list[str] = []
        explanation_lines: list[str] = []
        for index, result in enumerate(contexts, start=1):
            text = " ".join(result.chunk.text.split())
            snippet = text[:420] + ("..." if len(text) > 420 else "")
            explanation_lines.append(f"[{index}] {snippet}")
            metadata = result.chunk.metadata
            location = metadata.section_title or metadata.title
            source_lines.append(f"[{index}] {metadata.title} - {location} ({metadata.source_path})")

        short_answer = (
            "Ở mức học tập, thông tin trong tài liệu gợi ý rằng câu trả lời nên dựa trên "
            f"{len(contexts)} nguồn được truy xuất liên quan đến câu hỏi."
        )
        return (
            "1. Câu trả lời ngắn gọn:\n"
            f"{short_answer}\n\n"
            "2. Giải thích chi tiết:\n"
            + "\n".join(explanation_lines)
            + "\n\n3. Nguồn đã dùng:\n"
            + "\n".join(source_lines)
            + "\n\n4. Cảnh báo y tế:\n"
            + MEDICAL_DISCLAIMER
        )

    def generate_structured(self, question: str, contexts: list[SearchResult], *, errors=None) -> GenerationResult:
        """Extractive draft: whole sentences quoted from each source, citing it; document labels like [3] are
        neutralized. The short answer quotes the first source's first sentence."""
        claims = []
        for index, result in enumerate(contexts, start=1):
            quote = _leading_sentences(result.chunk.text, limit=420)
            if quote:
                claims.append(CitedClaim(quote, [str(index)]))
        short = f"{claims[0].text} [1]" if claims else ""
        return GenerationResult(AnswerDraft(short, "", claims), "stop", {}, None)


def _leading_sentences(text: str, *, limit: int) -> str:
    """The first sentences of one contiguous block of a source (prose first, else table data rows), at most
    `limit` characters unless the first sentence alone is longer. Quoted verbatim, never stitched across
    headings or table rules, so the extractive verifier can check them."""
    import re

    from app.ingestion.token_chunker import split_sentences
    from app.rag.answer_validation import neutralize_citations

    blocks: list[list[str]] = [[]]
    for line in neutralize_citations(text).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "<!--", ">")) or re.fullmatch(r"\|[\s|:-]+\|", stripped):
            blocks.append([])
        else:
            blocks[-1].append(stripped)
    blocks = [block for block in blocks if block]
    prose = [b for b in blocks if not b[0].startswith("|") and (len(" ".join(b).split()) >= 8 or b[-1][-1] in ".!?:")]
    tables = [b for b in blocks if b[0].startswith("|")]
    chosen = prose[0] if prose else (tables[-1] if tables else (blocks[0] if blocks else []))
    picked: list[str] = []
    for sentence in split_sentences(" ".join(chosen)):
        if picked and len(" ".join([*picked, sentence])) > limit:
            break
        picked.append(sentence)
    return " ".join(picked).strip()
