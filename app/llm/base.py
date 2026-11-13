from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.document import SearchResult


class LLMUnavailable(RuntimeError):
    """The generator could not be reached or failed; not the same as an answer the documents cannot support."""


def source_header(index: int, result: SearchResult) -> str:
    """How source `[index]` is introduced to the model; context budgets count exactly this text."""
    metadata = result.chunk.metadata
    location = metadata.section_title or metadata.title
    if metadata.page_number is not None:
        location = f"{location}, trang {metadata.page_number}"
    return f"[{index}] {metadata.title} - {location}\n"


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, question: str, contexts: list[SearchResult]) -> str:
        raise NotImplementedError

    def prompt_overhead(self, question: str) -> str:
        """Everything sent besides the source blocks (system prompt, instructions, the question)."""
        return question

    def generate_structured(self, question: str, contexts: list[SearchResult], *, errors: list[str] | None = None):
        """A draft (short answer + cited claims). The default adapter parses the legacy text `generate()`."""
        from app.rag.answer_validation import parse_text_answer

        return parse_text_answer(self.generate(question, contexts))
