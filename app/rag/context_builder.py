"""Pack selected evidence into the generator's input budget and number it for citation.

Budget = context window − output reserve − safety margin − everything else in the prompt (system prompt,
instructions, question). Each source costs its header plus its text, counted with the *generator's* counter (not
the embedding tokenizer). An inexact counter is reported as such: `utf8-bytes` is a guaranteed upper bound for
byte-level BPE models, `lexical` only an approximation. Items that do not fit are trimmed to a window around their
matched child when enough room is left, otherwise left out; numbers are assigned after packing (1..n, contiguous)
and do not change during generation or repair. Separators between blocks are covered by the safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from app.ingestion.tokenization import (
    ByteUpperBoundCounter,
    HuggingFaceTokenCounter,
    LexicalTokenCounter,
    TiktokenCounter,
    TokenCounter,
)
from app.llm.base import source_header
from app.observability import tracing
from app.retrieval.context_budget import anchor_span, window_around
from app.schemas.document import Chunk, SearchResult

__all__ = ["ContextBuilder", "GenerationContext", "PackedContext", "create_generation_counter", "source_header"]

QUOTE_CHARS = 300


@dataclass(frozen=True)
class PackedContext:
    items: list[SearchResult]
    token_count: int
    source_map: dict[str, dict]
    omitted_ids: list[str] = field(default_factory=list)
    budget: int | None = None
    counter: str = "unknown"
    exact: bool = False
    upper_bound: bool = False

    def to_dict(self) -> dict:
        return {
            "token_count": self.token_count,
            "budget": self.budget,
            "counter": self.counter,
            "exact": self.exact,
            "upper_bound": self.upper_bound,
            "omitted_ids": list(self.omitted_ids),
            "sources": dict(self.source_map),
        }


def create_generation_counter(spec: str, llm_provider: str) -> TokenCounter:
    """`auto` (bytes for real generators, lexical for the mock), `bytes`, `lexical`, `tiktoken[:enc]`, `hf:<model>`."""
    spec = spec.strip()
    if spec == "auto":
        spec = "lexical" if llm_provider.strip().lower() == "mock" else "bytes"
    if spec == "bytes":
        return ByteUpperBoundCounter()
    if spec == "lexical":
        return LexicalTokenCounter()
    if spec.startswith("tiktoken"):
        _, _, encoding = spec.partition(":")
        return TiktokenCounter(encoding or "cl100k_base")
    if spec.startswith("hf:") and spec[3:]:
        return HuggingFaceTokenCounter(spec[3:])
    raise ValueError(f"LLM_TOKEN_COUNTER='{spec}' is invalid. Use auto, bytes, lexical, tiktoken[:enc] or hf:<model>.")


def _anchor(result: SearchResult) -> tuple[int, int]:
    text = result.chunk.text
    child = result.chunk.metadata.extra.get("matched_child_text") or ""
    return anchor_span(text, child)


def _trimmed(result: SearchResult, text: str, tokens: int) -> SearchResult:
    extra = {**result.chunk.metadata.extra, "context_truncated": True, "context_tokens": tokens}
    chunk = Chunk(result.chunk.chunk_id, text, replace(result.chunk.metadata, extra=extra))
    return SearchResult(chunk, result.score, dict(result.signals))


def _source_entry(result: SearchResult, truncated: bool) -> dict:
    metadata = result.chunk.metadata
    extra = metadata.extra
    return {
        "chunk_id": result.chunk.chunk_id,
        "doc_id": metadata.doc_id,
        "revision_id": metadata.doc_id,
        "title": metadata.title,
        "source_path": metadata.source_path,
        "page_number": metadata.page_number,
        "page_label": extra.get("page_label"),
        "section_title": metadata.section_title,
        "quote": " ".join(result.chunk.text.split())[:QUOTE_CHARS],
        "truncated": truncated,
        "score": result.score,
        # A parent inherits its matched child's retrieval score; the score is not evidence for the whole parent.
        "score_scope": "child" if extra.get("is_parent") else "chunk",
        "matched_child_id": extra.get("matched_child_id"),
    }


class ContextBuilder:
    def __init__(self, counter: TokenCounter, *, min_item_tokens: int = 48) -> None:
        self.counter = counter
        self.min_item_tokens = min_item_tokens

    def pack(self, query: str, results: list[SearchResult], *, input_budget: int | None) -> PackedContext:
        items: list[SearchResult] = []
        source_map: dict[str, dict] = {}
        omitted: list[str] = []
        used = 0
        for result in results:
            if input_budget is not None and input_budget <= 0:
                omitted.append(result.chunk.chunk_id)
                continue
            index = len(items) + 1
            header = source_header(index, result)
            cost = self.counter.count(header + result.chunk.text)
            chosen, truncated = result, False
            if input_budget is not None and used + cost > input_budget:
                room = input_budget - used - self.counter.count(header)
                window = ""
                if room >= self.min_item_tokens:
                    start, end = _anchor(result)
                    window, _ = window_around(result.chunk.text, start, end, room, self.counter)
                cost = self.counter.count(header + window) if window else 0
                if not window or used + cost > input_budget:
                    omitted.append(result.chunk.chunk_id)
                    continue
                chosen, truncated = _trimmed(result, window, self.counter.count(window)), True
            items.append(chosen)
            source_map[str(index)] = _source_entry(chosen, truncated)
            used += cost
        return PackedContext(
            items=items,
            token_count=used,
            source_map=source_map,
            omitted_ids=omitted,
            budget=input_budget,
            counter=getattr(self.counter, "name", type(self.counter).__name__),
            exact=bool(getattr(self.counter, "exact", False)),
            upper_bound=bool(getattr(self.counter, "upper_bound", False)),
        )


class GenerationContext:
    """The request's input budget for a generator, and packing into it."""

    def __init__(
        self,
        counter: TokenCounter,
        *,
        context_window: int | None = None,
        output_reserve: int = 0,
        safety_margin: int = 0,
        min_item_tokens: int = 48,
        verifier=None,
        support_policy: str = "strict",
        sanitize_sources: bool = True,
    ) -> None:
        if support_policy not in {"strict", "lenient"}:
            raise ValueError("support_policy must be strict or lenient")
        if context_window is not None and context_window - output_reserve - safety_margin < 256:
            raise ValueError("The context window must leave at least 256 tokens after the output reserve and margin.")
        self.counter = counter
        self.context_window = context_window
        self.output_reserve = output_reserve
        self.safety_margin = safety_margin
        self.builder = ContextBuilder(counter, min_item_tokens=min_item_tokens)
        # How generated answers are checked against the packed sources (Task 13); None = not verified.
        self.verifier = verifier
        self.support_policy = support_policy
        # Drop sentences that address the assistant (indirect prompt injection) before packing.
        self.sanitize_sources = sanitize_sources

    @classmethod
    def unbounded(cls, verifier=None) -> GenerationContext:
        """No window (injected RAG classes in tests); numbering and source maps still apply."""
        return cls(LexicalTokenCounter(), verifier=verifier)

    def input_budget(self, llm, question: str) -> int | None:
        if self.context_window is None:
            return None
        overhead = getattr(llm, "prompt_overhead", None)
        fixed = overhead(question) if callable(overhead) else question
        return max(0, self.context_window - self.output_reserve - self.safety_margin - self.counter.count(fixed))

    @tracing.traced("pack")
    def pack(self, llm, question: str, results: list[SearchResult]) -> PackedContext:
        return self.builder.pack(question, results, input_budget=self.input_budget(llm, question))
