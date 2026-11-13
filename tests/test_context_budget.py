"""Generation context: an explicit token budget, stable source numbering and bounded parent windows."""

from __future__ import annotations

import pytest

from app.ingestion.tokenization import ByteUpperBoundCounter, HuggingFaceTokenCounter, LexicalTokenCounter
from app.rag.context_builder import ContextBuilder, GenerationContext, create_generation_counter, source_header
from app.retrieval.context_budget import window_around
from tests.rag_helpers import make_result


class Words:
    name = "words"

    def count(self, text):
        return len(text.split())


def _long(chunk_id: str, words: int, marker: str = "") -> object:
    text = " ".join(f"w{index}" for index in range(words))
    if marker:
        middle = words // 2
        tokens = text.split()
        tokens[middle] = marker
        text = " ".join(tokens)
    return make_result(chunk_id, text)


def test_context_builder_returns_empty_for_zero_budget():
    class Counter:
        def count(self, text):
            return len(text.split())

    packed = ContextBuilder(Counter()).pack("Q?", [make_result("c1", "Evidence")], input_budget=0)
    assert packed.items == []
    assert packed.token_count == 0


def test_small_budget_never_overflows_and_counts_what_the_model_sees():
    results = [_long("a", 40), _long("b", 40), _long("c", 40)]

    packed = ContextBuilder(Words(), min_item_tokens=10).pack("Q?", results, input_budget=70)

    rendered = sum(
        Words().count(source_header(index, item) + item.chunk.text) for index, item in enumerate(packed.items, start=1)
    )
    assert packed.token_count == rendered <= 70
    assert packed.budget == 70


def test_numbering_is_contiguous_after_an_item_is_left_out():
    first, too_long, third = make_result("a", "short evidence one"), _long("b", 200), make_result("c", "short three")

    packed = ContextBuilder(Words(), min_item_tokens=500).pack("Q?", [first, too_long, third], input_budget=40)

    assert [item.chunk.chunk_id for item in packed.items] == ["a", "c"]
    assert list(packed.source_map) == ["1", "2"]
    assert packed.source_map["2"]["chunk_id"] == "c"
    assert packed.omitted_ids == ["b"]


def test_trimmed_item_keeps_the_matched_child_and_is_flagged():
    parent = _long("p", 400, marker="KEYEVIDENCE")
    parent.chunk.metadata.extra.update(is_parent=True, matched_child_text="KEYEVIDENCE", matched_child_id="child-1")

    packed = ContextBuilder(Words(), min_item_tokens=10).pack("Q?", [parent], input_budget=60)

    [item] = packed.items
    assert "KEYEVIDENCE" in item.chunk.text
    assert item.chunk.metadata.extra["context_truncated"] is True
    assert "context_truncated" not in parent.chunk.metadata.extra  # input chunk untouched
    entry = packed.source_map["1"]
    assert entry["truncated"] is True and entry["score_scope"] == "child" and entry["matched_child_id"] == "child-1"


def test_source_map_records_revision_page_and_quote():
    result = make_result("c1", "Hemoglobin carries oxygen in red cells.")
    result.chunk.metadata.page_number = 3
    result.chunk.metadata.extra["page_label"] = "iii"

    packed = ContextBuilder(Words()).pack("Q?", [result], input_budget=None)

    entry = packed.source_map["1"]
    assert entry["revision_id"] == "doc-test" and entry["page_number"] == 3 and entry["page_label"] == "iii"
    assert entry["quote"].startswith("Hemoglobin carries oxygen")
    assert entry["score_scope"] == "chunk"
    assert packed.budget is None


def test_window_around_keeps_the_child_within_the_limit():
    text = " ".join(f"w{index}" for index in range(1000))
    start = text.index("w500")
    end = start + len("w500 w501 w502")

    window, cut = window_around(text, start, end, 50, Words())

    assert cut and "w500 w501 w502" in window
    assert Words().count(window) <= 50
    assert window_around("short text", 0, 5, 50, Words()) == ("short text", False)


def test_child_longer_than_the_limit_is_cut_from_its_start():
    text = " ".join(f"w{index}" for index in range(300))

    window, cut = window_around(text, 0, len(text), 20, Words())

    assert cut and window.startswith("w0 ") and Words().count(window) <= 20


def test_generation_counters_say_whether_they_are_exact():
    byte_counter = ByteUpperBoundCounter()

    assert byte_counter.count("Đái tháo đường") == len("Đái tháo đường".encode())
    assert byte_counter.upper_bound and not byte_counter.exact
    assert isinstance(create_generation_counter("auto", "mock"), LexicalTokenCounter)
    assert isinstance(create_generation_counter("auto", "ollama"), ByteUpperBoundCounter)
    assert isinstance(create_generation_counter("hf:Qwen/Qwen3-4B-Instruct-2507", "ollama"), HuggingFaceTokenCounter)
    with pytest.raises(ValueError):
        create_generation_counter("nonsense", "ollama")


def test_generation_budget_subtracts_reserve_margin_and_prompt_overhead():
    class FixedPromptLLM:
        def prompt_overhead(self, question):
            return "system words " * 50 + question

    context = GenerationContext(Words(), context_window=1000, output_reserve=300, safety_margin=50)

    assert context.input_budget(FixedPromptLLM(), "one two") == 1000 - 300 - 50 - (100 + 2)
    assert GenerationContext.unbounded().input_budget(FixedPromptLLM(), "q") is None
    with pytest.raises(ValueError):
        GenerationContext(Words(), context_window=500, output_reserve=400, safety_margin=200)


def test_ollama_prompt_uses_the_same_numbering_and_sends_the_context_window():
    from app.llm.ollama_llm import OllamaLLM

    class Session:
        def post(self, url, json, timeout):
            self.payload = json

            class Response:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {"message": {"content": "Trả lời [1]."}}

            return Response()

    session = Session()
    llm = OllamaLLM("http://ollama.test:11434", session=session, num_ctx=8192)
    first, second = make_result("a", "Alpha evidence."), make_result("b", "Beta evidence.")
    llm.generate("Q?", [first, second])

    user = session.payload["messages"][1]["content"]
    assert session.payload["options"]["num_ctx"] == 8192
    assert source_header(1, first) + first.chunk.text in user
    assert source_header(2, second) + second.chunk.text in user
    assert "Q?" in llm.prompt_overhead("Q?")


def test_chat_reports_the_packed_context_and_numbered_sources(tmp_path):
    from app.rag.service import RAGService
    from tests.rag_helpers import index_settings

    service = RAGService(index_settings(tmp_path))
    service.ingest_file("hb.md", b"# Hemoglobin\n\nHemoglobin carries oxygen in red blood cells.")
    service.ingest_file("o2.md", b"# Oxygen\n\nHemoglobin oxygen saturation is measured by pulse oximetry.")

    result = service.chat("Hemoglobin oxygen?", rag_mode="hybrid", top_k=3)

    assert result.sources and [source["source_id"] for source in result.sources] == list(
        range(1, len(result.sources) + 1)
    )
    assert all(source["quote"] and source["revision_id"] == source["doc_id"] for source in result.sources)
    context = result.context
    assert context["budget"] is not None and context["token_count"] <= context["budget"]
    assert context["counter"] == "lexical" and context["exact"] is False


def test_long_parent_is_windowed_per_parent_after_relevance(tmp_path):
    from app.rag.service import RAGService
    from tests.rag_helpers import index_settings

    settings = index_settings(
        tmp_path, chunk_token_target=60, chunk_token_overlap=10, chunk_token_min=20, parent_context_max_tokens=80
    )
    service = RAGService(settings)
    filler = " ".join(f"Câu đệm số {index} không liên quan." for index in range(120))
    service.ingest_file(
        "notes.md", f"# Bài học\n\n{filler} Hemoglobin vận chuyển oxy trong hồng cầu. {filler}".encode()
    )

    results = service.parent_child_rag.retrieve("Hemoglobin vận chuyển gì?", top_k=2)

    assert results
    counter = service.parent_child_rag.token_counter
    assert all(counter.count(result.chunk.text) <= 80 for result in results)
    assert any("Hemoglobin vận chuyển oxy" in result.chunk.text for result in results)
    assert all(result.chunk.metadata.extra.get("is_parent") for result in results)


def test_unbounded_context_is_the_default_for_injected_rag_classes():
    packed = GenerationContext.unbounded().pack(None, "Q?", [make_result("a", "x " * 5000)])

    assert len(packed.items) == 1 and packed.budget is None


@pytest.mark.parametrize(
    ("model_length", "status"),
    [(262144, "ok"), (4096, "error"), (None, "not_checked")],
)
def test_doctor_compares_the_context_window_with_the_model(model_length, status):
    from unittest.mock import patch

    from app.config import Settings
    from app.runtime import doctor

    class Response:
        def __init__(self, payload, code=200):
            self.payload, self.status_code = payload, code

        def json(self):
            return self.payload

        def raise_for_status(self):
            return None

    settings = Settings(llm_provider="ollama", llm_context_window=8192)
    tags = Response({"models": [{"name": settings.ollama_model}]})
    info = {"qwen3.context_length": model_length} if model_length else {}
    with (
        patch.object(doctor.requests, "get", return_value=tags),
        patch.object(doctor.requests, "post", return_value=Response({"model_info": info})) as post,
    ):
        checks = {check.name: check for check in doctor._check_ollama(settings, probe_models=False)}

    assert post.call_args.args[0].endswith("/api/show")
    assert checks["ollama_context"].status == status
    assert "8192" in checks["ollama_context"].message
