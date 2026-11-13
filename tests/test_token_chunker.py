import itertools
import os
import re

import pytest

from app.ingestion.token_chunker import TokenChunker, split_sentences
from app.ingestion.tokenization import (
    HuggingFaceTokenCounter,
    LexicalTokenCounter,
    TiktokenCounter,
    create_token_counter,
)
from app.retrieval.vector_store import chunk_search_text
from tests.rag_helpers import WordCounter, make_document


def _spans_text(document, chunk) -> str:
    return "\n".join(document.text[span["start"] : span["end"]] for span in chunk.metadata.extra["source_spans"])


def test_chunk_count_matches_tokenizer():
    counter = WordCounter()
    chunks = TokenChunker(counter, target_tokens=20, overlap_tokens=4, min_tokens=5, max_tokens=24).chunk(
        make_document("Enzymes lower activation energy. " * 25)
    )
    assert chunks
    assert all(c.metadata.extra["token_count"] == counter.count(c.text) for c in chunks)
    assert all(c.metadata.extra["indexed_token_count"] <= 24 for c in chunks)


SENTENCES = [f"Sentence {index} has some extra words." for index in range(12)]


def test_overlap_reuses_whole_trailing_sentences_within_budget():
    document = make_document(" ".join(SENTENCES), title="T")
    chunks = TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=8, min_tokens=5, max_tokens=30).chunk(
        document
    )

    assert len(chunks) > 2
    assert chunks[0].metadata.extra["overlap_tokens"] == 0
    for previous, current in itertools.pairwise(chunks):
        previous_sentences = re.findall(r"Sentence \d+ has some extra words\.", previous.text)
        current_sentences = re.findall(r"Sentence \d+ has some extra words\.", current.text)
        assert current_sentences[0] == previous_sentences[-1]
        assert current.metadata.extra["overlap_tokens"] == 6
    for chunk in chunks:
        assert chunk.metadata.extra["indexed_token_count"] <= 30
        assert document.text[chunk.metadata.extra["char_start"] : chunk.metadata.extra["char_end"]] == chunk.text
    assert set(re.findall(r"Sentence \d+", " ".join(c.text for c in chunks))) == {f"Sentence {i}" for i in range(12)}


def test_split_sentences_keeps_decimals_and_abbreviations():
    text = "TS. Nguyễn nói Na+ 135.5 mmol/L là bình thường. Kali giảm, v.v. thì sao? Đúng vậy! Ví dụ e.g. Dr. Smith said so."

    assert split_sentences(text) == [
        "TS. Nguyễn nói Na+ 135.5 mmol/L là bình thường.",
        "Kali giảm, v.v. thì sao?",
        "Đúng vậy!",
        "Ví dụ e.g. Dr. Smith said so.",
    ]


def test_split_sentences_after_units_but_not_after_initials():
    text = "Natri 135 mmol/L. Kali thấp 3.5. Hội chứng A. B. Cushing hiếm. Theo U.S. FDA thì khác. Ghi nhận 3 ca. Bệnh nhân ổn."

    assert split_sentences(text) == [
        "Natri 135 mmol/L.",
        "Kali thấp 3.5.",
        "Hội chứng A. B. Cushing hiếm.",
        "Theo U.S. FDA thì khác.",
        "Ghi nhận 3 ca.",
        "Bệnh nhân ổn.",
    ]


TABLE_ROWS = [f"| Xét nghiệm {index} | {130 + index}.5 | mmol/L |" for index in range(12)]
TABLE_HEAD = "Bảng 1. Giá trị điện giải\n\n| Xét nghiệm | Giá trị | Đơn vị |\n| --- | --- | --- |"


def test_table_is_split_between_rows_and_repeats_caption_and_header():
    document = make_document("# Bảng tham chiếu\n\n" + TABLE_HEAD + "\n" + "\n".join(TABLE_ROWS) + "\n\nKết thúc bảng.")
    chunks = TokenChunker(WordCounter(), target_tokens=60, overlap_tokens=5, min_tokens=10, max_tokens=70).chunk(
        document
    )

    assert len(chunks) > 2
    # Section text starts after the heading's `#` marks.
    source_lines = set(document.text.splitlines()) | {"Bảng tham chiếu"}
    for row in TABLE_ROWS:
        assert sum(row in chunk.text for chunk in chunks) == 1
    for index, chunk in enumerate(chunks):
        assert TABLE_HEAD in chunk.text
        assert all(line in source_lines for line in chunk.text.splitlines())
        assert _spans_text(document, chunk) == chunk.text
        assert chunk.metadata.extra["indexed_token_count"] <= 70
        if index:
            assert chunk.text.startswith(TABLE_HEAD)
            assert chunk.metadata.extra["table_header_repeated"] is True
            assert chunk.metadata.extra["overlap_tokens"] == 0
            assert len(chunk.metadata.extra["source_spans"]) == 2
            assert "char_start" not in chunk.metadata.extra
    assert chunks[-1].text.endswith("Kết thúc bảng.")


def test_list_is_split_between_items_only():
    items = [f"- Mục {index}: dấu hiệu cần theo dõi khi học\n  tiếp tục mô tả mục {index}" for index in range(10)]
    document = make_document("\n".join(items))
    chunks = TokenChunker(WordCounter(), target_tokens=40, overlap_tokens=16, min_tokens=10, max_tokens=50).chunk(
        document
    )

    assert len(chunks) > 2
    for chunk in chunks:
        assert chunk.text.startswith("- Mục")
        assert re.search(r"tiếp tục mô tả mục \d+$", chunk.text)
    assert all(any(item in chunk.text for chunk in chunks) for item in items)


def test_long_sentence_is_split_at_token_offsets_and_always_progresses():
    words = [f"từ{index}" for index in range(100)]
    document = make_document(" ".join(words))
    chunks = TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=4, min_tokens=5, max_tokens=24).chunk(
        document
    )

    assert " ".join(chunk.text for chunk in chunks).split() == words
    assert all(chunk.metadata.extra["indexed_token_count"] <= 24 for chunk in chunks)
    assert all(chunk.metadata.extra["split_by_tokens"] is True for chunk in chunks)
    counts = [chunk.metadata.extra["token_count"] for chunk in chunks]
    assert max(counts) - min(counts) <= 1  # balanced windows, no tiny remainder


def test_short_tail_merges_into_previous_chunk_of_the_section():
    document = make_document(" ".join(SENTENCES[:7]), title="T")
    chunks = TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=0, min_tokens=10, max_tokens=40).chunk(
        document
    )

    assert len(chunks) == 2
    assert chunks[-1].text.endswith(SENTENCES[6])
    assert chunks[-1].metadata.extra["token_count"] == 24


MIXED = (
    "<!-- page:1 -->\n# Natri máu\n\n"
    + " ".join(SENTENCES)
    + "\n\n- Theo dõi natri\n- Theo dõi kali\n\n<!-- page:2 -->\n"
    + TABLE_HEAD
    + "\n"
    + "\n".join(TABLE_ROWS)
    + "\n\n## Kết luận\n\nNatri và kali cần theo dõi."
)


def test_ids_are_deterministic_and_spans_slice_back_to_the_text():
    document = make_document(MIXED)
    chunker = TokenChunker(WordCounter(), target_tokens=40, overlap_tokens=8, min_tokens=10, max_tokens=60)

    first, second = chunker.chunk(document), chunker.chunk(document)

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    for chunk in first:
        extra = chunk.metadata.extra
        assert extra["offset_space"] == "document_text"
        assert _spans_text(document, chunk) == chunk.text
        assert {span["page_number"] for span in extra["source_spans"]} == {chunk.metadata.page_number}
        assert ("char_start" in extra) == (len(extra["source_spans"]) == 1)
        assert extra["chunker_version"] == "token-v1"
        assert extra["token_counter"] == "test-words" and extra["token_counter_revision"] == "1"
    assert {c.metadata.section_title for c in first} == {"Natri máu", "Kết luận"}
    assert {c.metadata.page_number for c in first} == {1, 2}


def test_parents_hold_the_original_section_text_without_overlap_duplication():
    document = make_document(MIXED)
    result = TokenChunker(
        WordCounter(), target_tokens=40, overlap_tokens=8, min_tokens=10, max_tokens=60
    ).chunk_document(document)
    parents = {parent.parent_id: parent for parent in result.parents}

    assert len(parents) == 3
    for parent in parents.values():
        extra = parent.metadata.extra
        assert document.text[extra["char_start"] : extra["char_end"]] == parent.text
    for chunk in result.chunks:
        parent = parents[chunk.metadata.parent_id]
        for span in chunk.metadata.extra["source_spans"]:
            assert document.text[span["start"] : span["end"]] in parent.text
    first_section = next(p for p in parents.values() if p.metadata.page_number == 1)
    assert all(first_section.text.count(sentence) == 1 for sentence in SENTENCES)
    # Overlap repeats a sentence in two chunks; the parent still holds it once.
    assert any(sum(sentence in c.text for c in result.chunks) == 2 for sentence in SENTENCES)


def test_exact_duplicates_are_stored_once_but_near_duplicates_stay():
    document = make_document(
        "<!-- page:1 -->\nNatri máu bình thường là 135-145 mmol/L.\n"
        "<!-- page:2 -->\nNatri máu bình thường là 135-145 mmol/L.\n"
        "<!-- page:3 -->\nNatri máu bình thường là 135-146 mmol/L.\n"
        "<!-- page:4 -->\nNatri máu không bình thường là 135-145 mmol/L.\n"
    )
    result = TokenChunker(LexicalTokenCounter()).chunk_document(document)

    assert [c.metadata.page_number for c in result.chunks] == [1, 3, 4]
    occurrences = result.chunks[0].metadata.extra["source_occurrences"]
    assert [occurrence["page_number"] for occurrence in occurrences] == [2]
    span = occurrences[0]["source_spans"][0]
    assert document.text[span["start"] : span["end"]] == result.chunks[0].text
    assert result.report.duplicates_merged == 1


def test_short_definition_is_kept_and_flagged():
    document = make_document(
        "# Định nghĩa\n\nHạ natri máu là natri dưới 135 mmol/L.\n\n# Nguyên nhân\n\n" + "Mất nước kéo dài. " * 200
    )
    chunks = TokenChunker(LexicalTokenCounter()).chunk(document)

    definition = [c for c in chunks if c.metadata.section_title == "Định nghĩa"]
    assert [c.text for c in definition] == ["Định nghĩa\n\nHạ natri máu là natri dưới 135 mmol/L."]
    assert definition[0].metadata.extra["short_semantic_unit"] is True
    assert all(c.metadata.extra["indexed_token_count"] <= 640 for c in chunks)
    assert not any(
        c.metadata.extra.get("short_semantic_unit") for c in chunks if c.metadata.section_title != "Định nghĩa"
    )


def test_long_title_prefix_is_cut_and_reported_but_body_is_not():
    title = " ".join(f"word{index}" for index in range(50))
    document = make_document("Short body sentence here.", title=title)
    [chunk] = TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=4, min_tokens=5, max_tokens=24).chunk(
        document
    )

    assert chunk.text == "Short body sentence here."
    assert chunk.metadata.extra["index_prefix"] == "word0 word1 word2 word3 word4 word5"
    assert chunk.metadata.extra["index_prefix_truncated"] is True
    assert chunk_search_text(chunk).startswith("word0 word1") and "word49" not in chunk_search_text(chunk)
    assert chunk.metadata.extra["indexed_token_count"] == WordCounter().count(chunk_search_text(chunk)) <= 24


def test_symbol_only_sections_are_dropped_and_counted():
    document = make_document("# Ghi chú\n\nNội dung thật về natri.\n\n<!-- page:2 -->\n---\n\n***")
    result = TokenChunker(LexicalTokenCounter()).chunk_document(document)

    assert [c.text for c in result.chunks] == ["Ghi chú\n\nNội dung thật về natri."]
    assert result.report.empty_dropped == 1


def test_page_provenance_is_attached_but_not_the_report():
    document = make_document(
        "<!-- page:1 -->\nNội dung OCR về natri.",
        source_type="pdf",
        metadata={
            "extraction": {
                "pages": [
                    {
                        "page_number": 1,
                        "methods": ["ocr"],
                        "metrics": {"ocr_confidence": 0.42},
                        "page_label": "iv",
                    }
                ]
            }
        },
    )
    [chunk] = TokenChunker(LexicalTokenCounter()).chunk(document)

    assert chunk.metadata.extra["extraction_method"] == "ocr"
    assert chunk.metadata.extra["ocr_confidence"] == 0.42
    assert chunk.metadata.extra["page_label"] == "iv"
    assert "extraction" not in chunk.metadata.extra


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_tokens": 0},
        {"min_tokens": 600},
        {"target_tokens": 700},
        {"overlap_tokens": 500},
        {"overlap_tokens": -1},
    ],
)
def test_invalid_budgets_are_rejected(overrides):
    with pytest.raises(ValueError):
        TokenChunker(LexicalTokenCounter(), **overrides)


def test_lexical_counter_offsets_match_its_count():
    counter = LexicalTokenCounter()
    text = "Na+ 135.5 mmol/L; không"

    offsets = counter.offsets(text)

    assert [text[start:end] for start, end in offsets] == ["Na", "+", "135", ".", "5", "mmol", "/", "L", ";", "không"]
    assert counter.count(text) == len(offsets)
    assert (counter.revision, counter.special_tokens) == ("1", 0)


def test_tiktoken_counter_offsets_use_decoded_positions():
    class FakeEncoder:
        def encode(self, text, disallowed_special=()):
            return [1, 2, 3]

        def decode_with_offsets(self, tokens):
            return "Natri máu", [0, 3, 5]

    counter = TiktokenCounter("cl100k_base")
    counter._encoder = FakeEncoder()

    assert counter.offsets("Natri máu") == [(0, 3), (3, 5), (5, 9)]
    assert counter.revision == "cl100k_base"


class FakeHFTokenizer:
    is_fast = True

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False, verbose=True):
        assert add_special_tokens is False
        spans = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]
        encoded = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            encoded["offset_mapping"] = spans
        return encoded

    def num_special_tokens_to_add(self, pair=False):
        return 2


def test_embedding_counter_uses_fast_tokenizer_offsets_and_special_tokens():
    counter = HuggingFaceTokenCounter("BAAI/bge-m3", tokenizer=FakeHFTokenizer())

    assert counter.name == "hf:BAAI/bge-m3"
    assert counter.count("Natri máu.") == 3
    assert counter.offsets("Natri máu.") == [(0, 5), (6, 9), (9, 10)]
    assert counter.special_tokens == 2
    assert counter.revision


def test_embedding_counter_is_created_lazily_from_the_factory():
    counter = create_token_counter("embedding", model_name="not/downloaded")

    assert isinstance(counter, HuggingFaceTokenCounter)
    assert counter.name == "hf:not/downloaded"
    with pytest.raises(ValueError):
        create_token_counter("embedding")


@pytest.mark.skipif(os.getenv("MODELS_LIVE") != "1", reason="set MODELS_LIVE=1 with a cached BGE-M3 tokenizer")
def test_live_bge_m3_tokenizer_offsets_and_no_truncation():
    counter = HuggingFaceTokenCounter(os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"), local_files_only=True)
    text = "Hạ natri máu là natri < 135 mmol/L; IL-6 và beta-blocker. " * 120

    offsets = counter.offsets(text)
    chunks = TokenChunker(counter).chunk(make_document(text, title="Bài giảng điện giải"))

    assert len(offsets) == counter.count(text)
    assert all(0 <= start <= end <= len(text) for start, end in offsets)
    assert counter.special_tokens == 2
    for chunk in chunks:
        indexed = counter.count(chunk_search_text(chunk)) + counter.special_tokens
        assert chunk.metadata.extra["indexed_token_count"] == indexed <= 640


def test_block_larger_than_target_is_split_even_when_the_maximum_would_allow_it():
    document = make_document("# Ghi chú\n\n" + " ".join(SENTENCES), title="T")
    chunks = TokenChunker(WordCounter(), target_tokens=20, overlap_tokens=0, min_tokens=10, max_tokens=200).chunk(
        document
    )

    assert len(chunks) > 3
    assert all(chunk.metadata.extra["indexed_token_count"] <= 20 for chunk in chunks)


def test_exact_recount_keeps_chunks_under_the_maximum_for_non_additive_tokenizers():
    class NewlineCounter(WordCounter):
        name = "words-and-newlines"

        def offsets(self, text):
            return [(m.start(), m.end()) for m in re.finditer(r"\S+|\n", text)]

    # Four-token items: the packer's sum (4 x 4 = 16) fits, but the joined text adds three newline tokens.
    items = [f"- mục{index} cần học" for index in range(10)]
    document = make_document("\n".join(items), title="T")
    chunks = TokenChunker(NewlineCounter(), target_tokens=20, overlap_tokens=0, min_tokens=1, max_tokens=20).chunk(
        document
    )

    assert all(
        c.metadata.extra["indexed_token_count"] == NewlineCounter().count(chunk_search_text(c)) <= 20 for c in chunks
    )
    assert all(sum(item in c.text for c in chunks) == 1 for item in items)
    assert len(chunks) == 4  # a piece moved out of a full chunk starts the next one, not a chunk of its own
