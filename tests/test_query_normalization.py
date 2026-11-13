"""Query normalization: one dense form that keeps the question as written, one folded sparse form for BM25."""

from __future__ import annotations

import unicodedata

import pytest

from app.retrieval.query_normalizer import normalize_query, sparse_tokens


def test_query_preserves_entities_and_numbers():
    query = "HbA1c 6.5%, Na+ 135 mmol/L, IL-6 không tăng"
    result = normalize_query(query)
    assert result.dense_text == query
    assert "khong" in result.sparse_text
    assert "135" in result.sparse_text


def test_dense_text_is_precomposed_unicode_and_never_rewritten():
    decomposed = unicodedata.normalize("NFD", "Đái tháo đường type 2 không   kiểm soát?")

    result = normalize_query(decomposed)

    assert result.dense_text == "Đái tháo đường type 2 không kiểm soát?"
    assert unicodedata.is_normalized("NFC", result.dense_text)
    assert result.original == decomposed
    assert (
        normalize_query("Đái tháo đường").sparse_text
        == normalize_query(unicodedata.normalize("NFD", "Đái tháo đường")).sparse_text
    )


def test_sparse_form_folds_vietnamese_diacritics():
    accented = sparse_tokens("Đái tháo đường và huyết áp")
    plain = sparse_tokens("dai thao duong va huyet ap")

    assert accented == plain == ["dai", "thao", "duong", "va", "huyet", "ap"]


@pytest.mark.parametrize(
    ("text", "compound"),
    [
        ("IL-6 tăng trong viêm", "il6"),
        ("COVID-19 test", "covid19"),
        ("Na+ máu", "na+"),
        ("Ca2+ ion", "ca2+"),
        ("Cl- trong huyết tương", "cl-"),
        ("Kali 3,5 mmol/L", "3.5"),
        ("Kali 3.5 mmol/L", "3.5"),
        ("Glucose 7,0 mg/dL", "mg/dl"),
    ],
)
def test_entities_numbers_and_units_get_compound_tokens(text, compound):
    tokens = sparse_tokens(text)

    assert compound in tokens
    # The plain word pieces stay too, so "IL6" or "IL 6" in a document still matches.
    assert all(piece in tokens for piece in ("il", "6")) if compound == "il6" else True


def test_hyphenated_words_and_negation_are_not_mangled():
    tokens = sparse_tokens("non-steroidal anti-inflammatory, không dùng")

    assert "on-" not in tokens and "non-" not in tokens
    assert "khong" in tokens and "dung" in tokens
    assert "nonsteroidal" not in tokens  # only letter+digit codes are joined


def test_numbers_signs_and_case_survive_in_entities():
    result = normalize_query("HbA1c và IL-6, Na+ 135")

    assert result.entities == ("HbA1c", "IL-6", "Na+", "135")


@pytest.mark.parametrize(
    ("query", "language"),
    [
        ("Huyết áp cao là gì?", "vi"),
        ("huyet ap cao la gi", "vi"),
        ("What causes hypertension?", "en"),
        ("Glycolysis là gì?", "vi"),
        ("What is huyết áp?", "mixed"),
        ("HbA1c", "unknown"),
    ],
)
def test_language_is_reported_but_never_blocks_retrieval(query, language):
    result = normalize_query(query)

    assert result.language == language
    assert result.sparse_text  # every language still produces sparse terms


def test_empty_query_is_empty_not_an_error():
    result = normalize_query("   ")

    assert result.dense_text == "" and result.sparse_text == "" and result.entities == ()


def test_every_dense_search_receives_precomposed_text(tmp_path):
    import unicodedata

    from app.rag.service import RAGService
    from tests.rag_helpers import index_settings

    service = RAGService(index_settings(tmp_path))
    service.ingest_file("dtd.md", "Đái tháo đường type 2.".encode())
    seen: list[str] = []
    original = service.vector_store.store.search

    def spy(query, top_k=5, min_score=0.0):
        seen.append(query)
        return original(query, top_k=top_k, min_score=min_score)

    service.vector_store.store.search = spy
    decomposed = unicodedata.normalize("NFD", "Đái tháo đường là gì?")
    for mode in ("naive", "hybrid"):
        service.retrieve(decomposed, rag_mode=mode)
        service.chat(decomposed, rag_mode=mode)

    assert seen and all(unicodedata.is_normalized("NFC", query) for query in seen)
