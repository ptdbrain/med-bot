import pytest

from app.nlp_basics.attention import causal_attention, scaled_dot_product_attention
from app.nlp_basics.tfidf import TfidfVectorizer, cosine_similarity
from app.nlp_basics.tokenizer import Vocabulary


def test_tokenizer_and_vocabulary_round_trip_unknown_tokens():
    vocab = Vocabulary.build([["the", "cat"], ["the", "dog"]])
    ids = vocab.encode(["the", "fox"])
    assert vocab.decode(ids) == ["the", "<unk>"]
    assert vocab.pad_id != vocab.unk_id


def test_tfidf_downweights_terms_shared_by_all_documents():
    vectorizer = TfidfVectorizer().fit(["heart rhythm", "heart anatomy", "lung anatomy"])
    vectors = vectorizer.transform(["heart rhythm", "lung anatomy"])
    assert vectorizer.idf_["heart"] < vectorizer.idf_["rhythm"]
    assert cosine_similarity(vectors[0], vectors[1]) == pytest.approx(0.0)


def test_scaled_attention_normalizes_rows_and_causal_attention_hides_future_tokens():
    q = [[1.0, 0.0], [0.0, 1.0]]
    result = scaled_dot_product_attention(q, q, q)
    assert all(sum(row) == pytest.approx(1.0) for row in result.weights)
    causal = causal_attention(q, q, q)
    assert causal.weights[0][1] == 0.0
    assert causal.weights[1][0] > 0.0
    assert len(causal.output) == 2
