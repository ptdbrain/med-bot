import pytest

from app.nlp_lab.encoders import DenseTextEncoder, SparseTextEncoder


class P:
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(texts)
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, t):
        return [float(len(t)), 1.0]


def test_sparse_encoder_shape_and_zero():
    e = SparseTextEncoder().fit(["alpha beta", "beta"])
    x = e.encode_documents(["alpha", "zzz"])
    assert x.shape == (2, 2)
    assert x[1] == [0.0, 0.0]


def test_dense_adapter_batches_and_errors():
    p = P()
    e = DenseTextEncoder(p)
    assert e.encode_documents(["a", "bb"]) == [[1.0, 1.0], [2.0, 1.0]]
    assert p.calls == [["a", "bb"]]

    class Bad:
        def embed_documents(self, t):
            raise RuntimeError("boom")

        def embed_query(self, t):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        DenseTextEncoder(Bad()).encode_documents(["x"])
