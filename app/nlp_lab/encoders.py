from __future__ import annotations

import math
import re
from collections import Counter


class FeatureMatrix(list):
    @property
    def shape(self):
        return (len(self), len(self[0]) if self else 0)

    def tolist(self):
        return [list(x) for x in self]


class SparseTextEncoder:
    def __init__(self):
        self.vocab = []
        self.idf = {}

    def fit(self, texts):
        docs = [set(self._tok(x)) for x in texts]
        self.vocab = sorted(set().union(*docs) if docs else set())
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + sum(t in d for d in docs))) + 1 for t in self.vocab}
        return self

    def _tok(self, s):
        return re.findall(r"\w+", str(s).casefold(), flags=re.UNICODE)

    def _encode(self, texts):
        out = FeatureMatrix()
        for s in texts:
            c = Counter(self._tok(s))
            vals = [c[t] * self.idf[t] for t in self.vocab]
            norm = math.sqrt(sum(v * v for v in vals))
            out.append([v / norm for v in vals] if norm else [0.0] * len(vals))
        return out

    def encode_documents(self, texts):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)


class DenseTextEncoder:
    def __init__(self, provider):
        self.provider = provider

    def encode_documents(self, texts):
        vals = self.provider.embed_documents(list(texts))
        return FeatureMatrix([[float(x) for x in v] for v in vals])

    def encode_queries(self, texts):
        vals = self.provider.embed_documents(list(texts))
        return FeatureMatrix([[float(x) for x in v] for v in vals])
