from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from app.retrieval.vector_store import tokenize


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


@dataclass
class TfidfVectorizer:
    smooth_idf: bool = True
    vocabulary_: dict[str, int] = field(default_factory=dict)
    idf_: dict[str, float] = field(default_factory=dict)

    def fit(self, documents: list[str]) -> TfidfVectorizer:
        if not documents:
            raise ValueError("documents cannot be empty")
        document_frequency: Counter[str] = Counter()
        for document in documents:
            document_frequency.update(set(tokenize(document)))
        self.vocabulary_ = {token: index for index, token in enumerate(sorted(document_frequency))}
        total = len(documents)
        offset = 1.0 if self.smooth_idf else 0.0
        self.idf_ = {
            token: math.log((total + offset) / (frequency + offset)) + 1.0
            for token, frequency in document_frequency.items()
        }
        return self

    def transform(self, documents: list[str]) -> list[dict[str, float]]:
        if not self.vocabulary_:
            raise ValueError("fit must be called before transform")
        vectors = []
        for document in documents:
            counts = Counter(tokenize(document))
            total = sum(counts.values()) or 1
            vectors.append(
                {token: (count / total) * self.idf_[token] for token, count in counts.items() if token in self.idf_}
            )
        return vectors

    def fit_transform(self, documents: list[str]) -> list[dict[str, float]]:
        return self.fit(documents).transform(documents)
