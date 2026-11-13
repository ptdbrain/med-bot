from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Recommendation:
    item_id: str
    score: float
    shared_terms: list[str]


def _terms(item):
    tags = item.get("tags", [])
    if isinstance(tags, str):
        tags = [tags]
    return str(item.get("title", "")) + " " + str(item.get("description", "")) + " " + " ".join(map(str, tags))


def _tok(s):
    return re.findall(r"\w+", s.casefold(), flags=re.UNICODE)


def ranking_metrics(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> dict[str, float]:
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(retrieved_ids[:k])
    rel = set(relevant_ids)
    if not rel:
        raise ValueError("relevant_ids must not be empty")
    hits = [x in rel for x in top]
    first = next((i + 1 for i, h in enumerate(hits) if h), None)
    dcg = sum((1.0 / math.log2(i + 2)) for i, h in enumerate(hits) if h)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return {
        f"recall@{k}": sum(hits) / len(rel),
        "mrr": 0.0 if first is None else 1.0 / first,
        f"ndcg@{k}": 0.0 if idcg == 0 else dcg / idcg,
    }


class ContentRecommender:
    def __init__(self):
        self.items = {}
        self.vocab = []
        self.idf = {}
        self.vectors = {}

    def fit(self, items: list[dict]):
        self.items = {str(x["id"]): x for x in items}
        if len(self.items) != len(items):
            raise ValueError("duplicate item id")
        docs = {i: set(_tok(_terms(x))) for i, x in self.items.items()}
        self.vocab = sorted(set().union(*docs.values()) if docs else set())
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + sum(t in d for d in docs.values()))) + 1 for t in self.vocab}
        self.vectors = {i: self._vector(_tok(_terms(x))) for i, x in self.items.items()}
        return self

    def _vector(self, tokens):
        c = Counter(tokens)
        vals = [c[t] * self.idf.get(t, 0.0) for t in self.vocab]
        norm = math.sqrt(sum(v * v for v in vals))
        return [v / norm for v in vals] if norm else [0.0] * len(vals)

    def _rank(self, profile, excluded, k):
        if k <= 0:
            raise ValueError("k must be positive")
        if not profile or not any(profile):
            return []
        scores = []
        for iid, v in self.vectors.items():
            if iid in excluded:
                continue
            score = sum(a * b for a, b in zip(profile, v))
            shared = [t for t, j in zip(self.vocab, range(len(self.vocab))) if profile[j] and v[j]]
            scores.append(Recommendation(iid, float(score), shared))
        return sorted(scores, key=lambda x: (-x.score, x.item_id))[:k]

    def recommend_item(self, item_id, k=5):
        if item_id not in self.items:
            raise KeyError(item_id)
        return self._rank(self.vectors[item_id], {item_id}, k)

    def recommend_history(self, seen_ids, k=5):
        unknown = [x for x in seen_ids if x not in self.items]
        if unknown:
            raise KeyError(unknown[0])
        if not seen_ids:
            return []
        profile = [sum(self.vectors[i][j] for i in seen_ids) / len(seen_ids) for j in range(len(self.vocab))]
        return self._rank(profile, set(seen_ids), k)
