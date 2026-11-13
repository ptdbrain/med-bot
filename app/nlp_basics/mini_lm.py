"""A transparent character bigram language model for CPU teaching labs.

This is deliberately not a competitive LLM: it demonstrates next-token
training, maximum-likelihood estimation and autoregressive generation.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from itertools import pairwise


class BigramLanguageModel:
    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.vocabulary: list[str] = []

    def fit(self, text: str) -> BigramLanguageModel:
        if len(text) < 2:
            raise ValueError("training text must contain at least two characters")
        self.vocabulary = sorted(set(text))
        for left, right in pairwise(text):
            self.counts[left][right] += 1
        return self

    def next_token_distribution(self, token: str) -> dict[str, float]:
        counts = self.counts.get(token, Counter())
        denominator = sum(counts.values())
        if not denominator:
            probability = 1.0 / len(self.vocabulary)
            return {candidate: probability for candidate in self.vocabulary}
        return {candidate: counts.get(candidate, 0) / denominator for candidate in self.vocabulary}

    def generate(self, prompt: str, max_new_tokens: int = 40, seed: int = 0) -> str:
        if not self.vocabulary:
            raise ValueError("fit must be called before generate")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        randomizer = random.Random(seed)
        output = prompt or self.vocabulary[0]
        for _ in range(max_new_tokens):
            distribution = self.next_token_distribution(output[-1])
            tokens, probabilities = zip(*distribution.items())
            output += randomizer.choices(tokens, weights=probabilities, k=1)[0]
        return output
