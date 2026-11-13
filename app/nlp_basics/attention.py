from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionResult:
    output: list[list[float]]
    weights: list[list[float]]


def _softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def scaled_dot_product_attention(query, key, value, mask=None) -> AttentionResult:
    if not query or not key or not value:
        raise ValueError("query, key and value cannot be empty")
    dimension = len(query[0])
    if any(len(row) != dimension for row in query + key + value):
        raise ValueError("all vectors must have the same dimension")
    weights = []
    output = []
    for row_index, q in enumerate(query):
        scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(dimension) for k in key]
        if mask is not None:
            scores = [score if mask[row_index][column] else -float("inf") for column, score in enumerate(scores)]
        row_weights = _softmax(scores)
        weights.append(row_weights)
        output.append([sum(weight * v[index] for weight, v in zip(row_weights, value)) for index in range(dimension)])
    return AttentionResult(output, weights)


def causal_attention(query, key, value) -> AttentionResult:
    mask = [[column <= row for column in range(len(key))] for row in range(len(query))]
    return scaled_dot_product_attention(query, key, value, mask)
