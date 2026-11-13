from __future__ import annotations

import math


def classification_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred lengths differ")
    matrix = [[0 for _ in labels] for _ in labels]
    index = {l: i for i, l in enumerate(labels)}
    for truth, pred in zip(y_true, y_pred):
        if truth not in index or pred not in index:
            raise ValueError("unknown label")
        matrix[index[truth]][index[pred]] += 1
    per_class = {}
    f1s = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    return {
        "accuracy": sum(matrix[i][i] for i in range(len(labels))) / len(y_true) if y_true else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "support": len(y_true),
    }


def ranking_metrics(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> dict:
    if k <= 0:
        raise ValueError("k must be positive")
    ranked = list(dict.fromkeys(retrieved_ids[:k]))
    hits = [item for item in ranked if item in relevant_ids]
    recall = len(set(hits)) / len(relevant_ids) if relevant_ids else 0.0
    mrr = next((1 / (i + 1) for i, item in enumerate(ranked) if item in relevant_ids), 0.0)
    dcg = sum((1 if item in relevant_ids else 0) / math.log2(i + 2) for i, item in enumerate(ranked))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant_ids))))
    return {"recall_at_k": recall, "mrr": mrr, "ndcg_at_k": dcg / ideal if ideal else 0.0}
