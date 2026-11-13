from __future__ import annotations

from .classifiers import build_text_pipeline


def sentiment_pipeline(classifier="logistic_regression"):
    return build_text_pipeline(classifier, analyzer="char", ngram_range=(2, 5))


def evaluate_sentiment_slices(predictions: list[dict]) -> dict:
    result = {}
    for tag in ("negation", "no_accents", "emoji", "mixed", "slang"):
        rows = [row for row in predictions if tag in row.get("tags", [])]
        result[tag] = {
            "count": len(rows),
            "accuracy": sum(row["true_label"] == row["predicted_label"] for row in rows) / len(rows) if rows else None,
        }
    return result
