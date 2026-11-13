from __future__ import annotations

import json
from pathlib import Path

from .metrics import classification_metrics


def train_and_evaluate(
    train_texts,
    train_labels,
    validation_texts,
    validation_labels,
    classifier="logistic_regression",
    analyzer="word",
    ngram_range=(1, 2),
    seed=42,
):
    from .classifiers import build_text_pipeline

    model = build_text_pipeline(classifier, analyzer, ngram_range, seed)
    model.fit(train_texts, train_labels)
    predicted = model.predict(validation_texts).tolist()
    labels = sorted(set(train_labels) | set(validation_labels))
    return model, classification_metrics(validation_labels, predicted, labels), predicted


def write_run_report(report: dict, predictions: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions)
    )
