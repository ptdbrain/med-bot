from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelBundle:
    pipeline: Any
    metadata: dict

    def predict(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        labels = self.pipeline.predict(texts)
        scores = None
        if hasattr(self.pipeline, "predict_proba"):
            scores = self.pipeline.predict_proba(texts).max(axis=1).tolist()
        elif hasattr(self.pipeline, "decision_function"):
            raw = self.pipeline.decision_function(texts)
            scores = [float(max(row) if hasattr(row, "__iter__") else row) for row in raw]
        return [
            {
                "label": str(label),
                "score": scores[i] if scores is not None else None,
                "score_type": "probability" if hasattr(self.pipeline, "predict_proba") else "decision",
            }
            for i, label in enumerate(labels)
        ]


def save_bundle(pipeline: Any, metadata: dict, path: Path) -> None:
    if not isinstance(metadata, dict) or "labels" not in metadata or "preprocess" not in metadata:
        raise ValueError("metadata must include labels and preprocess")
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("Install requirements-nlp.txt") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata, "schema_version": 1}, path)


def load_bundle(path: Path) -> ModelBundle:
    try:
        import joblib

        payload = joblib.load(path)
    except ImportError as exc:
        raise RuntimeError("Install requirements-nlp.txt") from exc
    if payload.get("schema_version") != 1 or "pipeline" not in payload or "metadata" not in payload:
        raise ValueError("Invalid model bundle")
    return ModelBundle(payload["pipeline"], payload["metadata"])
