from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.nlp_lab.artifacts import save_bundle
from app.nlp_lab.classifiers import build_text_pipeline
from app.nlp_lab.metrics import classification_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--classifier", default="logistic_regression")
    p.add_argument("--artifact", type=Path, required=True)
    args = p.parse_args()
    train = [json.loads(x) for x in args.train.read_text().splitlines() if x.strip()]
    valid = [json.loads(x) for x in args.validation.read_text().splitlines() if x.strip()]
    model = build_text_pipeline(args.classifier)
    model.fit([r["text"] for r in train], [r["label"] for r in train])
    pred = model.predict([r["text"] for r in valid]).tolist()
    labels = sorted({r["label"] for r in train + valid})
    print(json.dumps(classification_metrics([r["label"] for r in valid], pred, labels), ensure_ascii=False, indent=2))
    save_bundle(model, {"labels": labels, "preprocess": {"analyzer": "word", "ngram_range": [1, 2]}}, args.artifact)


if __name__ == "__main__":
    main()
