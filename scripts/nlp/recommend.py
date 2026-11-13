from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.nlp_lab.recommendation import ContentRecommender


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--catalog", default="data/nlp/catalog.jsonl")
    p.add_argument("--item", required=True)
    p.add_argument("--top-k", type=int, default=5)
    a = p.parse_args()
    path = Path(a.catalog)
    if not path.exists():
        print(json.dumps({"error": f"catalog not found: {path}"}))
        return 1
    items = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    for r in ContentRecommender().fit(items).recommend_item(a.item, a.top_k):
        print(json.dumps({"item_id": r.item_id, "score": r.score, "shared_terms": r.shared_terms}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
