from __future__ import annotations

import argparse
import json

from app.nlp_lab.tagging import entity_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--text", default="")
    a = p.parse_args()
    text = a.text
    print(json.dumps({"text": text, "entities": [], "bio": [], "metric": entity_metrics([], [])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
