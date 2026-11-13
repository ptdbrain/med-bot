from __future__ import annotations

import argparse
import json

from app.nlp_lab.encoders import SparseTextEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", action="append", default=[])
    p.add_argument("--query", action="append", default=[])
    a = p.parse_args()
    e = SparseTextEncoder().fit(a.text)
    print(
        json.dumps(
            {
                "encoder": "sparse-tfidf",
                "shape": e.encode_documents(a.text).shape,
                "query_shape": e.encode_queries(a.query).shape,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
