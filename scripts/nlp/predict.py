from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.nlp_lab.artifacts import load_bundle

p = argparse.ArgumentParser()
p.add_argument("--artifact", type=Path, required=True)
p.add_argument("--text", required=True)
a = p.parse_args()
print(json.dumps(load_bundle(a.artifact).predict([a.text])[0], ensure_ascii=False))
