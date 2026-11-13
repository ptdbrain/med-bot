"""Dataset schema, JSONL loading, and leakage-safe group splitting."""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TextRecord:
    id: str
    text: str
    label: str
    group_id: str
    source: str
    synthetic: bool
    tags: tuple[str, ...] = field(default_factory=tuple)


def _record_from_mapping(row: Mapping[str, object], line_no: int) -> TextRecord:
    required = ("id", "text", "label", "group_id", "source", "synthetic")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"line {line_no}: missing required fields: {', '.join(missing)}")
    values = {key: row[key] for key in required}
    if any(not isinstance(values[key], str) or not values[key].strip() for key in required[:-1]):
        raise ValueError(f"line {line_no}: id, text, label, group_id, and source must be non-blank strings")
    if not isinstance(values["synthetic"], bool):
        raise TypeError(f"line {line_no}: synthetic must be boolean")
    tags = row.get("tags", ())
    if isinstance(tags, str) or not isinstance(tags, (list, tuple)) or any(not isinstance(t, str) for t in tags):
        raise TypeError(f"line {line_no}: tags must be a list of strings")
    return TextRecord(tags=tuple(tags), **values)  # type: ignore[arg-type]


def load_records(path: Path) -> list[TextRecord]:
    records: list[TextRecord] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise TypeError(f"line {line_no}: expected a JSON object")
            record = _record_from_mapping(row, line_no)
            if record.id in seen:
                raise ValueError(f"duplicate record id: {record.id}")
            seen.add(record.id)
            records.append(record)
    if not records:
        raise ValueError("dataset contains no records")
    return records


def normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _hash(text: str) -> str:
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()


def _manifest_mapping(manifest: Mapping[str, Iterable[str]] | Path) -> Mapping[str, Iterable[str]]:
    if isinstance(manifest, (str, Path)):
        data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("manifest must be an object mapping split names to IDs")
        manifest = data
    return manifest


def validate_splits(records: list[TextRecord], manifest: Mapping[str, Iterable[str]] | Path) -> None:
    manifest = _manifest_mapping(manifest)
    known = {record.id: record for record in records}
    assignments: dict[str, str] = {}
    for split, ids in manifest.items():
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"unknown split: {split}")
        for record_id in ids:
            if record_id not in known:
                raise ValueError(f"unknown record id in manifest: {record_id}")
            if record_id in assignments:
                raise ValueError(f"record IDs must occur exactly once; duplicate: {record_id}")
            assignments[record_id] = split
    missing = set(known) - set(assignments)
    if missing:
        raise ValueError(f"record IDs must occur exactly once; missing: {sorted(missing)}")
    by_split: dict[str, list[TextRecord]] = {
        split: [known[i] for i, s in assignments.items() if s == split] for split in manifest
    }
    for split_a, rows_a in by_split.items():
        for split_b, rows_b in by_split.items():
            if split_a >= split_b:
                continue
            groups_a, groups_b = {r.group_id for r in rows_a}, {r.group_id for r in rows_b}
            if groups_a & groups_b:
                raise ValueError(f"group overlap between {split_a} and {split_b}: {sorted(groups_a & groups_b)}")
            hashes_a, hashes_b = {_hash(r.text) for r in rows_a}, {_hash(r.text) for r in rows_b}
            if hashes_a & hashes_b:
                raise ValueError(f"normalized text hash overlap between {split_a} and {split_b}")


def create_group_split(
    records: list[TextRecord], seed: int = 42, train_ratio: float = 0.7, validation_ratio: float = 0.15
) -> dict[str, list[str]]:
    if not records or train_ratio <= 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("invalid split ratios or empty records")
    # Build connected components: records sharing a group or normalized text hash
    # are assigned together, including transitive overlaps.
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    anchors: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        for key in (("group", record.group_id), ("text", _hash(record.text))):
            if key in anchors:
                union(index, anchors[key])
            else:
                anchors[key] = index
    units: dict[int, list[TextRecord]] = {}
    for index, record in enumerate(records):
        units.setdefault(find(index), []).append(record)
    keys = list(units)
    random.Random(seed).shuffle(keys)
    targets = {"train": len(records) * train_ratio, "validation": len(records) * validation_ratio}
    result = {"train": [], "validation": [], "test": []}
    counts = {name: 0 for name in result}
    for key in keys:
        size = len(units[key])
        split = min(result, key=lambda name: (counts[name] - targets.get(name, 0), counts[name], name))
        result[split].extend(record.id for record in units[key])
        counts[split] += size
    validate_splits(records, result)
    return result
