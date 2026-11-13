import json
from pathlib import Path

import pytest

from app.nlp_lab.data import TextRecord, create_group_split, load_records, validate_splits


def _write(path: Path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _rows():
    return [
        {"id": "a", "text": "Một bài học", "label": "x", "group_id": "g1", "source": "synthetic", "synthetic": True},
        {
            "id": "b",
            "text": "  Một   bài học ",
            "label": "x",
            "group_id": "g1",
            "source": "synthetic",
            "synthetic": True,
        },
        {"id": "c", "text": "Bài khác", "label": "y", "group_id": "g3", "source": "synthetic", "synthetic": True},
        {"id": "d", "text": "Bài cuối", "label": "y", "group_id": "g4", "source": "synthetic", "synthetic": True},
    ]


def test_load_records_parses_schema_and_tags(tmp_path):
    path = tmp_path / "data.jsonl"
    row = _rows()[0] | {"tags": ["negation", "emoji"]}
    _write(path, [row])
    records = load_records(path)
    assert records == [TextRecord("a", "Một bài học", "x", "g1", "synthetic", True, ("negation", "emoji"))]


@pytest.mark.parametrize("bad", [{"id": "", "text": "x"}, {"id": "a", "text": "x"}])
def test_load_records_rejects_missing_or_blank_required_fields(tmp_path, bad):
    path = tmp_path / "bad.jsonl"
    _write(path, [bad])
    with pytest.raises(ValueError):
        load_records(path)


def test_load_records_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "dupes.jsonl"
    rows = _rows()
    rows[1]["id"] = "a"
    _write(path, rows)
    with pytest.raises(ValueError, match="duplicate"):
        load_records(path)


def test_validate_splits_rejects_unknown_duplicate_and_leakage():
    records = [TextRecord(**r) for r in _rows()]
    with pytest.raises(ValueError, match="group"):
        validate_splits(records, {"train": ["a", "c"], "validation": ["b"], "test": ["d"]})
    independent = [
        TextRecord("a", "Một bài học", "x", "g1", "synthetic", True),
        TextRecord("b", " Một  bài học ", "x", "g2", "synthetic", True),
        TextRecord("c", "Bài khác", "y", "g3", "synthetic", True),
        TextRecord("d", "Bài cuối", "y", "g4", "synthetic", True),
    ]
    with pytest.raises(ValueError, match="normalized text"):
        validate_splits(independent, {"train": ["a"], "validation": ["b"], "test": ["c", "d"]})
    with pytest.raises(ValueError, match="unknown|exactly once"):
        validate_splits(records, {"train": ["a"], "validation": ["c"], "test": ["d", "unknown"]})


def test_create_group_split_is_deterministic_and_validates():
    records = [TextRecord(**r) for r in _rows()]
    first = create_group_split(records, seed=7)
    second = create_group_split(records, seed=7)
    assert first == second
    validate_splits(records, first)
    assert set().union(*map(set, first.values())) == {r.id for r in records}
