from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class TokenSpan:
    text: str
    start: int
    end: int


def validate_entities(text: str, entities: list[Entity]) -> None:
    previous = None
    for entity in sorted(entities, key=lambda item: (item.start, item.end)):
        if (
            not isinstance(entity, Entity)
            or not isinstance(entity.start, int)
            or not isinstance(entity.end, int)
            or not isinstance(entity.label, str)
            or entity.start < 0
            or entity.end <= entity.start
            or entity.end > len(text)
            or not entity.label
        ):
            raise ValueError("invalid entity span")
        if previous is not None and entity.start < previous.end:
            raise ValueError("overlapping or nested entities are not supported")
        previous = entity


def _validate_entity_structure(entities: list[Entity]) -> None:
    previous = None
    for entity in sorted(entities, key=lambda item: (item.start, item.end)):
        if (
            not isinstance(entity, Entity)
            or not isinstance(entity.start, int)
            or not isinstance(entity.end, int)
            or not isinstance(entity.label, str)
            or entity.start < 0
            or entity.end <= entity.start
            or not entity.label
        ):
            raise ValueError("invalid entity span")
        if previous is not None and entity.start < previous.end:
            raise ValueError("overlapping or nested entities are not supported")
        previous = entity


def spans_to_bio(text: str, tokens: list[TokenSpan], entities: list[Entity]) -> list[str]:
    validate_entities(text, entities)
    previous = None
    for token in tokens:
        if (
            not isinstance(token, TokenSpan)
            or token.start < 0
            or token.end <= token.start
            or token.end > len(text)
            or text[token.start : token.end] != token.text
        ):
            raise ValueError("invalid token span")
        if previous is not None and token.start < previous.end:
            raise ValueError("overlapping token spans")
        previous = token
    labels = []
    for token in tokens:
        containing = [entity for entity in entities if entity.start <= token.start and token.end <= entity.end]
        partial = [
            entity for entity in entities if token.start < entity.end and entity.start < token.end and not containing
        ]
        if partial:
            raise ValueError("entity does not align to complete token spans")
        if not containing:
            labels.append("O")
        else:
            entity = containing[0]
            labels.append(("B-" if token.start == entity.start else "I-") + entity.label)
    return labels


def entity_metrics(gold: list[Entity], predicted: list[Entity]) -> dict[str, float]:
    _validate_entity_structure(gold)
    _validate_entity_structure(predicted)
    gold_set = {(e.start, e.end, e.label) for e in gold}
    predicted_set = {(e.start, e.end, e.label) for e in predicted}
    true_positive = len(gold_set & predicted_set)
    precision = true_positive / len(predicted_set) if predicted_set else 0.0
    recall = true_positive / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "gold": len(gold_set),
        "predicted": len(predicted_set),
        "true_positive": true_positive,
    }
