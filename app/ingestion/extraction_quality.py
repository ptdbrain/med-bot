"""Decide per PDF page whether the native text layer is enough or OCR is needed."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class PageQualityPolicy:
    # Usable text shorter than this on a page that also has an image is treated as mixed.
    min_text_chars: int = 40
    # Text with fewer letters than this ratio (and at least ``garbled_min_chars`` characters) is garbled.
    min_alpha_ratio: float = 0.15
    garbled_min_chars: int = 20
    # Share of U+FFFD, private-use or control characters above which a text layer is garbled.
    max_replacement_ratio: float = 0.05
    # Image area share of the page above which a page with native text is mixed.
    mixed_image_coverage: float = 0.3


DEFAULT_POLICY = PageQualityPolicy()


def _is_replacement(character: str) -> bool:
    if character == "�":
        return True
    category = unicodedata.category(character)
    return category in {"Co", "Cc"}


def assess_text(text: str) -> dict[str, float]:
    characters = [character for character in text if not character.isspace()]
    total = len(characters)
    if not total:
        return {"chars": 0.0, "alpha_ratio": 0.0, "replacement_ratio": 0.0}
    return {
        "chars": float(total),
        "alpha_ratio": sum(1 for character in characters if character.isalpha()) / total,
        "replacement_ratio": sum(1 for character in characters if _is_replacement(character)) / total,
    }


def is_garbled(metrics: dict[str, float], policy: PageQualityPolicy = DEFAULT_POLICY) -> bool:
    if metrics["chars"] == 0:
        return False
    if metrics["replacement_ratio"] > policy.max_replacement_ratio:
        return True
    return metrics["chars"] >= policy.garbled_min_chars and metrics["alpha_ratio"] < policy.min_alpha_ratio


def classify_page(
    text: str,
    *,
    image_coverage: float,
    has_visual_content: bool,
    policy: PageQualityPolicy = DEFAULT_POLICY,
) -> str:
    """Return ``text``, ``scan``, ``mixed`` or ``blank``.

    Many characters do not prove the text layer is complete: a page whose large image may hold text is
    ``mixed``. A garbled text layer is ``scan`` because the rendered glyphs can still be OCR'd.
    """
    metrics = assess_text(text)
    if metrics["chars"] == 0:
        return "scan" if has_visual_content else "blank"
    if is_garbled(metrics, policy):
        return "scan"
    if has_visual_content and (
        image_coverage >= policy.mixed_image_coverage or metrics["chars"] < policy.min_text_chars
    ):
        return "mixed"
    return "text"
