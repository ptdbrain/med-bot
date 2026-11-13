"""Configurable, deterministic text cleaning for applied NLP experiments."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

try:
    from sklearn.base import BaseEstimator, TransformerMixin

    _SKLEARN_ERROR = None
except ImportError as exc:  # pragma: no cover - exercised in dependency-light installs
    _SKLEARN_ERROR = exc

    class BaseEstimator:  # type: ignore[no-redef]
        def get_params(self, deep: bool = True):
            return {"config": self.config}

        def set_params(self, **params):
            for key, value in params.items():
                setattr(self, key, value)
            return self

    class TransformerMixin:  # type: ignore[no-redef]
        def fit_transform(self, X, y=None, **fit_params):
            return self.fit(X, y, **fit_params).transform(X)


@dataclass(frozen=True)
class PreprocessConfig:
    unicode_form: str = "NFC"
    lowercase: bool = True
    strip_accents: bool = False
    replace_urls: bool = True
    remove_stopwords: bool = False
    preserve_negation: bool = True


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.IGNORECASE)
_STOPWORDS = {"là", "và", "của", "cho", "một", "ở", "được", "có", "này", "những", "các"}
_NEGATIONS = {"không", "chưa", "chẳng", "chả", "đâu", "không phải", "không hề"}


class TextCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, config: PreprocessConfig | None = None):
        self.config = config if config is not None else PreprocessConfig()
        if self.config.unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError(f"unsupported unicode form: {self.config.unicode_form}")

    def fit(self, X: list[str], y: Any = None) -> TextCleaner:
        return self

    def _clean_one(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("TextCleaner expects strings")
        cfg = self.config
        value = unicodedata.normalize(cfg.unicode_form, text)
        parser = _TextExtractor()
        parser.feed(value)
        parser.close()
        value = " ".join(parser.parts)
        if cfg.replace_urls:
            value = _URL_RE.sub(" URL ", value)
        if cfg.strip_accents:
            value = "".join(ch for ch in unicodedata.normalize("NFD", value) if unicodedata.category(ch) != "Mn")
        if cfg.lowercase:
            value = value.lower()
        value = " ".join(value.split())
        if cfg.remove_stopwords and value:
            tokens = value.split()
            stops = {
                (
                    s
                    if not cfg.strip_accents
                    else "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
                )
                for s in _STOPWORDS
            }
            if cfg.preserve_negation:
                stops -= _NEGATIONS
            value = " ".join(token for token in tokens if token not in stops)
        return unicodedata.normalize("NFC", value)

    def transform(self, X: list[str]) -> list[str]:
        return [self._clean_one(text) for text in X]
