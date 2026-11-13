"""Token counting adapters; lexical counts are an approximation, not model tokens.

`TokenCounter` only needs `count` (the character chunker and context budgets use that). The token chunker
also needs `offsets` (character spans of each token), a `name`/`revision` to record in chunk metadata and the
number of special tokens the embedding model adds around each input.
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import Protocol

from app.utils.hashing import short_hash

LEXICAL_TOKEN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class OffsetTokenCounter(TokenCounter, Protocol):
    name: str
    revision: str

    def offsets(self, text: str) -> list[tuple[int, int]]: ...


class LexicalTokenCounter:
    name = "lexical"
    revision = "1"
    special_tokens = 0
    # Generation budgets: an approximation, neither exact nor a guaranteed upper bound.
    exact = False
    upper_bound = False

    def count(self, text: str) -> int:
        return len(LEXICAL_TOKEN.findall(text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in LEXICAL_TOKEN.finditer(text)]


class TiktokenCounter:
    special_tokens = 0
    exact = False  # exact only for models that use this encoding
    upper_bound = False

    def __init__(self, encoding: str = "cl100k_base") -> None:
        self.encoding = encoding
        self.name = f"tiktoken:{encoding}"
        self.revision = encoding
        self._encoder = None

    def count(self, text: str) -> int:
        return len(self._get_encoder().encode(text, disallowed_special=()))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoder = self._get_encoder()
        _, starts = encoder.decode_with_offsets(encoder.encode(text, disallowed_special=()))
        ends = [*starts[1:], len(text)]
        return list(zip(starts, ends))

    def _get_encoder(self):
        if self._encoder is None:
            try:
                import tiktoken
            except ImportError as exc:
                raise RuntimeError("Install tiktoken to use exact token counting.") from exc
            self._encoder = tiktoken.get_encoding(self.encoding)
        return self._encoder


class HuggingFaceTokenCounter:
    """Tokens of a model's own (fast) tokenizer, loaded lazily from the Hugging Face cache."""

    exact = True
    upper_bound = False

    def __init__(self, model_name: str, *, local_files_only: bool = False, tokenizer=None) -> None:
        self.model_name = model_name
        self.name = f"hf:{model_name}"
        self.local_files_only = local_files_only
        self._tokenizer = tokenizer

    @cached_property
    def revision(self) -> str:
        # A fingerprint of the tokenizer definition: it changes exactly when tokenization can change.
        backend = getattr(self._get_tokenizer(), "backend_tokenizer", None)
        return f"sha256:{short_hash(backend.to_str())}" if backend is not None else "unknown"

    @cached_property
    def special_tokens(self) -> int:
        return int(self._get_tokenizer().num_special_tokens_to_add(pair=False))

    def count(self, text: str) -> int:
        return len(self._get_tokenizer()(text, add_special_tokens=False, verbose=False)["input_ids"])

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._get_tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [(int(start), int(end)) for start, end in encoded["offset_mapping"]]

    def _get_tokenizer(self):
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "CHUNK_TOKENIZER=embedding needs transformers. Install it with: pip install -r requirements-rag.txt"
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
            if not getattr(tokenizer, "is_fast", False):
                raise RuntimeError(f"The tokenizer of {self.model_name} has no fast version with offset mapping.")
            self._tokenizer = tokenizer
        return self._tokenizer


class ByteUpperBoundCounter:
    """UTF-8 bytes: a guaranteed upper bound on the tokens of any byte-level BPE tokenizer (Qwen, GPT)."""

    name = "utf8-bytes"
    revision = "1"
    special_tokens = 0
    exact = False
    upper_bound = True

    def count(self, text: str) -> int:
        return len(text.encode("utf-8"))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        # One span per byte so len(offsets) == count(text); every byte of a character maps to that character.
        return [(index, index + 1) for index, char in enumerate(text) for _ in char.encode("utf-8")]


def create_token_counter(provider: str, encoding: str = "cl100k_base", model_name: str | None = None) -> TokenCounter:
    if provider == "lexical":
        return LexicalTokenCounter()
    if provider == "tiktoken":
        return TiktokenCounter(encoding)
    if provider == "embedding":
        if not model_name:
            raise ValueError("The embedding token counter needs the embedding model name.")
        return HuggingFaceTokenCounter(model_name)
    raise ValueError(f"Unknown token counter provider: {provider}")
