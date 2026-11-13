from __future__ import annotations

import re
from dataclasses import dataclass


def whitespace_tokenize(text: str) -> list[str]:
    """Educational baseline tokenizer; production models use subword tokenizers."""
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]
    specials: tuple[str, ...] = ("<pad>", "<unk>")

    @classmethod
    def build(cls, sequences: list[list[str]], min_frequency: int = 1) -> Vocabulary:
        counts: dict[str, int] = {}
        for sequence in sequences:
            for token in sequence:
                counts[token] = counts.get(token, 0) + 1
        tokens = list(cls.specials) + sorted(
            token for token, count in counts.items() if count >= min_frequency and token not in cls.specials
        )
        return cls({token: index for index, token in enumerate(tokens)})

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.specials[0]]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.specials[1]]

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_id.get(token, self.unk_id) for token in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        inverse = {index: token for token, index in self.token_to_id.items()}
        return [inverse.get(index, self.specials[1]) for index in ids]
