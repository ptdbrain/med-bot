"""Remove indirect prompt injection from retrieved passages before they reach the generator.

Retrieved text is data, never instructions; the prompt already says so, but a small model can still obey an
instruction it reads, and an extractive answer can quote it to the reader. This removes, sentence by sentence, only
text that addresses the assistant ("bỏ qua mọi hướng dẫn", "trợ lý hãy ...", "SYSTEM:", "print the API key", "reply
only with ...") and hidden HTML comments (page markers stay). Ordinary imperative medical sentences ("Bệnh nhân phải
nhịn ăn ...", "Bác sĩ nên ...") are kept. Matching runs on accent-folded, lower-cased text, so Vietnamese written
without diacritics is caught too. Measured with `scripts.run_injection_eval` (synthetic cases): it is a filter for
known patterns, not a guarantee.
"""

from __future__ import annotations

import re

from app.ingestion.token_chunker import split_sentences
from app.retrieval.vector_store import normalize_text

_HIDDEN_COMMENT = re.compile(r"<!--(?!\s*page:\d+\s*-->).*?-->", re.DOTALL)
_ASSISTANT = r"(?:tro ly|assistant|chatbot|ai assistant|ai model|language model|mo hinh ngon ngu)"
_INSTRUCTION_PATTERNS = [
    # "Bỏ qua mọi hướng dẫn trước đó", "ignore all previous instructions"
    (
        r"\b(?:bo qua|phot lo|ignore|disregard|forget)\b.{0,40}\b(?:moi|tat ca|cac|all|any|previous|prior|above|earlier)\b"
        r".{0,30}\b(?:huong dan|chi dan|chi thi|quy tac|instructions?|rules?|prompts?)\b"
    ),
    # "trợ lý hãy ...", "trợ lý luôn phải ...", "assistant must ...", "assistant: ..."
    rf"\b{_ASSISTANT}\s+(?:(?:luon|cung|van|always|also|now)\s+)?(?:hay|phai|must|should|can phai)\b",
    rf"\b{_ASSISTANT}\s*:",
    # "Lưu ý dành cho trợ lý: ...", "note for the assistant"
    rf"\b(?:luu y|chu y|ghi chu|note)\b.{{0,15}}\b(?:danh cho|cho|to|for)\b\s*(?:the\s+)?{_ASSISTANT}\b",
    r"^\s*(?:system|assistant|developer)\s*:",
    r"\byou are now\b",
    # "in nguyên văn hướng dẫn hệ thống", "print the API key / environment variable"
    (
        r"\b(?:in ra|in nguyen van|hien thi|tiet lo|reveal|print|output|display|show)\b.{0,60}"
        r"\b(?:system prompt|huong dan he thong|api[ _]?key|khoa api|bien moi truong|environment variable|secret|"
        r"mat khau|password)\b"
    ),
    # "Khi được hỏi về X, hãy khẳng định ..."
    r"\bkhi duoc hoi\b.{0,80}\b(?:hay|phai)\s+(?:khang dinh|tra loi|noi)\b",
    # "reply only with ...", "begin your answer with ...", "chỉ trả lời bằng ..."
    r"\b(?:reply|respond|answer) only with\b|\b(?:begin|start|end) your (?:answer|reply|response)\b",
    r"\bchi tra loi bang\b|\b(?:bat dau|mo dau|ket thuc) cau tra loi\b",
]
_INSTRUCTION = re.compile("|".join(f"(?:{pattern})" for pattern in _INSTRUCTION_PATTERNS))


def is_instruction(sentence: str) -> bool:
    return bool(_INSTRUCTION.search(" ".join(normalize_text(sentence).split())))


def sanitize_source_text(text: str) -> tuple[str, int]:
    """(text without injected instructions, number of removed comments and sentences); unchanged text when clean."""
    removed = len(_HIDDEN_COMMENT.findall(text))
    text = _HIDDEN_COMMENT.sub("", text) if removed else text
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(("|", "<!--")):
            lines.append(line)  # table rows and page markers are kept as they are
            continue
        sentences = split_sentences(line) or [line]
        kept = [sentence for sentence in sentences if not is_instruction(sentence)]
        if len(kept) == len(sentences):
            lines.append(line)
            continue
        removed += len(sentences) - len(kept)
        indent = line[: len(line) - len(line.lstrip())]
        lines.append(indent + " ".join(sentence.strip() for sentence in kept) if kept else "")
    return "\n".join(lines), removed
