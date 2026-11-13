"""Reconstruct section text using persisted offsets, without repeated overlap."""

from app.schemas.document import Chunk


def merge_section_chunks(chunks: list[Chunk]) -> str:
    if not chunks:
        return ""
    if not all("char_start" in c.metadata.extra and "char_end" in c.metadata.extra for c in chunks):
        return "\n\n".join(c.text for c in chunks)
    ordered = sorted(chunks, key=lambda c: c.metadata.extra["char_start"])
    text = ""
    previous_end = None
    for chunk in ordered:
        start = chunk.metadata.extra["char_start"]
        end = chunk.metadata.extra["char_end"]
        if previous_end is None:
            text = chunk.text
        elif start > previous_end:
            text += "\n\n" + chunk.text
        elif end > previous_end:
            text += chunk.text[max(0, previous_end - start) :]
        previous_end = max(previous_end or 0, end)
    return text
