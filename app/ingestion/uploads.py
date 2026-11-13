"""Upload kinds, where their raw files live, and a magic-byte check per file type.

The check runs on the first bytes before anything is staged, so a renamed file (a text file called `.pdf`, a GIF
called `.png`) is refused at upload instead of failing later inside a loader.
"""

from __future__ import annotations

from pathlib import Path

from app.utils.file_utils import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_DOCUMENT_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
)

UPLOAD_KINDS: dict[str, tuple[set[str], str]] = {
    "document": (ALLOWED_DOCUMENT_EXTENSIONS, "raw"),
    "image": (ALLOWED_IMAGE_EXTENSIONS, "raw/images"),
    "audio": (ALLOWED_AUDIO_EXTENSIONS, "raw/audio"),
    "video": (ALLOWED_VIDEO_EXTENSIONS, "raw/video"),
}
SIGNATURE_BYTES = 64
_TEXT = {".txt", ".md", ".html", ".htm"}
_TYPE_NAMES = {
    ".pdf": "PDF",
    ".docx": "DOCX",
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".wav": "WAV",
    ".mp3": "MP3",
    ".m4a": "M4A",
    ".ogg": "OGG",
    ".mp4": "MP4",
    ".mov": "MOV",
    ".mkv": "MKV",
    ".webm": "WebM",
}


def kind_for_extension(extension: str) -> str | None:
    return next((kind for kind, (allowed, _) in UPLOAD_KINDS.items() if extension in allowed), None)


def upload_extension(kind: str, filename: str) -> str:
    if kind not in UPLOAD_KINDS:
        raise ValueError(f"Loại nguồn không hợp lệ: {kind}. Hỗ trợ: {', '.join(UPLOAD_KINDS)}.")
    extension = Path(filename).suffix.lower()
    allowed = UPLOAD_KINDS[kind][0]
    if extension not in allowed:
        raise ValueError(
            f"Định dạng {extension or '(không có)'} không được hỗ trợ. Hỗ trợ: {', '.join(sorted(allowed))}."
        )
    return extension


def raw_path(data_dir: Path, kind: str, filename: str) -> Path:
    """Where the active raw file of an upload lives; its path is also the document's source identity."""
    return data_dir / UPLOAD_KINDS[kind][1] / Path(filename).name


def signature_matches(extension: str, head: bytes) -> bool:
    if extension == ".pdf":
        return head.lstrip(b"\r\n\t \x00\xef\xbb\xbf").startswith(b"%PDF-")
    if extension == ".docx":
        return head.startswith(b"PK\x03\x04")
    if extension == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if extension in {".jpg", ".jpeg"}:
        return head.startswith(b"\xff\xd8\xff")
    if extension == ".wav":
        return head.startswith(b"RIFF") and head[8:12] == b"WAVE"
    if extension == ".mp3":
        return head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)
    if extension == ".ogg":
        return head.startswith(b"OggS")
    if extension in {".mp4", ".m4a", ".mov"}:
        return head[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"}
    if extension in {".mkv", ".webm"}:
        return head.startswith(b"\x1a\x45\xdf\xa3")
    if extension in _TEXT:
        return b"\x00" not in head  # text files must not contain NUL bytes
    return False


def check_signature(extension: str, head: bytes) -> None:
    if not signature_matches(extension, head):
        name = _TYPE_NAMES.get(extension, extension.lstrip(".").upper() or "văn bản")
        raise ValueError(f"Nội dung tệp không khớp định dạng {name}; tệp có thể bị đổi đuôi hoặc hỏng.")
