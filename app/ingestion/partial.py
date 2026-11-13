"""When an extraction is incomplete enough that a person should confirm it before it is published.

Two cases: pages that failed (OCR error or timeout, nothing readable), and a replacement that has fewer usable
pages than the revision it replaces. A document with no usable text at all is not partial; it fails earlier.
"""

from __future__ import annotations


def usable_pages(summary: dict) -> int:
    return int(summary.get("pages", 0)) - int(summary.get("blank_pages", 0)) - len(summary.get("failed_pages") or [])


def assess_partial(summary: dict | None, previous: dict | None) -> list[dict]:
    """Issues in a new extraction `summary`, compared with the `previous` active revision's summary."""
    if not summary:
        return []
    issues: list[dict] = []
    failed = list(summary.get("failed_pages") or [])
    if failed:
        pages = ", ".join(str(page) for page in failed)
        issues.append(
            {
                "code": "pages_failed",
                "pages": failed,
                "message": f"Không đọc được {len(failed)} trang (trang {pages}); nội dung các trang này sẽ bị thiếu.",
            }
        )
    if previous:
        before, after = usable_pages(previous), usable_pages(summary)
        if after < before:
            issues.append(
                {
                    "code": "pages_lost",
                    "pages": [],
                    "message": (
                        f"Bản mới có {after} trang dùng được, ít hơn bản đang hoạt động ({before} trang); "
                        "xuất bản sẽ làm mất nội dung đang được trích dẫn."
                    ),
                }
            )
    return issues
