from __future__ import annotations

import json
import logging
import traceback
from datetime import UTC, datetime

TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
HANDLER_NAME = "medtutor"
_STANDARD_ATTRIBUTES = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Fields passed with `extra=` are included.

    An exception is reduced to its type and where it was raised: its message could quote user text, which may be
    health information and must not be copied into logs.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({key: value for key, value in record.__dict__.items() if key not in _STANDARD_ATTRIBUTES})
        if record.exc_info and record.exc_info[0] is not None:
            frames = traceback.extract_tb(record.exc_info[2])
            payload["exc_type"] = record.exc_info[0].__name__
            if frames:
                payload["exc_where"] = f"{frames[-1].filename}:{frames[-1].lineno}"
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(log_format: str = "text") -> None:
    """Install (once) a handler of ours on the root logger and give it the requested format."""
    root = logging.getLogger()
    handler = next((item for item in root.handlers if item.name == HANDLER_NAME), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler.name = HANDLER_NAME
        root.addHandler(handler)
    handler.setFormatter(JsonFormatter() if log_format == "json" else logging.Formatter(TEXT_FORMAT))
    root.setLevel(logging.INFO)
