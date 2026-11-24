"""API keys for a closed group of users.

A key is shown once when it is created; only its SHA-256 is stored, in a JSON file kept outside the repository
(mode 0600). The file is re-read when it changes, so disabling a key from the CLI takes effect without a restart.
Keys are random 256-bit tokens, so a plain digest lookup is enough (no password-style stretching needed).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

KEY_PREFIX = "mt_"
ROLES = ("user", "admin")
_KEY_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")


class ApiKeyError(ValueError):
    """Invalid request to the key store, or a key file that cannot be trusted."""


@dataclass(frozen=True)
class Principal:
    key_id: str
    role: str
    # Document groups this key may read besides public documents (an admin reads everything).
    groups: frozenset[str] = frozenset()


def _groups(values) -> list[str]:
    from app.retrieval.access_scope import normalize_groups

    try:
        return normalize_groups(values or [])
    except ValueError as exc:
        raise ApiKeyError(str(exc)) from exc


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class ApiKeyStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._signature: tuple | None = None
        self._by_hash: dict[str, Principal] = {}

    # -- reading ---------------------------------------------------------------------------------------------

    def _signature_of_file(self) -> tuple | None:
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return None
        return (info.st_ino, info.st_mtime_ns, info.st_size)

    def _read(self) -> list[dict]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        try:
            data = json.loads(raw)
            entries = data["keys"]
            if not isinstance(entries, list) or not all(
                isinstance(item, dict) and {"id", "role", "sha256"} <= item.keys() and item["role"] in ROLES
                for item in entries
            ):
                raise ValueError("unexpected structure")
        except (ValueError, KeyError, TypeError) as exc:
            raise ApiKeyError(f"API key file {self.path} is unreadable: {exc}") from exc
        return entries

    def _refresh(self) -> None:
        signature = self._signature_of_file()
        if signature is not None and signature == self._signature:
            return
        entries = self._read()
        self._by_hash = {
            entry["sha256"]: Principal(entry["id"], entry["role"], frozenset(entry.get("groups") or ()))
            for entry in entries
            if not entry.get("disabled")
        }
        self._signature = signature

    def verify(self, token: str) -> Principal | None:
        """The principal of an enabled key, or None. A corrupt key file raises `ApiKeyError` (fail closed)."""
        if not token.startswith(KEY_PREFIX):
            return None
        with self._lock:
            self._refresh()
            return self._by_hash.get(hash_key(token))

    def active_count(self) -> int:
        with self._lock:
            self._refresh()
            return len(self._by_hash)

    def list(self) -> list[dict]:
        return [
            {
                "id": entry["id"],
                "role": entry["role"],
                "groups": list(entry.get("groups") or []),
                "disabled": bool(entry.get("disabled")),
                "created_at": entry.get("created_at"),
            }
            for entry in self._read()
        ]

    # -- writing (CLI) ---------------------------------------------------------------------------------------

    def _write(self, entries: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".keys-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump({"keys": entries}, file, indent=2)
                file.write("\n")
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)  # atomic: a reader never sees a half-written file
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def create(self, key_id: str, role: str, groups=()) -> str:
        names = _groups(groups)
        if role not in ROLES:
            raise ApiKeyError(f"role must be one of {', '.join(ROLES)}")
        if not _KEY_ID.match(key_id):
            raise ApiKeyError("key id: 1-48 characters of a-z, 0-9, '.', '_' or '-', starting with a letter or digit")
        entries = self._read()
        if any(entry["id"] == key_id for entry in entries):
            raise ApiKeyError(f"key id '{key_id}' already exists")
        key = generate_key()
        entries.append(
            {
                "id": key_id,
                "role": role,
                "groups": names,
                "sha256": hash_key(key),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "disabled": False,
            }
        )
        self._write(entries)
        return key

    def set_groups(self, key_id: str, groups) -> list[str]:
        names = _groups(groups)
        entries = self._read()
        matches = [entry for entry in entries if entry["id"] == key_id]
        if not matches:
            raise ApiKeyError(f"unknown key id '{key_id}'")
        matches[0]["groups"] = names
        self._write(entries)
        return names

    def disable(self, key_id: str) -> None:
        entries = self._read()
        matches = [entry for entry in entries if entry["id"] == key_id]
        if not matches:
            raise ApiKeyError(f"unknown key id '{key_id}'")
        matches[0]["disabled"] = True
        self._write(entries)
