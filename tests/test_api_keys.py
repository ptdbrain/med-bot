"""API-key store: keys are shown once, only their SHA-256 is stored, and a disabled key stops working at once."""

from __future__ import annotations

import json
import os
import stat

import pytest

from app.security.api_keys import ApiKeyError, ApiKeyStore, generate_key, hash_key


def test_a_created_key_verifies_and_only_its_hash_is_stored(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")

    key = store.create("alice", "user")

    principal = store.verify(key)
    assert principal is not None and (principal.key_id, principal.role) == ("alice", "user")
    stored = (tmp_path / "keys.json").read_text(encoding="utf-8")
    assert key not in stored and hash_key(key) in stored
    assert stat.S_IMODE(os.stat(tmp_path / "keys.json").st_mode) == 0o600


def test_unknown_malformed_and_empty_tokens_do_not_verify(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    store.create("alice", "user")

    assert store.verify(generate_key()) is None
    assert store.verify("") is None
    assert store.verify("not-a-key") is None


def test_a_disabled_key_stops_verifying_without_a_restart(tmp_path):
    path = tmp_path / "keys.json"
    reader = ApiKeyStore(path)
    key = reader.create("bob", "admin")
    assert reader.verify(key) is not None

    ApiKeyStore(path).disable("bob")  # another process (the CLI) edits the file

    assert reader.verify(key) is None


def test_key_ids_are_unique_and_roles_are_checked(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    store.create("alice", "user")

    with pytest.raises(ApiKeyError):
        store.create("alice", "admin")
    with pytest.raises(ApiKeyError):
        store.create("carol", "root")
    with pytest.raises(ApiKeyError):
        store.create("bad id!", "user")


def test_a_missing_file_means_no_keys_and_a_corrupt_file_fails_closed(tmp_path):
    assert ApiKeyStore(tmp_path / "absent.json").verify(generate_key()) is None
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    with pytest.raises(ApiKeyError):
        ApiKeyStore(broken).verify(generate_key())


def test_list_never_exposes_hashes(tmp_path):
    store = ApiKeyStore(tmp_path / "keys.json")
    store.create("alice", "user")

    rows = store.list()

    assert rows == [
        {"id": "alice", "role": "user", "groups": [], "disabled": False, "created_at": rows[0]["created_at"]}
    ]
    assert "sha256" not in json.dumps(rows)
