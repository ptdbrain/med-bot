"""CLI that administrators use to issue, list and revoke API keys."""

from __future__ import annotations

import json

from app.security.api_keys import ApiKeyStore
from scripts.manage_api_keys import main


def run(tmp_path, capsys, *args):
    code = main(["--file", str(tmp_path / "keys.json"), *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_create_prints_the_key_once_and_the_key_works(tmp_path, capsys):
    code, out, _ = run(tmp_path, capsys, "create", "--id", "alice", "--role", "user")

    key = next(line for line in out.splitlines() if line.startswith("mt_"))
    assert code == 0
    assert ApiKeyStore(tmp_path / "keys.json").verify(key).key_id == "alice"
    _, listing, _ = run(tmp_path, capsys, "list")
    assert key not in listing and "alice" in listing  # never shown again


def test_list_as_json_has_no_secrets(tmp_path, capsys):
    run(tmp_path, capsys, "create", "--id", "alice", "--role", "user")

    _, out, _ = run(tmp_path, capsys, "list", "--json")

    rows = json.loads(out)
    assert [(row["id"], row["role"], row["disabled"]) for row in rows] == [("alice", "user", False)]
    assert "sha256" not in out


def test_disable_revokes_the_key_and_unknown_ids_fail(tmp_path, capsys):
    _, out, _ = run(tmp_path, capsys, "create", "--id", "bob", "--role", "admin")
    key = next(line for line in out.splitlines() if line.startswith("mt_"))

    assert run(tmp_path, capsys, "disable", "--id", "bob")[0] == 0
    assert ApiKeyStore(tmp_path / "keys.json").verify(key) is None
    code, _, err = run(tmp_path, capsys, "disable", "--id", "nobody")
    assert code == 1 and "nobody" in err


def test_invalid_input_exits_with_an_error_not_a_traceback(tmp_path, capsys):
    code, _, err = run(tmp_path, capsys, "create", "--id", "Bad Id", "--role", "user")

    assert code == 1 and "key id" in err
