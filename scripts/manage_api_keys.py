"""Issue, list and revoke API keys. A new key is printed once; only its SHA-256 is stored.

    python -m scripts.manage_api_keys --file /srv/medtutor/secrets/api_keys.json create --id alice --role user
    python -m scripts.manage_api_keys --file ... list [--json]
    python -m scripts.manage_api_keys --file ... disable --id alice

`--file` defaults to $API_KEYS_FILE. A disabled key stops working on the next request, without a restart.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from app.security.api_keys import ROLES, ApiKeyError, ApiKeyStore


def _split(value: str) -> list[str]:
    return [part for part in (value or "").split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=os.getenv("API_KEYS_FILE"), help="key file (default: $API_KEYS_FILE)")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="issue a key (shown once)")
    create.add_argument("--id", required=True, dest="key_id")
    create.add_argument("--role", required=True, choices=ROLES)
    create.add_argument("--groups", default="", help="comma-separated document groups this key may read")
    groups = commands.add_parser("set-groups", help="replace the document groups of a key (empty: public only)")
    groups.add_argument("--id", required=True, dest="key_id")
    groups.add_argument("--groups", required=True, help="comma-separated, or '' for none")
    listing = commands.add_parser("list", help="show key ids, roles and status (never the keys)")
    listing.add_argument("--json", action="store_true")
    disable = commands.add_parser("disable", help="revoke a key")
    disable.add_argument("--id", required=True, dest="key_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.file:
        print("error: pass --file or set API_KEYS_FILE", file=sys.stderr)
        return 1
    store = ApiKeyStore(args.file)
    try:
        if args.command == "create":
            key = store.create(args.key_id, args.role, groups=_split(args.groups))
            print(f"Key for '{args.key_id}' ({args.role}). It is shown only once; store it in a password manager:")
            print(key)
        elif args.command == "list":
            rows = store.list()
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                for row in rows:
                    state = "disabled" if row["disabled"] else "active"
                    groups = ",".join(row["groups"]) or "-"
                    print(f"{row['id']}\t{row['role']}\t{groups}\t{state}\t{row['created_at']}")
        elif args.command == "set-groups":
            names = store.set_groups(args.key_id, _split(args.groups))
            print(f"Groups of '{args.key_id}': {', '.join(names) or '(none: public documents only)'}.")
        else:
            store.disable(args.key_id)
            print(f"Disabled '{args.key_id}'.")
    except ApiKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
