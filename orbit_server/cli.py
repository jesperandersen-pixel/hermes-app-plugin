"""Command line: run the server, create the first admin, write the OpenAPI file."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from .config import Settings, settings_from_env


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .app import create_app
    from .routes.accounts import create_user, issue_pairing_code

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = settings_from_env(dev=args.dev)
    app = create_app(settings)
    db = app.state.db
    if args.dev and db.scalar("SELECT COUNT(*) FROM devices") == 0:
        # Nobody is paired yet: make sure there is an admin and print a code for it.
        user_id = db.scalar("SELECT id FROM users WHERE role = 'admin' ORDER BY created_at LIMIT 1")
        user_id = user_id or create_user(db, "Admin", "adult", "admin")
        pairing = issue_pairing_code(db, user_id, None, settings.pairing_code_ttl_seconds)
        print(f"\n  Development admin. Pairing code: {pairing.code}\n", flush=True)
    host = args.host or os.environ.get("ORBIT_HOST", "127.0.0.1")
    port = args.port or int(os.environ.get("ORBIT_PORT", "8787"))
    # Idle connections stay open for a while: a phone that reuses one just as
    # the server closes it loses that request.
    uvicorn.run(app, host=host, port=port, log_level="info", timeout_keep_alive=65)


def _create_admin(args: argparse.Namespace) -> None:
    from .db import Database
    from .routes.accounts import create_user, issue_pairing_code

    settings = settings_from_env()
    db = Database(settings.db_path)
    user_id = create_user(db, args.name, "adult", "admin")
    pairing = issue_pairing_code(db, user_id, None, settings.pairing_code_ttl_seconds)
    print(f"Admin created. Pairing code (valid until {pairing.expires_at}): {pairing.code}")


def _openapi(args: argparse.Namespace) -> None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .app import create_app

    with TemporaryDirectory() as tmp:
        spec = create_app(Settings(data_dir=Path(tmp))).openapi()
    text = json.dumps(spec, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="orbit-server", description="Orbit multi-user server")
    sub = parser.add_subparsers(dest="command", description="Without a command the server is started.")

    parser.add_argument("--dev", action="store_true", help="use the fake agent and create a first admin")
    parser.add_argument("--host", help="bind address (default 127.0.0.1, or ORBIT_HOST)")
    parser.add_argument("--port", type=int, help="port (default 8787, or ORBIT_PORT)")

    admin = sub.add_parser("create-admin", help="create an admin user and print a pairing code")
    admin.add_argument("name")
    admin.set_defaults(func=_create_admin)

    openapi = sub.add_parser("openapi", help="print the OpenAPI document")
    openapi.add_argument("-o", "--output", help="write to this file instead of stdout")
    openapi.set_defaults(func=_openapi)

    args = parser.parse_args(argv)
    (getattr(args, "func", None) or _serve)(args)


if __name__ == "__main__":
    main()
