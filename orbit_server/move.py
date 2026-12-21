"""Moves a person's topics with one agent from the Orbit server into that
agent's own Hermes (the app plugin's app API), files included.

The topic keeps its id, which is also the chat id Hermes knows it by, so the
agent's own session for the topic carries on.

    # on the Orbit server's machine
    python -m orbit_server.move export --db orbit.sqlite3 --files attachments \\
        --user <person id> [--agent <added agent>] --out <folder>
    # in the Hermes (HERMES_HOME set): adds them for the app's one person
    python -m orbit_server.move import <folder>
    # back on the server, once the import is checked
    python -m orbit_server.move remove --db orbit.sqlite3 --files attachments <folder>

Each step writes only what it names; the server and the app API may keep
running.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path

MANIFEST = "topics.json"


def _rows(db: sqlite3.Connection, sql: str, args: tuple) -> list[dict]:
    db.row_factory = sqlite3.Row
    return [dict(row) for row in db.execute(sql, args)]


def export(db_path: Path, files: Path, user_id: str, agent: str | None, out: Path) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    if agent:
        conversations = _rows(db, "SELECT * FROM conversations WHERE user_id = ? AND agent_name = ?"
                                  " ORDER BY created_at", (user_id, agent))
    else:
        conversations = _rows(db, "SELECT * FROM conversations WHERE user_id = ? AND agent_name IS NULL"
                                  " ORDER BY created_at", (user_id,))
    ids = [c["id"] for c in conversations]
    marks = ",".join("?" * len(ids))
    messages = _rows(db, f"SELECT * FROM messages WHERE conversation_id IN ({marks}) ORDER BY seq", tuple(ids)) if ids else []
    message_ids = [m["id"] for m in messages]
    marks = ",".join("?" * len(message_ids))
    attachments = _rows(db, f"SELECT * FROM attachments WHERE message_id IN ({marks})",
                        tuple(message_ids)) if message_ids else []
    db.close()
    (out / "files").mkdir(parents=True, exist_ok=True)
    for a in attachments:
        source = files / user_id / a["stored_name"]
        if source.exists():
            shutil.copy2(source, out / "files" / a["stored_name"])
    manifest = {"user_id": user_id, "agent": agent, "conversations": conversations,
                "messages": messages, "attachments": attachments}
    (out / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False))
    (out / MANIFEST).chmod(0o600)
    return {"conversations": len(conversations), "messages": len(messages), "attachments": len(attachments)}


def import_into(folder: Path, db_path: Path, files: Path, owner: str) -> dict:
    """Adds the exported topics for `owner`. A topic already there is left as it is."""
    manifest = json.loads((folder / MANIFEST).read_text())
    db = sqlite3.connect(db_path, timeout=30)
    added = {"conversations": 0, "messages": 0, "attachments": 0}
    with db:
        for c in manifest["conversations"]:
            if db.execute("SELECT 1 FROM conversations WHERE id = ?", (c["id"],)).fetchone():
                continue
            db.execute("INSERT INTO conversations (id, user_id, title, agent_name, created_at, updated_at)"
                       " VALUES (?, ?, ?, NULL, ?, ?)", (c["id"], owner, c["title"], c["created_at"], c["updated_at"]))
            added["conversations"] += 1
        for m in manifest["messages"]:
            if db.execute("SELECT 1 FROM messages WHERE id = ?", (m["id"],)).fetchone():
                continue
            status = m["status"] if m["status"] != "streaming" else "failed"
            db.execute("INSERT INTO messages (id, conversation_id, user_id, role, content, status, error_code, created_at)"
                       " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (m["id"], m["conversation_id"], owner, m["role"], m["content"], status,
                        m["error_code"], m["created_at"]))
            added["messages"] += 1
        (files / owner).mkdir(parents=True, exist_ok=True)
        for a in manifest["attachments"]:
            if db.execute("SELECT 1 FROM attachments WHERE id = ?", (a["id"],)).fetchone():
                continue
            source = folder / "files" / a["stored_name"]
            if not source.exists():
                continue
            shutil.copy2(source, files / owner / a["stored_name"])
            db.execute("INSERT INTO attachments (id, user_id, message_id, filename, media_type, size_bytes, sha256,"
                       " stored_name, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (a["id"], owner, a["message_id"], a["filename"], a["media_type"], a["size_bytes"],
                        a["sha256"], a["stored_name"], a["created_at"]))
            added["attachments"] += 1
    db.close()
    return added


def remove(folder: Path, db_path: Path, files: Path) -> dict:
    """Deletes the exported topics from the server: only rows and files the
    export listed, and only for the person it was made for."""
    manifest = json.loads((folder / MANIFEST).read_text())
    user_id = manifest["user_id"]
    db = sqlite3.connect(db_path, timeout=30)
    gone = {"conversations": 0, "messages": 0, "attachments": 0}
    with db:
        for a in manifest["attachments"]:
            gone["attachments"] += db.execute("DELETE FROM attachments WHERE id = ? AND user_id = ?",
                                              (a["id"], user_id)).rowcount
        for c in manifest["conversations"]:
            gone["messages"] += db.execute("DELETE FROM messages WHERE conversation_id = ? AND user_id = ?",
                                           (c["id"], user_id)).rowcount
            db.execute("DELETE FROM agent_homes WHERE conversation_id = ? AND user_id = ?", (c["id"], user_id))
            gone["conversations"] += db.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?",
                                                (c["id"], user_id)).rowcount
    db.close()
    for a in manifest["attachments"]:
        (files / user_id / a["stored_name"]).unlink(missing_ok=True)
    return gone


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="orbit_server.move")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--db", type=Path, required=True)
    e.add_argument("--files", type=Path, required=True)
    e.add_argument("--user", required=True)
    e.add_argument("--agent", default=None, help="an added agent's name; leave out for the person's own")
    e.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("import")
    i.add_argument("folder", type=Path)
    r = sub.add_parser("remove")
    r.add_argument("--db", type=Path, required=True)
    r.add_argument("--files", type=Path, required=True)
    r.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        print(json.dumps(export(args.db, args.files, args.user, args.agent, args.out)))
    elif args.command == "import":
        from . import embedded
        from .db import Database

        s = embedded.settings(embedded.hermes_home(), "", "")
        owner = embedded.owner(Database(s.db_path))
        print(json.dumps(import_into(args.folder, s.db_path, s.attachments_dir, owner)))
    else:
        print(json.dumps(remove(args.folder, args.db, args.files)))


if __name__ == "__main__":
    main()
