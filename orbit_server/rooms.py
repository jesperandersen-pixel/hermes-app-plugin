"""Rooms: several people and one agent in one conversation (the "rooms"
feature, off unless the agent's owner turns it on).

A room is one Hermes session shared by its people: the plugin posts each
message to Hermes as a group message with the sender's id and name, and
Hermes, with `group_sessions_per_user: false`, keeps one history for the
room and writes `[Name]` in front of each message itself.

A direct room is one member's own conversation with the agent (one per
member and staff): only that member opens it, the agent answers every
message, and it is its own Hermes session, so nothing said there reaches
the staff's room or another member's.

In the staff's room the agent answers only when a message is addressed to it (an explicit
`to_agent`, or its name in the text), the way Hermes' own adapters do with
`require_mention`. What was said in between is kept here without a turn and
given to Hermes with the next addressed message as `channel_context`, as
Hermes' Discord adapter does with its history backfill.

Turns in one room run one at a time, in order (a queue per room). Every
message and every change of one gets the next `rev`; a phone that asks for
rev > N gets everything it missed, and the reply as it is written arrives as
`delta` events to whoever is listening.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import AsyncIterator

from .agents import AgentError, AgentRequest, AgentRegistry, TextDelta, TextReplace, ToolProgress
from .config import Settings
from .db import Database, new_id, now_iso
from .errors import ApiError, not_found

log = logging.getLogger("orbit.rooms")

CHAT_PREFIX = "room-"
CONTEXT_LIMIT = 40  # messages given as context at most
MAX_TEXT = 20_000
VIEW_KEYS = ("section", "period", "game")
VIEW_VALUE = re.compile(r"[A-Za-z0-9_-]{1,60}")


def chat_id(room_id: str) -> str:
    return CHAT_PREFIX + room_id


class RoomService:
    def __init__(self, db: Database, agents: AgentRegistry, settings: Settings):
        self._db, self._agents, self._settings = db, agents, settings
        self._queues: dict[str, asyncio.Queue] = {}
        self._workers: dict[str, asyncio.Task] = {}
        self._listeners: dict[str, set[asyncio.Queue]] = {}
        db.execute("INSERT OR IGNORE INTO room_revs (id, rev) VALUES (1, 0)")

    @property
    def enabled(self) -> bool:
        return "rooms" in self._settings.features

    # ---- who may do what

    def membership(self, user_id: str, staff_id: str) -> str | None:
        """The person's role in a staff, or None when they are not in it."""
        return self._db.scalar(
            "SELECT role FROM staff_members WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL",
            (staff_id, user_id),
        )

    def room_for(self, user_id: str, room_id: str):
        """The room, if the person is in its staff and, for a direct room,
        is its member. Anyone else is told it does not exist."""
        room = self._db.one("SELECT * FROM rooms WHERE id = ?", (room_id,))
        if room is None or self.membership(user_id, room["staff_id"]) is None \
                or (room["member_id"] is not None and room["member_id"] != user_id):
            raise not_found("Room")
        return room

    def direct(self, user_id: str, staff_id: str):
        """The member's own conversation with the agent in this staff, made
        the first time it is asked for."""
        if self.membership(user_id, staff_id) is None:
            raise not_found("Staff")
        room = self._db.one("SELECT * FROM rooms WHERE staff_id = ? AND member_id = ?", (staff_id, user_id))
        if room is None:
            now = now_iso()
            self._db.execute(
                "INSERT OR IGNORE INTO rooms (id, staff_id, title, match_id, member_id, created_at, updated_at)"
                " VALUES (?, ?, ?, NULL, ?, ?, ?)",
                (new_id(), staff_id, "Bobby", user_id, now, now),
            )
            room = self._db.one("SELECT * FROM rooms WHERE staff_id = ? AND member_id = ?", (staff_id, user_id))
        return room

    def staffs_of(self, user_id: str) -> list:
        return self._db.all(
            "SELECT s.id, s.name, m.role FROM staff_members m JOIN staffs s ON s.id = m.staff_id"
            " WHERE m.user_id = ? AND m.removed_at IS NULL ORDER BY s.name",
            (user_id,),
        )

    def rooms_of(self, user_id: str) -> list:
        return self._db.all(
            "SELECT r.* FROM rooms r JOIN staff_members m ON m.staff_id = r.staff_id"
            " WHERE m.user_id = ? AND m.removed_at IS NULL AND r.member_id IS NULL ORDER BY r.updated_at DESC",
            (user_id,),
        )

    def members(self, staff_id: str) -> list:
        return self._db.all(
            "SELECT u.id, u.name, m.role FROM staff_members m JOIN users u ON u.id = m.user_id"
            " WHERE m.staff_id = ? AND m.removed_at IS NULL AND u.disabled_at IS NULL ORDER BY u.name",
            (staff_id,),
        )

    # ---- set up by the owner (from the command line)

    def add_staff(self, staff_id: str, name: str) -> None:
        from .library import check_slug
        check_slug(staff_id, "staff")
        self._db.execute("INSERT OR IGNORE INTO staffs (id, name, created_at) VALUES (?, ?, ?)",
                         (staff_id, name.strip() or staff_id, now_iso()))

    def add_member(self, staff_id: str, user_id: str, role: str) -> None:
        if role not in ("coach", "staff"):
            raise ValueError("role must be coach or staff")
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO staff_members (staff_id, user_id, role, added_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT (staff_id, user_id) DO UPDATE SET role = excluded.role, removed_at = NULL",
                (staff_id, user_id, role, now_iso()),
            )
            self._db.execute("UPDATE users SET scope = 'rooms' WHERE id = ? AND role != 'admin'", (user_id,))

    def remove_member(self, staff_id: str, user_id: str) -> None:
        """Out of the staff: their open streams end at once and every later
        call about the staff's rooms is answered as if they did not exist."""
        self._db.execute(
            "UPDATE staff_members SET removed_at = ? WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL",
            (now_iso(), staff_id, user_id),
        )
        for room in self._db.all("SELECT id FROM rooms WHERE staff_id = ?", (staff_id,)):
            self._changed(room["id"])

    def add_room(self, staff_id: str, title: str, match_id: str | None = None) -> str:
        if self._db.one("SELECT 1 FROM staffs WHERE id = ?", (staff_id,)) is None:
            raise not_found("Staff")
        title = " ".join(title.split())
        if not title:
            raise ApiError(422, "validation_error", "A room needs a title")
        room_id, now = new_id(), now_iso()
        self._db.execute(
            "INSERT INTO rooms (id, staff_id, title, match_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (room_id, staff_id, title, match_id, now, now),
        )
        return room_id

    def note_decision(self, user_id: str, room_id: str, decision: dict, idempotency_key: str) -> dict:
        """A decision taken in the room: a line in the room that points to
        the library version."""
        text = f"Beslutning: {decision['title']} (version {decision['version']})"
        message, _ = self.post(user_id, room_id, text, idempotency_key, to_agent=False, plain=True,
                               shared={"kind": "decision", "item": decision["id"], "version": decision["version"]},
                               decision_id=f"{decision['id']}@{decision['version']}")
        return message

    # ---- messages

    def _next_rev(self) -> int:
        return int(self._db.scalar("UPDATE room_revs SET rev = rev + 1 WHERE id = 1 RETURNING rev"))

    def message(self, message_id: str) -> dict:
        rows = self._db.all(
            "SELECT m.*, u.name AS sender_name FROM room_messages m LEFT JOIN users u ON u.id = m.sender_id"
            " WHERE m.id = ?", (message_id,))
        return as_dict(rows[0])

    def by_key(self, user_id: str, room_id: str, key: str) -> dict | None:
        found = self._db.scalar(
            "SELECT id FROM room_messages WHERE room_id = ? AND sender_id = ? AND idempotency_key = ?",
            (room_id, user_id, key),
        )
        return self.message(found) if found else None

    def messages_after(self, room_id: str, after: int, limit: int = 200) -> list[dict]:
        rows = self._db.all(
            "SELECT m.*, u.name AS sender_name FROM room_messages m LEFT JOIN users u ON u.id = m.sender_id"
            " WHERE m.room_id = ? AND m.rev > ? ORDER BY m.rev LIMIT ?",
            (room_id, after, limit),
        )
        return [as_dict(r) for r in rows]

    def addressed(self, text: str) -> bool:
        if not self._settings.require_mention:
            return True
        for name in self._settings.mention_names:
            if re.search(rf"(?<![\w@])@?{re.escape(name)}(?!\w)", text, re.IGNORECASE):
                return True
        return False

    def post(self, user_id: str, room_id: str, text: str, idempotency_key: str, *,
             to_agent: bool = False, shared: dict | None = None, plain: bool = False,
             decision_id: str | None = None) -> tuple[dict, bool]:
        """Saves a person's message. Returns (message, new): the same key
        from the same person gives the message it already made, so a phone
        that sends again after a lost answer makes one message."""
        room = self.room_for(user_id, room_id)
        text = text.strip()
        if not text:
            raise ApiError(422, "validation_error", "A message needs text")
        if len(text) > MAX_TEXT:
            raise ApiError(413, "message_too_long", f"A message can be at most {MAX_TEXT} characters")
        key = (idempotency_key or "").strip()
        if not key or len(key) > 100:
            raise ApiError(422, "validation_error", "Give an idempotency_key of at most 100 characters")
        if shared and shared.get("kind") == "context":
            shared = self._context(room["staff_id"], shared)
        # `plain`: a line the app writes itself, never a turn for the agent.
        # In a direct room every message is to the agent.
        to_agent = False if plain else (to_agent or room["member_id"] is not None or self.addressed(text))
        message_id, now = new_id(), now_iso()
        with self._db.transaction():
            existing = self._db.scalar(
                "SELECT id FROM room_messages WHERE room_id = ? AND sender_id = ? AND idempotency_key = ?",
                (room_id, user_id, key),
            )
            if existing:
                return self.message(existing), False
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, to_agent, shared,"
                " decision_id, idempotency_key, created_at) VALUES (?, ?, ?, ?, 'user', ?, 'complete', ?, ?, ?, ?, ?)",
                (self._next_rev(), message_id, room_id, user_id, text, int(to_agent),
                 json.dumps(shared, ensure_ascii=False) if shared else None, decision_id, key, now),
            )
            self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now, room_id))
        self._changed(room_id)
        if to_agent:
            self._enqueue(room["id"], message_id)
        return self.message(message_id), True

    def _context(self, staff_id: str, shared: dict) -> dict:
        """What a question is about, as the app sends it: exact versions in
        the staff's own library (a report, a player, stats) and the match.
        Each must exist, so the agent looks up what the coach saw."""
        from .library import Library, LibraryError

        refs = shared.get("refs")
        if not isinstance(refs, list) or not 1 <= len(refs) <= 6:
            raise ApiError(422, "validation_error", "A context names 1 to 6 library versions")
        if "library" not in self._settings.features or self._settings.library_dir is None:
            raise ApiError(422, "unknown_reference", "The staff has no library")
        library, found = Library(self._settings.library_dir), []
        for ref in refs:
            item, version = (ref or {}).get("item"), (ref or {}).get("version")
            try:
                v = library.get(staff_id, str(item), int(version)) if item and version else None
            except (LibraryError, ValueError, TypeError):
                v = None
            if v is None:
                raise ApiError(422, "unknown_reference", "A referenced version is not in the staff's library")
            found.append({"item": v["id"], "version": v["version"], "kind": v["kind"], "title": v["title"]})
        match = shared.get("match_id")
        context = {"kind": "context", "refs": found, "match_id": str(match)[:100] if match else None}
        # Optional: what part of it was on the screen (section, period, game).
        view = shared.get("view")
        if view is not None:
            if not isinstance(view, dict) or not all(
                    k in VIEW_KEYS and isinstance(v, str) and VIEW_VALUE.fullmatch(v) for k, v in view.items()):
                raise ApiError(422, "validation_error", "A view names a section, a period or a game")
            if view:
                context["view"] = view
        return context

    def from_agent(self, room_id: str, text: str) -> dict | None:
        """A message the agent sent to the room on its own (send_message)."""
        if self._db.one("SELECT 1 FROM rooms WHERE id = ?", (room_id,)) is None or not text.strip():
            return None
        message_id, now = new_id(), now_iso()
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, created_at)"
                " VALUES (?, ?, ?, NULL, 'assistant', ?, 'complete', ?)",
                (self._next_rev(), message_id, room_id, text.strip(), now),
            )
            self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now, room_id))
        self._changed(room_id)
        return self.message(message_id)

    # ---- listening

    def listen(self, room_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self._listeners.setdefault(room_id, set()).add(queue)
        return queue

    def stop_listening(self, room_id: str, queue: asyncio.Queue) -> None:
        self._listeners.get(room_id, set()).discard(queue)

    def _publish(self, room_id: str, event: tuple[str, dict]) -> None:
        for queue in list(self._listeners.get(room_id, ())):
            queue.put_nowait(event)

    def _changed(self, room_id: str) -> None:
        self._publish(room_id, ("changed", {}))

    # ---- turns

    def _enqueue(self, room_id: str, message_id: str) -> None:
        queue = self._queues.setdefault(room_id, asyncio.Queue())
        queue.put_nowait(message_id)
        worker = self._workers.get(room_id)
        if worker is None or worker.done():
            self._workers[room_id] = asyncio.create_task(self._work(room_id, queue))

    async def _work(self, room_id: str, queue: asyncio.Queue) -> None:
        while not queue.empty():
            message_id = await queue.get()
            try:
                await self._turn(room_id, message_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("room turn crashed")

    def context_for(self, room_id: str, trigger: dict) -> str | None:
        """What was said in the room since the agent last took part, before
        the message that addresses it: Hermes gets it as channel_context."""
        last = self._db.scalar(
            "SELECT MAX(rev) FROM room_messages WHERE room_id = ? AND rev < ? AND (role = 'assistant' OR to_agent = 1)",
            (room_id, trigger["rev"]),
        ) or 0
        rows = self._db.all(
            "SELECT m.content, u.name FROM room_messages m JOIN users u ON u.id = m.sender_id"
            " WHERE m.room_id = ? AND m.role = 'user' AND m.to_agent = 0 AND m.rev > ? AND m.rev < ?"
            " ORDER BY m.rev DESC LIMIT ?",
            (room_id, last, trigger["rev"], CONTEXT_LIMIT),
        )
        if not rows:
            return None
        lines = [f"[{_safe_name(r['name'])}] {r['content']}" for r in reversed(rows)]
        return "[Recent channel messages]\n" + "\n".join(lines)

    async def _turn(self, room_id: str, trigger_id: str) -> None:
        trigger = self.message(trigger_id)
        sender = self._db.one("SELECT id, name FROM users WHERE id = ?", (trigger["sender"]["id"],))
        direct = self._db.scalar("SELECT member_id FROM rooms WHERE id = ?", (room_id,)) is not None
        reply_id, now = new_id(), now_iso()
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, reply_to, created_at)"
                " VALUES (?, ?, ?, NULL, 'assistant', '', 'streaming', ?, ?)",
                (self._next_rev(), reply_id, room_id, trigger_id, now),
            )
        self._changed(room_id)
        text = trigger["content"]
        if (trigger.get("shared") or {}).get("kind") == "context":
            text = context_line(trigger["shared"]) + "\n\n" + text
        request = AgentRequest(
            user_id=sender["id"], conversation_id=room_id, chat_id=chat_id(room_id), text=text,
            chat_type="dm" if direct else "group", sender_id=sender["id"], sender_name=sender["name"],
            channel_context=None if direct else self.context_for(room_id, trigger),
        )
        parts: list[str] = []
        note, status = "", "complete"
        try:
            agent = self._agent()
            async with asyncio.timeout(self._settings.agent_timeout_seconds):
                async for event in agent.stream_reply(request):
                    if isinstance(event, TextDelta):
                        parts.append(event.text)
                        self._publish(room_id, ("delta", {"message_id": reply_id, "text": event.text}))
                    elif isinstance(event, TextReplace):
                        parts[:] = [event.text]
                        self._publish(room_id, ("delta", {"message_id": reply_id, "replace": event.text}))
                    elif isinstance(event, ToolProgress):
                        if "".join(parts).strip():
                            note = "".join(parts)
                        parts.clear()
                        self._publish(room_id, ("tool", {"message_id": reply_id, "label": event.label}))
        except (AgentError, TimeoutError) as exc:
            log.warning("room turn failed: %s", getattr(exc, "code", type(exc).__name__))
            status = "failed"
        except asyncio.CancelledError:
            status = "failed"
            raise
        finally:
            content = ("".join(parts) if "".join(parts).strip() else note).strip()
            with self._db.transaction():
                self._db.execute(
                    "UPDATE room_messages SET content = ?, status = ?, rev = ? WHERE id = ?",
                    (content, status, self._next_rev(), reply_id),
                )
                self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now_iso(), room_id))
            self._changed(room_id)

    def _agent(self):
        name = self._settings.rooms_agent or self._settings.default_agent
        if not name:
            raise AgentError("agent_unavailable", "No agent is set up for rooms")
        try:
            return self._agents.named(name)
        except ApiError as exc:
            raise AgentError(exc.code, exc.message) from None

    async def shutdown(self) -> None:
        workers = list(self._workers.values())
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    async def stream(self, room_id: str, after: int, still_allowed, keepalive: float) -> AsyncIterator[str]:
        """Server-sent events: every message with rev > after, then each new
        one or change as it happens, and the reply being written as deltas.
        Ends when `still_allowed()` turns false (device removed, member left)."""
        queue = self.listen(room_id)
        try:
            cursor = after
            pending = True
            while True:
                if not still_allowed():
                    yield _sse("gone", {})
                    return
                if pending:
                    for m in self.messages_after(room_id, cursor):
                        cursor = max(cursor, m["rev"])
                        yield _sse("message", m)
                    pending = False
                try:
                    kind, data = await asyncio.wait_for(queue.get(), keepalive)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if kind == "changed":
                    pending = True
                else:
                    yield _sse(kind, data)
        finally:
            self.stop_listening(room_id, queue)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _safe_name(name: str) -> str:
    return re.sub(r"[\[\]\r\n\x00-\x1f]", " ", name or "?").strip() or "?"


def as_dict(row) -> dict:
    shared = row["shared"]
    return {
        "id": row["id"],
        "rev": row["rev"],
        "room_id": row["room_id"],
        "role": row["role"],
        "sender": {"id": row["sender_id"], "name": row["sender_name"]} if row["sender_id"] else None,
        "content": row["content"],
        "status": row["status"],
        "to_agent": bool(row["to_agent"]),
        "reply_to": row["reply_to"],
        "shared": json.loads(shared) if shared else None,
        "decision_id": row["decision_id"],
        "created_at": row["created_at"],
    }


def context_line(shared: dict) -> str:
    """The context the coach asked from, for the agent: exact versions to
    read with staff_library_read (item and version), not the newest."""
    refs = "; ".join(f"{r['kind']} \"{r['title']}\" = {r['item']} v{r['version']}" for r in shared.get("refs") or [])
    match = f"; match {shared['match_id']}" if shared.get("match_id") else ""
    view = ", ".join(f"{k} {v}" for k, v in (shared.get("view") or {}).items())
    if view:
        match += f"; the coach is looking at {view}, so answer for that and name the period"
    return (f"[Asked from the app about: {refs}{match}. Read exactly these versions with staff_library_read "
            "(item and version) and say which version you answer about.]")

