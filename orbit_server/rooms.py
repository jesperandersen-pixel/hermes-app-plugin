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

With the "decisions" feature the agent takes part the way a colleague does:
- One person in the staff: it answers every message; nobody needs to name it.
- Several: once a person has addressed it, that person's next messages are to
  it too (a dialogue), until they end it, another person speaks without
  addressing it, or ten minutes pass.
- What the others say among themselves is read once, when it has been quiet
  for a while: one turn in the same Hermes session, whose only visible result
  can be a proposed decision (see decisions.py).

Files (the "files" feature): what the agent sends with a reply becomes the
reply's own `media` in a direct room, and a person can send it a PDF there.
Nothing is lost in silence: a file that was not delivered, a reply that was
stopped and one a restart cut off say so in the message's `issues`.

Turns in one room run one at a time, in order (a queue per room). Every
message and every change of one gets the next `rev`; a phone that asks for
rev > N gets everything it missed, and the reply as it is written arrives as
`delta` events to whoever is listening.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import replace
from datetime import UTC, datetime
from typing import AsyncIterator

from .agents import (
    AgentAttachment, AgentError, AgentRegistry, AgentRequest, FileLost, FileOut, Heard, TextDelta, TextReplace, ToolProgress,
)
from . import attachments as files
from .alerts import Alerts
from .chat import store_reply_file
from .config import Settings
from .db import Database, new_id, now_iso
from .decisions import CARD, CARD_ONLY, Decisions, as_text, is_card, source_card
from .errors import ApiError, not_found
from .find import Find
from .intelligence import Intelligence
from .coaching import Coaching
from .pdftext import words as pdf_words
from .plan import Plans

log = logging.getLogger("orbit.rooms")

# A finished answer in a person's own room is told to their phones unless
# the app says within this long that it is on their screen.
REPLY_KIND = "room_reply"
REPLY_GRACE = 4.0

CHAT_PREFIX = "room-"
CONTEXT_LIMIT = 40  # messages given as context at most
MAX_TEXT = 20_000
MAX_SENT_BYTES = 40 * 1024 * 1024  # in one message: the channel takes 64 MB, and base64 grows a file by a third
# Why something is missing from a message, in words for an app that does not
# know the code. {name} is the file.
ISSUES = {
    "file_too_large": "{name} was not delivered: it is too large.",
    "file_unavailable": "{name} was not delivered: it could not be read.",
    "file_not_shared": "{name} was not delivered: files from the agent only reach a person's own conversation.",
    "files_off": "{name} was not delivered: files are not turned on for this agent.",
    "stopped": "Stopped.",
    "interrupted": "The reply was cut off by a restart. Ask again.",
}
VIEW_KEYS = ("section", "period", "game", "until")
QUIET = ""  # in a room's queue instead of a message id: read the discussion
QUIET_ID = "app-quiet"  # who that turn is from, for the agent's tools
QUIET_NAME = "FIVE app"
ROOM_FILE_TYPES = ("application/pdf",)  # what a person can send besides photos and a voice note
RECENT_SECONDS = 3600  # a discussion this new is still read after a restart
VIEW_VALUE = re.compile(r"[A-Za-z0-9_-]{1,60}")


def chat_id(room_id: str) -> str:
    return CHAT_PREFIX + room_id


class RoomService:
    def __init__(self, db: Database, agents: AgentRegistry, settings: Settings):
        self._db, self._agents, self._settings = db, agents, settings
        self._queues: dict[str, asyncio.Queue] = {}
        self._workers: dict[str, asyncio.Task] = {}
        self._listeners: dict[str, set[asyncio.Queue]] = {}
        self._timers: dict[str, asyncio.Task] = {}
        self._writing: dict[str, tuple[str, str, asyncio.Task]] = {}  # room -> (reply, who asked, its turn)
        self._stopped: set[str] = set()  # replies whose person pressed stop
        self.push = None  # the queue for notifications (app.py)
        self.reply_grace = REPLY_GRACE
        self._telling: set[asyncio.Task] = set()
        self.decisions = Decisions(db, settings.library_dir if "library" in settings.features else None,
                                   settings.task_timezone)
        self.plans = Plans(db, self.decisions, settings.data_dir)
        self.coaching = Coaching(db, self.plans)
        self.alerts = Alerts(db, self.decisions)
        self.intelligence = Intelligence(db, self.decisions, None, settings.intelligence_provider, settings.task_timezone)
        self.intelligence._find = Find(db, self.decisions, self.intelligence if self.knowing else None)
        if self.coached:
            self.plans.principles = lambda staff: self.coaching.for_agent(staff)["team_principles_adopted"]
        db.execute("INSERT OR IGNORE INTO room_revs (id, rev) VALUES (1, 0)")

    @property
    def enabled(self) -> bool:
        return "rooms" in self._settings.features

    @property
    def deciding(self) -> bool:
        return self.enabled and "decisions" in self._settings.features

    @property
    def planning(self) -> bool:
        return self.deciding and "gameplan" in self._settings.features

    @property
    def coached(self) -> bool:
        return self.planning and "coaching" in self._settings.features

    @property
    def knowing(self) -> bool:
        return self.enabled and {"library", "decisions", "season", "find", "intelligence"} <= set(self._settings.features)

    @property
    def alerting(self) -> bool:
        return self.deciding and "alerts" in self._settings.features

    @property
    def hearing(self) -> bool:
        return self.enabled and "media" in self._settings.features

    @property
    def filing(self) -> bool:
        return self.enabled and "files" in self._settings.features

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

    def remove_member(self, staff_id: str, user_id: str) -> bool:
        """Out of the staff: their open streams end at once and every later
        call about the staff's rooms is answered as if they did not exist.
        True when that was their last staff here and their phones went too."""
        self._db.execute(
            "UPDATE staff_members SET removed_at = ? WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL",
            (now_iso(), staff_id, user_id),
        )
        for room in self._db.all("SELECT id FROM rooms WHERE staff_id = ?", (staff_id,)):
            self._changed(room["id"])
        return self._close_out(user_id)

    def _close_out(self, user_id: str) -> bool:
        """A person who is only here as a staff member and is in no staff any
        more has nothing left to reach: their phones are removed, so the
        access goes with the last membership. Someone still in another staff
        keeps every phone."""
        user = self._db.one("SELECT scope FROM users WHERE id = ?", (user_id,))
        if user is None or user["scope"] != "rooms":
            return False
        if self._db.one("SELECT 1 FROM staff_members WHERE user_id = ? AND removed_at IS NULL", (user_id,)):
            return False
        self._db.execute(
            "UPDATE devices SET revoked_at = ?, push_token = NULL WHERE user_id = ? AND revoked_at IS NULL",
            (now_iso(), user_id))
        return True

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
        return self._full(rows)[0]

    def _full(self, rows: list) -> list[dict]:
        """The messages, each with the decisions whose card it is, as they
        are now."""
        cards = self.decisions.on_messages([r["id"] for r in rows]) if self.deciding else {}
        media = self._media([r["id"] for r in rows]) if self.hearing or self.filing else {}
        return [as_dict(r) | {"decisions": cards.get(r["id"], [])} | ({"media": media[r["id"]]} if r["id"] in media else {})
                for r in rows]

    def _media(self, message_ids: list[str]) -> dict[str, list[dict]]:
        found: dict[str, list[dict]] = {}
        for r in self._db.all("SELECT x.message_id, x.heard, a.id, a.filename, a.media_type, a.size_bytes FROM room_media x"
                              " JOIN attachments a ON a.id = x.attachment_id WHERE x.message_id IN"
                              f" ({','.join('?' * len(message_ids))}) ORDER BY x.place", tuple(message_ids)):
            found.setdefault(r["message_id"], []).append({
                "id": r["id"], "kind": media_kind(r["media_type"]), "media_type": r["media_type"],
                "filename": r["filename"], "size_bytes": r["size_bytes"], "heard": r["heard"]})
        return found

    def _keep_file(self, room, reply_id: str, out: FileOut) -> dict | None:
        """A file from the agent becomes part of its reply, in the person's
        own conversation only. Returns why not, when it is not kept."""
        name = files.clean_filename(out.filename)
        if room["member_id"] is None:
            return issue("file_not_shared", name)
        if not self.filing:
            return issue("files_off", name)
        if not out.data:
            return issue("file_unavailable", name)
        if len(out.data) > self._settings.max_attachment_bytes:
            return issue("file_too_large", name)
        have = self._db.all("SELECT a.sha256, a.filename FROM room_media x JOIN attachments a ON a.id = x.attachment_id"
                            " WHERE x.message_id = ?", (reply_id,))
        if (hashlib.sha256(out.data).hexdigest(), name) in {(r["sha256"], r["filename"]) for r in have}:
            return None  # the same file handed over twice in one reply
        with self._db.transaction():
            attachment_id = store_reply_file(self._db, self._settings, room["member_id"], None, name, out.data)
            self._db.execute("INSERT INTO room_media (attachment_id, message_id, room_id, place) VALUES (?, ?, ?, ?)",
                             (attachment_id, reply_id, room["id"], len(have)))
        return None  # told to the phones with the finished reply

    def _take_media(self, user_id: str, room, ids: list[str]) -> list:
        """The uploads a message carries: the person's own, not sent before,
        and only to the agent in their own conversation."""
        if not (self.hearing or self.filing) or room["member_id"] is None:
            raise ApiError(422, "direct_room_only", "Voice notes, photos and files go to the agent in your own conversation")
        if len(ids) > self._settings.max_attachments_per_message or len(set(ids)) != len(ids):
            raise ApiError(422, "too_many_attachments",
                           f"At most {self._settings.max_attachments_per_message} attachments per message")
        rows = []
        for attachment_id in ids:
            row = self._db.one("SELECT * FROM attachments WHERE id = ? AND user_id = ?", (attachment_id, user_id))
            if row is None:
                raise not_found("Attachment")
            if row["message_id"] or self._db.one("SELECT 1 FROM room_media WHERE attachment_id = ?", (attachment_id,)):
                raise ApiError(409, "attachment_already_used", "An attachment can be sent only once")
            if row["media_type"].split("/")[0] in ("image", "audio"):
                allowed = self.hearing
            else:
                allowed = self.filing and row["media_type"] in ROOM_FILE_TYPES
            if not allowed:
                raise ApiError(415, "attachment_type_not_allowed",
                               "Only voice notes, photos and PDF files" if self.filing else "Only voice notes and photos")
            rows.append(row)
        if sum(r["size_bytes"] for r in rows) > MAX_SENT_BYTES:
            raise ApiError(413, "attachment_too_large", f"The files in one message can be at most {MAX_SENT_BYTES} bytes together")
        if sum(r["media_type"].startswith("audio/") for r in rows) > 1:
            raise ApiError(422, "too_many_attachments", "One voice note at a time")
        return rows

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
        return self._full(rows)

    def addressed(self, text: str) -> bool:
        if not self._settings.require_mention:
            return True
        for name in self._settings.mention_names:
            if re.search(rf"(?<![\w@])@?{re.escape(name)}(?!\w)", text, re.IGNORECASE):
                return True
        return False

    def post(self, user_id: str, room_id: str, text: str, idempotency_key: str, *,
             to_agent: bool = False, shared: dict | None = None, plain: bool = False,
             decision_id: str | None = None, reply_to: str | None = None,
             audience: list[str] | None = None, attachments: list[str] | None = None) -> tuple[dict, bool]:
        """Saves a person's message. Returns (message, new): the same key
        from the same person gives the message it already made, so a phone
        that sends again after a lost answer makes one message."""
        room = self.room_for(user_id, room_id)
        text = text.strip()
        if not text and not attachments:
            raise ApiError(422, "validation_error", "A message needs text")
        if len(text) > MAX_TEXT:
            raise ApiError(413, "message_too_long", f"A message can be at most {MAX_TEXT} characters")
        key = (idempotency_key or "").strip()
        if not key or len(key) > 100:
            raise ApiError(422, "validation_error", "Give an idempotency_key of at most 100 characters")
        sent = self.by_key(user_id, room_id, key)
        if sent:
            return sent, False
        if audience is not None and set(audience) != {m["id"] for m in self.members(room["staff_id"])}:
            # Someone joined or left while the person was looking at who gets it.
            raise ApiError(409, "audience_changed", "The staff has changed")
        answered = self._db.one("SELECT * FROM room_messages WHERE id = ? AND room_id = ?", (reply_to, room_id)) \
            if reply_to else None
        if reply_to and answered is None:
            raise ApiError(422, "unknown_reference", "That message is not in this room")
        if shared and shared.get("kind") in ("context", "share"):
            shared = self._context(room["staff_id"], shared, user_id, text)
        media = self._take_media(user_id, room, attachments) if attachments else []
        # `plain`: a line the app writes itself, never a turn for the agent.
        # In a direct room every message is to the agent.
        if plain:
            to_agent = False
        elif room["member_id"] is not None:
            to_agent = True
        elif self.deciding:
            to_agent = self._to_agent(room, user_id, text, to_agent, shared, answered)
        else:
            to_agent = to_agent or self.addressed(text)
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
                " decision_id, idempotency_key, reply_to, created_at)"
                " VALUES (?, ?, ?, ?, 'user', ?, 'complete', ?, ?, ?, ?, ?, ?)",
                (self._next_rev(), message_id, room_id, user_id, text, int(to_agent),
                 json.dumps(shared, ensure_ascii=False) if shared else None, decision_id, key,
                 answered["id"] if answered else None, now),
            )
            for place, row in enumerate(media):
                self._db.execute("INSERT INTO room_media (attachment_id, message_id, room_id, place) VALUES (?, ?, ?, ?)",
                                 (row["id"], message_id, room_id, place))
            if self.deciding and not plain and room["member_id"] is None:
                self._note_dialog(room, user_id, to_agent, now)
            self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now, room_id))
        self._changed(room_id)
        if to_agent:
            self._enqueue(room["id"], message_id)
        elif self.deciding and not plain:
            self._read_when_quiet(room["id"], self._settings.quiet_seconds)
        return self.message(message_id), True

    # ---- who the agent is talking with (feature "decisions")

    def _to_agent(self, room, user_id: str, text: str, asked: bool, shared: dict | None, answered) -> bool:
        if asked or self.addressed(text) or (answered is not None and answered["role"] == "assistant"):
            return True
        if shared and shared.get("kind") == "share":
            return False  # shown to the staff; asking about it is its own act
        people = self.members(room["staff_id"])
        if len(people) == 1:
            return True
        if answered is not None and answered["sender_id"] not in (None, user_id):
            return False  # an answer to a colleague
        for person in people:
            first = person["name"].split()[0] if person["name"].split() else ""
            if person["id"] != user_id and first and re.search(rf"@{re.escape(first)}(?!\w)", text, re.IGNORECASE):
                return False
        return self.dialog(room, user_id)["active"]

    def _note_dialog(self, room, user_id: str, to_agent: bool, now: str) -> None:
        if to_agent:
            self._db.execute("INSERT INTO room_dialogs (room_id, user_id, last_at) VALUES (?, ?, ?)"
                             " ON CONFLICT (room_id, user_id) DO UPDATE SET last_at = excluded.last_at",
                             (room["id"], user_id, now))
        else:  # the staff is talking among themselves
            self._db.execute("DELETE FROM room_dialogs WHERE room_id = ?", (room["id"],))

    def dialog(self, room, user_id: str) -> dict:
        """Whether this person's next message goes to the agent without
        naming it. With one person in the staff everything does."""
        last = self._db.scalar("SELECT last_at FROM room_dialogs WHERE room_id = ? AND user_id = ? AND last_at > ?",
                               (room["id"], user_id, now_iso(-self._settings.dialog_seconds)))
        if last is None or len(self.members(room["staff_id"])) == 1:
            return {"active": False, "seconds": 0}
        since = (datetime.now(UTC) - datetime.fromisoformat(last)).total_seconds()
        return {"active": True, "seconds": max(0, int(self._settings.dialog_seconds - since))}

    def end_dialog(self, user_id: str, room_id: str) -> None:
        self.room_for(user_id, room_id)
        self._db.execute("DELETE FROM room_dialogs WHERE room_id = ? AND user_id = ?", (room_id, user_id))
        self._changed(room_id)

    def state(self, room, user_id: str) -> dict:
        """Who is in the room now and whether the agent is listening to this
        person: sent when it changes."""
        out = {"members": [{"id": m["id"], "name": m["name"], "role": m["role"]} for m in self.members(room["staff_id"])],
               "dialog": self.dialog(room, user_id)["active"]}
        if self.planning:  # another number: a gameplan changed, read it again
            out["plan"] = self.plans.tick(room["staff_id"])
        if self.coached:
            out["coaching"] = self.coaching.tick(room["staff_id"])
        return out

    def plan_room(self, staff_id: str):
        """The staff's room, which its decisions belong to."""
        def first():
            return self._db.one("SELECT * FROM rooms WHERE staff_id = ? AND member_id IS NULL ORDER BY created_at", (staff_id,))
        if first() is None:
            self.add_room(staff_id, "Staff")
        return first()

    def planned(self, decision: dict) -> None:
        """A gameplan changed: the cards it touches, and every open phone."""
        self.show(decision)
        for room in self._db.all("SELECT id FROM rooms WHERE staff_id = ?", (decision["staff_id"],)):
            self._changed(room["id"])

    # ---- decisions

    def staff_room(self, user_id: str, room_id: str):
        room = self.room_for(user_id, room_id)
        if room["member_id"] is not None:
            raise ApiError(422, "staff_room_only", "A staff decision is recorded in the staff's room")
        return room

    def record_decision(self, user_id: str, room_id: str, key: str, **call) -> dict:
        """A decision a person records themselves: its card in the room and
        the decision, both or neither."""
        room = self.staff_room(user_id, room_id)
        earlier = self.decisions.by_key(user_id, room_id, key)
        if earlier:
            return earlier
        message_id, now = new_id(), now_iso()
        with self._db.transaction():
            d = self.decisions.record(room, user_id, key=key, message_id=message_id, **call)
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, to_agent, shared,"
                " idempotency_key, created_at) VALUES (?, ?, ?, ?, 'user', ?, 'complete', 0, ?, ?, ?)",
                (self._next_rev(), message_id, room_id, user_id, as_text(d), json.dumps({"kind": CARD}), key, now))
            self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now, room_id))
        self.show(d)
        return d

    def show(self, decision: dict) -> None:
        """Sends the card, and the one it took over from, to every phone."""
        ids = [decision["id"]] + ([decision["replaces"]["id"]] if decision["replaces"] else [])
        for row in self._db.all(f"SELECT m.id, m.shared, d.id AS decision FROM staff_decisions d JOIN room_messages m"
                                f" ON m.id = d.message_id WHERE d.id IN ({','.join('?' * len(ids))})"
                                # A card changed in the gameplan keeps its message: its words are the current ones.
                                " ORDER BY d.status = 'active'", tuple(ids)):
            if is_card(row["shared"]):
                text = as_text(self.decisions.get(decision["staff_id"], row["decision"]))
                self._db.execute("UPDATE room_messages SET content = ? WHERE id = ?", (text, row["id"]))
            self._db.execute("UPDATE room_messages SET rev = ? WHERE id = ?", (self._next_rev(), row["id"]))
        self._changed(decision["room_id"])

    def _attach(self, room_id: str, reply_id: str | None) -> None:
        """Puts what the agent proposed in this turn on its reply, or, when
        it said nothing, in the room as a card of its own."""
        if not self.deciding:
            return
        new = self._db.all("SELECT id, staff_id FROM staff_decisions WHERE room_id = ? AND message_id IS NULL"
                           " AND recorded_by IS NULL ORDER BY created_at", (room_id,))
        if not new:
            return
        cards = [self.decisions.get(r["staff_id"], r["id"]) for r in new]
        text, shared, now = "\n".join(as_text(d) for d in cards), json.dumps({"kind": CARD}), now_iso()
        with self._db.transaction():
            if reply_id is None:
                reply_id = new_id()
                self._db.execute(
                    "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, shared, created_at)"
                    " VALUES (?, ?, ?, NULL, 'assistant', ?, 'complete', ?, ?)",
                    (self._next_rev(), reply_id, room_id, text, shared, now))
            else:
                self._db.execute("UPDATE room_messages SET content = ?, shared = ?, status = 'complete'"
                                 " WHERE id = ? AND content = ''", (text, shared, reply_id))
            for d in cards:
                self._db.execute("UPDATE staff_decisions SET message_id = ? WHERE id = ?", (reply_id, d["id"]))
                old = self._db.scalar("SELECT message_id FROM staff_decisions WHERE status = 'superseded' AND"
                                      " room_id = ? AND game_id = ? ORDER BY closed_at DESC", (room_id, d["game"]["id"])) \
                    if d["game"] else None
                if old:  # its card now says it was replaced by new wording
                    self._db.execute("UPDATE room_messages SET rev = ? WHERE id = ?", (self._next_rev(), old))

    # ---- reading the staff's own discussion once it is quiet

    def _read_when_quiet(self, room_id: str, seconds: float) -> None:
        timer = self._timers.pop(room_id, None)
        if timer is not None:
            timer.cancel()

        async def wait() -> None:
            await asyncio.sleep(seconds)
            self._timers.pop(room_id, None)
            self._enqueue(room_id, QUIET)

        try:
            self._timers[room_id] = asyncio.get_running_loop().create_task(wait())
        except RuntimeError:  # no server running (the command line)
            pass

    def resume(self) -> None:
        """After a restart: a discussion from just before is still read."""
        if not self.deciding:
            return
        for r in self._db.all("SELECT DISTINCT m.room_id FROM room_messages m JOIN rooms r ON r.id = m.room_id"
                              " WHERE r.member_id IS NULL AND m.role = 'user' AND m.to_agent = 0"
                              " AND r.seen_rev IS NOT NULL AND m.rev > r.seen_rev AND m.created_at > ?",
                              (now_iso(-RECENT_SECONDS),)):
            self._read_when_quiet(r["room_id"], self._settings.quiet_seconds)

    async def _read(self, room_id: str) -> None:
        """One turn over what the staff said since the agent last read. It
        stays silent; only a proposal can come of it."""
        room = self._db.one("SELECT * FROM rooms WHERE id = ?", (room_id,))
        rows = self._unread(room_id)
        said = [r for r in rows if len(r["content"].split()) >= 3]
        if not said or rows[-1]["created_at"] > now_iso(1 - self._settings.quiet_seconds):
            return  # nothing to read, or they went on talking: a new wait is running
        now = {d["status"]: [] for d in self.decisions.all(room["staff_id"])}
        for d in self.decisions.all(room["staff_id"])[:40]:
            now[d["status"]].append(f"{d['id']}: {as_text(d)}")
        known = "".join(f"\n{label}: " + " | ".join(now[key]) for key, label in
                        (("active", "Recorded"), ("proposed", "Already proposed"), ("dismissed", "Dismissed"))
                        if now.get(key))
        request = AgentRequest(
            user_id=QUIET_ID, conversation_id=room_id, chat_id=chat_id(room_id), text=QUIET_TEXT + known,
            chat_type="group", sender_id=QUIET_ID, sender_name=QUIET_NAME, channel_context=self._lines(rows))
        try:
            async with asyncio.timeout(self._settings.agent_timeout_seconds):
                async for _ in self._agent().stream_reply(request):
                    pass
        except (AgentError, TimeoutError) as exc:
            # Not marked as read: it goes along with the next message to the agent.
            log.warning("quiet turn failed: %s", getattr(exc, "code", type(exc).__name__))
        else:
            self._db.execute("UPDATE rooms SET seen_rev = MAX(COALESCE(seen_rev, 0), ?) WHERE id = ?",
                             (rows[-1]["rev"], room_id))
        self._attach(room_id, None)
        self._changed(room_id)

    # ----

    def _context(self, staff_id: str, shared: dict, user_id: str | None = None, text: str = "") -> dict:
        """What a question is about, as the app sends it: exact versions in
        the staff's own library (a report, a player, stats) and the match.
        Each must exist, so the agent looks up what the coach saw."""
        from .library import Library, LibraryError

        kind, refs = shared.get("kind"), shared.get("refs")
        if shared.get("event") is not None:
            return self._about_event(staff_id, shared, user_id, text)
        if kind == "share" and not refs:
            return {"kind": kind, "refs": [], "match_id": None} | self._author(shared, user_id, text)
        if not isinstance(refs, list) or not 1 <= len(refs) <= 8:
            raise ApiError(422, "validation_error", "A context names 1 to 8 library versions")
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
        context = {"kind": kind, "refs": found, "match_id": str(match)[:100] if match else None}
        if kind == "share":
            context |= self._author(shared, user_id, text)
        # Optional: what part of it was on the screen (section, period, game).
        view = shared.get("view")
        if view is not None:
            if not isinstance(view, dict) or not all(
                    k in VIEW_KEYS and isinstance(v, str) and VIEW_VALUE.fullmatch(v) for k, v in view.items()):
                raise ApiError(422, "validation_error", "A view names a section, a period or a game")
            if view:
                context["view"] = view
        return context

    def _about_event(self, staff_id: str, shared: dict, user_id: str | None, text: str) -> dict:
        """One update of the intelligence feature: the revision the coach
        saw, and the one there is now, looked up when it is sent."""
        event, match = shared["event"], shared.get("match_id")
        if not self.knowing or not isinstance(event, dict) or not isinstance(event.get("revision"), int):
            raise ApiError(422, "validation_error", "An event has an id and the revision that was read")
        try:
            now = self.intelligence.event(staff_id, user_id, str(event.get("id"))[:100], str(match)[:100] if match else None)
        except ApiError as exc:
            if exc.status == 404:
                raise ApiError(422, "unknown_reference", "That update is not there any more") from None
            raise
        out = {"kind": shared["kind"], "refs": [], "match_id": str(match)[:100] if match else None,
               "event": {"id": now["id"], "revision": now["revision"], "read": event["revision"], "title": now["headline"]}}
        return out | (self._author(shared, user_id, text) if shared["kind"] == "share" else {})

    def _author(self, shared: dict, user_id: str | None, text: str) -> dict:
        """Whose words an excerpt from a direct conversation is: the agent's
        when the person shares them unchanged, else the person's own. Only
        that is kept, never which conversation or message it came from."""
        words = self._db.scalar(
            "SELECT m.content FROM room_messages m JOIN rooms r ON r.id = m.room_id WHERE m.id = ? AND r.member_id = ?"
            " AND m.role = 'assistant'", (str(shared.get("excerpt_of") or ""), user_id)) or ""
        same = " ".join(text.split())
        return {"author": "agent" if same and same in " ".join(words.split()) else "person"}

    def from_agent(self, room_id: str, text: str, file: FileOut | FileLost | None = None) -> dict | None:
        """A message the agent sent to the room on its own (send_message),
        with or without a file."""
        room = self._db.one("SELECT * FROM rooms WHERE id = ?", (room_id,))
        if room is None or not (text.strip() or file):
            return None
        message_id, now = new_id(), now_iso()
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, created_at)"
                " VALUES (?, ?, ?, NULL, 'assistant', ?, 'complete', ?)",
                (self._next_rev(), message_id, room_id, text.strip(), now),
            )
            self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now, room_id))
        if file is not None:
            lost = issue(file.code, file.filename) if isinstance(file, FileLost) else self._keep_file(room, message_id, file)
            if lost:
                self._db.execute("UPDATE room_messages SET issues = ?, status = ?, rev = ? WHERE id = ?",
                                 (json.dumps([lost], ensure_ascii=False), "complete" if text.strip() else "failed",
                                  self._next_rev(), message_id))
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
            # A task of its own, so that stopping one reply leaves the queue alone.
            turn = asyncio.create_task(self._read(room_id) if message_id == QUIET else self._turn(room_id, message_id))
            try:
                await turn
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("room turn crashed")

    def stop(self, user_id: str, room_id: str, message_id: str) -> None:
        """Stops the reply being written to this person, in Hermes too. The
        reply is named, so a tap that comes late never stops the next one,
        and nobody stops what a colleague asked for."""
        self.room_for(user_id, room_id)
        reply, asked_by, turn = self._writing.get(room_id) or (None, None, None)
        if reply != message_id or asked_by != user_id:
            raise ApiError(409, "no_active_response", "That reply is not being written, or somebody else asked for it")
        self._stopped.add(reply)
        turn.cancel()

    def recover(self) -> None:
        """Replies that were being written when the server stopped are lost,
        and say so. Files they had already brought stay."""
        for r in self._db.all("SELECT id FROM room_messages WHERE status = 'streaming'"):
            self._db.execute("UPDATE room_messages SET status = 'failed', issues = ?, rev = ? WHERE id = ?",
                             (json.dumps([issue("interrupted")]), self._next_rev(), r["id"]))

    def context_for(self, room_id: str, trigger: dict) -> str | None:
        """What was said in the room since the agent last took part, before
        the message that addresses it: Hermes gets it as channel_context."""
        rows = self._unread(room_id, trigger["rev"])
        return self._lines(rows) if rows else None

    def _unread(self, room_id: str, before: int | None = None) -> list:
        """What people said that the agent has not been given, oldest first."""
        seen = self._db.scalar("SELECT seen_rev FROM rooms WHERE id = ?", (room_id,))
        if seen is None:  # a room from before the agent's place was kept
            seen = self._db.scalar(
                "SELECT MAX(rev) FROM room_messages WHERE room_id = ? AND rev < ? AND (role = 'assistant' OR to_agent = 1)",
                (room_id, before or 1 << 62)) or 0
        rows = self._db.all(
            "SELECT m.*, u.name FROM room_messages m JOIN users u ON u.id = m.sender_id"
            " WHERE m.room_id = ? AND m.role = 'user' AND m.to_agent = 0 AND m.rev > ? AND m.rev < ?"
            " ORDER BY m.rev DESC LIMIT ?",
            (room_id, seen, before or 1 << 62, CONTEXT_LIMIT),
        )
        return [r for r in reversed(rows) if not is_card(r["shared"])]

    def _lines(self, rows: list) -> str:
        lines = []
        for r in rows:
            shared = json.loads(r["shared"]) if r["shared"] else {}
            about = context_line(shared) + " " if shared.get("refs") or shared.get("event") else ""
            lines.append(f"[{_safe_name(r['name'])}] {about}{r['content']}")
        return "[Recent channel messages]\n" + "\n".join(lines)

    def _about(self, trigger: dict) -> str:
        """What the message is about, before its words: the source card it
        carries or answers, and the message it answers."""
        out = []
        shared = source_card(self._db, self._db.one("SELECT * FROM room_messages WHERE id = ?", (trigger["id"],)))
        if shared:
            out.append(context_line(shared))
        first = self._db.one("SELECT m.content, u.name FROM room_messages m LEFT JOIN users u ON u.id = m.sender_id"
                             " WHERE m.id = ?", (trigger["reply_to"],)) if trigger["reply_to"] else None
        if first is not None and first["content"]:
            words = " ".join(first["content"].split())
            out.append(f"[In reply to {_safe_name(first['name'] or 'you')}: \"{words[:400]}\"]")
        return "\n".join(out)

    async def _turn(self, room_id: str, trigger_id: str) -> None:
        trigger = self.message(trigger_id)
        sender = self._db.one("SELECT id, name FROM users WHERE id = ?", (trigger["sender"]["id"],))
        room = self._db.one("SELECT * FROM rooms WHERE id = ?", (room_id,))
        direct = room["member_id"] is not None
        reply_id, now = new_id(), now_iso()
        with self._db.transaction():
            self._db.execute(
                "INSERT INTO room_messages (rev, id, room_id, sender_id, role, content, status, reply_to, created_at)"
                " VALUES (?, ?, ?, NULL, 'assistant', '', 'streaming', ?, ?)",
                (self._next_rev(), reply_id, room_id, trigger_id, now),
            )
        self._changed(room_id)
        text, about = trigger["content"], self._about(trigger)
        if about:
            text = about + "\n\n" + text
        media = self._files(trigger_id)
        request = AgentRequest(
            user_id=sender["id"], conversation_id=room_id, chat_id=chat_id(room_id), text=text,
            chat_type="dm" if direct else "group", sender_id=sender["id"], sender_name=sender["name"],
            channel_context=None if direct else self.context_for(room_id, trigger),
            attachments=media, voice=any(a.media_type.startswith("audio/") for a in media),
        )
        self._db.execute("UPDATE rooms SET seen_rev = MAX(COALESCE(seen_rev, 0), ?) WHERE id = ?",
                         (trigger["rev"], room_id))
        parts: list[str] = []
        issues: list[dict] = []
        note, status = "", "complete"
        self._writing[room_id] = (reply_id, sender["id"], asyncio.current_task())
        try:
            agent = self._agent()
            async with asyncio.timeout(self._settings.agent_timeout_seconds):
                read = [await pdf_words(a.path, a.filename) for a in media if a.media_type == "application/pdf"]
                if read:
                    request = replace(request, text="\n\n".join([*read, text]))
                async for event in agent.stream_reply(request):
                    if isinstance(event, TextDelta):
                        held = _is_card_only("".join(parts))
                        parts.append(event.text)
                        if _is_card_only("".join(parts)):
                            continue  # perhaps only the marker: wait and see
                        self._publish(room_id, ("delta", {"message_id": reply_id, "replace": "".join(parts)} if held
                                                else {"message_id": reply_id, "text": event.text}))
                    elif isinstance(event, TextReplace):
                        parts[:] = [event.text]
                        self._publish(room_id, ("delta", {"message_id": reply_id, "replace": event.text}))
                    elif isinstance(event, Heard):
                        self._heard(room_id, trigger_id, event.text)
                    elif isinstance(event, FileOut | FileLost):
                        lost = issue(event.code, event.filename) if isinstance(event, FileLost) \
                            else self._keep_file(room, reply_id, event)
                        if lost and lost not in issues:
                            issues.append(lost)
                    elif isinstance(event, ToolProgress):
                        if request.voice and event.label.startswith("🎙"):
                            continue  # the words above, shown on the note itself
                        if "".join(parts).strip():
                            note = "".join(parts)
                        parts.clear()
                        self._publish(room_id, ("tool", {"message_id": reply_id, "label": event.label}))
        except (AgentError, TimeoutError) as exc:
            log.warning("room turn failed: %s", getattr(exc, "code", type(exc).__name__))
            status = "failed"
        except asyncio.CancelledError:
            status = "failed"
            if reply_id not in self._stopped:
                issues.append(issue("interrupted"))
                raise
            issues.append(issue("stopped"))
        finally:
            self._writing.pop(room_id, None)
            self._stopped.discard(reply_id)
            content = ("".join(parts) if "".join(parts).strip() else note).replace(CARD_ONLY, "").strip()
            if issues and not content and not self._files(reply_id):
                status = "failed"  # nothing came of it: never an empty answer that looks fine
            with self._db.transaction():
                self._db.execute(
                    "UPDATE room_messages SET content = ?, status = ?, issues = ?, rev = ? WHERE id = ?",
                    (content, status, json.dumps(issues, ensure_ascii=False) if issues else None, self._next_rev(), reply_id),
                )
                self._db.execute("UPDATE rooms SET updated_at = ? WHERE id = ?", (now_iso(), room_id))
                # The ten minutes count from the answer.
                self._db.execute("UPDATE room_dialogs SET last_at = ? WHERE room_id = ? AND user_id = ?",
                                 (now_iso(), room_id, sender["id"]))
            self._attach(room_id, reply_id)
            self._changed(room_id)
            self._answered(room, reply_id, status)

    # ---- telling a person that their own answer is ready

    def replies_wanted(self, staff_id: str, user_id: str) -> bool:
        return bool(self._db.scalar("SELECT enabled FROM staff_replies_on WHERE staff_id = ? AND user_id = ?",
                                    (staff_id, user_id)))

    def want_replies(self, staff_id: str, user_id: str, enabled: bool) -> bool:
        self._db.execute("INSERT INTO staff_replies_on (staff_id, user_id, enabled, updated_at) VALUES (?, ?, ?, ?)"
                         " ON CONFLICT (staff_id, user_id) DO UPDATE SET enabled = excluded.enabled,"
                         " updated_at = excluded.updated_at", (staff_id, user_id, int(enabled), now_iso()))
        return enabled

    def seen(self, room_id: str, user_id: str, rev: int | None = None) -> int:
        """How far the person has had the room on their screen. The app says
        so only while it shows the room; an open stream says nothing."""
        if rev is not None:
            newest = self._db.scalar("SELECT MAX(rev) FROM room_messages WHERE room_id = ?", (room_id,)) or 0
            self._db.execute("INSERT INTO room_seen (room_id, user_id, rev, updated_at) VALUES (?, ?, ?, ?)"
                             " ON CONFLICT (room_id, user_id) DO UPDATE SET rev = MAX(rev, excluded.rev),"
                             " updated_at = excluded.updated_at", (room_id, user_id, min(rev, newest), now_iso()))
        return self._db.scalar("SELECT rev FROM room_seen WHERE room_id = ? AND user_id = ?", (room_id, user_id)) or 0

    def _answered(self, room, reply_id: str, status: str) -> None:
        """Only a person's own room, only a finished answer, only if asked for."""
        user_id = room["member_id"]
        if user_id is None or self.push is None:
            return
        if status != "complete":
            log.info("room reply push: not told (%s) reply=%s", status, reply_id)
            return
        if not self.replies_wanted(room["staff_id"], user_id):
            log.info("room reply push: not told (off) reply=%s", reply_id)
            return
        log.info("room reply push: waiting to see if it is on screen reply=%s", reply_id)
        task = asyncio.create_task(self._tell(room["id"], room["staff_id"], user_id, reply_id))
        self._telling.add(task)
        task.add_done_callback(self._telling.discard)

    def _reply_stands(self, staff_id: str, room_id: str, user_id: str, reply_id: str) -> str | None:
        """Why the person is not to be told, asked when it is queued and again
        when it is sent."""
        if self._db.one("SELECT 1 FROM staff_members m JOIN users u ON u.id = m.user_id JOIN rooms r ON r.id = ?"
                        " WHERE m.staff_id = ? AND m.user_id = ? AND m.removed_at IS NULL AND u.disabled_at IS NULL"
                        " AND r.staff_id = m.staff_id AND r.member_id = m.user_id", (room_id, staff_id, user_id)) is None:
            return "no_access"
        if not self.replies_wanted(staff_id, user_id):
            return "off"
        reply = self._db.one("SELECT rev, status FROM room_messages WHERE id = ? AND room_id = ?", (reply_id, room_id))
        if reply is None or reply["status"] != "complete":
            return "gone"
        if self.seen(room_id, user_id) >= reply["rev"]:
            return "seen"
        return None

    async def _tell(self, room_id: str, staff_id: str, user_id: str, reply_id: str) -> None:
        await asyncio.sleep(self.reply_grace)
        payload = {"staff_id": staff_id, "room_id": room_id, "message_id": reply_id}
        if self._db.one("SELECT 1 FROM push_queue WHERE kind = ? AND user_id = ? AND payload = ?",
                        (REPLY_KIND, user_id, json.dumps(payload))):
            return  # once for an answer
        why = self._reply_stands(staff_id, room_id, user_id, reply_id)
        if why is None and not self._db.one("SELECT 1 FROM devices WHERE user_id = ? AND revoked_at IS NULL"
                                            " AND push_token IS NOT NULL", (user_id,)):
            why = "no_phone"
        title = self._db.scalar("SELECT name FROM staffs WHERE id = ?", (staff_id,)) or staff_id
        queued = self.push.enqueue(user_id, REPLY_KIND, title, "Your answer is ready.", payload)
        if why:
            self._db.execute("UPDATE push_queue SET status = 'failed', last_error = ? WHERE id = ?", (why, queued))
            log.info("room reply push: not told (%s) reply=%s", why, reply_id)
            return
        log.info("room reply push: queued reply=%s", reply_id)
        sent = await self.push.dispatch_pending()
        log.info("room reply push: sent=%s reply=%s", sent, reply_id)

    def reply_allowed(self, row) -> bool:
        """Asked again when it goes out: read, turned off or out of the staff
        in the meantime is nothing to tell."""
        if row["kind"] != REPLY_KIND:
            return True
        about = json.loads(row["payload"])
        return self._reply_stands(about.get("staff_id"), about.get("room_id"), row["user_id"], about.get("message_id")) is None

    async def shutdown_replies(self) -> None:
        waiting = list(self._telling)
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)

    def _files(self, message_id: str) -> list[AgentAttachment]:
        return [AgentAttachment(
            filename=r["filename"], media_type=r["media_type"], stored_name=r["stored_name"], attachment_id=r["id"],
            path=self._settings.attachments_dir / r["user_id"] / r["stored_name"],
        ) for r in self._db.all("SELECT a.* FROM room_media x JOIN attachments a ON a.id = x.attachment_id"
                                " WHERE x.message_id = ? ORDER BY x.place", (message_id,))]

    def _heard(self, room_id: str, message_id: str, words: str) -> None:
        """What Hermes heard in the voice note, for the person to check."""
        self._db.execute("UPDATE room_media SET heard = ? WHERE message_id = ? AND attachment_id IN"
                         " (SELECT id FROM attachments WHERE media_type LIKE 'audio/%')", (words, message_id))
        self._db.execute("UPDATE room_messages SET rev = ? WHERE id = ?", (self._next_rev(), message_id))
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
        await self.shutdown_replies()
        workers = list(self._workers.values()) + list(self._timers.values())
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    async def stream(self, room_id: str, after: int, still_allowed, keepalive: float,
                     user_id: str | None = None, files_known: bool = True) -> AsyncIterator[str]:
        """Server-sent events: every message with rev > after, then each new
        one or change as it happens, and the reply being written as deltas.
        Ends when `still_allowed()` turns false (device removed, member left)."""
        queue = self.listen(room_id)
        try:
            cursor = after
            pending, told = True, None
            room = self._db.one("SELECT * FROM rooms WHERE id = ?", (room_id,))
            while True:
                if not still_allowed():
                    yield _sse("gone", {})
                    return
                if self.deciding and user_id:
                    now = self.state(room, user_id)
                    if now != told:
                        told = now
                        yield _sse("state", now)
                if pending:
                    for m in self.messages_after(room_id, cursor):
                        cursor = max(cursor, m["rev"])
                        yield _sse("message", m if files_known else in_words(m))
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


QUIET_TEXT = """\
[Automatic note from the FIVE app, not from a coach. The staff's own discussion above has gone quiet and nobody \
asked you anything. Nothing you write now is shown. If, and only if, the coaches clearly agreed on something \
concrete for a game that is not recorded, proposed or dismissed already, call staff_decision_propose once for it, \
with reported_by set to the coach who said it was agreed. A suggestion, a question, a disagreement or silence is \
not an agreement: then do nothing. End with NO_REPLY.]"""


def _is_card_only(text: str) -> bool:
    """The marker, or as much of it as has come."""
    text = text.strip()
    return bool(text) and CARD_ONLY.startswith(text)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _safe_name(name: str) -> str:
    return re.sub(r"[\[\]\r\n\x00-\x1f]", " ", name or "?").strip() or "?"


def media_kind(media_type: str) -> str:
    kind = media_type.split("/")[0]
    return kind if kind in ("image", "audio") else "file"


def issue(code: str, filename: str | None = None) -> dict:
    """Something a message is missing: a code for the app, and words."""
    return {"code": code, "text": ISSUES.get(code, code).format(name=filename or "A file")} \
        | ({"filename": filename} if filename else {})


def in_words(message: dict) -> dict:
    """The message for an app from before files (it did not ask with
    files=1): what it cannot show is said in the text, so nothing is empty."""
    lines = [f"Update the app to open {m['filename']}." for m in message.get("media", []) if m["kind"] == "file"]
    lines += [i["text"] for i in message.get("issues", [])]
    return message | {"content": "\n\n".join([message["content"]] * bool(message["content"]) + lines)} if lines else message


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
    } | ({"issues": json.loads(row["issues"])} if row["issues"] else {})


def context_line(shared: dict) -> str:
    """The context the coach asked from, for the agent: exact versions to
    read with staff_library_read (item and version), not the newest."""
    if shared.get("event"):
        e, match = shared["event"], f"; match {shared['match_id']}" if shared.get("match_id") else ""
        newer = f" The coach read revision {e['read']}, and it has changed since: say what is different now, in the coach's words and without revision numbers." if e["read"] != e["revision"] else ""
        return (f"[Asked from the app about the update \"{e['title']}\": event {e['id']} revision {e['revision']}{match}.{newer} "
                "Read it by its event_id with the tool that reads updates, and say what the source says and what is your own view.]")
    refs = "; ".join(f"{r['kind']} \"{r['title']}\" = {r['item']} v{r['version']}" for r in shared.get("refs") or [])
    match = f"; match {shared['match_id']}" if shared.get("match_id") else ""
    view = dict(shared.get("view") or {})
    until = view.pop("until", None)
    view = ", ".join(f"{k} {v}" for k, v in view.items())
    if view:
        match += f"; the coach is looking at {view}, so answer for that and name the period"
    if until:
        match += f"; only games up to {until} count, so leave out everything later and say so"
    return (f"[Asked from the app about: {refs}{match}. Read exactly these versions with staff_library_read "
            "(item and version) and say which version you answer about.]")

