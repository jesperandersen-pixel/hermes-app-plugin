"""The agent's own tools for a staff (feature "rooms"): save what a coach
tells it as a note for the whole staff, look up the staff's notes, and read
the staff's published library.

They work only in a staff conversation in the app: the coach is the member
the gateway says sent this turn, and the staff is the room's. A tool call
from anywhere else (Telegram, the owner's own chats, the command line) is
refused, so nothing here crosses into those.
"""

from __future__ import annotations

import json
from pathlib import Path

from .db import Database
from .errors import ApiError
from .notes import KINDS, SUBJECTS, Notes
from .rooms import CHAT_PREFIX

TOOLSET = "five"
PLATFORM = "app"  # the plugin's platform name (adapter.NAME)
_dbs: dict[Path, Database] = {}


class NotHere(Exception):
    pass


def _session(name: str) -> str:
    try:
        from gateway.session_context import get_session_env
    except ImportError:  # outside a gateway
        return ""
    return get_session_env(name, "") or ""


def where() -> tuple[Database, dict, str, Path | None]:
    """(database, room, member id, library dir) of the conversation this
    turn is in. Raises NotHere outside a staff conversation in the app."""
    from .embedded import hermes_home, settings

    chat = _session("HERMES_SESSION_CHAT_ID")
    if _session("HERMES_SESSION_PLATFORM") != PLATFORM or not chat.startswith(CHAT_PREFIX):
        raise NotHere("These tools work only in a FIVE staff conversation in the app.")
    member = _session("HERMES_SESSION_ACTOR_ID") or _session("HERMES_SESSION_USER_ID")
    s = settings(hermes_home(), "", "")
    if "rooms" not in s.features:
        raise NotHere("Rooms are off for this agent.")
    db = _dbs.get(s.db_path)
    if db is None:
        db = _dbs[s.db_path] = Database(s.db_path)
    room = db.one("SELECT * FROM rooms WHERE id = ?", (chat[len(CHAT_PREFIX):],))
    if room is not None and room["member_id"] is not None:
        # A direct room: only its member posts there (the API checks), and
        # the channel sends its turns as a DM without the member's id.
        member = room["member_id"]
    in_staff = room is not None and db.scalar(
        "SELECT 1 FROM staff_members WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL",
        (room["staff_id"], member))
    if not in_staff:
        raise NotHere("This conversation is not one of a staff member's.")
    return db, room, member, s.library_dir


def _result(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def save_note(args: dict, **_) -> str:
    try:
        db, room, member, _lib = where()
        note = Notes(db).add(
            room["staff_id"], member, subject_type=args.get("subject_type", ""),
            subject_label=args.get("subject_label", ""), subject_id=args.get("subject_id"),
            text=args.get("text", ""), kind=args.get("kind", "observation"), match_id=args.get("match_id"),
            clip=args.get("clip"), source="direct" if room["member_id"] else "staff")
    except (NotHere, ApiError) as err:
        return _result({"error": str(getattr(err, "message", err))})
    return _result({"saved": note, "receipt": f"Saved for the staff · {note['subject']['label']}"})


def find_notes(args: dict, **_) -> str:
    try:
        db, room, _member, _lib = where()
    except NotHere as err:
        return _result({"error": str(err)})
    notes = Notes(db).find(room["staff_id"], subject_id=args.get("subject_id"), query=args.get("query"),
                           limit=int(args.get("limit") or 50))
    return _result({"staff": room["staff_id"], "notes": notes})


def read_library(args: dict, **_) -> str:
    from .library import Library, LibraryError, summary

    try:
        _db, room, _member, library_dir = where()
    except NotHere as err:
        return _result({"error": str(err)})
    if library_dir is None:
        return _result({"error": "The staff has no library yet.", "items": []})
    library, staff, item = Library(library_dir), room["staff_id"], args.get("item")
    try:
        if not item:
            return _result({"staff": staff, "items": [summary(v) for v in library.items(staff)]})
        version = args.get("version")
        found = library.get(staff, item, int(version) if version else None)
    except LibraryError as err:
        return _result({"error": err.message})
    return _result(found or {"error": "No such item or version in the staff's library."})


SAVE_NOTE = {
    "name": "staff_note_save",
    "description": (
        "Save a concrete basketball observation a coach just gave you as a note for the whole staff, "
        "so you can use it with the other coaches. Use it on your own, without asking, whenever a coach "
        "tells you something specific about a player, a team or a match (what they saw, a film clip, a "
        "hunch). First find the stable id: look the player up in the staff's current report or player "
        "items (staff_library_read) or in the KBL data, matching name, team and season, and pass it as "
        "subject_id (and match_id when you know the match). A shirt number is never the key: two teams "
        "can both have a #9. If more than one player could be meant, ask the coach which one before "
        "saving. If you cannot find an id, save without subject_id; never guess one. Write the observation in your own short words; never copy the coach's whole message, "
        "and leave out private or sensitive personal details. If it is unclear which player is meant "
        "(no number and team, or two possible players), ask the coach first and save afterwards. A "
        "suggestion, a question or a disagreement is not a decision: save it with that kind. Never "
        "overwrite: a correction is a new note of kind correction. After saving, tell the coach the "
        "receipt you get back, e.g. 'Saved for the staff · #9', in the language of the conversation. The coach and the staff come from the "
        "conversation; you never set them."),
    "parameters": {
        "type": "object",
        "properties": {
            "subject_type": {"type": "string", "enum": list(SUBJECTS)},
            "subject_label": {"type": "string",
                              "description": "Name, number and team, e.g. '#9 Lou Eksempel, Havneby BK'."},
            "subject_id": {"type": "string",
                           "description": "The stable id from the library or KBL data (player_id, team_id, "
                                          "match_id), when known. Never a name or a shirt number."},
            "text": {"type": "string", "description": "The observation in short words."},
            "kind": {"type": "string", "enum": list(KINDS),
                     "description": "film: seen on a specific clip; observation: seen live; hypothesis: "
                                    "a hunch not yet seen; suggestion, question, disagreement, correction."},
            "match_id": {"type": "string", "description": "The match it was seen in, when known."},
            "clip": {"type": "string", "description": "Clip and time code, for kind film."},
        },
        "required": ["subject_type", "subject_label", "text", "kind"],
    },
}

FIND_NOTES = {
    "name": "staff_notes_find",
    "description": (
        "Look up what the coaches of this staff have told you, across all their conversations with you: "
        "the saved notes, with who said it, when and of which kind. Always use it before you answer about "
        "a player, a team or a match, and bring the coaches' notes together with the library: say who "
        "noticed what, and keep film apart from hypothesis. Quote a note with its author, never as a "
        "whole message from another coach's conversation. Look a player up by subject_id: that gives "
        "the notes bound to exactly that player. Notes found only by words have no id or another one; "
        "never treat them as about the player unless name and team clearly match, and say so."),
    "parameters": {
        "type": "object",
        "properties": {
            "subject_id": {"type": "string", "description": "A player, team or match id."},
            "query": {"type": "string", "description": "Words to look for, e.g. '#9 Havneby'."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
        },
    },
}

READ_LIBRARY = {
    "name": "staff_library_read",
    "description": (
        "Read the staff's published library (scouting reports, players, stats), the same versions the "
        "coaches see in the app. Without an item: the newest version of every item. With an item, and "
        "optionally a version: that one. A report's data.players names the exact player and stats "
        "versions it was built on; read those versions, not the newest, when you explain that report."),
    "parameters": {
        "type": "object",
        "properties": {
            "item": {"type": "string"},
            "version": {"type": "integer", "minimum": 1},
        },
    },
}


def register(ctx) -> None:
    """Gives the agent the tools, on the app only, when Hermes can take
    plugin tools."""
    if not hasattr(ctx, "register_tool"):
        return
    for schema, handler, emoji in ((SAVE_NOTE, save_note, "📝"), (FIND_NOTES, find_notes, "🔎"),
                                   (READ_LIBRARY, read_library, "📚")):
        try:
            ctx.register_tool(name=schema["name"], toolset=TOOLSET, schema=schema, handler=handler,
                              description=schema["description"], emoji=emoji, default_platforms=("app",))
        except TypeError:  # an older Hermes without platform scoping
            ctx.register_tool(name=schema["name"], toolset=TOOLSET, schema=schema, handler=handler,
                              description=schema["description"], emoji=emoji)
