"""The agent's own tools for a staff (feature "rooms"): save what a coach
tells it as a note for the whole staff, look up the staff's notes, read the
staff's published library and, with the feature "decisions", see what the
staff has decided and propose a decision. None of them records one: that takes
a coach's own tap in the app.

They work only in a staff conversation in the app: the coach is the member
the gateway says sent this turn, and the staff is the room's. A tool call
from anywhere else (Telegram, the owner's own chats, the command line) is
refused, so nothing here crosses into those.
"""

from __future__ import annotations

import json
from pathlib import Path

from .coaching import Coaching
from .db import Database
from .decisions import CARD_ONLY, SIDES, Decisions
from .errors import ApiError
from .plan import CHAT, SECTIONS, Plans
from .notes import KINDS, SUBJECTS, Notes
from .rooms import CHAT_PREFIX, QUIET_ID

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


def where(quiet: bool = False) -> tuple[Database, dict, str | None, Path | None]:
    """(database, room, member id, library dir) of the conversation this
    turn is in. Raises NotHere outside a staff conversation in the app.
    `quiet`: also when the turn is the app's own reading of the staff's
    discussion; then there is no member."""
    from .embedded import hermes_home, settings

    chat = _session("HERMES_SESSION_CHAT_ID")
    checking = chat.startswith(CHAT)
    if _session("HERMES_SESSION_PLATFORM") != PLATFORM or not (checking or chat.startswith(CHAT_PREFIX)):
        raise NotHere("These tools work only in a FIVE staff conversation in the app.")
    member = _session("HERMES_SESSION_ACTOR_ID") or _session("HERMES_SESSION_USER_ID")
    s = settings(hermes_home(), "", "")
    if "rooms" not in s.features:
        raise NotHere("Rooms are off for this agent.")
    db = _dbs.get(s.db_path)
    if db is None:
        db = _dbs[s.db_path] = Database(s.db_path)
    if checking:  # a coach's check of a gameplan: their own, in their staff
        room = db.one("SELECT thread_id AS id, staff_id, user_id AS member_id FROM staff_plan_checks WHERE id = ?",
                      (chat[len(CHAT):],))
    else:
        room = db.one("SELECT * FROM rooms WHERE id = ?", (chat[len(CHAT_PREFIX):],))
    if room is not None and room["member_id"] is not None:
        # A direct room: only its member posts there (the API checks), and
        # the channel sends its turns as a DM without the member's id.
        member = room["member_id"]
    if quiet and room is not None and room["member_id"] is None and member == QUIET_ID:
        return db, room, None, s.library_dir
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
        db, room, _member, _lib = where(quiet=True)
    except NotHere as err:
        return _result({"error": str(err)})
    notes = Notes(db).find(room["staff_id"], subject_id=args.get("subject_id"), query=args.get("query"),
                           limit=int(args.get("limit") or 50))
    return _result({"staff": room["staff_id"], "notes": notes})


def read_library(args: dict, **_) -> str:
    from .library import Library, LibraryError, summary

    try:
        _db, room, _member, library_dir = where(quiet=True)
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


def _decisions(db: Database, library_dir: Path | None) -> Decisions:
    from .embedded import hermes_home, settings

    s = settings(hermes_home(), "", "")
    if "decisions" not in s.features:
        raise NotHere("Staff decisions are off for this agent.")
    return Decisions(db, library_dir, s.task_timezone)


def _for_agent(d: dict) -> dict:
    out = {"id": d["id"], "game": d["game"], "side": d["side"], "call": d["text"],
           "player": d["subject"], "source": d["source"],
           "reported_by": (d["reported_by"] or {}).get("name"),
           "recorded_by": (d["recorded_by"] or {}).get("name"), "recorded_at": d["recorded_at"]}
    if d["follow_up"]:
        out["note"] = "Practice follow-up, recorded after the game"
    if d["newer"]:
        out["source_updated"] = [{"item": n["item"], "version": n["version"]} for n in d["newer"]]
    if d["review"]:
        out["waiting_for_staff_review"] = {k: d["review"][k] for k in ("question", "reason")}
    if d["reviewed"]:
        out["kept_after_review_by"] = (d["reviewed"]["closed_by"] or {}).get("name")
    if d["closed_at"]:
        out |= {"closed_by": (d["closed_by"] or {}).get("name"), "closed_at": d["closed_at"],
                "replaced_by": d["replaced_by"]}
    return {k: v for k, v in out.items() if v is not None}


def read_decisions(args: dict, **_) -> str:
    try:
        db, room, _member, library_dir = where(quiet=True)
        book = _decisions(db, library_dir)
        found = book.all(room["staff_id"], args.get("game_id"))
        games = book.games(room["staff_id"])
    except (NotHere, ApiError) as err:
        return _result({"error": str(getattr(err, "message", err))})

    plan = Plans(db, book).for_agent([d["id"] for d in found]) if _on("gameplan") else {}

    def some(*status):
        return [_for_agent(d) | plan.get(d["id"], {}) for d in found if d["status"] in status][:30]

    more = Coaching(db, Plans(db, book)).for_agent(room["staff_id"], args.get("game_id")) if _on("coaching") else {}
    return _result(more | {
        "active_staff_decisions": some("active"),
        "open_proposals_not_decided": some("proposed"),
        "no_longer_active": [x | {"status": d["status"]} for d in found if d["status"] in ("replaced", "withdrawn")
                             for x in (_for_agent(d),)][:30],
        "dismissed_proposals": some("dismissed"),
        "games": [{k: g[k] for k in ("id", "opponent", "starts_at", "home", "past")} | {"has_scout": bool(g["report"])}
                  | {k: g[k] for k in ("status", "next", "score", "conflict") if g.get(k)}
                  | ({"venue": g["venue"], "competition": g["competition"], "competition_rules": g["rules"]}
                     if g.get("rules") else {}) for g in games],
    })


def propose_decision(args: dict, **_) -> str:
    try:
        db, room, member, library_dir = where(quiet=True)
        if _session("HERMES_SESSION_CHAT_ID").startswith(CHAT):
            raise NotHere("The coach is looking at the gameplan itself: put the wording in staff_plan_answer.")
        if room["member_id"] is not None:
            raise NotHere("This is the coach's own conversation. A staff decision is confirmed in Staff: suggest "
                          "they bring it there (Bring to Staff).")
        book = _decisions(db, library_dir)
        proposal, new = book.propose(
            room, text=args.get("call", ""), side=args.get("side", ""), game_id=args.get("game_id"),
            subject_id=args.get("subject_id"), subject_label=args.get("subject_label"), source=args.get("source"),
            replaces=args.get("replaces"), reported_by=args.get("reported_by"), passive=member is None)
    except (NotHere, ApiError) as err:
        out = {"error": str(getattr(err, "message", err)), "code": getattr(err, "code", "not_here")}
        if out["code"] == "game_required":
            out["games"] = [{k: g[k] for k in ("id", "opponent", "starts_at", "past")} for g in book.games(room["staff_id"])]
        return _result(out)
    if not new:
        return _result({"already": proposal["status"], "proposal": _for_agent(proposal),
                        "next": "Nothing was added. Do not propose it again."})
    return _result({"proposal": _for_agent(proposal), "status": "waiting for a coach to confirm; not decided",
                    "next": "The card with Confirm, Edit and Dismiss now stands in Staff. It says it all: unless the "
                            "coach also asked you something else, your whole answer is the marker "
                            + (CARD_ONLY if member else "NO_REPLY") + " and nothing else"})


def add_game(args: dict, **_) -> str:
    try:
        db, room, member, library_dir = where()
        game = _decisions(db, library_dir).add_game(
            room["staff_id"], member, opponent=args.get("opponent", ""), starts_at=args.get("starts_at", ""),
            home=args.get("home"), venue=args.get("venue"), official_id=args.get("official_id"))
    except (NotHere, ApiError) as err:
        return _result({"error": str(getattr(err, "message", err))})
    return _result({"game": {k: game[k] for k in ("id", "opponent", "starts_at", "home", "past")}})


def answer_plan(args: dict, **_) -> str:
    chat = _session("HERMES_SESSION_CHAT_ID")
    try:
        if not chat.startswith(CHAT):
            raise NotHere("Only for a check a coach asked for on the gameplan. Here, answer in your own words.")
        db, _room, _member, library_dir = where()
        Plans(db, _decisions(db, library_dir)).answer(chat[len(CHAT):], args)
    except (NotHere, ApiError) as err:
        return _result({"error": str(getattr(err, "message", err)), "code": getattr(err, "code", "not_here")})
    return _result({"shown": True, "next": f"The coach sees it now. Your whole answer is the marker {CARD_ONLY} and nothing else"})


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


READ_DECISIONS = {
    "name": "staff_decisions_read",
    "description": (
        "What this staff has decided for its games, what is only proposed, what was replaced, withdrawn or "
        "dismissed, and the staff's games with their ids. This record is the only truth about decisions: always "
        "call it before you answer what has been decided, what the gameplan is or whether something is agreed, and "
        "before you propose one, also when you think you remember. Only active_staff_decisions are decided. Never "
        "call an open proposal, a coach's suggestion or observation, your own proposal, earlier Falcon practice or a "
        "statistic a decision."),
    "parameters": {"type": "object", "properties": {
        "game_id": {"type": "string", "description": "Only this game. Leave out for all."}}},
}

PROPOSE_DECISION = {
    "name": "staff_decision_propose",
    "description": (
        "Show a proposed staff decision as a card in Staff, for a coach to confirm, edit or dismiss. It records "
        "nothing by itself, and nothing else you do or say records a decision either. Use it when a coach reports or "
        "makes an agreement: 'we agreed…', 'let's do that' when it is clear what 'that' is, 'put that in the "
        "gameplan', 'we changed that, go under instead'. One coach is enough; never ask for others to agree. Do not "
        "use it for 'I think we should…', 'I noticed…', 'Julie suggested…', a question or a disagreement: discuss "
        "those. First call staff_decisions_read for the game's id and the current decisions. When the new call "
        "changes a current one, pass that one's id as replaces. When it is about one player ('on her'), pass subject_id "
        "(or subject_label without a scout), so the card names the player. If the game, the player or which decision is meant "
        "is unclear, ask one short question instead. If the game is not on the list, ask for opponent and date and "
        "add it with staff_game_add. Write the call in English, one short, exact instruction with the coach's own "
        "conditions, e.g. 'Go over every ball screen when #3 is the ball handler.'; add nothing they did not say."),
    "parameters": {
        "type": "object",
        "properties": {
            "game_id": {"type": "string", "description": "The game's id from staff_decisions_read."},
            "side": {"type": "string", "enum": list(SIDES)},
            "call": {"type": "string", "description": "The exact instruction, in English."},
            "subject_id": {"type": "string", "description": "The player's id from the game's scout, when it is about "
                                                            "one player and the game has a scout."},
            "subject_label": {"type": "string", "description": "The player as the coach said it, e.g. '#3 Lee', when "
                                                               "the game has no scout."},
            "source": {"type": "string", "description": "Where it was agreed, in one or two English words, when the "
                                                        "coach said so: Practice, Film session, Staff meeting."},
            "replaces": {"type": "string", "description": "The id of the active decision or open proposal it changes."},
            "reported_by": {"type": "string", "description": "In a discussion you were not part of: the name of the "
                                                             "coach who said it was agreed."},
        },
        "required": ["game_id", "side", "call"],
    },
}

ADD_GAME = {
    "name": "staff_game_add",
    "description": (
        "Put a game on the staff's list so its decisions have a place, when there is no scout for it yet. Only a game "
        "a coach told you about or that you found in the official schedule, with its real opponent and date. Never "
        "make one up or guess a date: ask."),
    "parameters": {
        "type": "object",
        "properties": {
            "opponent": {"type": "string"},
            "starts_at": {"type": "string", "description": "2027-01-16, or 2027-01-16T14:00 when the time is known."},
            "home": {"type": "boolean", "description": "Whether we play at home, when known."},
            "venue": {"type": "string"},
            "official_id": {"type": "string", "description": "The league's match id, when you looked it up."},
        },
        "required": ["opponent", "starts_at"],
    },
}


ANSWER_PLAN = {
    "name": "staff_plan_answer",
    "description": (
        "Your answer when a coach pressed Check plan on a gameplan, or followed up on it there. Only for that: the "
        "request itself tells you to use it. The app shows it beside the plan, and the coach alone decides whether "
        "anything is added. Call it once. English, short, spoken like a coach."),
    "parameters": {
        "type": "object",
        "properties": {
            "headline": {"type": "string", "description": "The one point, at most 12 words: a question ('Who takes #9 "
                                                          "when we help on #3?') or a plain finding ('I don't see a "
                                                          "material gap.')."},
            "text": {"type": "string", "description": "Why, in at most three short sentences."},
            "evidence": {
                "type": "array", "maxItems": 4,
                "description": "Only facts from the scout that bear on this point; leave out when it is about the plan itself.",
                "items": {"type": "object", "properties": {
                    "text": {"type": "string", "description": "The fact with its numbers and sample."},
                    "source": {"type": "string", "description": "Where it is from and which games or dates, e.g. 'KBL box "
                                                                "scores · 25 Nov, 3 Dec and 19 Dec 2026'."}},
                    "required": ["text", "source"]}},
            "based_on": {
                "type": "array", "maxItems": 6, "items": {"type": "string"},
                "description": "The ids of the plan's own instructions this point comes from: the two that clash, or the "
                               "one that leaves a job open. Always when the point is about the plan itself."},
            "suggestion": {
                "type": "object", "description": "At most one change. Leave out when nothing needs changing.",
                "properties": {
                    "call": {"type": "string", "description": "The exact instruction."},
                    "section": {"type": "string", "enum": list(SECTIONS)},
                    "player_ids": {"type": "array", "items": {"type": "string"},
                                   "description": "The opponents it is about, from the scout's roster; the main one first."},
                    "replaces": {"type": "string", "description": "The id of the instruction it takes the place of. Leave "
                                                                  "out to add one."}},
                "required": ["call", "section"]},
            "ask_next": {"type": "string", "description": "A short question the coach may want to put to you next, in the "
                                                          "coach's voice, e.g. 'What if we stay home on #9?'. Optional."},
        },
        "required": ["headline", "text"],
    },
}


def _on(feature: str) -> bool:
    from .embedded import hermes_home, settings

    try:
        return feature in settings(hermes_home(), "", "").features
    except Exception:
        return False


def _deciding() -> bool:
    from .embedded import hermes_home, settings

    try:
        return "decisions" in settings(hermes_home(), "", "").features
    except Exception:  # a home that cannot be read yet: the tools refuse by themselves
        return False


def register(ctx) -> None:
    """Gives the agent the tools, on the app only, when Hermes can take
    plugin tools."""
    if not hasattr(ctx, "register_tool"):
        return
    tools = [(SAVE_NOTE, save_note, "📝"), (FIND_NOTES, find_notes, "🔎"), (READ_LIBRARY, read_library, "📚")]
    if _deciding():
        tools += [(READ_DECISIONS, read_decisions, "📋"), (PROPOSE_DECISION, propose_decision, "✅"),
                  (ADD_GAME, add_game, "📅")]
        if _on("gameplan"):
            tools.append((ANSWER_PLAN, answer_plan, "🏀"))
    for schema, handler, emoji in tools:
        try:
            ctx.register_tool(name=schema["name"], toolset=TOOLSET, schema=schema, handler=handler,
                              description=schema["description"], emoji=emoji, default_platforms=("app",))
        except TypeError:  # an older Hermes without platform scoping
            ctx.register_tool(name=schema["name"], toolset=TOOLSET, schema=schema, handler=handler,
                              description=schema["description"], emoji=emoji)
