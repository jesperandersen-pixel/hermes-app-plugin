"""What has changed around a staff's games (the "intelligence" feature, off
by default). Another package knows the sport; this carries it.

The package is one Python file, named in the agent's .env as
APP_INTELLIGENCE_PROVIDER. It only reads, and has:

    API = 1
    feed(staff, scope, game_id=, team=, follows=, cursor=, seen=) -> dict | None
    event(staff, event_id, game_id=, seen=) -> dict | None
    entities(staff) -> {"season", "clubs": [{id, name}], "players": [{id, name, number, club_id}]}

`staff` is a staff_context.StaffContext, `follows` what this person has in
their own watchlists, and `seen` how far they have looked ("12.40"). None is
"not there", also for what this staff may not see. BadCursor (a ValueError)
and Unavailable are the only errors with a meaning.

What is a person's own is here: how far they have looked, whether they want
to be told, and what is waiting to be sent to them. A job of the agent's writes
what a change asks the staff (`changed`) and queues who is to be told; nothing
is sent before `flush` has asked again whether it still holds.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .db import Database, now_iso
from .errors import ApiError, not_found

log = logging.getLogger("orbit.intelligence")

KIND = "intelligence"
WORDS = ("FIVE", "Your game preparation needs a review.")  # no player, no reason, no tactic
AGAIN = ("FIVE", "Correction: your game preparation needs a new review.")  # what the person was told has been corrected
TOGETHER = timedelta(minutes=5)  # changes to one game that come close together are one notification
WINDOW = timedelta(hours=72)
NIGHT = (22, 8)  # nothing is sent between these hours, local time
SEEN = re.compile(r"\d{1,12}\.\d{1,12}")
SCOPES = ("game", "league", "following")
OTHERS = ("review", "plan_changed")  # another notification that already sent the coach to the same game

_loaded: dict[Path, object] = {}


def provider(path: Path | None):
    """The package, loaded once. None when there is none, or not one of ours."""
    if path is None or not path.exists():
        return None
    if path not in _loaded:
        if str(path.parent) not in sys.path:
            sys.path.append(str(path.parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(path.stem, module)
        spec.loader.exec_module(module)
        if getattr(module, "API", None) != 1:
            log.warning("intelligence provider has another API")
            module = None
        _loaded[path] = module
    return _loaded[path]


def _time(text: str) -> datetime:
    when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=UTC)


class Intelligence:
    def __init__(self, db: Database, decisions, find=None, path: Path | None = None, timezone: str = "Europe/Copenhagen"):
        self._db, self._decisions, self._find, self._path, self._tz = db, decisions, find, path, ZoneInfo(timezone)
        self.now = lambda: datetime.now(UTC)  # a test's clock

    # ---- reading

    def staff(self, staff_id: str):
        from .staff_context import StaffContext  # it imports the tools, which import this

        library = self._decisions._library
        return StaffContext(staff_id, False, self._db, library.root if library else None)

    def _ask(self, call: str, *args, **kw):
        found = provider(self._path)
        if found is None:
            raise ApiError(503, "intelligence_unavailable", "The league's news cannot be read right now")
        try:
            return getattr(found, call)(*args, **kw)
        except ValueError as exc:
            if type(exc).__name__ == "BadCursor":
                raise ApiError(422, "stale_cursor", str(exc)) from None
            raise
        except Exception as exc:
            if type(exc).__name__ == "Unavailable":
                raise ApiError(503, "intelligence_unavailable", "The league's news cannot be read right now") from None
            raise

    def _follows(self, staff_id: str, user_id: str, list_id: str | None) -> tuple[dict, list[dict]]:
        """(ids, lists) of what the person has in their own watchlists."""
        lists = self._find.saved(staff_id, user_id)["lists"]
        if list_id and not any(x["id"] == list_id for x in lists):
            raise not_found("Watchlist")
        things = [i for x in lists if list_id in (None, x["id"]) for i in x["items"]]
        clubs = self._find.club_ids(staff_id)
        return {"players": sorted({i["id"] for i in things if i["kind"] == "player"}),
                "teams": sorted({c for i in things if i["kind"] == "club" for c in clubs.get(i["id"], [i["id"]])})}, \
            [{"id": x["id"], "name": x["name"]} for x in lists]

    def feed(self, staff_id: str, user_id: str, scope: str, *, game_id: str | None = None, team: str | None = None,
             list_id: str | None = None, cursor: str | None = None) -> dict:
        if scope not in SCOPES or scope == "game" and not game_id:
            raise ApiError(422, "validation_error", "scope is game (with game_id), league or following")
        follows, lists = self._follows(staff_id, user_id, list_id) if scope == "following" else (None, [])
        if scope == "game":
            game_id = self._game(staff_id, game_id)
        out = self._ask("feed", self.staff(staff_id), scope, game_id=game_id, team=team, follows=follows, cursor=cursor,
                        seen=self.seen(staff_id, user_id, game_id if scope == "game" else None))
        if out is None:
            raise not_found("Game")
        return out | {"lists": lists, "notify": self.wanted(staff_id, user_id)}

    def event(self, staff_id: str, user_id: str, event_id: str, game_id: str | None = None) -> dict:
        game_id = self._game(staff_id, game_id) if game_id else None
        found = self._ask("event", self.staff(staff_id), event_id, game_id=game_id, seen=self.seen(staff_id, user_id, game_id))
        if found is None:
            raise not_found("Update")
        return found

    def _game(self, staff_id: str, game_id: str) -> str:
        game = self._decisions.game(staff_id, game_id)
        if game is None:
            raise not_found("Game")
        return game["id"]

    def known(self, staff_id: str) -> dict:
        """The league's clubs and players, for Find. Nothing when it cannot
        be read: what the staff has itself is still found."""
        try:
            return self._ask("entities", self.staff(staff_id))
        except ApiError:
            return {"season": None, "clubs": [], "players": []}

    # ---- a person's own

    def seen(self, staff_id: str, user_id: str, game_id: str | None = None) -> str | None:
        """How far in the league, or around one game when that is further."""
        r = self._db.one("SELECT max(claims) AS claims, max(signals) AS signals FROM staff_intel_seen WHERE staff_id = ? AND user_id = ?"
                         " AND game_id IN ('', ?)", (staff_id, user_id, game_id or ""))
        return f"{r['claims']}.{r['signals']}" if r["claims"] is not None else None

    def look(self, staff_id: str, user_id: str, through: str, game_id: str | None = None) -> str:
        """The person has seen this far, around one game or in the league. It
        never goes back, and never further than there is. One game does not
        make the news of another one seen."""
        game_id = self._game(staff_id, game_id) if game_id else ""
        if not SEEN.fullmatch(through or ""):
            raise ApiError(422, "validation_error", "seen_through is as the list gave it")
        there = self._ask("snapshot", self.staff(staff_id))
        a, b = (min(int(x), int(y)) for x, y in zip(through.split("."), there.split(".")))
        self._db.execute("INSERT INTO staff_intel_seen (staff_id, user_id, game_id, claims, signals, updated_at) VALUES (?, ?, ?, ?, ?, ?)"
                         " ON CONFLICT (staff_id, user_id, game_id) DO UPDATE SET claims = max(claims, excluded.claims),"
                         " signals = max(signals, excluded.signals), updated_at = excluded.updated_at",
                         (staff_id, user_id, game_id, a, b, now_iso()))
        return self.seen(staff_id, user_id, game_id)

    def wanted(self, staff_id: str, user_id: str) -> bool:
        return bool(self._db.scalar("SELECT enabled FROM staff_intel_on WHERE staff_id = ? AND user_id = ?", (staff_id, user_id)))

    def want(self, staff_id: str, user_id: str, enabled: bool) -> bool:
        self._db.execute("INSERT INTO staff_intel_on (staff_id, user_id, enabled, updated_at) VALUES (?, ?, ?, ?)"
                         " ON CONFLICT (staff_id, user_id) DO UPDATE SET enabled = excluded.enabled,"
                         " updated_at = excluded.updated_at", (staff_id, user_id, int(enabled), now_iso()))
        return enabled

    # ---- the job writes: what a change asks the staff

    def changes(self, staff_id: str, game_id: str | None = None) -> list[dict]:
        """Newest first: {id, game_id, data: {event_id, revision, ...}, reviews}."""
        return [c for c in self._decisions.season.changes(staff_id, game_id, every=True) if c["kind"] == KIND]

    def changed(self, staff_id: str, game_id: str, event_id: str, revision: int, *, data: dict, reviews: list[dict],
                correction: bool = False) -> dict | None:
        """One change of one event for one game, once. `reviews`:
        [{decision_id, question, reason}]; a review the staff has answered
        is answered for that revision only, so this opens it again. A revision
        older than what is known is not news."""
        season = self._decisions.season
        with self._db.transaction():
            last = next((c for c in self.changes(staff_id, game_id) if c["data"]["event_id"] == event_id), None)
            if last and last["data"]["revision"] >= revision:
                return None
            change = season._add_change(staff_id, game_id, KIND, f"{KIND}:{game_id}:{event_id}@{revision}",
                                        {**data, "event_id": event_id, "revision": revision, "correction": correction})
            if change is None:
                return None
            season.ask_again(staff_id, change["id"], reviews)
        return change

    # ---- who is to be told

    def queue(self, staff_id: str, change: dict) -> datetime | None:
        """Those who asked, once per person and revision. A correction goes to
        those who were told of the same event before. Returns when the first of
        them is to be sent."""
        event_id, revision = change["data"]["event_id"], change["data"]["revision"]
        told = {r["user_id"] for r in self._db.all(
            "SELECT user_id FROM staff_intel_out WHERE staff_id = ? AND game_id = ? AND event_id = ? AND state = 'sent'",
            (staff_id, change["game_id"], event_id))}
        with self._db.transaction():
            self._db.execute("UPDATE staff_intel_out SET state = 'cancelled', reason = 'superseded', done_at = ? WHERE staff_id = ?"
                             " AND game_id = ? AND event_id = ? AND revision < ? AND state = 'queued'",
                             (now_iso(), staff_id, change["game_id"], event_id, revision))
            for m in self._db.all("SELECT o.user_id FROM staff_intel_on o WHERE o.staff_id = ? AND o.enabled = 1", (staff_id,)):
                if not self._member(staff_id, m["user_id"]) or change["data"].get("correction") and m["user_id"] not in told:
                    continue
                self._db.execute("INSERT OR IGNORE INTO staff_intel_out (staff_id, user_id, game_id, event_id, revision, change_id,"
                                 " correction, state, send_after, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)",
                                 (staff_id, m["user_id"], change["game_id"], event_id, revision, change["id"],
                                  int(bool(change["data"].get("correction"))), self._iso(self._awake(self.now() + TOGETHER)), self._iso(self.now())))
        return self.waiting(staff_id)

    def waiting(self, staff_id: str) -> datetime | None:
        """When the next one is to be sent: the first of a game's changes
        decides for all of them."""
        at = self._db.scalar("SELECT MIN(send_after) FROM staff_intel_out WHERE staff_id = ? AND state = 'queued'", (staff_id,))
        return _time(at) if at else None

    def flush(self, staff_id: str, push) -> int:
        """Hands over what is due and still holds, one per person and game.
        What does not hold any more is cancelled with the reason."""
        now, sent = self.now(), 0
        if self._awake(now) != now:
            later = self._iso(self._awake(now))
            self._db.execute("UPDATE staff_intel_out SET send_after = ? WHERE staff_id = ? AND state = 'queued' AND send_after < ?",
                             (later, staff_id, later))
            return 0
        with self._db.transaction():
            due: dict[tuple, list] = {}
            for r in self._db.all("SELECT rowid, * FROM staff_intel_out WHERE staff_id = ? AND state = 'queued' ORDER BY rowid", (staff_id,)):
                due.setdefault((r["user_id"], r["game_id"]), []).append(r)
            for (user_id, game_id), rows in due.items():
                if min(r["send_after"] for r in rows) > self._iso(now):
                    continue
                good = []
                for r in rows:
                    why = self._stale(r)
                    if why:
                        self._done(r, "cancelled", why)
                    else:
                        good.append(r)
                if not good:
                    continue
                if self._told_already(user_id, game_id, min(r["created_at"] for r in good)):
                    for r in good:
                        self._done(r, "sent", "covered")
                    continue
                last = good[-1]
                push.enqueue(user_id, KIND, *(AGAIN if last["correction"] else WORDS), {"staff_id": staff_id, "game_id": game_id, "event_id": last["event_id"], "revision": last["revision"]})
                for r in good:
                    self._done(r, "sent", None)
                sent += 1
        return sent

    def _done(self, row, state: str, reason: str | None) -> None:
        self._db.execute("UPDATE staff_intel_out SET state = ?, reason = ?, done_at = ? WHERE rowid = ?", (state, reason, now_iso(), row["rowid"]))

    def _stale(self, r) -> str | None:
        """Why this is not to be sent, asked when it is about to be."""
        if not self.wanted(r["staff_id"], r["user_id"]):
            return "turned_off"
        if not self._member(r["staff_id"], r["user_id"]):
            return "no_access"
        game = self._decisions.game(r["staff_id"], r["game_id"])
        if game is None or game.get("status", "scheduled") != "scheduled" or not game["starts_at"] or len(game["starts_at"]) == 10:
            return "no_game"
        tip = self._decisions._time(game["starts_at"])
        if tip <= self.now():
            return "tipped_off"
        if not r["correction"] and tip - self.now() > WINDOW:
            return "too_early"
        change = next((c for c in self.changes(r["staff_id"], r["game_id"]) if c["data"]["event_id"] == r["event_id"]), None)
        if change is None or change["data"]["revision"] != r["revision"]:
            return "superseded"
        # A later change can have asked about the same decision: then it is still a question.
        if change["reviews"] and not any(self._db.one("SELECT 1 FROM staff_reviews WHERE decision_id = ? AND status = 'open'", (x["decision_id"],))
                                         for x in change["reviews"]):
            return "reviewed"
        return None

    def allowed(self, row) -> bool:
        """push.py asks once more when it sends."""
        if row["kind"] != KIND:
            return True
        p = json.loads(row["payload"])
        return self._stale({"staff_id": p.get("staff_id"), "user_id": row["user_id"], "game_id": p.get("game_id"), "event_id": p.get("event_id"),
                            "revision": p.get("revision"), "correction": True}) is None

    def _told_already(self, user_id: str, game_id: str, since: str) -> bool:
        marks = ",".join("?" * len(OTHERS))
        return any(json.loads(r["payload"]).get("game_id") == game_id for r in self._db.all(
            f"SELECT payload FROM push_queue WHERE user_id = ? AND kind IN ({marks}) AND created_at >= ? AND status != 'failed'", (user_id, *OTHERS, since)))

    def _member(self, staff_id: str, user_id: str) -> bool:
        return self._db.one("SELECT 1 FROM staff_members m JOIN users u ON u.id = m.user_id WHERE m.staff_id = ? AND m.user_id = ?"
                            " AND m.removed_at IS NULL AND u.disabled_at IS NULL", (staff_id, user_id)) is not None

    def _awake(self, when: datetime) -> datetime:
        local = when.astimezone(self._tz)
        if NIGHT[1] <= local.hour < NIGHT[0]:
            return when
        morning = local.replace(hour=NIGHT[1], minute=0, second=0, microsecond=0)
        return (morning if local.hour < NIGHT[1] else morning + timedelta(days=1)).astimezone(UTC)

    @staticmethod
    def _iso(when: datetime) -> str:
        return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def off(self, staff_id: str | None = None) -> int:
        """Switched off: nothing that waits is sent. What the staff has
        answered, and everything from before, stays."""
        return self._db.execute("UPDATE staff_intel_out SET state = 'cancelled', reason = 'switched_off', done_at = ? WHERE state = 'queued'"
                                " AND (? IS NULL OR staff_id = ?)", (now_iso(), staff_id, staff_id)).rowcount
