"""Staff decisions (the "decisions" feature): what the coaches have agreed for
one game, from Bobby's proposal to the recorded call and its history.

The agent can only propose. Recording, replacing and withdrawing take a
person's own signed-in action, and the server takes who it was from there.
A decision belongs to one staff and one game. Nothing is overwritten: a
replaced or withdrawn one stays, and every change needs the version the
person saw, so of two who act at once one wins and the other reads again.

    proposed -> active      Confirm (with the wording the person saw or edited)
             -> dismissed   Dismiss
             -> superseded  the agent proposed new wording instead
    active   -> replaced    another decision took its place
             -> withdrawn

A game comes from a published report, or is written down by a coach when
there is no scout. Neither is ever made up here.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .db import Database, new_id, now_iso
from .errors import ApiError, not_found
from .library import Library, LibraryError
from .rules import conflict, label
from .season import Season

SIDES = ("offense", "defense", "other")
MAX_CALL = 500
MAX_LABEL = 120
# "Close out short on her" says nothing without who she is.
PRONOUN = re.compile(r"\b(she|her|hers|he|him|his|hun|hende|hendes|han|ham|hans)\b", re.IGNORECASE)
AFTER_TIPOFF = 4 * 3600  # a game is over by then, whatever the source has got round to say


def _clean(value: str | None, limit: int, what: str, required: bool = False) -> str | None:
    text = " ".join((value or "").split())
    if required and not text:
        raise ApiError(422, "validation_error", f"{what} is missing")
    if len(text) > limit:
        raise ApiError(422, "validation_error", f"{what} can be at most {limit} characters")
    return text or None


def _same(a: str, b: str) -> bool:
    """The same words in the same order. Never "nearly": over and under are one
    word apart, and "deny #3, help off #9" turned around is another call."""
    a, b = (re.findall(r"\w+", t.casefold()) for t in (a, b))
    return a == b


class Decisions:
    def __init__(self, db: Database, library_dir: Path | None, timezone: str = "Europe/Copenhagen"):
        self._db = db
        self._library = Library(library_dir) if library_dir else None
        self._tz = ZoneInfo(timezone)
        self.season = Season(db)

    # ---- games

    def games(self, staff_id: str) -> list[dict]:
        """The staff's games, earliest first: the official ones when a season
        is kept, those with a published report, and those a coach wrote down.
        They are one game, with every id, when the official id says so."""
        scouts, played_in = self.season.scouts(staff_id), self.season.competitions(staff_id)

        def its(f) -> dict:  # only for a competition with rules of its own; other games are as before
            c = played_in.get(f["competition_id"])
            return {"competition": c["name"], "rules": c["rules"], "rules_line": label(c["rules"])} if c and c["rules"] else {}

        found: list[dict] = [{
            "id": f["id"], "ids": [f["id"]], "opponent": f["opponent"], "starts_at": f["starts_at"],
            "home": bool(f["home"]), "venue": f["venue"], "report": None, "official": True, "status": f["status"],
            "opponent_id": f["opponent_id"], "source_url": f["source_url"],
            "score": {"for": f["score_for"], "against": f["score_against"]} if f["score_for"] is not None else None,
            "conflict": json.loads(f["conflict"]) if f["conflict"] else None, "scout": scouts.get(f["id"]),
        } | its(f) for f in self.season.fixtures(staff_id)]
        official = {g["id"]: g for g in found}
        for item in self._library.items(staff_id) if self._library else []:
            if item["kind"] != "report":
                continue
            report = self._library.get(staff_id, item["id"])
            data = report.get("data") or {}
            match = data.get("match") or {}
            if data.get("status") != "published" or not match.get("id"):
                continue
            home, away = match.get("home") or {}, match.get("away") or {}
            fixture = official.get(str(match["id"]))
            if fixture:  # the schedule has the newer time and hall
                fixture["report"] = {"item": item["id"], "version": item["version"]}
                continue
            theirs = self._team_of(staff_id, data)
            opponent = away if away.get("id") == theirs else home
            known = theirs in (home.get("id"), away.get("id"))
            found.append({
                "id": str(match["id"]), "ids": [str(match["id"])],
                "opponent": opponent.get("name") if known else f"{home.get('name')} vs {away.get('name')}",
                "starts_at": match.get("tipoff"), "home": (opponent is away) if known else None,
                "venue": match.get("venue"), "report": {"item": item["id"], "version": item["version"]},
            })
        for row in self._db.all("SELECT * FROM staff_games WHERE staff_id = ? ORDER BY created_at", (staff_id,)):
            twin = next((g for g in found if row["id"] in g["ids"] or row["official_id"] in g["ids"] or (
                not g.get("official") and self._day(g["starts_at"]) == self._day(row["starts_at"])
                and (g["opponent"] or "").casefold() == row["opponent"].casefold())), None)
            if twin:
                twin["ids"].append(row["id"])
                continue
            found.append({"id": row["id"], "ids": [row["id"]], "opponent": row["opponent"],
                          "starts_at": row["starts_at"], "home": None if row["home"] is None else bool(row["home"]),
                          "venue": row["venue"], "report": None})
        for g in found:
            g["past"] = g.get("status") == "final" or self._past(g["starts_at"])
        if official:
            ahead = [g for g in found if g.get("status", "scheduled") in ("scheduled", "live") and self._ahead(g)]
            soon = min(ahead, key=lambda g: self._time(g["starts_at"]), default=None)
            for g in found:
                g["next"] = g is soon
        return sorted(found, key=lambda g: self._day(g["starts_at"]) or date.max)

    def _team_of(self, staff_id: str, data: dict) -> str | None:
        """The team the report's players are on: the opponent."""
        season = (data.get("match") or {}).get("season_id")
        for ref in data.get("players") or []:
            player = self._version(staff_id, ref)
            for line in ((player or {}).get("data") or {}).get("roster") or []:
                if line.get("season_id") == season or season is None:
                    return line.get("team_id")
        return None

    def _version(self, staff_id: str, ref: dict | None) -> dict | None:
        try:
            return self._library.get(staff_id, ref["item"], ref["version"]) if self._library and ref else None
        except (LibraryError, KeyError, TypeError):
            return None

    def _time(self, text: str | None) -> datetime | None:
        try:
            when = datetime.fromisoformat(text or "")
        except ValueError:
            return None
        return when if when.tzinfo else when.replace(tzinfo=self._tz)

    def _day(self, text: str | None) -> date | None:
        when = self._time(text)
        return when.astimezone(self._tz).date() if when else None

    def _past(self, text: str | None) -> bool:
        now, when = datetime.now(self._tz), self._time(text)
        if when is None:
            return False
        # A day without a time is over when the day is.
        return when.date() < now.date() if len(text) == 10 else when <= now

    def _ahead(self, g: dict) -> bool:
        """Not finished yet: a game under way is still the one that counts."""
        when = self._time(g["starts_at"])
        if when is None:
            return False
        return not g["past"] or (len(g["starts_at"]) > 10
                                 and (datetime.now(self._tz) - when).total_seconds() < AFTER_TIPOFF)

    def game(self, staff_id: str, game_id: str | None) -> dict | None:
        return next((g for g in self.games(staff_id) if game_id in g["ids"]), None) if game_id else None

    def add_game(self, staff_id: str, user_id: str | None, *, opponent: str, starts_at: str,
                 home: bool | None = None, venue: str | None = None, official_id: str | None = None,
                 idempotency_key: str | None = None) -> dict:
        opponent = _clean(opponent, MAX_LABEL, "The opponent", required=True)
        venue, official_id = _clean(venue, MAX_LABEL, "The venue"), _clean(official_id, 100, "The official id")
        starts_at = (starts_at or "").strip()
        if self._time(starts_at) is None:
            raise ApiError(422, "validation_error", "starts_at is a date (2027-01-16) or a time (2027-01-16T14:00)")
        if len(starts_at) != 10:
            starts_at = self._time(starts_at).isoformat()
        with self._db.transaction():
            for g in self.games(staff_id):
                if official_id in g["ids"] or (self._day(g["starts_at"]) == self._day(starts_at)
                                               and (g["opponent"] or "").casefold() == opponent.casefold()):
                    return g  # already there; also a resend
            game_id = new_id()
            self._db.execute(
                "INSERT INTO staff_games (id, staff_id, opponent, starts_at, home, venue, official_id, created_by,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (game_id, staff_id, opponent, starts_at, None if home is None else int(home), venue, official_id,
                 user_id, now_iso()))
        return self.game(staff_id, game_id)

    # ---- players

    def players(self, staff_id: str, game: dict) -> list[dict]:
        """The players in the game's report: official id, number and name."""
        report = self._version(staff_id, game.get("report"))
        season = ((report or {}).get("data") or {}).get("match", {}).get("season_id")
        out = []
        for ref in ((report or {}).get("data") or {}).get("players") or []:
            data = (self._version(staff_id, ref) or {}).get("data") or {}
            lines = data.get("roster") or []
            line = next((x for x in lines if x.get("season_id") == season), lines[0] if lines else {})
            out.append({"id": data.get("player_id") or ref["item"], "number": line.get("number"),
                        "name": data.get("name") or ref["item"], "ref": ref})
        return out

    def _subject(self, staff_id: str, game: dict, subject_id: str | None, label: str | None) -> tuple:
        """(id, label, player): the player the call is about. With a scout the
        id must be one of its players; a number alone is never enough."""
        label = _clean(label, MAX_LABEL, "The player")
        players = self.players(staff_id, game)
        if subject_id:
            player = next((p for p in players if p["id"] == subject_id), None)
            if player is None:
                raise ApiError(422, "unknown_player", "That id is not a player in this game's scout")
            return player["id"], f"#{player['number']} {player['name']}" if player["number"] else player["name"], player
        return None, label, None

    # ---- reading

    def _row(self, staff_id: str, decision_id: str):
        row = self._db.one("SELECT * FROM staff_decisions WHERE id = ? AND staff_id = ?", (decision_id, staff_id))
        if row is None:
            raise not_found("Decision")
        return row

    def get(self, staff_id: str, decision_id: str) -> dict:
        return self._dicts(staff_id, [self._row(staff_id, decision_id)])[0]

    def all(self, staff_id: str, game_id: str | None = None) -> list[dict]:
        """Every decision and proposal of the staff, newest first."""
        rows = self._db.all("SELECT * FROM staff_decisions WHERE staff_id = ?"
                            " ORDER BY COALESCE(recorded_at, created_at) DESC", (staff_id,))
        found = self._dicts(staff_id, rows)
        if game_id:
            game = self.game(staff_id, game_id)
            found = [d for d in found if game and d["game"] and d["game"]["id"] == game["id"]]
        return found

    def on_messages(self, message_ids: list[str]) -> dict[str, list[dict]]:
        """The decisions whose card is one of these messages."""
        if not message_ids:
            return {}
        marks = ",".join("?" * len(message_ids))
        rows = self._db.all(f"SELECT * FROM staff_decisions WHERE message_id IN ({marks}) ORDER BY created_at",
                            tuple(message_ids))
        out: dict[str, list[dict]] = {}
        for staff in {r["staff_id"] for r in rows}:
            mine = [r for r in rows if r["staff_id"] == staff]
            for row, d in zip(mine, self._dicts(staff, mine)):
                out.setdefault(row["message_id"], []).append(d)
        return out

    def _dicts(self, staff_id: str, rows: list) -> list[dict]:
        if not rows:
            return []
        games = self.games(staff_id)
        latest = {i["id"]: i for i in self._library.items(staff_id)} if self._library else {}
        reviews = self.season.reviews_of(staff_id)

        def person(user_id):
            return {"id": user_id, "name": self._db.scalar("SELECT name FROM users WHERE id = ?", (user_id,))} \
                if user_id else None

        out = []
        for r in rows:
            game = next((g for g in games if r["game_id"] in g["ids"]), None)
            before = self._db.one("SELECT id, text, version, status FROM staff_decisions WHERE id = ?",
                                  (r["replaces"],)) if r["replaces"] else None
            after = self._db.scalar("SELECT id FROM staff_decisions WHERE replaces = ? AND status IN"
                                    " ('active', 'replaced', 'withdrawn') ORDER BY recorded_at DESC", (r["id"],))
            refs = json.loads(r["refs"]) if r["refs"] else []
            seen = {x["item"]: x["version"] for x in (json.loads(r["reviewed"]) if r["reviewed"] else refs)}
            # A report gets a new version whenever one of its players does, so
            # a call about a player looks at the player and the statistics.
            basis = [x for x in refs if x["kind"] != "report"] or refs
            newer = [{"item": x["item"], "version": latest[x["item"]]["version"], "kind": x["kind"], "title": x["title"]}
                     for x in basis if x["item"] in latest and latest[x["item"]]["version"] > seen.get(x["item"], 0)]
            asked = reviews.get(r["id"], [])
            review = next((x for x in asked if x["status"] == "open"), None)
            if game and game.get("official") and review is None:
                newer = []  # the season's own job says which changes matter
            out.append({
                "id": r["id"], "staff_id": staff_id, "room_id": r["room_id"], "status": r["status"],
                "version": r["version"], "origin": r["origin"],
                "game": {k: game[k] for k in ("id", "opponent", "starts_at", "past")} if game else None,
                "side": r["side"], "text": r["text"],
                "subject": {"id": r["subject_id"], "label": r["subject_label"]} if r["subject_label"] else None,
                "source": r["source"], "reported_by": person(r["reported_by"]), "from_discussion": bool(r["passive"]),
                "replaces": {"id": before["id"], "text": before["text"], "version": before["version"],
                             "status": before["status"]} if before else None,
                "replaced_by": after, "recorded_by": person(r["recorded_by"]), "recorded_at": r["recorded_at"],
                "follow_up": bool(r["follow_up"]), "closed_by": person(r["closed_by"]), "closed_at": r["closed_at"],
                "created_at": r["created_at"], "message_id": r["message_id"],
                "source_message_id": r["source_message_id"], "refs": refs,
                "view": json.loads(r["view"]) if r["view"] else None,
                "newer": newer if r["status"] == "active" else [],
                "review": review if r["status"] == "active" else None,
                "reviewed": next((x for x in asked if x["status"] == "kept"), None),
            })
        return out

    # ---- the agent proposes

    def propose(self, room, *, text: str, side: str, game_id: str | None, subject_id: str | None = None,
                subject_label: str | None = None, source: str | None = None, replaces: str | None = None,
                reported_by: str | None = None, passive: bool = False) -> tuple[dict, bool]:
        """(proposal, new). Changes nothing the staff has recorded."""
        staff_id = room["staff_id"]
        text = _clean(text, MAX_CALL, "The call", required=True)
        if side not in SIDES:
            raise ApiError(422, "validation_error", f"side is one of {', '.join(SIDES)}")
        game = self.game(staff_id, game_id)
        if game is None:
            raise ApiError(422, "game_required", "Say which game: one of the staff's games")
        against = conflict(text, game.get("rules"), side=side, competition=game.get("competition"))
        if against:
            raise ApiError(422, "rule_conflict", against + " Nothing was proposed. Tell the coach that in one sentence; "
                           "do not propose it in other words.")
        if not subject_id and subject_label:
            number = re.search(r"#\s*(\d+)", subject_label)
            same = [p for p in self.players(staff_id, game) if number and p["number"] == number.group(1)]
            if same:
                raise ApiError(422, "player_id_required", "Give subject_id. In this game's scout: "
                               + "; ".join(f"#{p['number']} {p['name']} = {p['id']}" for p in same)
                               + (". More than one: ask the coach which." if len(same) > 1 else ""))
        said, who = self._said(room, reported_by, passive)
        if not subject_id and not subject_label and PRONOUN.search(text):
            subject_id = self._meant(staff_id, game, said)
            if subject_id is None:
                raise ApiError(422, "player_required", "The call does not say which player it is about. Give subject_id, "
                               "or subject_label with the name the coach used when the game has no scout. If it is not "
                               "clear who is meant, ask the coach; never guess.")
        subject_id, subject_label, player = self._subject(staff_id, game, subject_id, subject_label)
        refs, view = self._basis(staff_id, game, player, said)
        with self._db.transaction():
            for r in self._db.all("SELECT * FROM staff_decisions WHERE staff_id = ? AND status IN"
                                  " ('proposed', 'active', 'dismissed') ORDER BY created_at DESC", (staff_id,)):
                if r["game_id"] not in game["ids"] or r["subject_id"] != subject_id or not _same(r["text"], text):
                    continue
                if r["status"] == "dismissed" and not passive:
                    continue  # the coach asks for it again
                return self._dicts(staff_id, [r])[0], False
            old = None
            if replaces:
                old = self._db.one("SELECT * FROM staff_decisions WHERE id = ? AND staff_id = ?", (replaces, staff_id))
                if old is None or old["status"] not in ("proposed", "active") or old["game_id"] not in game["ids"]:
                    raise ApiError(422, "unknown_decision", "replaces is not an open proposal or active decision for this game")
            if old is not None and old["status"] == "proposed":
                self._close(old, "superseded", None)
                replaces = old["replaces"]
            decision_id = new_id()
            self._insert(decision_id, room, game, text, side, subject_id, subject_label,
                         _clean(source, MAX_LABEL, "The source"), who, refs, view, replaces, said,
                         origin="agent", status="proposed", passive=passive)
        return self.get(staff_id, decision_id), True

    def _insert(self, decision_id, room, game, text, side, subject_id, subject_label, source, who, refs, view,
                replaces, said, *, origin, status, passive=False, recorded_by=None, key=None, message_id=None):
        now = now_iso()
        self._db.execute(
            "INSERT INTO staff_decisions (id, staff_id, room_id, message_id, source_message_id, game_id, side, text,"
            " subject_id, subject_label, source, reported_by, passive, refs, view, origin, status, version, replaces,"
            " recorded_by, recorded_at, follow_up, idempotency_key, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)",
            (decision_id, room["staff_id"], room["id"], message_id, said["id"] if said else None, game["id"], side, text,
             subject_id, subject_label, source, who, int(passive), json.dumps(refs, ensure_ascii=False) if refs else None,
             json.dumps(view) if view else None, origin, status, replaces, recorded_by,
             now if recorded_by else None, int(bool(recorded_by) and game["past"]), key, now))

    def _said(self, room, reported_by: str | None, passive: bool) -> tuple:
        """The coach's message a proposal rests on, and who wrote it: the one
        being answered, or the latest in the discussion that was read."""
        turn = self._db.one("SELECT reply_to FROM room_messages WHERE room_id = ? AND status = 'streaming'"
                            " ORDER BY rev DESC", (room["id"],)) if not passive else None
        if turn is not None and turn["reply_to"]:
            said = self._db.one("SELECT * FROM room_messages WHERE id = ?", (turn["reply_to"],))
            return said, said["sender_id"]
        rows = self._db.all(
            "SELECT m.*, u.name FROM room_messages m JOIN users u ON u.id = m.sender_id WHERE m.room_id = ?"
            " AND m.role = 'user' AND m.rev > COALESCE(?, 0) ORDER BY m.rev DESC", (room["id"], room["seen_rev"]))
        rows = [r for r in rows if not is_card(r["shared"])]
        named = [r for r in rows if reported_by and r["name"].casefold() == reported_by.strip().casefold()]
        said = (named or rows or [None])[0]
        return said, said["sender_id"] if said else None

    def _meant(self, staff_id: str, game: dict, said) -> str | None:
        """Who "her" is: the one player on the source card the message is
        about. With none or several nobody is taken for granted."""
        items = {r["item"] for r in source_card(self._db, said).get("refs") or [] if r["kind"] == "player"}
        found = [p["id"] for p in self.players(staff_id, game) if p["ref"]["item"] in items]
        return found[0] if len(found) == 1 and len(items) == 1 else None

    def _basis(self, staff_id: str, game: dict, player: dict | None, said) -> tuple[list[dict], dict | None]:
        """The exact versions a call rests on: those on the source card of
        the message, else the game's scout and the player as they are now."""
        shared = source_card(self._db, said)
        refs = shared.get("refs") or []
        if refs and shared.get("match_id") in (None, *game["ids"]):
            items = {r["item"] for r in refs}
            if player is None or player["ref"]["item"] in items:
                return refs, shared.get("view")
        wanted = [game["report"]] if game.get("report") else []
        if player:
            wanted += [player["ref"]] + ([player["ref"]["stats"]] if player["ref"].get("stats") else [])
        found = [v for v in (self._version(staff_id, r) for r in wanted) if v]
        return [{"item": v["id"], "version": v["version"], "kind": v["kind"], "title": v["title"]} for v in found], None

    # ---- a person acts

    def _stale(self) -> ApiError:
        return ApiError(409, "decision_changed", "Someone changed it first")

    def _take(self, staff_id: str, decision_id: str, status: str, version: int):
        row = self._row(staff_id, decision_id)
        if row["status"] != status or row["version"] != version:
            raise self._stale()
        return row

    def _close(self, row, status: str, user_id: str | None) -> None:
        self._db.execute("UPDATE staff_decisions SET status = ?, version = version + 1, closed_by = ?, closed_at = ?"
                         " WHERE id = ?", (status, user_id, now_iso(), row["id"]))

    def _replace(self, staff_id: str, decision_id: str | None, version: int | None, user_id: str, game: dict) -> None:
        if not decision_id:
            return
        old = self._row(staff_id, decision_id)
        if old["status"] != "active" or old["game_id"] not in game["ids"] or (version is not None and old["version"] != version):
            raise self._stale()
        self._close(old, "replaced", user_id)
        self.season.settled(old["id"], user_id)

    def confirm(self, staff_id: str, decision_id: str, user_id: str, version: int, edit: dict | None = None,
                replaces_version: int | None = None) -> dict:
        """The person records the call, with the wording they saw or edited."""
        with self._db.transaction():
            row = self._row(staff_id, decision_id)
            if row["status"] == "active" and row["recorded_by"] == user_id and row["version"] == version + 1:
                return self.get(staff_id, decision_id)  # sent again after a lost answer
            row = self._take(staff_id, decision_id, "proposed", version)
            edit = edit or {}
            game = self.game(staff_id, edit.get("game_id") or row["game_id"])
            if game is None:
                raise ApiError(422, "game_required", "Choose the game first")
            text = _clean(edit.get("text", row["text"]), MAX_CALL, "The call", required=True)
            side = edit.get("side", row["side"])
            if side not in SIDES:
                raise ApiError(422, "validation_error", f"side is one of {', '.join(SIDES)}")
            source = _clean(edit.get("source", row["source"]), MAX_LABEL, "The source")
            subject = (row["subject_id"], row["subject_label"], None)
            refs, view = row["refs"], row["view"]
            changed_game = row["game_id"] not in game["ids"]
            if changed_game or "subject_id" in edit or "subject_label" in edit:
                subject = self._subject(staff_id, game, edit.get("subject_id"), edit.get("subject_label"))
                if changed_game or subject[0] != row["subject_id"]:
                    found, seen = self._basis(staff_id, game, subject[2], None)
                    refs, view = json.dumps(found, ensure_ascii=False) if found else None, None
            if edit and not any(subject[:2]) and PRONOUN.search(text):
                raise ApiError(422, "player_required", "Say which player it is about: choose her, or write the name")
            if row["replaces"] and not changed_game:
                self._replace(staff_id, row["replaces"], replaces_version, user_id, game)
            now = now_iso()
            self._db.execute(
                "UPDATE staff_decisions SET status = 'active', version = version + 1, game_id = ?, text = ?, side = ?,"
                " source = ?, subject_id = ?, subject_label = ?, refs = ?, view = ?, replaces = ?, recorded_by = ?,"
                " recorded_at = ?, follow_up = ? WHERE id = ?",
                (game["id"], text, side, source, subject[0], subject[1], refs, view,
                 None if changed_game else row["replaces"], user_id, now, int(game["past"]), decision_id))
        return self.get(staff_id, decision_id)

    def by_key(self, user_id: str, room_id: str, key: str) -> dict | None:
        row = self._db.one("SELECT staff_id, id FROM staff_decisions WHERE room_id = ? AND recorded_by = ?"
                           " AND idempotency_key = ?", (room_id, user_id, key))
        return self.get(row["staff_id"], row["id"]) if row else None

    def record(self, room, user_id: str, *, text: str, side: str, game_id: str, key: str, message_id: str,
               subject_id: str | None = None, subject_label: str | None = None, source: str | None = None,
               source_message_id: str | None = None, replaces: str | None = None,
               replaces_version: int | None = None, team: bool = False) -> dict:
        """A decision a person writes down without a proposal (inside the
        caller's transaction, with the card's message). team: the writer saw
        that it stands for the team, so "her" needs no name."""
        staff_id = room["staff_id"]
        text = _clean(text, MAX_CALL, "The call", required=True)
        if side not in SIDES:
            raise ApiError(422, "validation_error", f"side is one of {', '.join(SIDES)}")
        game = self.game(staff_id, game_id)
        if game is None:
            raise ApiError(422, "game_required", "Choose the game first")
        said = None
        if source_message_id:
            said = self._db.one("SELECT * FROM room_messages WHERE id = ? AND room_id = ?", (source_message_id, room["id"]))
            if said is None:
                raise ApiError(422, "unknown_reference", "That message is not in this room")
        if not team and not subject_id and not subject_label and PRONOUN.search(text):
            subject_id = self._meant(staff_id, game, said)
            if subject_id is None:
                raise ApiError(422, "player_required", "Say which player it is about: choose her, or write the name")
        subject = self._subject(staff_id, game, subject_id, subject_label)
        refs, view = self._basis(staff_id, game, subject[2], said)
        self._replace(staff_id, replaces, replaces_version, user_id, game)
        decision_id = new_id()
        self._insert(decision_id, room, game, text, side, subject[0], subject[1], _clean(source, MAX_LABEL, "The source"),
                     (said["sender_id"] if said else None) or user_id, refs, view, replaces, said,
                     origin="person", status="active", recorded_by=user_id, key=key, message_id=message_id)
        return self.get(staff_id, decision_id)

    def close(self, staff_id: str, decision_id: str, user_id: str, version: int, how: str) -> dict:
        """Dismiss a proposal or withdraw a decision."""
        was = {"dismissed": "proposed", "withdrawn": "active"}[how]
        with self._db.transaction():
            row = self._row(staff_id, decision_id)
            if row["status"] == how and row["closed_by"] == user_id and row["version"] == version + 1:
                return self.get(staff_id, decision_id)
            self._close(self._take(staff_id, decision_id, was, version), how, user_id)
            self.season.settled(decision_id, user_id)
        return self.get(staff_id, decision_id)

    def keep(self, staff_id: str, decision_id: str, version: int, user_id: str | None = None) -> dict:
        """The source was corrected and the call still stands: what was
        reviewed, by whom and when is noted; the call and the versions it was
        made on stay. A change that came after the person's screen was drawn
        has raised the version, so it is not waved through with the old one."""
        with self._db.transaction():
            row = self._row(staff_id, decision_id)
            last = next(iter(self.season.reviews_of(staff_id).get(decision_id, [])), None)
            if row["status"] == "active" and row["version"] == version + 1 and last and last["status"] == "kept" \
                    and (last["closed_by"] or {}).get("id") == user_id:
                return self.get(staff_id, decision_id)  # sent again after a lost answer
            row = self._take(staff_id, decision_id, "active", version)
            refs = json.loads(row["refs"]) if row["refs"] else []
            latest = {i["id"]: i["version"] for i in self._library.items(staff_id)} if self._library else {}
            reviewed = [r | {"version": latest.get(r["item"], r["version"])} for r in refs]
            self._db.execute("UPDATE staff_decisions SET reviewed = ?, version = version + 1 WHERE id = ?",
                             (json.dumps(reviewed, ensure_ascii=False), decision_id))
            self.season.kept(decision_id, user_id)
        return self.get(staff_id, decision_id)


CARD = "decision_card"
# The agent's whole answer when the card says it all. Hermes' own NO_REPLY
# is only for messages nobody asked it to answer: to an asked one it puts a
# warning in its place.
CARD_ONLY = "[CARD]"


def source_card(db: Database, message) -> dict:
    """The source a message is about: its own card, else that of the message
    it answers, and so on back. Empty when there is none: a new message
    without a reply never takes over the last one's."""
    for _ in range(10):
        if message is None:
            break
        shared = json.loads(message["shared"]) if message["shared"] else {}
        if shared.get("refs") or shared.get("event"):
            return shared
        message = db.one("SELECT * FROM room_messages WHERE id = ?", (message["reply_to"],)) if message["reply_to"] else None
    return {}


def is_card(shared: str | None) -> bool:
    """A message that is only a decision's card."""
    return bool(shared) and json.loads(shared).get("kind") == CARD


def as_text(d: dict) -> str:
    """The card in words, for an app without cards and for search."""
    head = {"proposed": "Proposed staff decision", "active": "Staff decision"}.get(d["status"], "Staff decision")
    about = " · ".join(x for x in ((d["game"] or {}).get("opponent"), (d["subject"] or {}).get("label")) if x)
    return f"{head}{' · ' + about if about else ''}: {d['text']}"
