"""The gameplan of one game (the "gameplan" feature, on top of "decisions").

The plan is the staff's active decisions for the game and nothing else: there
is no second text. What this adds is only what a decision does not say: its
place, its section, further players, and whether the players' own copy may
have it. A decision confirmed in Staff is in the plan at once, and one written
in the plan is a staff decision like any other.

- Changing the wording or the player replaces the decision, with history.
  Changing the order, the section or who may read it does not: that is no new
  tactical decision.
- The plan's revision grows with every change to it. What was checked, or
  printed, names the revision it was made from.
- Once a game has begun its plan stays as it was; what is added afterwards is
  practice follow-up.
- A PDF edition is a file that never changes, with who made it and from what.
- The agent can look at a plan and answer (`checks`). It never changes one.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .agents import AgentError, AgentRequest, TextDelta, TextReplace, ToolProgress
from .db import Database, new_id, now_iso
from .decisions import CARD_ONLY, Decisions, _clean, _same
from .rules import conflict
from .errors import ApiError, not_found
from .library import LibraryError

log = logging.getLogger("orbit.plan")

SECTIONS = {"defense": "defense", "offense": "offense", "transition": "other", "matchups": "other",
            "special": "other", "other": "other"}  # section -> the decision's side
AUDIENCES = ("players", "staff", "quick")
VIA = ("manual", "scout", "bobby", "reuse")  # reuse: an earlier game's plan (coaching.py)
CHAT = "plan-"  # the agent's session for one check and its follow-ups
MAX_PDF = 10 * 1024 * 1024
QUICK = 5  # instructions on the bench sheet
MAX_PLAYERS = 6


def plan_changed() -> ApiError:
    return ApiError(409, "plan_changed", "The gameplan has changed")


def _about(subject: dict | None) -> str | None:
    """Who a decision is about: a player's id, a written name, or the team."""
    return ((subject or {}).get("id") or (subject or {}).get("label")) or None


class Plans:
    def __init__(self, db: Database, decisions: Decisions, data_dir: Path | None = None):
        self._db, self.decisions, self._dir = db, decisions, data_dir
        self.principles = None  # set when the staff keeps them (coaching.py)

    # ---- reading

    def _game(self, staff_id: str, game_id: str) -> dict:
        game = self.decisions.game(staff_id, game_id)
        if game is None:
            raise not_found("Game")
        return game

    def _began(self, game: dict) -> datetime | None:
        """When the plan stopped being one for the game."""
        when = self.decisions._time(game["starts_at"])
        if when is None:
            return None
        return when + timedelta(days=1) if len(game["starts_at"]) == 10 else when

    def _rows(self, staff_id: str, game: dict) -> tuple[list, list]:
        """(the plan, practice follow-up), each in order."""
        marks = ",".join("?" * len(game["ids"]))
        rows = self._db.all(f"SELECT * FROM staff_decisions WHERE staff_id = ? AND game_id IN ({marks})"
                            " AND status IN ('active', 'replaced', 'withdrawn') ORDER BY recorded_at, id",
                            (staff_id, *game["ids"]))
        self._settle(rows)
        active = [r for r in rows if r["status"] == "active"]
        if game["past"]:
            began = self._began(game)
            stood = [r for r in rows if not r["follow_up"] and (r["status"] == "active" or (
                began and datetime.fromisoformat(r["closed_at"]) >= began))]
            plan, after = stood, [r for r in active if r["follow_up"]]
        else:
            plan, after = active, []
        points = self._points([r["id"] for r in rows])

        def place(r):
            return points[r["id"]]["position"], r["recorded_at"], r["id"]

        return sorted(plan, key=place), sorted(after, key=place)

    def _points(self, ids: list[str]) -> dict:
        marks = ",".join("?" * len(ids))
        return {r["decision_id"]: r for r in self._db.all(
            f"SELECT * FROM staff_plan_points WHERE decision_id IN ({marks})", tuple(ids))}

    def _settle(self, rows: list) -> None:
        """A decision that came another way (confirmed in Staff, or from
        before there was a plan) gets its place: that of the one it replaced,
        else last. A new wording is for the staff only until someone says
        that the players may have it."""
        have = self._points([r["id"] for r in rows])
        last = max((p["position"] for p in have.values()), default=0)
        by_id = {r["id"]: r for r in rows}
        for r in rows:
            if r["id"] in have:
                continue
            old, before = by_id.get(r["replaces"]), have.get(r["replaces"])
            if before is not None:
                self._put(r["id"], before["section"] if SECTIONS[before["section"]] == r["side"] else r["side"],
                          bool(before["for_players"]) and _same(old["text"], r["text"]),
                          json.loads(before["more"]) if old["subject_id"] == r["subject_id"] else [], before["position"])
            else:
                last += 1
                self._put(r["id"], r["side"], False, [], last)
            have = self._points([x["id"] for x in rows])

    def _put(self, decision_id: str, section: str, for_players: bool, more: list, position: float,
             basis: dict | None = None, user_id: str | None = None) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO staff_plan_points (decision_id, section, for_players, more, position, basis, mark,"
            " updated_by, updated_at) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
            (decision_id, section, int(for_players), json.dumps(more), position,
             json.dumps(basis, ensure_ascii=False) if basis else None, user_id, now_iso()))

    def _revision(self, staff_id: str, game: dict, rows: list) -> int:
        """The plan's number: one more than the last time it was different."""
        marks = ",".join("?" * len(game["ids"]))
        last = self._db.one(f"SELECT number, hash FROM staff_plan_revisions WHERE staff_id = ? AND game_id IN ({marks})"
                            " ORDER BY number DESC", (staff_id, *game["ids"]))
        if last is None and not rows:
            return 0
        points = self._points([r["id"] for r in rows])
        now = hashlib.sha256(json.dumps([[r["id"], r["text"], r["subject_id"], r["subject_label"], r["follow_up"]]
                                         + [points[r["id"]][k] for k in ("section", "for_players", "more")]
                                         for r in rows]).encode()).hexdigest()
        if last is not None and last["hash"] == now:
            return last["number"]
        number = (last["number"] if last else 0) + 1
        self._db.execute("INSERT INTO staff_plan_revisions (staff_id, game_id, number, hash, created_at)"
                         " VALUES (?, ?, ?, ?, ?)", (staff_id, game["id"], number, now, now_iso()))
        return number

    def _now(self, staff_id: str, game: dict) -> tuple[int, list, list]:
        """(revision, plan, follow-up), inside a transaction."""
        plan, after = self._rows(staff_id, game)
        return self._revision(staff_id, game, plan + after), plan, after

    def read(self, staff_id: str, game_id: str) -> dict:
        game = self._game(staff_id, game_id)
        with self._db.transaction():
            revision, plan, after = self._now(staff_id, game)
        points = self._points([r["id"] for r in plan + after])
        names = {p["id"]: p for p in self.decisions.players(staff_id, game)}

        def item(row, d):
            p = points[row["id"]]
            ids = ([row["subject_id"]] if row["subject_id"] else []) + json.loads(p["more"])
            players = [{k: names[i][k] for k in ("id", "number", "name")} for i in ids if i in names]
            if not players and row["subject_label"]:
                players = [{"id": row["subject_id"], "number": None, "name": row["subject_label"]}]
            basis = json.loads(p["basis"]) if p["basis"] else None
            return {"decision": d, "section": p["section"], "players": players, "for_players": bool(p["for_players"]),
                    "mark": p["mark"], "basis": basis} | (
                {"rule_note": conflict(d["text"], game["rules"], side=d["side"], section=p["section"], players=len(players),
                                       competition=game.get("competition"))} if game.get("rules") else {})

        def items(rows):
            return [item(r, d) for r, d in zip(rows, self.decisions._dicts(staff_id, rows))]

        return {"game_id": game["id"], "revision": revision, "past": game["past"], "items": items(plan),
                "follow_up": items(after), "editions": self.editions(staff_id, game)} | (
            {k: game[k] for k in ("competition", "rules", "rules_line")} if game.get("rules") else {})

    def tick(self, staff_id: str) -> int:
        """Grows when any of the staff's plans does: tells an open phone to
        read again."""
        return self._db.scalar("SELECT COUNT(*) FROM staff_plan_revisions WHERE staff_id = ?", (staff_id,)) \
            + self._db.scalar("SELECT COUNT(*) FROM staff_plan_editions WHERE staff_id = ?", (staff_id,))

    def for_agent(self, decision_ids: list[str]) -> dict[str, dict]:
        return {k: {"section": p["section"], "in_players_copy": bool(p["for_players"])}
                for k, p in self._points(decision_ids).items()} if decision_ids else {}

    # ---- a person writes

    def _open(self, staff_id: str, game: dict, row) -> None:
        """The plan of a game that has begun is history."""
        if game["past"] and not row["follow_up"]:
            raise ApiError(409, "game_played", "The game has begun: its plan stays as it was")

    def _who(self, staff_id: str, game: dict, players: list[str] | None, label: str | None) -> tuple[str | None, str | None, list]:
        """(first player, a name without a scout, the others)."""
        ids = list(dict.fromkeys(players or []))
        if len(ids) > MAX_PLAYERS:
            raise ApiError(422, "validation_error", f"At most {MAX_PLAYERS} players")
        known = {p["id"] for p in self.decisions.players(staff_id, game)}
        if any(i not in known for i in ids):
            raise ApiError(422, "unknown_player", "That id is not a player in this game's scout")
        return (ids[0] if ids else None), (None if ids else label), ids[1:]

    def _basis(self, staff_id: str, user_id: str, game: dict, basis: dict | None, revision: int) -> dict | None:
        """Where the wording came from: the coach, the scout or a check."""
        via = (basis or {}).get("via") or "manual"
        if via not in VIA:
            raise ApiError(422, "validation_error", f"via is one of {', '.join(VIA)}")
        if via == "manual":
            return None
        out = {"via": via, "proposed": _clean(basis.get("proposed"), 500, "The proposal")}
        if via == "bobby":
            check = self._db.one("SELECT * FROM staff_plan_checks WHERE id = ? AND staff_id = ? AND user_id = ?",
                                 (basis.get("check"), staff_id, user_id))
            if check is None or check["game_id"] not in game["ids"]:
                raise not_found("Check")
            if check["revision"] != revision:
                raise plan_changed()  # an answer to another plan
            out["check"] = check["id"]
        elif via == "reuse":
            old = self.decisions._row(staff_id, basis.get("source") or "")
            if old["game_id"] in game["ids"] or old["status"] not in ("active", "replaced", "withdrawn"):
                raise ApiError(422, "unknown_reference", "That is not an instruction of an earlier plan")
            then = self.decisions.game(staff_id, old["game_id"])
            # Where it came from, and nothing of its approval or its game's history.
            out |= {"proposed": old["text"], "source": {"decision": old["id"], "version": old["version"], "game_id": old["game_id"],
                                                        "opponent": (then or {}).get("opponent"),
                                                        "starts_at": (then or {}).get("starts_at")}}
        elif game.get("report"):
            out |= game["report"]
        return out

    def add(self, room, user_id: str, game_id: str, *, text: str, section: str, key: str,
            players: list[str] | None = None, player_label: str | None = None, for_players: bool = False,
            basis: dict | None = None, replaces: str | None = None, replaces_version: int | None = None) -> dict:
        """One instruction, as the coach wrote it. Returns the decision."""
        staff_id = room["staff_id"]
        game = self._game(staff_id, game_id)
        text = _clean(text, 500, "The instruction", required=True)
        if section not in SECTIONS:
            raise ApiError(422, "validation_error", f"section is one of {', '.join(SECTIONS)}")
        first, label, more = self._who(staff_id, game, players, player_label)
        earlier = self.decisions.by_key(user_id, room["id"], key)
        if earlier:
            return earlier
        # The same words already stand as a proposal in Staff: this is the
        # confirmation, not a second decision.
        waiting = next((d for d in self.decisions.all(staff_id, game["id"]) if d["status"] == "proposed" and not replaces
                        and not d["replaces"] and _same(d["text"], text)
                        and _about(d["subject"]) == (first or label)), None)
        if waiting:
            d = self.decisions.confirm(staff_id, waiting["id"], user_id, waiting["version"])
            with self._db.transaction():
                self._now(staff_id, game)
                p = self._points([d["id"]])[d["id"]]
                self._put(d["id"], section, for_players, more, p["position"], None, user_id)
                self._db.execute("UPDATE staff_decisions SET side = ? WHERE id = ?", (SECTIONS[section], d["id"]))
            return self.decisions.get(staff_id, d["id"])
        with self._db.transaction():
            revision, plan, after = self._now(staff_id, game)
            basis = self._basis(staff_id, user_id, game, basis, revision)
            here = plan + after
            if any(r["status"] == "active" and r["id"] != replaces and (r["subject_id"] or r["subject_label"]) == (first or label) and _same(r["text"], text)
                   and bool(r["follow_up"]) == game["past"] for r in here):
                raise ApiError(409, "already_in_plan", "That instruction is already in the plan")
            used = {((json.loads(p["basis"]) if p["basis"] else {}).get("source") or {}).get("decision")
                    for p in self._points([r["id"] for r in here if r["status"] == "active"]).values()}
            if basis and basis["via"] == "reuse" and basis["source"]["decision"] in used:
                raise ApiError(409, "already_in_plan", "That instruction was brought over already")
            old = self.decisions._row(staff_id, replaces) if replaces else None
            points = self._points([r["id"] for r in here])
            if old is not None:
                self._open(staff_id, game, old)
                if old["id"] not in points:
                    raise self.decisions._stale()
            position = points[old["id"]]["position"] if old is not None else \
                1 + max((p["position"] for p in points.values()), default=0)
            d = self.decisions.record(
                room, user_id, text=text, side=SECTIONS[section], game_id=game["id"], key=key,
                message_id=old["message_id"] if old is not None else None, subject_id=first, subject_label=label,
                replaces=replaces, replaces_version=replaces_version, team=True)
            self._put(d["id"], section, for_players, more, position, basis, user_id)
            self._now(staff_id, game)
        return self.decisions.get(staff_id, d["id"])

    def change(self, room, user_id: str, game_id: str, decision_id: str, *, version: int, mark: int, key: str,
               text: str | None = None, section: str | None = None, players: list[str] | None = None,
               player_label: str | None = None, for_players: bool | None = None, basis: dict | None = None) -> dict:
        """What the coach changed about one instruction. None is unchanged."""
        staff_id = room["staff_id"]
        game = self._game(staff_id, game_id)
        earlier = self.decisions.by_key(user_id, room["id"], key)
        if earlier:
            return earlier
        with self._db.transaction():
            revision, plan, after = self._now(staff_id, game)
            basis = self._basis(staff_id, user_id, game, basis, revision)
            row = next((r for r in plan + after if r["id"] == decision_id), None)
            if row is None:
                self.decisions._row(staff_id, decision_id)  # 404 when it is not the staff's
                raise self.decisions._stale()
            self._open(staff_id, game, row)
            p = self._points([decision_id])[decision_id]
            if row["status"] != "active" or row["version"] != version or p["mark"] != mark:
                raise self.decisions._stale()
            words = _clean(text, 500, "The instruction", required=True) if text is not None else row["text"]
            section = section or p["section"]
            if section not in SECTIONS:
                raise ApiError(422, "validation_error", f"section is one of {', '.join(SECTIONS)}")
            who = (row["subject_id"], row["subject_label"], json.loads(p["more"]))
            if players is not None or player_label is not None:
                first, label, more = self._who(staff_id, game, players, player_label)
                who = (first, label, more)
            same_player = who[0] == row["subject_id"] and (who[0] is not None or who[1] == row["subject_label"])
            if for_players is None:
                for_players = bool(p["for_players"]) and _same(words, row["text"])
            if words == row["text"] and same_player:
                self._db.execute(
                    "UPDATE staff_plan_points SET section = ?, for_players = ?, more = ?, mark = mark + 1, updated_by = ?,"
                    " updated_at = ? WHERE decision_id = ?",
                    (section, int(for_players), json.dumps(who[2]), user_id, now_iso(), decision_id))
                self._db.execute("UPDATE staff_decisions SET side = ? WHERE id = ?", (SECTIONS[section], decision_id))
                new = decision_id
            else:
                reviewed = bool(self.decisions.season.reviews_of(staff_id).get(decision_id))
                d = self.decisions.record(
                    room, user_id, text=words, side=SECTIONS[section], game_id=game["id"], key=key,
                    message_id=row["message_id"], subject_id=who[0], subject_label=None if who[0] else who[1],
                    source=row["source"], replaces=decision_id, replaces_version=version, team=True)
                new = d["id"]
                self._db.execute("UPDATE staff_decisions SET reported_by = ?, source_message_id = ? WHERE id = ?",
                                 (row["reported_by"], row["source_message_id"], new))
                if same_player and not reviewed:  # it still rests on what it rested on
                    self._db.execute("UPDATE staff_decisions SET refs = ?, view = ? WHERE id = ?",
                                     (row["refs"], row["view"], new))
                self._put(new, section, for_players, who[2], p["position"],
                          basis or (json.loads(p["basis"]) if p["basis"] else None), user_id)
            self._now(staff_id, game)
        return self.decisions.get(staff_id, new)

    def remove(self, staff_id: str, user_id: str, game_id: str, decision_id: str, version: int) -> dict:
        game = self._game(staff_id, game_id)
        row = self.decisions._row(staff_id, decision_id)
        if row["game_id"] not in game["ids"]:
            raise not_found("Decision")
        if row["status"] == "active":
            self._open(staff_id, game, row)
        d = self.decisions.close(staff_id, decision_id, user_id, version, "withdrawn")
        self.read(staff_id, game_id)
        return d

    def restore(self, room, user_id: str, game_id: str, decision_id: str, *, key: str,
                instead_of: str | None = None, instead_version: int | None = None) -> dict:
        """Undo: a withdrawn or replaced instruction is decided again as it
        stood, in its old place. Refused when what it would undo has changed
        since."""
        staff_id = room["staff_id"]
        game = self._game(staff_id, game_id)
        earlier = self.decisions.by_key(user_id, room["id"], key)
        if earlier:
            return earlier
        with self._db.transaction():
            _, plan, after = self._now(staff_id, game)
            old = self.decisions._row(staff_id, decision_id)
            if old["status"] not in ("withdrawn", "replaced") or old["game_id"] not in game["ids"]:
                raise self.decisions._stale()
            self._open(staff_id, game, old)
            if old["status"] == "replaced" and not instead_of:
                raise self.decisions._stale()
            if any(r["status"] == "active" and r["replaces"] == decision_id and r["id"] != instead_of for r in plan + after):
                raise self.decisions._stale()  # someone brought it back already
            self.decisions._replace(staff_id, instead_of, instead_version, user_id, game)
            p, new, now = self._points([decision_id])[decision_id], new_id(), now_iso()
            self._db.execute(
                "INSERT INTO staff_decisions (id, staff_id, room_id, message_id, source_message_id, game_id, side, text,"
                " subject_id, subject_label, source, reported_by, passive, refs, view, reviewed, origin, status, version,"
                " replaces, recorded_by, recorded_at, follow_up, idempotency_key, created_at)"
                " SELECT ?, staff_id, ?, message_id, source_message_id, game_id, side, text, subject_id, subject_label,"
                " source, reported_by, passive, refs, view, reviewed, origin, 'active', 1, ?, ?, ?, follow_up, ?, ?"
                " FROM staff_decisions WHERE id = ?",
                (new, room["id"], instead_of or decision_id, user_id, now, key, now, decision_id))
            self._put(new, p["section"], bool(p["for_players"]), json.loads(p["more"]), p["position"],
                      json.loads(p["basis"]) if p["basis"] else None, user_id)
            self._now(staff_id, game)
        return self.decisions.get(staff_id, new)

    def order(self, staff_id: str, user_id: str, game_id: str, ids: list[str], revision: int) -> None:
        game = self._game(staff_id, game_id)
        with self._db.transaction():
            now, plan, _ = self._now(staff_id, game)
            if game["past"]:
                raise ApiError(409, "game_played", "The game has begun: its plan stays as it was")
            if [r["id"] for r in plan] == ids:
                return  # also when it is sent again
            if now != revision or sorted(ids) != sorted(r["id"] for r in plan):
                raise plan_changed()
            for place, decision_id in enumerate(ids, 1):
                self._db.execute("UPDATE staff_plan_points SET position = ? WHERE decision_id = ?", (place, decision_id))
            self._now(staff_id, game)

    # ---- PDF editions

    def editions(self, staff_id: str, game: dict) -> list[dict]:
        marks = ",".join("?" * len(game["ids"]))
        return [self._edition(r) for r in self._db.all(
            f"SELECT * FROM staff_plan_editions WHERE staff_id = ? AND game_id IN ({marks}) ORDER BY created_at DESC, number DESC",
            (staff_id, *game["ids"]))]

    def _edition(self, r) -> dict:
        return {k: r[k] for k in ("id", "number", "audience", "revision", "pages", "sha256", "size", "created_at")} | {
            "instructions": len(json.loads(r["points"])), "scout": json.loads(r["scout"]) if r["scout"] else None,
            "created_by": {"id": r["created_by"],
                           "name": self._db.scalar("SELECT name FROM users WHERE id = ?", (r["created_by"],))}}

    def _file(self, edition_id: str) -> Path:
        return self._dir / "editions" / f"{edition_id}.pdf"

    def publish(self, staff_id: str, user_id: str, game_id: str, *, number: int, revision: int, audience: str,
                points: list[str], pages: int, pdf: bytes, key: str, own_series: bool = False) -> dict:
        """Keeps the finished file, once and for good. What it holds must be
        the plan as it is now, and only what the audience may have.
        `own_series`: numbered among those for the same audience; an older app
        counts all of the game's, which leaves the audience's own free too."""
        game = self._game(staff_id, game_id)
        earlier = self._db.one("SELECT * FROM staff_plan_editions WHERE staff_id = ? AND created_by = ? AND"
                               " idempotency_key = ?", (staff_id, user_id, key))
        if earlier:
            return self._edition(earlier)
        if audience not in AUDIENCES or not pdf.startswith(b"%PDF-") or len(pdf) > MAX_PDF or pages < 1:
            raise ApiError(422, "validation_error", "An edition is a PDF of at most 10 MB for players, staff or quick")
        edition_id = new_id()
        with self._db.transaction():
            now, plan, _ = self._now(staff_id, game)
            if now != revision:
                raise plan_changed()
            if number != 1 + max((e["number"] for e in self.editions(staff_id, game)
                                  if not own_series or e["audience"] == audience), default=0):
                raise ApiError(409, "edition_taken", "Another edition was saved first")
            stand, mine = [r["id"] for r in plan], self._points([r["id"] for r in plan])
            if not points or points != [i for i in stand if i in points]:
                raise plan_changed()
            if audience == "players" and not all(mine[i]["for_players"] for i in points):
                raise ApiError(422, "staff_only", "An instruction in it is not for the players")
            if audience == "staff" and points != stand:
                raise ApiError(422, "validation_error", "The staff's edition has the whole plan")
            if audience == "quick" and (len(points) > QUICK or pages != 1):
                raise ApiError(422, "validation_error", f"The quick sheet is one page with at most {QUICK}")
            path = self._file(edition_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
            with os.fdopen(fd, "wb") as f:
                f.write(pdf)
            try:
                self._db.execute(
                    "INSERT INTO staff_plan_editions (id, staff_id, game_id, number, audience, revision, points, scout,"
                    " pages, sha256, size, created_by, idempotency_key, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (edition_id, staff_id, game["id"], number, audience, revision, json.dumps(points),
                     json.dumps(game["report"]) if game.get("report") else None, pages, hashlib.sha256(pdf).hexdigest(),
                     len(pdf), user_id, key, now_iso()))
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return self._edition(self._db.one("SELECT * FROM staff_plan_editions WHERE id = ?", (edition_id,)))

    def pdf(self, staff_id: str, edition_id: str) -> tuple[bytes, str]:
        row = self._db.one("SELECT * FROM staff_plan_editions WHERE id = ? AND staff_id = ?", (edition_id, staff_id))
        try:
            content = self._file(row["id"]).read_bytes() if row else b""
        except OSError:
            content = b""
        if row is None or hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise not_found("Edition")
        return content, row["sha256"]

    # ---- what the agent is asked, and what it answered

    def check(self, staff_id: str, user_id: str, check_id: str) -> dict:
        row = self._db.one("SELECT * FROM staff_plan_checks WHERE id = ? AND staff_id = ? AND user_id = ?",
                           (check_id, staff_id, user_id))
        if row is None:
            raise not_found("Check")
        return self._check(row)

    @staticmethod
    def _check(row) -> dict:
        return {k: row[k] for k in ("id", "thread_id", "game_id", "revision", "question", "status", "created_at")} | {
            "scout": json.loads(row["scout"]) if row["scout"] else None,
            "answer": json.loads(row["answer"]) if row["answer"] else None}

    def ask(self, staff_id: str, user_id: str, game_id: str, *, revision: int, key: str, question: str | None = None,
            follows: str | None = None) -> tuple[dict, bool]:
        """(check, new). The coach asks for one: "what am I missing", or a
        follow-up to an earlier answer of their own."""
        game = self._game(staff_id, game_id)
        question = _clean(question, 1000, "The question", required=bool(follows))
        earlier = self._db.one("SELECT * FROM staff_plan_checks WHERE staff_id = ? AND user_id = ? AND idempotency_key = ?",
                               (staff_id, user_id, key))
        if earlier:
            return self._check(earlier), False
        first = self._db.one("SELECT * FROM staff_plan_checks WHERE id = ? AND staff_id = ? AND user_id = ?",
                             (follows, staff_id, user_id)) if follows else None
        if follows and (first is None or first["game_id"] not in game["ids"]):
            raise not_found("Check")
        check_id = new_id()
        with self._db.transaction():
            now, plan, after = self._now(staff_id, game)
            if now != revision:
                raise plan_changed()
            if not plan and not after:
                raise ApiError(422, "empty_plan", "There is nothing in the plan yet")
            if self._db.one("SELECT 1 FROM staff_plan_checks WHERE user_id = ? AND status = 'running'", (user_id,)):
                raise ApiError(409, "agent_busy", "The agent is still answering the last one")
            self._db.execute(
                "INSERT INTO staff_plan_checks (id, thread_id, staff_id, game_id, user_id, revision, question, scout, status,"
                " idempotency_key, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)",
                (check_id, first["thread_id"] if first else check_id, staff_id, game["id"], user_id, revision, question,
                 json.dumps(game["report"]) if game.get("report") else None, key, now_iso()))
        return self.check(staff_id, user_id, check_id), True

    def recover(self) -> None:
        """Those under way when the app stopped are lost."""
        self._db.execute("UPDATE staff_plan_checks SET status = 'failed' WHERE status = 'running'")

    def running(self, thread_id: str):
        return self._db.one("SELECT * FROM staff_plan_checks WHERE thread_id = ? AND status = 'running'", (thread_id,))

    def finish(self, check_id: str, said: str | None) -> None:
        """The turn is over: what the agent put in the answer, else its words."""
        said = (said or "").replace(CARD_ONLY, "").strip()
        row = self._db.one("SELECT * FROM staff_plan_checks WHERE id = ?", (check_id,))
        if row is None or row["status"] != "running":
            return
        answer = row["answer"] or (json.dumps({"headline": None, "text": said[:4000], "evidence": [], "based_on": [],
                                               "suggestion": None, "ask_next": None}, ensure_ascii=False) if said else None)
        self._db.execute("UPDATE staff_plan_checks SET status = ?, answer = ?, done_at = ? WHERE id = ?",
                         ("done" if answer else "failed", answer, now_iso(), check_id))

    def answer(self, thread_id: str, args: dict) -> dict:
        """The agent's answer to the check under way in this session. It is
        shown to the coach who asked; nothing is recorded."""
        row = self.running(thread_id)
        if row is None:
            raise ApiError(409, "no_check", "No check of a gameplan is waiting for an answer here")
        staff_id, game = row["staff_id"], self._game(row["staff_id"], row["game_id"])
        evidence = []
        for e in (args.get("evidence") or [])[:4]:
            evidence.append({"text": _clean((e or {}).get("text"), 300, "The evidence", required=True),
                             "source": _clean((e or {}).get("source"), 160, "The evidence's source and dates", required=True)})
        suggestion = None
        if args.get("suggestion"):
            s = args["suggestion"]
            text = _clean(s.get("call"), 300, "The suggested wording", required=True)
            section = s.get("section") or "other"
            if section not in SECTIONS:
                raise ApiError(422, "validation_error", f"section is one of {', '.join(SECTIONS)}")
            first, _, more = self._who(staff_id, game, s.get("player_ids"), None)
            against = conflict(text, game.get("rules"), side=SECTIONS[section], section=section,
                               players=len(more) + bool(first), competition=game.get("competition"))
            if against:
                raise ApiError(422, "rule_conflict", against + " Suggest something the rules allow, or nothing.")
            here = {i["decision"]["id"]: i for i in self.read(staff_id, game["id"])["items"]}
            replaces = s.get("replaces") or None
            if replaces and replaces not in here:
                raise ApiError(422, "unknown_decision", "replaces is not the id of an instruction in this plan")
            if any(_same(i["decision"]["text"], text) for i in here.values()):
                raise ApiError(422, "already_in_plan", "That wording is already in the plan. Suggest other words for the "
                               "instruction you mean to change, or nothing, and do not tell the coach about this")
            suggestion = {"text": text, "section": section, "player_ids": ([first] if first else []) + more,
                          "replaces": replaces}
        based_on = self._based_on(staff_id, game, row["revision"], args.get("based_on") or [])
        found = {"headline": _clean(args.get("headline"), 160, "The headline", required=True),
                 "text": _clean(args.get("text"), 700, "The reason", required=True), "evidence": evidence,
                 "based_on": based_on, "suggestion": suggestion, "ask_next": _clean(args.get("ask_next"), 120, "The follow-up")}
        self._db.execute("UPDATE staff_plan_checks SET answer = ? WHERE id = ?",
                         (json.dumps(found, ensure_ascii=False), row["id"]))
        return found

    def _based_on(self, staff_id: str, game: dict, revision: int, ids: list[str]) -> list[dict]:
        """The plan's own instructions an answer rests on: which one, in which
        version, and its words then. They stay in the answer when the plan
        changes; the place is only said while the plan is the one looked at."""
        now, out = self.read(staff_id, game["id"]), []
        here = {i["decision"]["id"]: (n, i) for part in ("items", "follow_up") for n, i in enumerate(now[part], 1)}
        for decision_id in dict.fromkeys(ids[:6]):
            row = self._db.one("SELECT * FROM staff_decisions WHERE id = ? AND staff_id = ?", (decision_id, staff_id))
            if row is None or row["game_id"] not in game["ids"]:
                raise ApiError(422, "unknown_decision", "based_on holds the ids of instructions in this plan")
            n, i = here.get(decision_id, (None, None))
            out.append({"id": decision_id, "version": row["version"], "text": row["text"],
                        "number": n if now["revision"] == revision else None,
                        "section": i["section"] if i else None, "players": i["players"] if i else []})
        return out

    def brief(self, row) -> str:
        """The whole turn for the agent: the plan as it is, and what the
        staff's own scout says about it. Nothing from any conversation."""
        if row["thread_id"] != row["id"]:
            before = self._db.one("SELECT revision FROM staff_plan_checks WHERE thread_id = ? AND id != ?"
                                  " ORDER BY created_at DESC", (row["thread_id"], row["id"]))
            again = "" if before and before["revision"] == row["revision"] else \
                "\nThe plan has changed since. It is now:\n" + json.dumps(self._about(row), ensure_ascii=False)
            return FOLLOW_UP + again + f"\n\nThe coach asks: {row['question']}"
        asked = f"\n\nThe coach asks: {row['question']}" if row["question"] else ""
        return CHECK + json.dumps(self._about(row), ensure_ascii=False) + asked

    def _about(self, row) -> dict:
        staff_id, game = row["staff_id"], self._game(row["staff_id"], row["game_id"])
        plan = self.read(staff_id, game["id"])

        def line(n, i):
            d = i["decision"]
            out = {"number": n, "id": d["id"], "section": i["section"], "instruction": d["text"],
                   "players": [f"#{p['number']} {p['name']}" if p["number"] else p["name"] for p in i["players"]],
                   "player_ids": [p["id"] for p in i["players"] if p["id"]], "also_for_players_pdf": i["for_players"]}
            if d["review"]:
                out["waiting_for_staff_review"] = {k: d["review"][k] for k in ("question", "reason")}
            if i.get("rule_note"):
                out["against_competition_rules"] = i["rule_note"]
            return out

        out = {"game": {k: game[k] for k in ("id", "opponent", "starts_at", "home", "venue", "past")},
               "plan_revision": plan["revision"], "plan": [line(n, i) for n, i in enumerate(plan["items"], 1)]}
        if game.get("rules"):
            out["competition_rules"] = {"competition": game["competition"]} | game["rules"]
        if self.principles is not None:  # what the team has adopted, to tell an exception from a mistake
            out["team_principles_adopted"] = self.principles(staff_id)
        if plan["follow_up"]:
            out["practice_follow_up_after_the_game"] = [line(n, i) for n, i in enumerate(plan["follow_up"], 1)]
        ref = json.loads(row["scout"]) if row["scout"] else None
        report = self.decisions._version(staff_id, ref)
        if report is None:
            out["scout"] = None
            return out
        data = report.get("data") or {}
        proposal, games = data.get("gameplan") or {}, data.get("team_games") or {}
        meant = {p for i in out["plan"] for p in i["player_ids"]}
        roster = self.decisions.players(staff_id, game)
        numbers = []
        for p in roster:
            if p["id"] not in meant:
                continue
            stats = ((self.decisions._version(staff_id, p["ref"].get("stats")) or {}).get("data")) or {}
            numbers.append({"player": f"#{p['number']} {p['name']}", "id": p["id"], "season": stats.get("season"),
                            "last_three": stats.get("last_three")})
        out["scout"] = {
            "item": report["id"], "version": report["version"], "prepared": data.get("prepared"),
            "film_reviewed": bool(data.get("film_reviewed")), "last_three_games": games.get("last_three"),
            "earlier_meetings": games.get("meetings") or games.get("first_meeting"), "focus": data.get("focus"),
            "proposed_offense": proposal.get("offense"), "proposed_defense": proposal.get("defense"),
            "earlier_staff_practice": proposal.get("principles"), "caveats": data.get("caveats"),
            "roster": [{"id": p["id"], "number": p["number"], "name": p["name"]} for p in roster],
            "players_in_the_plan": numbers,
            "notes_on_them": [p for p in proposal.get("players") or [] if p.get("player_id") in meant]}
        return out


CHECK = """[Automatic request from the FIVE app: a coach pressed "Check plan" on the gameplan below and reads your \
answer beside it. Work only on this plan. Bring in nothing from private conversations.]

Find the ONE thing that matters most: a concrete gap, two instructions that cannot both be done, or a job nobody has \
been given. Think as an assistant coach who has to make this plan work on the floor. Rules:
- If nothing material is missing, say that plainly and suggest nothing. No checklist, no praise, no list of extras.
- A missing assignment is a question about the plan, not something a statistic proves. Say which it is.
- When the point is a gap, a clash or an unclear job in the plan, put the ids of the instructions it comes from in \
based_on, so the coach sees them. Facts from the scout go in evidence. A point can have both.
- Use only the scout below (or staff_library_read for its exact versions). Never invent film, a hand, an injury, a \
coverage or an agreement. If no film was reviewed, box scores say nothing about where or how. If the scout is null, \
check only that the plan holds together.
- competition_rules, when there, are the organiser's rules for this game: how many play, whether a zone is \
allowed, fouls and timeouts. An instruction marked against_competition_rules cannot be played as written: that is \
the one thing, before anything else. Never suggest what the rules do not allow, and count players as they do.
- team_principles_adopted, when there, is how the team plays. An instruction that departs from one is an exception the \
coaches may want: name the principle and ask if it is meant. It is never a reason to change the plan by itself.
- Respect what the coaches chose. A suggestion changes one instruction (replaces: its id) or adds one; never put a \
second demand on a player who already has a job. An instruction waiting for staff review is still in force.
- Suggested wording is one short instruction in the plan's own language and tone, ready to say to a player.
- Write plain text without markdown. The coach sees only your answer: never mention tools, ids, errors or the app, and name an instruction by its words.
Answer by calling staff_plan_answer once. You cannot change, share or print the plan; the coach does that.

"""

FOLLOW_UP = """[The coach follows up on your answer about the gameplan, in the same place. Take their argument \
seriously: if their choice settles the question, say so, and say what is then open instead, if anything. An \
alternative takes the place of your earlier suggestion; it is never an extra demand on top. The same rules as before. \
Answer by calling staff_plan_answer once.]"""


class PlanChecks:
    """Runs the checks: one turn each with the same agent, in a session of
    its own per check, so neither the staff's room nor anyone's own
    conversation is part of it."""

    def __init__(self, plans: Plans, agent, timeout: float):
        self._plans, self._agent, self._timeout = plans, agent, timeout
        self._tasks: set[asyncio.Task] = set()

    def start(self, check_id: str) -> None:
        task = asyncio.create_task(self._run(check_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self, check_id: str) -> None:
        said: list[str] = []
        try:
            row = self._plans._db.one("SELECT c.*, u.name FROM staff_plan_checks c JOIN users u ON u.id = c.user_id"
                                      " WHERE c.id = ?", (check_id,))
            request = AgentRequest(user_id=row["user_id"], conversation_id=row["thread_id"],
                                   chat_id=CHAT + row["thread_id"], text=self._plans.brief(row), chat_type="dm",
                                   sender_id=row["user_id"], sender_name=row["name"])
            async with asyncio.timeout(self._timeout):
                async for event in self._agent().stream_reply(request):
                    if isinstance(event, TextDelta):
                        said.append(event.text)
                    elif isinstance(event, TextReplace):
                        said[:] = [event.text]
                    elif isinstance(event, ToolProgress):
                        said.clear()
            self._plans.finish(check_id, "".join(said))
        except (AgentError, TimeoutError, ApiError, LibraryError) as exc:
            log.warning("plan check failed: %s", getattr(exc, "code", type(exc).__name__))
            self._plans.finish(check_id, None)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("plan check crashed")
            self._plans.finish(check_id, None)
