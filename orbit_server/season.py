"""The staff's season (the "season" feature): the official fixtures, what has
changed since a scout was published, and which recorded decisions a change
asks the staff to look at again.

A job on the agent's machine writes here (it reads the league's own pages and
the agent writes the scouting); the app reads. Nothing here knows a league or
a sport: a fixture has an official id within one competition, a change says
what was before and after, and a review joins a change to a decision.

- A fixture keeps its id when it is moved. A game missing from one answer is
  not cancelled; only the source's own status says so.
- A review never touches the decision: a person keeps, replaces or withdraws
  it. Opening one raises the decision's version, so an older screen cannot
  answer for something it has not shown.
- Everything can be written again: the same event is stored once.
"""

from __future__ import annotations

import json

from .db import Database, new_id, now_iso

STATUSES = ("scheduled", "postponed", "cancelled", "live", "final", "unknown")
KINDS = ("new_game", "stat_correction", "fixture", "assessment", "intelligence")
FIXTURE_FIELDS = ("starts_at", "venue", "status")
# What a phone is told. Neutral on purpose: no player, no tactics.
PUSH = {
    "scout_ready": ("FIVE", "Your scout is ready"),
    "fixture": ("FIVE", "A game on your schedule has changed"),
    "review": ("FIVE", "Review an update to your gameplan"),
    "test": ("FIVE", "This is your test notification"),
}
# Asked for by a coach and not finished yet.
UNDER_WAY = ("requested", "preparing")


def _loads(text: str | None):
    return json.loads(text) if text else None


class Season:
    def __init__(self, db: Database):
        self._db = db

    # ---- reading

    def about(self, staff_id: str) -> dict | None:
        """The season the staff follows and how its last check went; None
        for a staff nobody keeps a season for."""
        row = self._db.one("SELECT * FROM staff_seasons WHERE staff_id = ?", (staff_id,))
        return {k: row[k] for k in ("season", "competition_id", "competition", "source", "source_url", "checked_at",
                                    "problem", "problem_at")} if row else None

    def competitions(self, staff_id: str) -> dict[str, dict]:
        """The competitions that have rules of their own, by id."""
        return {r["competition_id"]: {"name": r["name"], "rules": json.loads(r["rules"]) if r["rules"] else None}
                for r in self._db.all("SELECT * FROM staff_competitions WHERE staff_id = ?", (staff_id,))}

    def fixtures(self, staff_id: str) -> list:
        return self._db.all("SELECT * FROM staff_fixtures WHERE staff_id = ?", (staff_id,))

    def scouts(self, staff_id: str) -> dict[str, dict]:
        """What the job last said about each game's scout."""
        return {r["game_id"]: {k: r[k] for k in ("state", "problem", "checked_at", "verified_at", "planned_on", "requested_at")}
                | {"requested_by": {"id": r["requested_by"], "name": r["name"]} if r["requested_by"] else None}
                for r in self._db.all("SELECT s.*, u.name FROM staff_scouts s LEFT JOIN users u ON u.id = s.requested_by"
                                      " WHERE s.staff_id = ?", (staff_id,))}

    def changes(self, staff_id: str, game_id: str | None = None, every: bool = False) -> list[dict]:
        """Newest first, each with the reviews it asked for. Those of the
        intelligence feature have no scout version, which an older app would
        not know how to show: they come with `every`."""
        rows = self._db.all("SELECT * FROM staff_changes WHERE staff_id = ? AND (? IS NULL OR game_id = ?)"
                            " AND (? OR kind != 'intelligence') ORDER BY created_at DESC, rowid DESC",
                            (staff_id, game_id, game_id, int(every)))
        reviews: dict[str, list[dict]] = {}
        for r in self._db.all("SELECT r.*, u.name FROM staff_reviews r LEFT JOIN users u ON u.id = r.closed_by"
                              " WHERE r.staff_id = ? ORDER BY r.created_at, r.rowid", (staff_id,)):
            reviews.setdefault(r["change_id"], []).append(_review(r))
        return [_change(r) | {"reviews": reviews.get(r["id"], [])} for r in rows]

    def reviews_of(self, staff_id: str) -> dict[str, list[dict]]:
        """Each decision's reviews with their change's versions, newest first."""
        out: dict[str, list[dict]] = {}
        for r in self._db.all(
                "SELECT r.*, u.name, c.from_version, c.to_version, c.report_item FROM staff_reviews r"
                " JOIN staff_changes c ON c.id = r.change_id LEFT JOIN users u ON u.id = r.closed_by"
                " WHERE r.staff_id = ? ORDER BY r.created_at DESC, r.rowid DESC", (staff_id,)):
            out.setdefault(r["decision_id"], []).append(
                _review(r) | {"from_version": r["from_version"], "to_version": r["to_version"], "report": r["report_item"]})
        return out

    # ---- the job writes

    def sync(self, staff_id: str, *, season: str, competition_id: str, competition: str, source: str,
             source_url: str | None, fixtures: list[dict], job: str | None = None,
             rules: dict | None = None) -> list[dict]:
        """The official fixtures as the source has them now: {id, opponent,
        opponent_id, home, venue, starts_at, status, score}. Returns the
        changes to games that were already known; the first time there are
        none, it is just the schedule. `job` is the name of the agent's own
        task that calls this, so a coach can have it run at once. `rules` are
        this competition's own (rules.py); without them it has none."""
        found, now = [], now_iso()
        with self._db.transaction():
            if rules is not None:
                self._db.execute(
                    "INSERT INTO staff_competitions (staff_id, competition_id, name, rules, updated_at) VALUES (?, ?, ?, ?, ?)"
                    " ON CONFLICT (staff_id, competition_id) DO UPDATE SET name = excluded.name, rules = excluded.rules,"
                    " updated_at = excluded.updated_at", (staff_id, competition_id, competition, json.dumps(rules), now))
            for f in fixtures:
                if f["status"] not in STATUSES:
                    raise ValueError(f"unknown status {f['status']}")
                old = self._db.one("SELECT * FROM staff_fixtures WHERE staff_id = ? AND competition_id = ? AND id = ?",
                                   (staff_id, competition_id, f["id"]))
                score = f.get("score") or {}
                new = {"starts_at": f.get("starts_at"), "venue": f.get("venue"), "status": f["status"]}
                if old is not None:
                    before = {k: old[k] for k in FIXTURE_FIELDS}
                    if before["status"] == "final" and new["status"] != "final":
                        new["status"] = "final"  # a played game is not unplayed by one odd answer
                    if new["status"] == "unknown":
                        new["status"] = before["status"]
                    if self._moved(before, new):
                        key = f"fixture:{competition_id}:{f['id']}:{new['starts_at']}|{new['venue']}|{new['status']}|{old['changed_at']}"
                        change = self._add_change(staff_id, f["id"], "fixture", key, {
                            "from": before, "to": new, "source": source, "source_url": source_url})
                        if change:
                            found.append(change)
                changed = old is not None and {k: old[k] for k in FIXTURE_FIELDS} != new
                self._db.execute(
                    "INSERT INTO staff_fixtures (staff_id, competition_id, id, opponent, opponent_id, home, venue,"
                    " starts_at, status, score_for, score_against, source_url, seen_at, changed_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT (staff_id, competition_id, id) DO UPDATE SET opponent = excluded.opponent,"
                    " opponent_id = excluded.opponent_id, home = excluded.home, venue = excluded.venue,"
                    " starts_at = excluded.starts_at, status = excluded.status, score_for = excluded.score_for,"
                    " score_against = excluded.score_against, source_url = excluded.source_url, seen_at = excluded.seen_at,"
                    " changed_at = COALESCE(excluded.changed_at, staff_fixtures.changed_at)",
                    (staff_id, competition_id, f["id"], f["opponent"], f.get("opponent_id"), int(bool(f["home"])),
                     new["venue"], new["starts_at"], new["status"], score.get("for"), score.get("against"),
                     f.get("source_url"), now, now if changed else None))
            self._db.execute(
                "INSERT INTO staff_seasons (staff_id, season, competition_id, competition, source, source_url, checked_at, job)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (staff_id) DO UPDATE SET season = excluded.season,"
                " competition_id = excluded.competition_id, competition = excluded.competition, source = excluded.source,"
                " source_url = excluded.source_url, checked_at = excluded.checked_at, problem = NULL, problem_at = NULL,"
                " job = COALESCE(excluded.job, staff_seasons.job)",
                (staff_id, season, competition_id, competition, source, source_url, now, job))
            self._adopt(staff_id)
        return found

    @staticmethod
    def _moved(before: dict, now: dict) -> bool:
        """Another time or hall for a game still to be played, or it was
        called off or put back on. Being played is no change of the schedule,
        and neither is a hall that was not known before."""
        if now["status"] in ("live", "final"):
            return False
        return before["status"] != now["status"] or before["starts_at"] != now["starts_at"] \
            or (before["venue"] is not None and now["venue"] is not None and before["venue"] != now["venue"])

    @staticmethod
    def essential(change: dict) -> bool:
        """Worth a phone's attention: called off, put back on, or another
        day or time. A time that was only missing is not."""
        old, new = change["data"]["from"], change["data"]["to"]
        a, b = old["starts_at"] or "", new["starts_at"] or ""
        filled = len(a) == 10 and b.startswith(a)
        return old["status"] != new["status"] or (a != b and not filled)

    def _adopt(self, staff_id: str) -> None:
        """A game a coach wrote down is the official one when exactly one
        official game has that opponent on that day. The link is kept, so it
        holds when the game is moved. In doubt they stay two."""
        official = self.fixtures(staff_id)
        for g in self._db.all("SELECT * FROM staff_games WHERE staff_id = ? AND official_id IS NULL", (staff_id,)):
            same = [f for f in official if f["starts_at"] and f["starts_at"][:10] == g["starts_at"][:10]
                    and f["opponent"].casefold() == g["opponent"].casefold()
                    and (g["home"] is None or g["home"] == f["home"])]
            if len(same) == 1:
                self._db.execute("UPDATE staff_games SET official_id = ? WHERE id = ?", (same[0]["id"], g["id"]))

    def failed(self, staff_id: str, problem: str) -> None:
        """The source could not be read: what is known stays."""
        self._db.execute("UPDATE staff_seasons SET problem = ?, problem_at = ? WHERE staff_id = ?",
                         (problem[:300], now_iso(), staff_id))

    def scout_state(self, staff_id: str, game_id: str, state: str, problem: str | None = None,
                    verified: bool = False, planned_on: str | None = None) -> None:
        """`planned_on` is the day a waiting scout will be begun. A game
        asked for while the job was looking is not set back to waiting."""
        now = now_iso()
        self._db.execute(
            "INSERT INTO staff_scouts (staff_id, game_id, state, problem, checked_at, verified_at, planned_on)"
            " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (staff_id, game_id) DO UPDATE SET"
            " state = CASE WHEN excluded.state = 'waiting' AND staff_scouts.requested_at IS NOT NULL"
            " THEN 'requested' ELSE excluded.state END,"
            " problem = excluded.problem, checked_at = excluded.checked_at, planned_on = excluded.planned_on,"
            " verified_at = COALESCE(excluded.verified_at, staff_scouts.verified_at)",
            (staff_id, game_id, state, problem[:300] if problem else None, now, now if verified else None, planned_on))

    # ---- a scout before its time

    def request(self, staff_id: str, game_id: str, user_id: str | None) -> bool:
        """Someone asks for the game's scout now. It is one order however
        many ask: True only when there is something to start."""
        with self._db.transaction():
            old = self._db.one("SELECT * FROM staff_scouts WHERE staff_id = ? AND game_id = ?", (staff_id, game_id))
            now = now_iso()
            if old is None:
                self._db.execute("INSERT INTO staff_scouts (staff_id, game_id, state, checked_at, requested_by, requested_at)"
                                 " VALUES (?, ?, 'requested', ?, ?, ?)", (staff_id, game_id, now, user_id, now))
                return True
            busy = old["state"] in UNDER_WAY
            self._db.execute(
                "UPDATE staff_scouts SET state = ?, problem = NULL, requested_by = COALESCE(requested_by, ?),"
                " requested_at = COALESCE(requested_at, ?) WHERE staff_id = ? AND game_id = ?",
                (old["state"] if busy else "requested", user_id, now, staff_id, game_id))
            return not busy

    def requested(self, staff_id: str) -> set[str]:
        """The games whose scout is kept from the day it was asked for."""
        return {r["game_id"] for r in self._db.all(
            "SELECT game_id FROM staff_scouts WHERE staff_id = ? AND requested_at IS NOT NULL", (staff_id,))}

    def under_way(self, staff_id: str) -> list[str]:
        """Asked for, and neither finished nor given up."""
        return [r["game_id"] for r in self._db.all(
            "SELECT game_id FROM staff_scouts WHERE staff_id = ? AND requested_at IS NOT NULL"
            " AND state IN (?, ?)", (staff_id, *UNDER_WAY))]

    def job(self, staff_id: str) -> str | None:
        return self._db.scalar("SELECT job FROM staff_seasons WHERE staff_id = ?", (staff_id,))

    def staffs_waiting(self) -> list[str]:
        return [r["staff_id"] for r in self._db.all(
            "SELECT DISTINCT staff_id FROM staff_scouts WHERE requested_at IS NOT NULL AND state IN (?, ?)", UNDER_WAY)]

    def conflict(self, staff_id: str, game_id: str, conflict: dict | None) -> None:
        """Another source has another time. The official one still counts."""
        self._db.execute("UPDATE staff_fixtures SET conflict = ? WHERE staff_id = ? AND id = ?",
                         (json.dumps(conflict, ensure_ascii=False) if conflict else None, staff_id, game_id))

    def report_changed(self, staff_id: str, game_id: str, kind: str, *, report: str, from_version: int,
                       to_version: int, data: dict, reviews: list[dict]) -> dict | None:
        """A new version of a scout, and the decisions it asks about:
        [{decision_id, question, reason}]. Returns None when it was stored
        before. An open review of the same decision gives way to the new one."""
        with self._db.transaction():
            change = self._add_change(staff_id, game_id, kind, f"report:{report}@{to_version}", data,
                                      report=report, from_version=from_version, to_version=to_version)
            if change is None:
                return None
            self.ask_again(staff_id, change["id"], reviews)
        return next(c for c in self.changes(staff_id, game_id) if c["id"] == change["id"])

    def ask_again(self, staff_id: str, change_id: str, reviews: list[dict]) -> None:
        """Opens the reviews of one change, inside the caller's transaction."""
        for r in reviews:
            d = self._db.one("SELECT * FROM staff_decisions WHERE id = ? AND staff_id = ? AND status = 'active'",
                             (r["decision_id"], staff_id))
            if d is None:
                continue  # withdrawn or replaced since it was read
            self._close(d["id"], "superseded", None)
            self._db.execute(
                "INSERT INTO staff_reviews (id, staff_id, change_id, decision_id, question, reason, data, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                (new_id(), staff_id, change_id, d["id"], r["question"], r["reason"],
                 json.dumps(r["data"], ensure_ascii=False) if r.get("data") else None, now_iso()))
            self._db.execute("UPDATE staff_decisions SET version = version + 1 WHERE id = ?", (d["id"],))

    def _add_change(self, staff_id: str, game_id: str, kind: str, key: str, data: dict, *, report: str | None = None,
                    from_version: int | None = None, to_version: int | None = None) -> dict | None:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        change_id = new_id()
        done = self._db.execute(
            "INSERT OR IGNORE INTO staff_changes (id, staff_id, game_id, kind, event_key, report_item, from_version,"
            " to_version, data, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (change_id, staff_id, game_id, kind, key, report, from_version, to_version,
             json.dumps(data, ensure_ascii=False), now_iso()))
        return _change(self._db.one("SELECT * FROM staff_changes WHERE id = ?", (change_id,))) if done.rowcount else None

    def _close(self, decision_id: str, status: str, user_id: str | None) -> None:
        self._db.execute("UPDATE staff_reviews SET status = ?, closed_by = ?, closed_at = ? WHERE decision_id = ?"
                         " AND status = 'open'", (status, user_id, now_iso(), decision_id))

    # ---- a person acts (called by decisions.py inside its transaction)

    def kept(self, decision_id: str, user_id: str | None) -> None:
        self._close(decision_id, "kept", user_id)

    def settled(self, decision_id: str, user_id: str | None) -> None:
        """The decision itself was replaced or withdrawn."""
        self._close(decision_id, "closed", user_id)

    # ---- notifications

    def notify(self, staff_id: str, user_id: str) -> bool:
        return bool(self._db.scalar("SELECT enabled FROM staff_notify WHERE staff_id = ? AND user_id = ?",
                                    (staff_id, user_id)))

    def set_notify(self, staff_id: str, user_id: str, enabled: bool) -> bool:
        self._db.execute("INSERT INTO staff_notify (staff_id, user_id, enabled, updated_at) VALUES (?, ?, ?, ?)"
                         " ON CONFLICT (staff_id, user_id) DO UPDATE SET enabled = excluded.enabled,"
                         " updated_at = excluded.updated_at", (staff_id, user_id, int(enabled), now_iso()))
        return enabled

    def tell(self, push, staff_id: str, game_id: str, kind: str, event_key: str, change_id: str | None = None) -> int:
        """Queues one notification for each member of the staff who asked for
        them, once per event. Returns how many."""
        title, body = PUSH[kind]
        told = 0
        for m in self._db.all("SELECT n.user_id FROM staff_notify n JOIN staff_members m ON m.staff_id = n.staff_id"
                              " AND m.user_id = n.user_id JOIN users u ON u.id = n.user_id WHERE n.staff_id = ?"
                              " AND n.enabled = 1 AND m.removed_at IS NULL AND u.disabled_at IS NULL", (staff_id,)):
            with self._db.transaction():
                new = self._db.execute("INSERT OR IGNORE INTO staff_told (staff_id, user_id, event_key, created_at)"
                                       " VALUES (?, ?, ?, ?)", (staff_id, m["user_id"], event_key, now_iso())).rowcount
                if new:
                    push.enqueue(m["user_id"], kind, title, body, {
                        "staff_id": staff_id, "game_id": game_id, **({"change_id": change_id} if change_id else {})})
            told += new
        return told

    def tell_me(self, push, staff_id: str, user_id: str, game_id: str | None) -> int:
        """A test notification to this person's own phones and nobody
        else's. Returns how many phones that is."""
        phones = self._db.scalar("SELECT COUNT(*) FROM devices WHERE user_id = ? AND revoked_at IS NULL"
                                 " AND push_token IS NOT NULL", (user_id,))
        if phones and self.notify(staff_id, user_id):
            push.enqueue(user_id, "test", *PUSH["test"], {"staff_id": staff_id, **({"game_id": game_id} if game_id else {})})
            return phones
        return 0

    def drop_stale(self) -> None:
        """A notification still waiting for someone who has left the staff or
        turned them off is not sent."""
        marks = ",".join("?" * len(PUSH))
        for r in self._db.all(f"SELECT id, user_id, payload FROM push_queue WHERE status = 'queued' AND kind IN ({marks})",
                              tuple(PUSH)):
            staff_id = (_loads(r["payload"]) or {}).get("staff_id")
            if not self.notify(staff_id, r["user_id"]) or self._db.one(
                    "SELECT 1 FROM staff_members WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL",
                    (staff_id, r["user_id"])) is None:
                self._db.execute("UPDATE push_queue SET status = 'failed', last_error = 'no_access' WHERE id = ?", (r["id"],))


def _change(r) -> dict:
    return {"id": r["id"], "game_id": r["game_id"], "kind": r["kind"], "report": r["report_item"],
            "from_version": r["from_version"], "to_version": r["to_version"], "data": _loads(r["data"]) or {},
            "created_at": r["created_at"]}


def _review(r) -> dict:
    return {"id": r["id"], "change_id": r["change_id"], "decision_id": r["decision_id"], "question": r["question"],
            "reason": r["reason"], "data": _loads(r["data"]), "status": r["status"],
            "closed_by": {"id": r["closed_by"], "name": r["name"]} if r["closed_by"] else None,
            "closed_at": r["closed_at"], "created_at": r["created_at"]}
