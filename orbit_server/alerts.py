"""Notifications when the staff's decisions for a game change (the "alerts"
feature, off by default).

Each member asks for them per staff; nobody else gets any. Only what another
coach confirmed, replaced or withdrew for a game that is not over counts:
never a proposal, a dismissal, another order or one's own act. Changes that
come close together are one notification per game, and the text names no
player and no tactic.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime

from .db import Database, now_iso
from .season import PUSH as SEASON

log = logging.getLogger("orbit.alerts")

KIND = "plan_changed"
WORDS = ("FIVE", "The gameplan has changed.")
QUIET = 60  # seconds without another change
LONGEST = 300  # after the first one, however busy the staff is
FRESH = 120  # an act older than this is somebody opening an old decision


def _age(when: str) -> float:
    return (datetime.now(UTC) - datetime.fromisoformat(when.replace("Z", "+00:00"))).total_seconds()


class Alerts:
    def __init__(self, db: Database, decisions):
        self._db, self._decisions = db, decisions
        self.push = None
        self.quiet, self.longest = QUIET, LONGEST
        self._timers: dict[tuple[str, str], asyncio.Task] = {}

    # ---- who wants them

    def wanted(self, staff_id: str, user_id: str) -> bool:
        return bool(self._db.scalar("SELECT enabled FROM staff_alerts_on WHERE staff_id = ? AND user_id = ?",
                                    (staff_id, user_id)))

    def want(self, staff_id: str, user_id: str, enabled: bool) -> bool:
        self._db.execute("INSERT INTO staff_alerts_on (staff_id, user_id, enabled, updated_at) VALUES (?, ?, ?, ?)"
                         " ON CONFLICT (staff_id, user_id) DO UPDATE SET enabled = excluded.enabled,"
                         " updated_at = excluded.updated_at", (staff_id, user_id, int(enabled), now_iso()))
        return enabled

    def allowed(self, row) -> bool:
        """Asked again when it is sent, which can be later than when it was
        queued: a person who has left or turned them off gets nothing."""
        if row["kind"] != KIND:
            return True
        staff_id = json.loads(row["payload"]).get("staff_id")
        return self.wanted(staff_id, row["user_id"]) and self._db.one(
            "SELECT 1 FROM staff_members m JOIN users u ON u.id = m.user_id WHERE m.staff_id = ? AND m.user_id = ?"
            " AND m.removed_at IS NULL AND u.disabled_at IS NULL", (staff_id, row["user_id"])) is not None

    # ---- what happened

    def acted(self, decision: dict, user_id: str) -> None:
        """A person acted on a decision. Notes it when it is news."""
        how = decision["status"]
        by, at = (decision["recorded_by"], decision["recorded_at"]) if how == "active" else \
            (decision["closed_by"], decision["closed_at"])
        if how not in ("active", "withdrawn") or decision["game"] is None or not by or by["id"] != user_id \
                or _age(at) > FRESH:
            return
        staff_id, game = decision["staff_id"], self._decisions.game(decision["staff_id"], decision["game"]["id"])
        if game is None or decision["follow_up"] or not self._decisions._ahead(game):
            return
        new = self._db.execute("INSERT OR IGNORE INTO staff_alerts (decision_id, status, staff_id, game_id, actor_id,"
                               " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                               (decision["id"], how, staff_id, game["id"], user_id, now_iso())).rowcount
        if new:
            self._soon(staff_id, game["id"])

    def resume(self) -> None:
        """What was waiting when the server stopped."""
        for r in self._db.all("SELECT DISTINCT staff_id, game_id FROM staff_alerts WHERE done_at IS NULL"):
            self._soon(r["staff_id"], r["game_id"])

    def _soon(self, staff_id: str, game_id: str) -> None:
        waiting = self._timers.get((staff_id, game_id))
        if waiting is None or waiting.done():
            try:
                self._timers[staff_id, game_id] = asyncio.create_task(self._wait(staff_id, game_id))
            except RuntimeError:  # no server running (the command line): told when it starts
                pass

    async def _wait(self, staff_id: str, game_id: str) -> None:
        while True:
            r = self._db.one("SELECT MIN(created_at) AS first, MAX(created_at) AS last FROM staff_alerts"
                             " WHERE staff_id = ? AND game_id = ? AND done_at IS NULL", (staff_id, game_id))
            if r["first"] is None:
                return
            left = min(self.quiet - _age(r["last"]), self.longest - _age(r["first"]))
            if left > 0:
                await asyncio.sleep(left)
                continue
            self.tell(staff_id, game_id)
            try:
                await self.push.dispatch_pending()
            except Exception as exc:  # it stays queued
                log.warning("notification not sent: %s", type(exc).__name__)

    def tell(self, staff_id: str, game_id: str) -> int:
        """One notification to each member who asked, for what the others
        changed. Returns how many."""
        told = 0
        with self._db.transaction():
            rows = self._db.all("SELECT rowid, * FROM staff_alerts WHERE staff_id = ? AND game_id = ? AND done_at IS NULL"
                                " ORDER BY rowid", (staff_id, game_id))
            self._db.execute("UPDATE staff_alerts SET done_at = ? WHERE staff_id = ? AND game_id = ? AND done_at IS NULL",
                             (now_iso(), staff_id, game_id))
            game = self._decisions.game(staff_id, game_id)
            if not rows or game is None or not self._decisions._ahead(game):
                return 0
            # Added and taken out again before anyone was told: nothing changed.
            made = {r["decision_id"] for r in rows if r["status"] == "active" and self._db.scalar(
                "SELECT replaces FROM staff_decisions WHERE id = ?", (r["decision_id"],)) is None}
            undone = made & {r["decision_id"] for r in rows if r["status"] == "withdrawn"}
            for m in self._db.all("SELECT o.user_id FROM staff_alerts_on o JOIN staff_members m ON m.staff_id = o.staff_id"
                                  " AND m.user_id = o.user_id JOIN users u ON u.id = o.user_id WHERE o.staff_id = ?"
                                  " AND o.enabled = 1 AND m.removed_at IS NULL AND u.disabled_at IS NULL", (staff_id,)):
                news = [r for r in rows if r["actor_id"] != m["user_id"] and r["decision_id"] not in undone]
                if not news or self._season_told(m["user_id"], game["ids"], news[0]["created_at"]):
                    continue
                new = self._db.execute("INSERT OR IGNORE INTO staff_told (staff_id, user_id, event_key, created_at)"
                                       " VALUES (?, ?, ?, ?)",
                                       (staff_id, m["user_id"], f"alert:{news[-1]['rowid']}", now_iso())).rowcount
                if new:
                    self.push.enqueue(m["user_id"], KIND, *WORDS, {
                        "staff_id": staff_id, "game_id": game["id"], "decision_id": news[-1]["decision_id"]})
                told += new
        return told

    def _season_told(self, user_id: str, games: list[str], since: str) -> bool:
        """The season's own notification about the same game came with these
        changes: one is enough."""
        marks = ",".join("?" * len(SEASON))
        return any(json.loads(r["payload"]).get("game_id") in games for r in self._db.all(
            f"SELECT payload FROM push_queue WHERE user_id = ? AND kind IN ({marks}) AND kind != 'test'"
            " AND (status = 'queued' OR created_at >= ?)", (user_id, *SEASON, since)))

    async def shutdown(self) -> None:
        for task in list(self._timers.values()):
            task.cancel()
        await asyncio.gather(*self._timers.values(), return_exceptions=True)
