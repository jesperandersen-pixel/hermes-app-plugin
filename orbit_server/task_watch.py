"""Tells the person when one of their agent's scheduled tasks has run.

Hermes keeps the tasks and runs them (`hermes cron`); the server only looks,
once a minute, at when each task last ran, and queues a notification with the
start of the result when that changes. Runs from before the server started
are not announced.
"""

from __future__ import annotations

import logging
import re

from . import manage
from .db import Database, now_iso
from .errors import ApiError
from .push import PushQueue

log = logging.getLogger("orbit.tasks")


def snippet(text: str, limit: int = 180) -> str:
    plain = re.sub(r"[*_`#>]+", "", text)
    plain = " ".join(plain.split())
    return plain if len(plain) <= limit else plain[: limit - 1].rstrip() + "…"


class TaskWatcher:
    def __init__(self, db: Database, agents, push: PushQueue):
        self._db, self._agents, self._push = db, agents, push
        self._started = now_iso()

    async def check(self) -> int:
        """Look at every person's tasks once. Returns how many were announced."""
        announced = 0
        for row in self._db.all("SELECT user_id FROM agent_bindings"):
            user_id = row["user_id"]
            try:
                box = self._agents.container_for(user_id)
                tasks = await manage.list_tasks(box)
            except ApiError:
                continue  # Not manageable, or not reachable right now.
            for task in tasks:
                ran = task["last_run_at"]
                if not ran:
                    continue
                seen = self._db.scalar(
                    "SELECT last_run_at FROM task_runs_seen WHERE user_id = ? AND task_id = ?",
                    (user_id, task["id"]),
                )
                if seen == ran:
                    continue
                self._db.execute(
                    "INSERT INTO task_runs_seen (user_id, task_id, last_run_at) VALUES (?, ?, ?)"
                    " ON CONFLICT(user_id, task_id) DO UPDATE SET last_run_at = excluded.last_run_at",
                    (user_id, task["id"], ran),
                )
                if seen is None and ran < self._started:
                    continue  # An old run, from before we were watching.
                if task["last_status"] != "ok" or task.get("silent"):
                    continue
                if task.get("deliver", "").split(":")[0] == "app":
                    continue  # the result reaches the app as a message of its own

                try:
                    result = await manage.last_result(box, task["id"])
                except ApiError:
                    result = {"text": ""}
                self._push.enqueue(
                    user_id,
                    "task_done",
                    task["name"] or "Fast opgave",
                    snippet(result["text"]) or "Opgaven er lavet.",
                    {"task_id": task["id"]},
                )
                announced += 1
        if announced:
            await self._push.dispatch_pending()
        return announced
