"""Runs a staff's season job at once when a coach asks for a scout before its
time (the "season" feature).

The job is the agent's own Hermes task: the same agent, sources, checks and
publishing as when it runs by the clock. This only starts it, and starts it
again when it was busy with something else or ended without an answer. Hermes
sees to it that one task never runs twice at the same time.
"""

from __future__ import annotations

import asyncio
import logging

from . import manage

log = logging.getLogger("orbit.season")
ROUNDS = 10
PAUSE = 60  # seconds between them
LONGEST = 1800  # one run; several scouts can be asked for together


class SeasonRunner:
    def __init__(self, season, agents, agent_name: str | None):
        self._season, self._agents, self._name = season, agents, agent_name
        self._running: dict[str, asyncio.Task] = {}
        self.pause = PAUSE

    def start(self, staff_id: str) -> None:
        """Returns at once. A staff has one round of runs; what is asked for
        meanwhile is seen by it."""
        if staff_id not in self._running:
            self._running[staff_id] = asyncio.create_task(self._run(staff_id))

    def resume(self) -> None:
        """What was asked for before a restart."""
        for staff_id in self._season.staffs_waiting():
            self.start(staff_id)

    async def shutdown(self) -> None:
        for task in list(self._running.values()):
            task.cancel()
        await asyncio.gather(*self._running.values(), return_exceptions=True)

    async def _run(self, staff_id: str) -> None:
        try:
            for turn in range(ROUNDS):
                if turn:
                    await asyncio.sleep(self.pause)
                    if not self._season.under_way(staff_id):
                        return
                try:
                    box = self._agents.container_of(self._name)
                    name = self._season.job(staff_id)
                    job = next((t for t in await manage.list_tasks(box) if name and t["name"] == name), None)
                    if job is None or not job["enabled"]:
                        log.warning("no season job is on for staff %s", staff_id)
                    else:
                        await box.hermes("cron", "run", job["id"], timeout=LONGEST)
                except Exception as exc:  # the order stands; the next round or the job's own hour takes it
                    log.warning("season job not started: %s", type(exc).__name__)
                if not self._season.under_way(staff_id):
                    return
            for game_id in self._season.under_way(staff_id):
                self._season.scout_state(staff_id, game_id, "held", "The scout could not be finished")
        finally:
            self._running.pop(staff_id, None)
