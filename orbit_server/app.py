"""Builds the application. Everything it needs hangs on `app.state`."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import API_VERSION, __version__
from .agents import Agent, AgentRegistry
from .agents.hermes import probe
from .chat import ChatService
from .config import Settings
from .db import Database
from .errors import install_error_handlers
from .intelligence import KIND
from .plan import PlanChecks
from .push import ApnsProvider, LogPushProvider, PushProvider, PushQueue, RelayPushProvider
from .routes import accounts, agent, approvals, chat, rooms as room_routes
from .rooms import RoomService
from .season_run import SeasonRunner
from .schemas import ErrorResponse
from .security import RateLimiter
from .inbox import ChannelInbox
from .task_watch import TaskWatcher
from .vpn import VpnManager

DESCRIPTION = """\
The API between the Orbit app and each person's agent.

Every call except `GET /v1/health` and `POST /v1/pairing/claim` needs
`Authorization: Bearer <device token>`. Every error has the shape
`{"error": {"code": "...", "message": "..."}}`.
"""


def create_app(
    settings: Settings,
    agents: dict[str, Agent] | None = None,
    push_provider: PushProvider | None = None,
) -> FastAPI:
    """`agents` lets tests inject agent instances by name."""
    db = Database(settings.db_path)
    registry = AgentRegistry(db, settings, agents)
    if push_provider is None and settings.apns_key_file:
        push_provider = ApnsProvider(
            settings.apns_key_file, settings.apns_key_id, settings.apns_team_id, settings.apns_topic,
            settings.apns_environment,
            # A phone Apple no longer knows gets no more notifications.
            forget_token=lambda token: db.execute("UPDATE devices SET push_token = NULL WHERE push_token = ?", (token,)),
        )
    if push_provider is None and settings.push_relay_url and settings.push_relay_key:
        push_provider = RelayPushProvider(
            settings.push_relay_url, settings.push_relay_key,
            forget_token=lambda token: db.execute("UPDATE devices SET push_token = NULL WHERE push_token = ?", (token,)),
        )
    push = PushQueue(db, push_provider or LogPushProvider())
    watcher = TaskWatcher(db, registry, push)
    inbox = ChannelInbox(db, registry, push, settings)
    chat_service = ChatService(db, registry, push, settings)
    chat_service.recover()
    vpn = VpnManager(db, settings)
    vpn.sync()
    rooms = RoomService(db, registry, settings)
    rooms.recover()
    inbox.rooms = rooms
    rooms.alerts.push = push
    rooms.push = push
    push.allowed = lambda row: rooms.alerts.allowed(row) and rooms.reply_allowed(row) and (row["kind"] != KIND or rooms.knowing and rooms.intelligence.allowed(row))
    rooms.plans.recover()
    plan_checks = PlanChecks(rooms.plans, rooms._agent, settings.agent_timeout_seconds)
    season_runner = SeasonRunner(rooms.decisions.season, registry, settings.rooms_agent or settings.default_agent)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async def retire_vpn_peers() -> None:
            # Unused pairing codes expire without any request to notice it.
            while True:
                await asyncio.sleep(60)
                vpn.sync()

        async def watch_tasks() -> None:
            while True:
                await asyncio.sleep(settings.task_watch_seconds)
                try:
                    await watcher.check()
                except Exception as exc:  # keep watching whatever one round did
                    logging.getLogger("orbit.tasks").warning("task watch failed: %s", type(exc).__name__)

        task = asyncio.create_task(retire_vpn_peers()) if vpn.enabled else None
        watching = asyncio.create_task(watch_tasks()) if settings.task_watch_seconds > 0 else None
        listening = asyncio.create_task(inbox.run())
        rooms.resume()
        if rooms.alerting:
            rooms.alerts.resume()
        if not rooms.knowing:
            rooms.intelligence.off()  # switched off: what waited is not sent
        if "season" in settings.features:
            season_runner.resume()
        yield
        for running in (task, watching, listening):
            if running:
                running.cancel()
        if hasattr(push_provider, "aclose"):
            await push_provider.aclose()
        await chat_service.shutdown()
        await season_runner.shutdown()
        await plan_checks.shutdown()
        await rooms.alerts.shutdown()
        await rooms.shutdown()
        await registry.aclose()
        db.close()

    app = FastAPI(
        title="Orbit server",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_url=f"/{API_VERSION}/openapi.json",
        docs_url=f"/{API_VERSION}/docs",
        redoc_url=None,
        responses={
            401: {"model": ErrorResponse, "description": "`unauthorized`: missing, wrong or revoked token"},
            422: {"model": ErrorResponse, "description": "`validation_error`"},
        },
    )
    app.state.settings = settings
    app.state.db = db
    app.state.agents = registry
    app.state.agent_probe = probe
    app.state.push = push
    app.state.chat = chat_service
    app.state.vpn = vpn
    app.state.task_watcher = watcher
    app.state.inbox = inbox
    app.state.rooms = rooms
    app.state.season_runner = season_runner
    app.state.plan_checks = plan_checks
    app.state.background = set()  # running task runs, so they are not collected early
    app.state.pairing_limiter = RateLimiter(settings.pairing_max_failures, settings.pairing_window_seconds)
    app.state.pairing_limiter_global = RateLimiter(
        settings.pairing_max_failures_global, settings.pairing_window_seconds
    )

    install_error_handlers(app)
    for module in (accounts, chat, approvals, agent, room_routes):
        app.include_router(module.router, prefix=f"/{API_VERSION}")
    return app
