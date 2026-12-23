"""Messages an agent sends on its own, through the app channel.

A scheduled task delivered to the app, or the agent's send_message tool, ends
up as a message Hermes sends to a chat when nobody asked. One listener per
channel agent follows the channel's event stream and saves those as messages
from the agent, then tells the phone.

A chat that is one of the person's conversations gets the message there.
Any other chat (the channel's "home", where scheduled tasks write) gets its
own conversation, made the first time; writing in it continues that chat.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re

import httpx

from .agents import AgentRegistry, FileLost, FileOut, HermesChannel
from .agents.channel import sse_events
from .chat import store_reply_file
from .config import Settings
from .db import Database, new_id, now_iso
from .push import PushQueue
from .task_watch import snippet

log = logging.getLogger("orbit.inbox")

HOME_TITLE = "Fra din agent"
RETRY_SECONDS = 5.0


# The shape of a topic's id (db.new_id): a chat with such an id that is not
# here belongs to another connection to the same Hermes.
TOPIC_ID = re.compile(r"[0-9a-f]{32}")

class ChannelInbox:
    def __init__(self, db: Database, agents: AgentRegistry, push: PushQueue, settings: Settings):
        self._db, self._agents, self._push, self._settings = db, agents, push, settings
        self.rooms = None  # the RoomService, when the app has one

    async def run(self) -> None:
        channels = self._agents.channels()
        if not channels:
            return
        await asyncio.gather(*(self.follow(name, channel) for name, channel in channels.items()))

    async def follow(self, name: str, channel: HermesChannel, *, once: bool = False) -> None:
        """Follows one channel for good (or for one connection with `once`)."""
        after: str | None = None
        boot: str | None = None
        failures = 0
        while True:
            try:
                if after is None:
                    r = await channel.client.get(channel.base_url + "/v1/health", headers=channel.headers)
                    r.raise_for_status()
                    after, boot = str(r.json()["seq"]), r.json().get("boot")
                params = {"after": after} | ({"boot": boot} if boot else {})
                async with channel.client.stream(
                    "GET", channel.base_url + "/v1/events", params=params, headers=channel.headers
                ) as resp:
                    if resp.status_code != 200:
                        raise httpx.HTTPStatusError("events refused", request=resp.request, response=resp)
                    if failures:
                        log.info("app channel of %s is back", name)
                    failures = 0
                    async for kind, data in sse_events(resp):
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if "seq" in event:
                            after, boot = str(event["seq"]), event.get("boot", boot)
                        if event.get("in_turn"):
                            continue  # part of a reply; the turn itself saves it
                        try:
                            await self.deliver(name, channel, kind, event)
                        except Exception:
                            log.exception("message from %s not saved", name)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A stopped container (the UI test's) is normal: say so once.
                if failures == 0:
                    log.warning("app channel of %s: %s", name, type(exc).__name__)
                failures += 1
            if once:
                return
            await asyncio.sleep(min(RETRY_SECONDS * 2 ** min(failures, 4), 60.0))

    async def deliver(self, name: str, channel: HermesChannel, kind: str | None, event: dict) -> int:
        """Saves one event the agent sent on its own. Returns how many
        messages were saved."""
        if kind == "text":
            if not event.get("final"):
                return 0  # a preview; the finished text follows
            text = str(event.get("text") or "").strip()
            if not text:
                return 0
            data, filename = None, None
        elif kind == "file":
            data = await channel.fetch_file(str(event.get("file_id")), event.get("size"))
            if data is None and not str(event.get("chat_id") or "").startswith("room-"):
                return 0
            text, filename = str(event.get("caption") or "").strip(), str(event.get("name") or "fil")
        else:
            return 0
        chat_id = str(event.get("chat_id") or "")
        if chat_id.startswith("room-"):
            # The agent writes to a room on its own (a cron job, send_message).
            if self.rooms is None:
                return 0
            file = None
            if filename is not None:
                file = FileOut(filename, data) if data is not None else FileLost(filename, channel.why_lost(event.get("size")))
            return 1 if self.rooms.from_agent(chat_id.removeprefix("room-"), text, file) else 0
        saved = 0
        for user_id, conversation_id in self._targets(name, str(event.get("chat_id") or "")):
            message_id = new_id()
            now = now_iso()
            with self._db.transaction():
                self._db.execute(
                    "INSERT INTO messages (id, conversation_id, user_id, role, content, status, created_at)"
                    " VALUES (?, ?, ?, 'assistant', ?, 'complete', ?)",
                    (message_id, conversation_id, user_id, text, now),
                )
                if data is not None and filename is not None:
                    store_reply_file(self._db, self._settings, user_id, message_id, filename, data)
                self._db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            title = self._db.scalar("SELECT title FROM conversations WHERE id = ?", (conversation_id,))
            self._push.enqueue(
                user_id,
                "reply_ready",
                title or HOME_TITLE,
                snippet(text) or (filename or "Din agent har skrevet."),
                {"conversation_id": conversation_id, "message_id": message_id},
            )
            saved += 1
        if saved:
            await self._push.dispatch_pending()
        return saved

    def _targets(self, name: str, chat_id: str) -> list[tuple[str, str]]:
        """(person, conversation) pairs the message goes to."""
        if not chat_id:
            return []
        row = self._db.one("SELECT id, user_id, agent_name FROM conversations WHERE id = ?", (chat_id,))
        if row is not None:
            theirs = row["agent_name"] or self._agents.own_name(row["user_id"])
            return [(row["user_id"], row["id"])] if theirs == name else []
        if TOPIC_ID.fullmatch(chat_id):
            # A topic kept elsewhere: the app talks to this Hermes directly
            # too, and that connection has it.
            return []
        out = []
        for user_id in self._agents.people_of(name):
            conversation_id = self._db.scalar(
                "SELECT conversation_id FROM agent_homes WHERE user_id = ? AND agent_name = ? AND chat_id = ?",
                (user_id, name, chat_id),
            )
            if conversation_id is None:
                conversation_id = new_id()
                now = now_iso()
                agent_name = None if self._agents.own_name(user_id) == name else name
                with self._db.transaction():
                    self._db.execute(
                        "INSERT INTO conversations (id, user_id, title, agent_name, created_at, updated_at)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (conversation_id, user_id, HOME_TITLE, agent_name, now, now),
                    )
                    self._db.execute(
                        "INSERT INTO agent_homes (user_id, agent_name, chat_id, conversation_id) VALUES (?, ?, ?, ?)",
                        (user_id, name, chat_id, conversation_id),
                    )
            out.append((user_id, conversation_id))
        return out
