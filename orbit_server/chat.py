"""Turns: one user message and the agent's reply to it.

A turn runs as its own task, independent of the HTTP request that started it.
If the phone loses its connection mid-reply, the reply is still finished and
saved, and a notification is queued. Each user can have one turn running at a
time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import AsyncIterator

from . import agent_files
from . import attachments as files

from .agents import (
    Agent,
    AgentAttachment,
    AgentError,
    AgentRegistry,
    AgentRequest,
    FileOut,
    Heard,
    TextDelta,
    TextReplace,
    ToolProgress,
)
from .config import Settings
from .db import Database, new_id, now_iso
from .errors import ApiError, not_found
from .push import PushQueue
from .task_watch import snippet
from .schemas import Attachment, Message

log = logging.getLogger("orbit.chat")

# One stream event: (event name, JSON-serialisable data).
Event = tuple[str, dict]


def store_reply_file(db: Database, settings: Settings, user_id: str, message_id: str | None, filename: str,
                     data: bytes) -> str:
    """Keeps a file the agent sent as an attachment of its message. A room's
    message is not in this table: the room binds the file itself (None)."""
    attachment_id = new_id()
    media_type = files.media_type_of_output(data, filename)
    stored_name, sha256 = files.store(settings.attachments_dir, user_id, attachment_id, media_type, data)
    db.execute(
        "INSERT INTO attachments (id, user_id, message_id, filename, media_type, size_bytes, sha256,"
        " stored_name, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (attachment_id, user_id, message_id, filename, media_type, len(data), sha256, stored_name, now_iso()),
    )
    return attachment_id


def load_messages(db: Database, rows: list) -> list[Message]:
    """Build API messages, with their attachments, from message rows."""
    if not rows:
        return []
    ids = [r["id"] for r in rows]
    marks = ",".join("?" * len(ids))
    by_message: dict[str, list[Attachment]] = {}
    for a in db.all(f"SELECT * FROM attachments WHERE message_id IN ({marks}) ORDER BY created_at", tuple(ids)):
        by_message.setdefault(a["message_id"], []).append(Attachment.from_row(a))
    return [
        Message(
            id=r["id"],
            conversation_id=r["conversation_id"],
            role=r["role"],
            content=r["content"],
            status=r["status"],
            error_code=r["error_code"],
            created_at=r["created_at"],
            attachments=by_message.get(r["id"], []),
        )
        for r in rows
    ]


class Turn:
    def __init__(self, user_id: str, conversation_id: str, assistant_message_id: str):
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.assistant_message_id = assistant_message_id
        self.events: list[Event] = []
        self.finished = False
        self.listeners = 0
        self.task: asyncio.Task | None = None
        self._changed = asyncio.Condition()

    async def publish(self, event: Event, final: bool = False) -> None:
        async with self._changed:
            self.events.append(event)
            self.finished = self.finished or final
            self._changed.notify_all()

    def attach(self) -> None:
        """Count a listener. Called before the turn's task first runs, so a
        reply that finishes at once still knows somebody is watching."""
        self.listeners += 1

    async def stream(self, keepalive: float) -> AsyncIterator[Event | None]:
        """Yield every event from the start of the turn; None is a keepalive.
        The caller must have called attach() first."""
        try:
            i = 0
            while True:
                while i < len(self.events):
                    yield self.events[i]
                    i += 1
                if self.finished:
                    return
                try:
                    async with asyncio.timeout(keepalive):
                        async with self._changed:
                            await self._changed.wait_for(lambda: i < len(self.events) or self.finished)
                except TimeoutError:
                    yield None
        finally:
            self.listeners -= 1


class ChatService:
    def __init__(self, db: Database, agents: AgentRegistry, push: PushQueue, settings: Settings):
        self._db = db
        self._agents = agents
        self._push = push
        self._settings = settings
        self._active: dict[str, Turn] = {}

    def recover(self) -> None:
        """Replies that were being written when the server stopped are lost."""
        self._db.execute(
            "UPDATE messages SET status = 'failed', error_code = 'interrupted' WHERE status = 'streaming'"
        )

    def active_turn(self, user_id: str) -> Turn | None:
        return self._active.get(user_id)

    async def _heard(self, turn: "Turn", text: str) -> None:
        """A voice message's words become its text, and name a new topic."""
        user_message_id = self._db.scalar(
            "SELECT id FROM messages WHERE conversation_id = ? AND role = 'user' ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (turn.conversation_id,),
        )
        with self._db.transaction():
            self._db.execute("UPDATE messages SET content = ? WHERE id = ? AND content = ''", (text, user_message_id))
            self._db.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND title IS NULL", (text[:60], turn.conversation_id)
            )
        await turn.publish(("heard", {"message_id": user_message_id, "text": text}))

    def start_turn(
        self, user_id: str, conversation_id: str, text: str, attachment_ids: list[str], voice: bool = False
    ) -> Turn:
        """Validate, save the user's message and start the agent.

        There is no await in here, so the check for a running turn and the
        registration of the new one cannot be interleaved with another request.
        """
        db, s = self._db, self._settings
        conversation = db.one(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id)
        )
        if conversation is None:
            raise not_found("Conversation")
        text = text.strip()
        if not text and not attachment_ids:
            raise ApiError(422, "validation_error", "A message needs text or an attachment")
        if len(text) > s.max_message_chars:
            raise ApiError(413, "message_too_long", f"A message can be at most {s.max_message_chars} characters")
        if len(attachment_ids) > s.max_attachments_per_message:
            raise ApiError(
                422, "too_many_attachments", f"At most {s.max_attachments_per_message} attachments per message"
            )
        if len(set(attachment_ids)) != len(attachment_ids):
            raise ApiError(422, "validation_error", "The same attachment is listed twice")
        attachments = []
        for attachment_id in attachment_ids:
            row = db.one("SELECT * FROM attachments WHERE id = ? AND user_id = ?", (attachment_id, user_id))
            if row is None:
                raise not_found("Attachment")
            if row["message_id"] is not None:
                raise ApiError(409, "attachment_already_used", "An attachment can be sent only once")
            attachments.append(row)
        voice = voice and len(attachments) == 1 and attachments[0]["media_type"].startswith("audio/")
        if user_id in self._active:
            raise ApiError(
                409,
                "response_in_progress",
                "Wait for the current reply to finish, or cancel it, before sending a new message",
            )
        agent = self._agents.for_user(user_id, conversation["agent_name"])

        user_message_id, assistant_message_id, now = new_id(), new_id(), now_iso()
        with db.transaction():
            db.execute(
                "INSERT INTO messages (id, conversation_id, user_id, role, content, status, created_at)"
                " VALUES (?, ?, ?, 'user', ?, 'complete', ?)",
                (user_message_id, conversation_id, user_id, text, now),
            )
            db.execute(
                "INSERT INTO messages (id, conversation_id, user_id, role, content, status, created_at)"
                " VALUES (?, ?, ?, 'assistant', '', 'streaming', ?)",
                (assistant_message_id, conversation_id, user_id, now),
            )
            for row in attachments:
                db.execute("UPDATE attachments SET message_id = ? WHERE id = ?", (user_message_id, row["id"]))
            title = conversation["title"] or (text[:60] if text else None)
            db.execute(
                "UPDATE conversations SET updated_at = ?, title = ? WHERE id = ?", (now, title, conversation_id)
            )

        home = db.scalar("SELECT chat_id FROM agent_homes WHERE conversation_id = ?", (conversation_id,))
        request = AgentRequest(
            user_id=user_id,
            conversation_id=conversation_id,
            chat_id=home,
            text=text,
            voice=voice,
            attachments=[
                AgentAttachment(
                    filename=row["filename"],
                    media_type=row["media_type"],
                    path=s.attachments_dir / user_id / row["stored_name"],
                    stored_name=row["stored_name"],
                    attachment_id=row["id"],
                )
                for row in attachments
            ],
        )
        turn = Turn(user_id, conversation_id, assistant_message_id)
        started = {
            "user_message": self._message(user_message_id),
            "assistant_message": self._message(assistant_message_id),
        }
        turn.events.append(("turn.started", started))
        self._active[user_id] = turn
        turn.task = asyncio.create_task(self._run(turn, agent, request))
        return turn

    def cancel(self, user_id: str, conversation_id: str) -> None:
        turn = self._active.get(user_id)
        if turn is None or turn.conversation_id != conversation_id or turn.task is None:
            raise ApiError(409, "no_active_response", "There is no reply in progress to cancel")
        turn.task.cancel()

    async def shutdown(self) -> None:
        tasks = [t.task for t in self._active.values() if t.task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _message(self, message_id: str) -> dict:
        rows = self._db.all("SELECT * FROM messages WHERE id = ?", (message_id,))
        return load_messages(self._db, rows)[0].model_dump()

    def _box(self, user_id: str, conversation_id: str):
        try:
            agent = self._db.scalar("SELECT agent_name FROM conversations WHERE id = ?", (conversation_id,))
            return self._agents.container_for(user_id, agent)
        except ApiError:
            return None  # an agent without a container the server can reach

    async def _hand_over(self, request: AgentRequest) -> AgentRequest:
        """Put the files that are not pictures into the agent's own home.
        Pictures go along inside the message itself."""
        box = self._box(request.user_id, request.conversation_id) if request.attachments else None
        handed: list[AgentAttachment] = []
        for a in request.attachments:
            where = None
            if box is not None and not a.media_type.startswith("image/"):
                try:
                    where = await box.put_file(agent_files.upload_path(a.attachment_id, a.filename), a.path.read_bytes())
                except (ApiError, OSError) as exc:
                    log.warning("file not handed to the agent user=%s: %s", request.user_id, type(exc).__name__)
            handed.append(dataclasses.replace(a, agent_path=where))
        return dataclasses.replace(request, attachments=handed)

    async def _keep_files(self, turn: Turn, text: str) -> str:
        """Files the reply hands over become attachments of the reply."""
        box = self._box(turn.user_id, turn.conversation_id)
        if box is None or not text:
            return text
        try:
            text, found = await agent_files.collect(box, text, self._settings.max_attachment_bytes)
        except Exception:
            log.exception("files from the agent not collected user=%s", turn.user_id)
            return text
        for out in found:
            store_reply_file(self._db, self._settings, turn.user_id, turn.assistant_message_id, out.filename, out.data)
        return text

    async def _run(self, turn: Turn, agent: Agent, request: AgentRequest) -> None:
        # What the agent writes before it uses a tool is a note about its own
        # work ("I'll look at the picture"), not part of the answer. The answer
        # is what comes after the last tool. If nothing comes after it, the
        # text before it is kept.
        parts: list[str] = []
        note = ""
        status, error = "complete", None
        content = ""
        try:
            async with asyncio.timeout(self._settings.agent_timeout_seconds):
                request = await self._hand_over(request)
                async for event in agent.stream_reply(request):
                    if isinstance(event, TextDelta):
                        parts.append(event.text)
                        await turn.publish(("delta", {"text": event.text}))
                    elif isinstance(event, ToolProgress):
                        if "".join(parts).strip():
                            note = "".join(parts)
                        parts.clear()
                        await turn.publish(("tool", {"label": event.label}))
                    elif isinstance(event, TextReplace):
                        # The phone shows the saved text when the turn ends.
                        parts[:] = [event.text]
                    elif isinstance(event, Heard):
                        await self._heard(turn, event.text)
                    elif isinstance(event, FileOut):
                        store_reply_file(self._db, self._settings, turn.user_id, turn.assistant_message_id,
                                         event.filename, event.data)
                content = ("".join(parts) if "".join(parts).strip() else note).strip()
                content = await self._keep_files(turn, content)
        except AgentError as exc:
            log.warning("turn failed user=%s code=%s: %s", turn.user_id, exc.code, exc.message)
            status, error = "failed", (exc.code, "The agent could not finish its reply")
        except TimeoutError:
            status, error = "failed", ("agent_timeout", "The agent did not finish in time")
        except asyncio.CancelledError:
            status, error = "cancelled", ("cancelled", "The reply was cancelled")
        except Exception:
            log.exception("turn crashed user=%s", turn.user_id)
            status, error = "failed", ("agent_error", "The agent could not finish its reply")

        # From here on nothing awaits until the turn is saved and released.
        if status != "complete":
            content = ("".join(parts) if "".join(parts).strip() else note).strip()
        self._db.execute(
            "UPDATE messages SET content = ?, status = ?, error_code = ? WHERE id = ?",
            (
                content,
                status,
                error[0] if error else None,
                turn.assistant_message_id,
            ),
        )
        self._db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now_iso(), turn.conversation_id)
        )
        self._active.pop(turn.user_id, None)
        message = self._message(turn.assistant_message_id)
        if status == "complete" and turn.listeners == 0:
            # Nobody is watching the stream: tell the phone a reply is waiting.
            title = self._db.scalar("SELECT title FROM conversations WHERE id = ?", (turn.conversation_id,))
            self._push.enqueue(
                turn.user_id,
                "reply_ready",
                title or "Nyt svar",
                snippet(message["content"]) or "Din agent har svaret.",
                {"conversation_id": turn.conversation_id, "message_id": turn.assistant_message_id},
            )
        try:
            if error:
                failed = {"error": {"code": error[0], "message": error[1]}, "assistant_message": message}
                await turn.publish(("turn.failed", failed), final=True)
            else:
                await turn.publish(("turn.completed", {"assistant_message": message}), final=True)
            await self._push.dispatch_pending()
        except asyncio.CancelledError:
            turn.finished = True
