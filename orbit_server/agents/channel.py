"""Chat through the Hermes app channel (profile-template/plugins/app).

The plugin makes the app a Hermes channel like Telegram. A message is posted
to it; what Hermes sends back arrives as events on one stream: previews and
finished pieces of text, tool progress, files, and the end of the turn.
Messages Hermes sends when nobody asked (scheduled tasks) are picked up by
inbox.ChannelInbox, not here.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import AsyncIterator
from urllib.parse import quote

import httpx

from .base import AgentError, AgentEvent, AgentRequest, FileLost, FileOut, Heard, TextDelta, TextReplace, ToolProgress

log = logging.getLogger("orbit.channel")
STOP_SECONDS = 10.0


async def sse_events(resp: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    """(event name, data) per server-sent event; comments are skipped."""
    event: str | None = None
    data: list[str] = []
    async for line in resp.aiter_lines():
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" ") if line.startswith("data: ") else line[5:])
    if data:
        yield event, "\n".join(data)


class HermesChannel:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        max_file_bytes: int = 15 * 1024 * 1024,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._max_file_bytes = max_file_bytes
        self._stops: dict[str, asyncio.Task] = {}  # chats where Hermes is being stopped
        # The plugin writes a keepalive every 15 s: a minute of silence is a dead line.
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0, read=60.0))

    @property
    def headers(self) -> dict[str, str]:
        return dict(self._headers)

    @property
    def client(self) -> httpx.AsyncClient:
        return self._client

    async def _post(self, chat_id: str, text: str, files: list[dict] | None = None, voice: bool = False,
                    group: AgentRequest | None = None) -> int:
        body = {"chat_id": chat_id, "text": text, "files": files or [], "voice": voice}
        if group is not None and group.chat_type == "group":
            # Only for a room: an older plugin ignores these fields.
            body |= {"chat_type": "group", "user_id": group.sender_id, "user_name": group.sender_name}
            if group.channel_context:
                body["channel_context"] = group.channel_context
        r = await self._client.post(self.base_url + "/v1/messages", json=body, headers=self._headers)
        if r.status_code in (401, 403):
            raise AgentError("agent_unavailable", "The app channel refused the key")
        if r.status_code != 202:
            raise AgentError("agent_error", f"The app channel answered {r.status_code}")
        return int(r.json()["seq"])

    def why_lost(self, size: int | None) -> str:
        return "file_too_large" if size is not None and size > self._max_file_bytes else "file_unavailable"

    async def fetch_file(self, file_id: str, size: int | None) -> bytes | None:
        if size is not None and size > self._max_file_bytes:
            return None
        r = await self._client.get(f"{self.base_url}/v1/files/{file_id}", headers=self._headers)
        if r.status_code != 200 or len(r.content) > self._max_file_bytes:
            return None
        return r.content

    async def forget(self, chat_id: str) -> bool:
        """Asks Hermes to delete its session for a chat. True when it did,
        or when it never had one."""
        r = await self._client.delete(f"{self.base_url}/v1/chats/{quote(chat_id, safe='')}", headers=self._headers)
        return r.status_code == 200

    async def stream_reply(self, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        chat_id = request.chat_id or request.conversation_id
        files = [
            {"name": a.filename, "media_type": a.media_type, "data": base64.b64encode(a.path.read_bytes()).decode()}
            for a in request.attachments
        ]
        done = False
        await self._stop_done(chat_id)
        try:
            seq = await self._post(chat_id, request.text, files, request.voice, request)
            url = f"{self.base_url}/v1/events"
            params = {"after": str(seq), "chat_id": chat_id}
            async with self._client.stream("GET", url, params=params, headers=self._headers) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    raise AgentError("agent_error", f"The app channel answered {resp.status_code}")
                pieces = _Pieces()
                async for kind, data in sse_events(resp):
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if kind == "text":
                        for item in pieces.text(str(event.get("text") or ""), bool(event.get("final"))):
                            yield item
                    elif kind == "tool":
                        label = str(event.get("label") or "")
                        heard = _heard(label) if request.voice else None
                        if heard:
                            yield Heard(heard)
                        if label:
                            pieces.tool()
                            yield ToolProgress(label)
                    elif kind == "file":
                        data_bytes = await self.fetch_file(str(event.get("file_id")), event.get("size"))
                        name = str(event.get("name") or "fil")
                        if data_bytes is None:
                            log.warning("a file from the agent was not fetched (%s)", self.why_lost(event.get("size")))
                            yield FileLost(name, self.why_lost(event.get("size")))
                        else:
                            yield FileOut(name, data_bytes)
                    elif kind == "turn.done":
                        done = True
                        outcome = event.get("outcome")
                        if outcome == "cancelled":
                            raise AgentError("cancelled", "Hermes stopped the reply")
                        if outcome != "success":
                            raise AgentError("agent_error", "Hermes could not finish the reply")
                        return
            raise AgentError("agent_error", "The app channel closed the stream before the reply ended")
        except httpx.TimeoutException as exc:
            raise AgentError("agent_timeout", "Agent did not answer in time") from exc
        except httpx.HTTPError as exc:
            raise AgentError("agent_unavailable", f"Agent connection failed ({type(exc).__name__})") from exc
        except asyncio.CancelledError:
            if not done:
                # The person pressed stop: ask Hermes to stop as well, the way
                # a person on Telegram would.
                stop = asyncio.create_task(self._stop(chat_id, request))
                self._stops[chat_id] = stop
                stop.add_done_callback(lambda t: self._stops.pop(chat_id, None) if self._stops.get(chat_id) is t else None)
            raise

    async def _stop_done(self, chat_id: str) -> None:
        """A new message waits until the stopped turn has ended in Hermes:
        else the stop, or that turn's end, could hit the new one."""
        stop = self._stops.get(chat_id)
        if stop is not None:
            await asyncio.wait({stop}, timeout=STOP_SECONDS)

    async def _stop(self, chat_id: str, request: AgentRequest | None = None) -> None:
        try:
            async with asyncio.timeout(STOP_SECONDS):
                seq = await self._post(chat_id, "/stop", group=request)
                params = {"after": str(seq), "chat_id": chat_id}
                async with self._client.stream("GET", f"{self.base_url}/v1/events", params=params, headers=self._headers) as resp:
                    async for kind, data in sse_events(resp):
                        if kind == "turn.done" and json.loads(data).get("outcome") == "cancelled":
                            return
        except TimeoutError:
            log.warning("Hermes did not say that it stopped")
        except (AgentError, httpx.HTTPError, ValueError) as exc:
            log.warning("stop not delivered: %s", type(exc).__name__)

    async def aclose(self) -> None:
        await self._client.aclose()


def _heard(label: str) -> str | None:
    """Hermes shows a transcribed voice message as `🎙️ "words"`."""
    if not label.startswith("🎙"):
        return None
    words = label.lstrip("🎙\ufe0f ").strip()
    if len(words) >= 2 and words[0] in "\"“" and words[-1] in "\"”":
        words = words[1:-1]
    return words.strip() or None


class _Pieces:
    """Turns the channel's text events into deltas.

    Hermes shows a reply as previews that grow, then sends the finished piece.
    A tool in between starts a new piece; the turn loop keeps the text before
    a tool as a note. Two pieces with no tool between are one paragraph apart.
    """

    def __init__(self) -> None:
        self.earlier = ""  # finished pieces since the last tool
        self.current = ""  # what was shown of the piece being written
        self.finished = False

    def tool(self) -> None:
        self.earlier, self.current, self.finished = "", "", False

    def text(self, text: str, final: bool) -> list[AgentEvent]:
        text = text.lstrip("\n")
        out: list[AgentEvent] = []
        if self.finished:
            if not text.strip():
                return out
            self.earlier = self.earlier + self.current + "\n\n"
            self.current, self.finished = "", False
            out.append(TextDelta("\n\n"))
        if text.startswith(self.current):
            added = text[len(self.current):]
            if added:
                out.append(TextDelta(added))
        else:
            out.append(TextReplace(self.earlier + text))
        self.current = text
        self.finished = final
        return out
