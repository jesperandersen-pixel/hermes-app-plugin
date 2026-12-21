"""Adapter for Hermes Agent's OpenAI-compatible API server.

Written from Hermes Agent's public documentation for the API server (tag
v1.0.7) and NOT yet run against a real container. See server/README.md for the
list of assumptions.

One instance talks to one person's Hermes: its own base URL and bearer key.
"""

from __future__ import annotations

import base64
import json
from typing import AsyncIterator

import httpx

from .base import AgentAttachment, AgentError, AgentEvent, AgentRequest, TextDelta, ToolProgress

SESSION_PREFIX = "orbit-"


async def probe(base_url: str, api_key: str, client: httpx.AsyncClient | None = None) -> str | None:
    """Asks a Hermes API server for its model list with the key. Returns None
    when it answers as Hermes does, else why not: "unreachable",
    "wrong_key" or "not_hermes"."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(10.0), follow_redirects=False)
    try:
        r = await client.get(
            base_url.rstrip("/") + "/v1/models", headers={"Authorization": f"Bearer {api_key}"}
        )
    except (httpx.HTTPError, ValueError):
        return "unreachable"
    finally:
        if own:
            await client.aclose()
    if r.status_code in (401, 403):
        return "wrong_key"
    try:
        models = r.json().get("data") if r.status_code == 200 else None
    except ValueError:
        models = None
    return None if isinstance(models, list) and models else "not_hermes"


class HermesAgent:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "hermes-agent",
        attachments_agent_path: str | None = None,
        timeout: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ):
        self._url = base_url.rstrip("/") + "/v1/chat/completions"
        self._api_key = api_key
        self._model = model
        self._attachments_agent_path = attachments_agent_path
        # Long read timeout: tool calls can be slow. Hermes sends a keepalive
        # comment every 10 s, so a silent connection for a minute is dead.
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0, read=60.0)
        )

    def _content(self, request: AgentRequest) -> str | list[dict]:
        """Images go inline as data URLs. Hermes' API rejects other file
        types, so those are named in the text with the path where the agent
        opens them in its own container."""
        text = request.text
        images: list[AgentAttachment] = []
        for a in request.attachments:
            if a.media_type.startswith("image/"):
                images.append(a)
            elif a.agent_path:
                text += f"\n\n[Attached file: {a.filename} at {a.agent_path}]"
            elif self._attachments_agent_path:
                where = f"{self._attachments_agent_path.rstrip('/')}/{a.stored_name}"
                text += f"\n\n[Attached file: {a.filename} at {where}]"
            else:
                text += f"\n\n[Attached file: {a.filename} (not available to the agent)]"
        if not images:
            return text
        parts: list[dict] = [{"type": "text", "text": text}]
        for a in images:
            encoded = base64.b64encode(a.path.read_bytes()).decode()
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{a.media_type};base64,{encoded}"},
                }
            )
        return parts

    async def stream_reply(self, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "text/event-stream",
            # Hermes keeps the transcript for this id, so only the new message
            # is sent. One Orbit conversation is one Hermes session.
            "X-Hermes-Session-Id": SESSION_PREFIX + request.conversation_id,
        }
        body = {
            "model": self._model,
            "stream": True,
            "messages": [{"role": "user", "content": self._content(request)}],
        }
        try:
            async with self._client.stream("POST", self._url, json=body, headers=headers) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    raise _http_error(resp)
                finished = False
                async for event, data in _sse_events(resp):
                    if data == "[DONE]":
                        finished = True
                        break
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event == "hermes.tool.progress":
                        yield ToolProgress(_tool_label(payload))
                        continue
                    if event not in (None, "message"):
                        continue
                    for item in _chunk_events(payload):
                        yield item
                if not finished:
                    raise AgentError("agent_error", "Agent stream ended without [DONE]")
        except httpx.TimeoutException as exc:
            raise AgentError("agent_timeout", "Agent did not answer in time") from exc
        except httpx.HTTPError as exc:
            # Only the exception type: the message can contain the URL.
            raise AgentError("agent_unavailable", f"Agent connection failed ({type(exc).__name__})") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


def _chunk_events(payload: dict) -> list[AgentEvent]:
    """Turn one chat.completion.chunk into events, or raise on a failed turn."""
    events: list[AgentEvent] = []
    for choice in payload.get("choices") or []:
        text = (choice.get("delta") or {}).get("content")
        if text:
            events.append(TextDelta(text))
        reason = choice.get("finish_reason")
        # "stop" is success. "length" means the agent ran out of its iteration
        # budget but still answered; Hermes says to treat the text as usable.
        if reason == "cancelled":
            raise AgentError("agent_cancelled", "Agent turn was cancelled")
        if reason == "error":
            detail = (payload.get("error") or {}).get("message") or "unknown"
            raise AgentError("agent_error", f"Agent reported an error: {detail}"[:300])
    return events


def _tool_label(payload: dict) -> str:
    # The payload of hermes.tool.progress is not documented; take the first
    # likely field and fall back to a generic label.
    for key in ("label", "tool", "name", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value[:100]
    return "tool"


def _http_error(resp: httpx.Response) -> AgentError:
    status = resp.status_code
    if status in (401, 403):
        return AgentError("agent_misconfigured", f"Agent rejected the server's key (HTTP {status})")
    if status == 429:
        return AgentError("agent_busy", "Agent has too many concurrent runs")
    if status == 503:
        return AgentError("agent_unavailable", "Agent is not accepting work right now")
    return AgentError("agent_error", f"Agent answered HTTP {status}")


async def _sse_events(resp: httpx.Response) -> AsyncIterator[tuple[str | None, str]]:
    """Minimal SSE parser: yields (event name, data) per event. Comment lines
    (Hermes' `: keepalive`) are skipped."""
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
            data.append(line[5:].removeprefix(" "))
    if data:
        yield event, "\n".join(data)
