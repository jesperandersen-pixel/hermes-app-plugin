"""A stand-in agent for tests and local development. No model, no network."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

from .base import AgentError, AgentEvent, AgentRequest, TextDelta, ToolProgress


class FakeAgent:
    """Echoes the message back word by word.

    `gate`, when given, is awaited after the first word, so a test can hold a
    reply open. A message starting with "/fail" raises an AgentError, and
    "/tool" emits a tool-progress event first.
    """

    def __init__(self, delay: float = 0.02, gate: asyncio.Event | None = None):
        self.delay = delay
        self.gate = gate
        self.requests: list[AgentRequest] = []

    async def stream_reply(self, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        self.requests.append(request)
        if request.text.startswith("/fail"):
            raise AgentError("agent_error", "The fake agent was asked to fail")
        if request.text.startswith("/tool"):
            yield ToolProgress("terminal")
        if request.text.startswith("/note"):
            yield TextDelta("Jeg kigger lige efter.")
            yield ToolProgress("terminal")
        if request.text.startswith("/noteonly"):
            return
        reply = f"Du skrev: {request.text}"
        if request.attachments:
            names = ", ".join(a.filename for a in request.attachments)
            reply += f" (vedhæftet: {names})"
        words = reply.split(" ")
        for i, word in enumerate(words):
            yield TextDelta(word if i == 0 else " " + word)
            if i == 0 and self.gate is not None:
                await self.gate.wait()
            if self.delay:
                await asyncio.sleep(self.delay)

    async def aclose(self) -> None:
        return None
