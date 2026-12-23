"""The interface between the server and one person's agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Protocol


@dataclass(frozen=True)
class AgentAttachment:
    filename: str
    media_type: str
    path: Path  # where the server stored the file
    stored_name: str  # file name inside the user's attachment folder
    attachment_id: str = ""
    agent_path: str | None = None  # where the agent finds it in its container


@dataclass(frozen=True)
class AgentRequest:
    user_id: str
    conversation_id: str
    text: str
    attachments: list[AgentAttachment] = field(default_factory=list)
    # The chat the agent knows this conversation by, when not its id (the
    # app channel's "home" chat, where scheduled tasks write).
    chat_id: str | None = None
    # The one attachment is a voice message for the agent to hear.
    voice: bool = False
    # A room: several people in one Hermes session ("group"). Hermes puts the
    # sender's name in front of the message itself. `channel_context` is what
    # was said in the room since the agent last spoke, not addressed to it
    # (Hermes' own MessageEvent.channel_context, as Discord's backfill).
    chat_type: str = "dm"
    sender_id: str | None = None
    sender_name: str | None = None
    channel_context: str | None = None


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolProgress:
    """The agent started using a tool. Shown as activity, not saved as text."""

    label: str


@dataclass(frozen=True)
class TextReplace:
    """The text since the last tool is this, not what the deltas added up to
    (the agent rewrote what it had shown as a preview)."""

    text: str


@dataclass(frozen=True)
class Heard:
    """What the agent heard in a voice message."""

    text: str


@dataclass(frozen=True)
class FileOut:
    """A file the agent sent with its reply."""

    filename: str
    data: bytes


@dataclass(frozen=True)
class FileLost:
    """A file the agent sent that could not be fetched: "file_too_large" or
    "file_unavailable"."""

    filename: str
    code: str


AgentEvent = TextDelta | ToolProgress | TextReplace | Heard | FileOut | FileLost


class AgentError(Exception):
    """A failed turn. `code` reaches the app; `message` is for logs and must
    not contain anything secret."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class Agent(Protocol):
    def stream_reply(self, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        """Yield the reply to one user message as it is produced.

        The agent keeps the conversation's history itself, keyed by
        `request.conversation_id`; the server sends only the new message.
        Raises AgentError when the turn fails.
        """
        ...

    async def aclose(self) -> None: ...
