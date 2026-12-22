"""Request and response shapes. These generate the OpenAPI document."""

from __future__ import annotations

import json
import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

AgeTier = Literal["minor", "adult"]
Role = Literal["member", "admin"]
MessageStatus = Literal["complete", "streaming", "failed", "cancelled"]
ApprovalKind = Literal["mcp_access", "scheduled_job"]
ApprovalStatus = Literal["pending", "approved", "rejected", "cancelled"]


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[dict] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    status: Literal["ok"]
    server_version: str
    api_version: str


class User(BaseModel):
    id: str
    name: str
    age_tier: AgeTier
    role: Role
    created_at: str
    disabled: bool = False

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "User":
        return cls(
            id=row["id"],
            name=row["name"],
            age_tier=row["age_tier"],
            role=row["role"],
            created_at=row["created_at"],
            disabled=row["disabled_at"] is not None,
        )


class AdminUser(User):
    agent_name: str | None = None


class Device(BaseModel):
    id: str
    name: str
    created_at: str
    last_seen_at: str | None
    revoked: bool
    current: bool = False

    @classmethod
    def from_row(cls, row: sqlite3.Row, current_id: str | None = None) -> "Device":
        return cls(
            id=row["id"],
            name=row["name"],
            created_at=row["created_at"],
            last_seen_at=row["last_seen_at"],
            revoked=row["revoked_at"] is not None,
            current=row["id"] == current_id,
        )


class Me(BaseModel):
    user: User
    device: Device


class CreateUser(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    age_tier: AgeTier
    role: Role = "member"


class PairingCode(BaseModel):
    code: str = Field(description="Shown once. Typed into the app on the new device.")
    expires_at: str
    user_id: str
    pairing_uri: str | None = Field(
        default=None,
        description="Present when the server runs the VPN. Shown as a QR code: it carries the code "
        "and the device's VPN key, so the app can connect and pair in one step. Treat it as a secret.",
    )


class CreatedUser(BaseModel):
    user: AdminUser
    pairing: PairingCode


class ClaimPairing(BaseModel):
    code: str = Field(min_length=1, max_length=32)
    device_name: str = Field(min_length=1, max_length=80)


class PairingResult(BaseModel):
    token: str = Field(description="Device token. Returned only here; store it in the Keychain.")
    user: User
    device: Device


class SetAgent(BaseModel):
    agent_name: str = Field(min_length=1, max_length=80)


class SetPushToken(BaseModel):
    push_token: str | None = Field(default=None, max_length=400)
    # The app's bundle id, when it is another app than the relay's own.
    topic: str | None = Field(default=None, max_length=200)


class CreateConversation(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    agent: str | None = Field(
        default=None, max_length=80, description="One of my agents from GET /agents. Default: my own."
    )


class AgentInfo(BaseModel):
    name: str
    title: str | None = Field(description="Shown for an extra agent. Null for my own: the app has my name for it.")
    own: bool
    manageable: bool = Field(description="False when the pages about the agent (GET /agent/...) are not offered.")
    removable: bool = Field(default=False, description="True for an agent I added myself (DELETE /agents/{name}).")


class AddAgent(BaseModel):
    title: str = Field(min_length=1, max_length=40, description="What I call it.")
    base_url: str = Field(min_length=8, max_length=300, description="Address of its Hermes API server.")
    api_key: str = Field(min_length=1, max_length=500, description="The API server's key.")


class AgentList(BaseModel):
    items: list[AgentInfo]


class RenameConversation(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class Conversation(BaseModel):
    id: str
    title: str | None
    agent: str | None = Field(default=None, description="Name of the extra agent it is with. Null: my own agent.")
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Conversation":
        return cls(
            id=row["id"],
            title=row["title"],
            agent=row["agent_name"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class ConversationPage(BaseModel):
    items: list[Conversation]
    next_cursor: str | None = Field(description="Pass as `cursor` to get the next page; null at the end.")


class SearchHit(BaseModel):
    conversation_id: str
    conversation_title: str | None
    message_id: str | None = Field(description="Null when only the topic's title matched.")
    role: Literal["user", "assistant"] | None
    snippet: str = Field(description="The words around the match.")
    created_at: str


class SearchResult(BaseModel):
    items: list[SearchHit]


class Attachment(BaseModel):
    id: str
    filename: str
    media_type: str
    size_bytes: int
    created_at: str
    message_id: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Attachment":
        return cls(
            id=row["id"],
            filename=row["filename"],
            media_type=row["media_type"],
            size_bytes=row["size_bytes"],
            created_at=row["created_at"],
            message_id=row["message_id"],
        )


class Message(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    status: MessageStatus
    error_code: str | None = None
    created_at: str
    attachments: list[Attachment] = []


class MessagePage(BaseModel):
    items: list[Message] = Field(description="Newest first.")
    next_cursor: str | None = Field(description="Pass as `cursor` to get older messages; null at the start.")


class SendMessage(BaseModel):
    text: str = Field(default="", description="May be empty when attachments are sent.")
    attachment_ids: list[str] = []
    voice: bool = Field(
        default=False,
        description="The one attachment is a recorded voice message: the agent hears it and writes back.",
    )


class CreateApproval(BaseModel):
    kind: ApprovalKind
    title: str = Field(min_length=1, max_length=200)
    details: dict = Field(default_factory=dict, description="Free-form description of what is asked for.")


class Decision(BaseModel):
    note: str | None = Field(default=None, max_length=500)


class Approval(BaseModel):
    id: str
    requester_id: str
    requester_name: str
    kind: ApprovalKind
    title: str
    details: dict
    status: ApprovalStatus
    auto_approved: bool
    decided_by: str | None
    decided_at: str | None
    decision_note: str | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Approval":
        return cls(
            id=row["id"],
            requester_id=row["requester_id"],
            requester_name=row["requester_name"],
            kind=row["kind"],
            title=row["title"],
            details=json.loads(row["details"]),
            status=row["status"],
            auto_approved=bool(row["auto_approved"]),
            decided_by=row["decided_by"],
            decided_at=row["decided_at"],
            decision_note=row["decision_note"],
            created_at=row["created_at"],
        )


class ApprovalList(BaseModel):
    items: list[Approval]
