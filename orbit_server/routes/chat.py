"""Conversations, messages with a streamed reply, and attachments."""

from __future__ import annotations

import json
import logging
from typing import Annotated, AsyncIterator

import httpx
from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from starlette.datastructures import UploadFile

from .. import attachments as files
from ..chat import ChatService, Turn, load_messages
from ..db import Database, new_id, now_iso
from ..agents.hermes import SESSION_PREFIX, probe
from ..agent_files import UPLOADS
from ..deps import Auth
from ..errors import ApiError, not_found
from ..schemas import (
    AddAgent,
    AgentInfo,
    AgentList,
    Attachment,
    Conversation,
    ConversationPage,
    CreateConversation,
    RenameConversation,
    ErrorResponse,
    SearchHit,
    SearchResult,
    MessagePage,
    SendMessage,
)

router = APIRouter()
log = logging.getLogger("orbit.chat")

Limit = Annotated[int, Query(ge=1, le=100)]


def _own_conversation(db: Database, conversation_id: str, user_id: str):
    row = db.one("SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))
    if row is None:
        raise not_found("Conversation")
    return row


def _agent_filter(request: Request, user_id: str, agent: str | None, column: str = "agent_name") -> tuple[str, list]:
    """SQL for "only conversations with this one of my agents"."""
    if agent is None:
        return "", []
    name = request.app.state.agents.resolve(user_id, agent)
    return (f" AND {column} IS NULL", []) if name is None else (f" AND {column} = ?", [name])


@router.get("/agents", response_model=AgentList, tags=["chat"], summary="The agents I can talk to, my own first")
async def list_agents(auth: Auth, request: Request) -> AgentList:
    return AgentList(items=request.app.state.agents.describe(auth.user_id))


MAX_ADDED_AGENTS = 10
ADD_FAILURES = {
    "unreachable": "The server could not reach that address",
    "wrong_key": "The agent did not accept the key",
    "not_hermes": "The address did not answer like a Hermes API server",
}


@router.post(
    "/agents",
    response_model=AgentInfo,
    status_code=201,
    tags=["chat"],
    summary="Add a Hermes of my own as one more agent",
    responses={
        422: {"model": ErrorResponse, "description": "`agent_unreachable`, `agent_wrong_key`, `agent_not_hermes`"}
    },
)
async def add_agent(body: AddAgent, auth: Auth, request: Request) -> AgentInfo:
    """Points the server at a Hermes that already runs somewhere. Nothing is
    changed in it: the server only needs the address and key of its API
    server, and checks both before keeping them. The key is never returned.
    Anyone may add any address: the agent's own key is what protects it."""
    agents = request.app.state.agents
    try:
        url = httpx.URL(body.base_url.strip().rstrip("/"))
    except httpx.InvalidURL:
        url = None
    if url is None or url.scheme not in ("http", "https") or not url.host or url.userinfo:
        raise ApiError(422, "validation_error", "Give the address as http(s)://host:port")
    if len(agents.added_by(auth.user_id)) >= MAX_ADDED_AGENTS:
        raise ApiError(409, "too_many_agents", "Remove an agent before adding another")
    base_url = str(url.copy_with(query=None, fragment=None))
    failure = await request.app.state.agent_probe(base_url, body.api_key.strip())
    if failure:
        raise ApiError(422, f"agent_{failure}", ADD_FAILURES[failure])
    name = agents.add(auth.user_id, " ".join(body.title.split()), base_url, body.api_key.strip())
    return AgentInfo(**next(a for a in agents.describe(auth.user_id) if a["name"] == name))


@router.delete("/agents/{name}", status_code=204, tags=["chat"], summary="Remove an agent I added")
async def remove_agent(name: str, auth: Auth, request: Request) -> Response:
    """Forgets the address and key. The topics with it stay and can be read
    and deleted, but not continued. Nothing happens in the agent itself."""
    turn = request.app.state.chat.active_turn(auth.user_id)
    if turn is not None:
        raise ApiError(409, "response_in_progress", "Stop the reply before removing the agent")
    await request.app.state.agents.remove(auth.user_id, name)
    return Response(status_code=204)


# --- Conversations ----------------------------------------------------------


@router.post(
    "/conversations",
    response_model=Conversation,
    status_code=201,
    tags=["chat"],
    summary="Start a conversation",
)
async def create_conversation(body: CreateConversation, auth: Auth, request: Request) -> Conversation:
    db: Database = request.app.state.db
    conversation_id, now = new_id(), now_iso()
    agent = request.app.state.agents.resolve(auth.user_id, body.agent)
    db.execute(
        "INSERT INTO conversations (id, user_id, title, agent_name, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (conversation_id, auth.user_id, body.title, agent, now, now),
    )
    return Conversation.from_row(_own_conversation(db, conversation_id, auth.user_id))


@router.get(
    "/conversations",
    response_model=ConversationPage,
    tags=["chat"],
    summary="My conversations, most recently active first",
)
async def list_conversations(
    auth: Auth,
    request: Request,
    limit: Limit = 30,
    cursor: str | None = None,
    agent: Annotated[str | None, Query(max_length=80, description="Only those with this one of my agents.")] = None,
) -> ConversationPage:
    db: Database = request.app.state.db
    where, extra = _agent_filter(request, auth.user_id, agent)
    params: list = [auth.user_id, *extra]
    if cursor:
        updated_at, _, last_id = cursor.partition("~")
        where += " AND (updated_at, id) < (?, ?)"
        params += [updated_at, last_id]
    rows = db.all(
        f"SELECT * FROM conversations WHERE user_id = ?{where} ORDER BY updated_at DESC, id DESC LIMIT ?",
        (*params, limit + 1),
    )
    page = rows[:limit]
    more = len(rows) > limit
    return ConversationPage(
        items=[Conversation.from_row(r) for r in page],
        next_cursor=f"{page[-1]['updated_at']}~{page[-1]['id']}" if more else None,
    )


def _snippet(text: str, needle: str, width: int = 70) -> str:
    at = text.casefold().find(needle)
    if at < 0:
        return text[: width * 2].strip()
    start, end = max(0, at - width), min(len(text), at + len(needle) + width)
    piece = " ".join(text[start:end].split())
    return ("…" if start > 0 else "") + piece + ("…" if end < len(text) else "")


@router.get(
    "/search",
    response_model=SearchResult,
    tags=["chat"],
    summary="Search my topics' titles and messages, newest first",
)
async def search(
    auth: Auth,
    request: Request,
    q: Annotated[str, Query(min_length=2, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=100)] = 40,
    agent: Annotated[str | None, Query(max_length=80, description="Only topics with this one of my agents.")] = None,
) -> SearchResult:
    db: Database = request.app.state.db
    only, extra = _agent_filter(request, auth.user_id, agent, "c.agent_name")
    needle = " ".join(q.split()).casefold()
    if len(needle) < 2:
        raise ApiError(422, "validation_error", "Search for at least two characters")
    hits: list[SearchHit] = []
    for row in db.all(
        "SELECT m.id, m.role, m.content, m.created_at, c.id AS cid, c.title FROM messages m"
        " JOIN conversations c ON c.id = m.conversation_id"
        " WHERE m.user_id = ? AND c.user_id = ? AND m.status = 'complete' AND instr(fold(m.content), ?) > 0"
        f"{only} ORDER BY m.seq DESC LIMIT ?",
        (auth.user_id, auth.user_id, needle, *extra, limit),
    ):
        hits.append(
            SearchHit(
                conversation_id=row["cid"],
                conversation_title=row["title"],
                message_id=row["id"],
                role=row["role"],
                snippet=_snippet(row["content"], needle),
                created_at=row["created_at"],
            )
        )
    found = {h.conversation_id for h in hits}
    for row in db.all(
        "SELECT * FROM conversations c WHERE user_id = ? AND instr(fold(coalesce(title, '')), ?) > 0"
        f"{only} ORDER BY updated_at DESC LIMIT ?",
        (auth.user_id, needle, *extra, limit),
    ):
        if row["id"] not in found:
            hits.append(
                SearchHit(
                    conversation_id=row["id"],
                    conversation_title=row["title"],
                    message_id=None,
                    role=None,
                    snippet=row["title"] or "",
                    created_at=row["updated_at"],
                )
            )
    return SearchResult(items=hits)


@router.get(
    "/conversations/{conversation_id}", response_model=Conversation, tags=["chat"], summary="One conversation"
)
async def get_conversation(conversation_id: str, auth: Auth, request: Request) -> Conversation:
    return Conversation.from_row(_own_conversation(request.app.state.db, conversation_id, auth.user_id))


@router.patch(
    "/conversations/{conversation_id}", response_model=Conversation, tags=["chat"], summary="Rename a conversation"
)
async def rename_conversation(
    conversation_id: str, body: RenameConversation, auth: Auth, request: Request
) -> Conversation:
    db: Database = request.app.state.db
    _own_conversation(db, conversation_id, auth.user_id)
    db.execute(
        "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
        (body.title.strip() or None, conversation_id, auth.user_id),
    )
    return Conversation.from_row(_own_conversation(db, conversation_id, auth.user_id))


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
    tags=["chat"],
    summary="Delete a conversation, its messages and pictures",
    responses={409: {"model": ErrorResponse, "description": "`response_in_progress`: stop the reply first"}},
)
async def delete_conversation(conversation_id: str, auth: Auth, request: Request) -> Response:
    """Removes the conversation here and, where the server can reach the
    person's container, Hermes' own session for it, so the agent cannot find
    it again in its session search either. What the agent chose to remember
    stays in its memory, where the person can see and remove it."""
    db: Database = request.app.state.db
    with_agent = _own_conversation(db, conversation_id, auth.user_id)["agent_name"]
    turn = request.app.state.chat.active_turn(auth.user_id)
    if turn is not None and turn.conversation_id == conversation_id:
        raise ApiError(409, "response_in_progress", "Stop the reply before deleting the conversation")
    agents = request.app.state.agents
    agent_name = with_agent or agents.own_name(auth.user_id)
    channel = agents.channels().get(agent_name)
    # The agent's own name for the chat: the topic's id, or the channel
    # chat its messages arrive in ("home"), unless someone else shares it.
    chat_id = db.scalar(
        "SELECT chat_id FROM agent_homes WHERE conversation_id = ? AND user_id = ?", (conversation_id, auth.user_id)
    )
    if chat_id is not None and db.scalar(
        "SELECT COUNT(*) FROM agent_homes WHERE agent_name = ? AND chat_id = ? AND user_id != ?",
        (agent_name, chat_id, auth.user_id),
    ):
        channel = None
    folder = request.app.state.settings.attachments_dir / auth.user_id
    with db.transaction():
        stored = db.all(
            "SELECT a.id, a.stored_name, a.media_type, m.role FROM attachments a JOIN messages m ON m.id = a.message_id"
            " WHERE m.conversation_id = ? AND a.user_id = ?",
            (conversation_id, auth.user_id),
        )
        db.execute(
            "DELETE FROM attachments WHERE user_id = ? AND message_id IN"
            " (SELECT id FROM messages WHERE conversation_id = ?)",
            (auth.user_id, conversation_id),
        )
        db.execute("DELETE FROM messages WHERE conversation_id = ? AND user_id = ?", (conversation_id, auth.user_id))
        db.execute("DELETE FROM agent_homes WHERE conversation_id = ? AND user_id = ?", (conversation_id, auth.user_id))
        db.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, auth.user_id))
    for row in stored:
        (folder / row["stored_name"]).unlink(missing_ok=True)
    if channel is not None:
        try:
            if not await channel.forget(chat_id or conversation_id):
                log.info("agent kept its session for %s", conversation_id)
        except httpx.HTTPError as exc:
            log.info("agent session not deleted: %s", type(exc).__name__)
    try:
        box = request.app.state.agents.container_for(auth.user_id, with_agent)
        await box.hermes("sessions", "delete", "--yes", SESSION_PREFIX + conversation_id, timeout=30)
    except ApiError as exc:
        # Not reachable, or Hermes never saw the conversation. Ours is gone.
        log.info("hermes session not deleted: %s", exc.code)
    else:
        # The copies of the files sent from the app go too. Files the agent
        # made itself are its own, like everything else in its home.
        for row in stored:
            if row["role"] == "user" and not row["media_type"].startswith("image/"):
                try:
                    await box.remove_upload(f"{UPLOADS}/{row['id'][:12]}")
                except ApiError as exc:
                    log.info("upload copy not removed: %s", exc.code)
    return Response(status_code=204)


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=MessagePage,
    tags=["chat"],
    summary="History, newest first",
)
async def list_messages(
    conversation_id: str, auth: Auth, request: Request, limit: Limit = 50, cursor: str | None = None
) -> MessagePage:
    db: Database = request.app.state.db
    _own_conversation(db, conversation_id, auth.user_id)
    before = None
    if cursor is not None:
        if not cursor.isdigit():
            raise ApiError(422, "validation_error", "Invalid cursor")
        before = int(cursor)
    rows = db.all(
        "SELECT * FROM messages WHERE conversation_id = ? AND user_id = ? AND (? IS NULL OR seq < ?)"
        " ORDER BY seq DESC LIMIT ?",
        (conversation_id, auth.user_id, before, before, limit + 1),
    )
    page = rows[:limit]
    return MessagePage(
        items=load_messages(db, page),
        next_cursor=str(page[-1]["seq"]) if len(rows) > limit else None,
    )


# --- Sending a message ------------------------------------------------------


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _event_stream(turn: Turn, keepalive: float) -> AsyncIterator[str]:
    async for item in turn.stream(keepalive):
        yield ": keepalive\n\n" if item is None else _sse(*item)


_STREAM_DOC = {
    200: {
        "description": (
            "Server-Sent Events. Events, in order: `turn.started` (the saved user message and the "
            "empty assistant message), any number of `delta` (`{\"text\": ...}`) and `tool` "
            "(`{\"label\": ...}`), then exactly one of `turn.completed` or `turn.failed`. "
            "Lines starting with `:` are keepalives. See docs/api.md."
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    409: {"model": ErrorResponse, "description": "`response_in_progress`: a reply is already being written"},
}


@router.post(
    "/conversations/{conversation_id}/messages",
    tags=["chat"],
    summary="Send a message and stream the agent's reply",
    responses=_STREAM_DOC,
    response_class=StreamingResponse,
)
async def send_message(conversation_id: str, body: SendMessage, auth: Auth, request: Request):
    chat: ChatService = request.app.state.chat
    turn = chat.start_turn(auth.user_id, conversation_id, body.text, body.attachment_ids, body.voice)
    turn.attach()
    return StreamingResponse(
        _event_stream(turn, request.app.state.settings.sse_keepalive_seconds),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/conversations/{conversation_id}/cancel",
    status_code=204,
    tags=["chat"],
    summary="Stop the reply that is being written",
)
async def cancel_reply(conversation_id: str, auth: Auth, request: Request) -> Response:
    _own_conversation(request.app.state.db, conversation_id, auth.user_id)
    request.app.state.chat.cancel(auth.user_id, conversation_id)
    return Response(status_code=204)


# --- Attachments ------------------------------------------------------------

_UPLOAD_DOC = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def _own_attachment(db: Database, attachment_id: str, user_id: str):
    row = db.one("SELECT * FROM attachments WHERE id = ? AND user_id = ?", (attachment_id, user_id))
    if row is None:
        raise not_found("Attachment")
    room = db.scalar("SELECT room_id FROM room_media WHERE attachment_id = ?", (attachment_id,))
    if room and db.one("SELECT 1 FROM rooms r JOIN staff_members m ON m.staff_id = r.staff_id AND m.user_id = ?"
                       " AND m.removed_at IS NULL WHERE r.id = ?", (user_id, room)) is None:
        raise not_found("Attachment")  # sent in a staff the person has left
    return row


@router.post(
    "/attachments",
    response_model=Attachment,
    status_code=201,
    tags=["attachments"],
    summary="Upload a file to attach to the next message",
    openapi_extra=_UPLOAD_DOC,
)
async def upload_attachment(auth: Auth, request: Request) -> Attachment:
    settings = request.app.state.settings
    db: Database = request.app.state.db
    # Refuse an oversized body before reading it. The slack covers the
    # multipart framing around the file.
    length = request.headers.get("content-length")
    if length is None or not length.isdigit():
        raise ApiError(411, "length_required", "Content-Length is required for uploads")
    if int(length) > settings.max_attachment_bytes + 64 * 1024:
        raise ApiError(
            413, "attachment_too_large", f"Attachments can be at most {settings.max_attachment_bytes} bytes"
        )
    try:
        form = await request.form(max_files=1, max_fields=1)
    except Exception:
        raise ApiError(400, "bad_request", "Expected a multipart form with one file") from None
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise ApiError(422, "validation_error", "Form field 'file' is missing")
    data = await upload.read()
    media_type = files.check_upload(
        data, upload.content_type, settings.allowed_attachment_types, settings.max_attachment_bytes, upload.filename
    )
    attachment_id = new_id()
    stored_name, sha256 = files.store(settings.attachments_dir, auth.user_id, attachment_id, media_type, data)
    db.execute(
        "INSERT INTO attachments (id, user_id, filename, media_type, size_bytes, sha256, stored_name, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            attachment_id,
            auth.user_id,
            files.clean_filename(upload.filename),
            media_type,
            len(data),
            sha256,
            stored_name,
            now_iso(),
        ),
    )
    return Attachment.from_row(_own_attachment(db, attachment_id, auth.user_id))


@router.get(
    "/attachments/{attachment_id}", response_model=Attachment, tags=["attachments"], summary="Attachment details"
)
async def get_attachment(attachment_id: str, auth: Auth, request: Request) -> Attachment:
    return Attachment.from_row(_own_attachment(request.app.state.db, attachment_id, auth.user_id))


@router.get(
    "/attachments/{attachment_id}/content",
    tags=["attachments"],
    summary="Download the file",
    response_class=FileResponse,
    responses={200: {"content": {"application/octet-stream": {}}, "description": "The file's bytes"}},
)
async def get_attachment_content(attachment_id: str, auth: Auth, request: Request) -> FileResponse:
    row = _own_attachment(request.app.state.db, attachment_id, auth.user_id)
    path = request.app.state.settings.attachments_dir / auth.user_id / row["stored_name"]
    if not path.is_file():
        raise not_found("Attachment")
    return FileResponse(
        path,
        media_type=row["media_type"],
        filename=row["filename"],
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"},
    )
