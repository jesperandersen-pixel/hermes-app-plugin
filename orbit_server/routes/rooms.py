"""Rooms and the staff library (features "rooms" and "library"). With a
feature off, its routes answer 404, as if they were not there, and the app
asks GET /v1/capabilities what the agent can do."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..deps import Auth
from ..errors import ApiError, not_found
from ..library import Library, LibraryError, summary
from ..rooms import RoomService

router = APIRouter(tags=["rooms"])


def _rooms(request: Request) -> RoomService:
    rooms: RoomService = request.app.state.rooms
    if not rooms.enabled:
        raise not_found()
    return rooms


def _library(request: Request) -> Library:
    settings = request.app.state.settings
    if "library" not in settings.features or settings.library_dir is None:
        raise not_found()
    return Library(settings.library_dir)


def _staff_of(request: Request, auth, staff_id: str) -> str:
    """The staff, if the person is in it."""
    if request.app.state.rooms.membership(auth.user_id, staff_id) is None:
        raise not_found("Staff")
    return staff_id


@router.get("/capabilities", summary="What this agent's app API can do")
async def capabilities(request: Request, auth: Auth) -> dict:
    settings = request.app.state.settings
    features = sorted(f for f in settings.features if f != "library" or settings.library_dir is not None)
    return {"version": __version__, "features": features, "scope": auth.user["scope"]}


@router.get("/staffs", summary="The staffs I am in")
async def staffs(request: Request, auth: Auth) -> list[dict]:
    rooms = _rooms(request)
    return [
        {"id": s["id"], "name": s["name"], "role": s["role"],
         "members": [{"id": m["id"], "name": m["name"], "role": m["role"]} for m in rooms.members(s["id"])]}
        for s in rooms.staffs_of(auth.user_id)
    ]


def _room(r) -> dict:
    return {"id": r["id"], "staff_id": r["staff_id"], "title": r["title"], "match_id": r["match_id"],
            "kind": "direct" if r["member_id"] else "staff",
            "created_at": r["created_at"], "updated_at": r["updated_at"]}


@router.get("/rooms", summary="The rooms of my staffs")
async def list_rooms(request: Request, auth: Auth) -> list[dict]:
    return [_room(r) for r in _rooms(request).rooms_of(auth.user_id)]


class CreateRoom(BaseModel):
    staff_id: str
    title: str = Field(min_length=1, max_length=200)
    match_id: str | None = Field(default=None, max_length=100)


@router.get("/staffs/{staff_id}/direct", summary="My own conversation with the agent in this staff")
async def direct_room(staff_id: str, request: Request, auth: Auth) -> dict:
    return _room(_rooms(request).direct(auth.user_id, staff_id))


@router.post("/rooms", status_code=201, summary="A new room for one of my staffs")
async def create_room(body: CreateRoom, request: Request, auth: Auth) -> dict:
    rooms = _rooms(request)
    _staff_of(request, auth, body.staff_id)
    room_id = rooms.add_room(body.staff_id, body.title, body.match_id)
    return _room(rooms.room_for(auth.user_id, room_id))


@router.get("/rooms/{room_id}", summary="One room")
async def get_room(room_id: str, request: Request, auth: Auth) -> dict:
    return _room(_rooms(request).room_for(auth.user_id, room_id))


@router.get("/rooms/{room_id}/messages", summary="Messages with rev > after, oldest first")
async def room_messages(
    room_id: str, request: Request, auth: Auth,
    after: Annotated[int, Query(ge=0)] = 0, limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> dict:
    rooms = _rooms(request)
    rooms.room_for(auth.user_id, room_id)
    items = rooms.messages_after(room_id, after, limit)
    return {"items": items, "rev": items[-1]["rev"] if items else after}


class RoomPost(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    idempotency_key: str = Field(min_length=1, max_length=100)
    to_agent: bool = False
    shared: dict[str, Any] | None = None


@router.post("/rooms/{room_id}/messages", summary="Say something in the room")
async def post_message(room_id: str, body: RoomPost, request: Request, auth: Auth):
    from fastapi.responses import JSONResponse

    message, new = _rooms(request).post(
        auth.user_id, room_id, body.text, body.idempotency_key, to_agent=body.to_agent, shared=body.shared
    )
    return JSONResponse(message, status_code=201 if new else 200)


@router.get("/rooms/{room_id}/events", summary="Server-sent events: messages with rev > after, then live")
async def room_events(
    room_id: str, request: Request, auth: Auth, after: Annotated[int, Query(ge=0)] = 0
):
    rooms = _rooms(request)
    room = rooms.room_for(auth.user_id, room_id)
    db = request.app.state.db
    user_id, device_id = auth.user_id, auth.device["id"]

    def still_allowed() -> bool:
        if db.one("SELECT 1 FROM devices WHERE id = ? AND revoked_at IS NULL", (device_id,)) is None:
            return False
        if db.one("SELECT 1 FROM users WHERE id = ? AND disabled_at IS NULL", (user_id,)) is None:
            return False
        return rooms.membership(user_id, room["staff_id"]) is not None

    return StreamingResponse(
        rooms.stream(room_id, after, still_allowed, request.app.state.settings.sse_keepalive_seconds),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---- library


def _library_error(exc: LibraryError) -> ApiError:
    return ApiError(409 if exc.code == "version_conflict" else 422, exc.code, exc.message)


@router.get("/library", tags=["library"], summary="The newest version of each item in a staff's library")
async def library_items(request: Request, auth: Auth, staff_id: str) -> list[dict]:
    library = _library(request)
    items = library.items(_staff_of(request, auth, staff_id))
    for item in items:  # which picture it has now, so an app fetches only new ones
        image = library.image(staff_id, item["id"])
        item["image"] = image[2] if image else None
    return items


@router.get("/library/{staff_id}/{item}/image", tags=["library"], summary="The item's picture", response_class=Response)
async def library_image(staff_id: str, item: str, request: Request, auth: Auth) -> Response:
    library = _library(request)
    try:
        found = library.image(_staff_of(request, auth, staff_id), item)
    except LibraryError:
        found = None
    if found is None:
        raise not_found("Image")
    return Response(found[0], media_type=found[1], headers={
        "ETag": f'"{found[2]}"', "Cache-Control": "private, no-cache", "X-Content-Type-Options": "nosniff"})


@router.get("/library/{staff_id}/{item}", tags=["library"], summary="An item, newest version")
async def library_item(staff_id: str, item: str, request: Request, auth: Auth) -> dict:
    library = _library(request)
    try:
        found = library.get(_staff_of(request, auth, staff_id), item)
    except LibraryError:
        found = None
    if found is None:
        raise not_found("Item")
    return found


@router.get("/library/{staff_id}/{item}/versions", tags=["library"], summary="Every version of an item")
async def library_versions(staff_id: str, item: str, request: Request, auth: Auth) -> list[dict]:
    library = _library(request)
    try:
        found = library.versions(_staff_of(request, auth, staff_id), item)
    except LibraryError:
        found = []
    if not found:
        raise not_found("Item")
    return [summary(v) for v in found]


@router.get("/library/{staff_id}/{item}/versions/{version}", tags=["library"], summary="One version")
async def library_version(staff_id: str, item: str, version: int, request: Request, auth: Auth) -> dict:
    library = _library(request)
    try:
        found = library.get(_staff_of(request, auth, staff_id), item, version)
    except LibraryError:
        found = None
    if found is None:
        raise not_found("Version")
    return found


class Decision(BaseModel):
    item: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(max_length=20_000)
    data: dict[str, Any] | None = None
    match_id: str | None = Field(default=None, max_length=100)
    based_on: dict[str, Any] | None = None
    # The version the person saw: of two who adopt at once, one wins.
    expected_version: int = Field(ge=0)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/rooms/{room_id}/decisions", status_code=201, tags=["library"],
             summary="Adopt a decision: a new version in the staff's library and a line in the room")
async def adopt(room_id: str, body: Decision, request: Request, auth: Auth) -> dict:
    rooms = _rooms(request)
    library = _library(request)
    room = rooms.room_for(auth.user_id, room_id)
    earlier = rooms.by_key(auth.user_id, room_id, body.idempotency_key)
    if earlier is not None and earlier["decision_id"]:
        # Sent again after a lost answer: the decision is already made.
        item, _, number = earlier["decision_id"].rpartition("@")
        return {"decision": summary(library.get(room["staff_id"], item, int(number))), "message": earlier}
    try:
        version = library.put(
            room["staff_id"], body.item, kind="decision", title=body.title, body=body.body, data=body.data,
            source=f"Besluttet i rummet «{room['title']}»", created_by=auth.user["name"],
            match_id=body.match_id or room["match_id"], based_on=body.based_on,
            expected_version=body.expected_version,
        )
    except LibraryError as exc:
        raise _library_error(exc) from None
    message = rooms.note_decision(auth.user_id, room_id, version, body.idempotency_key)
    return {"decision": summary(version), "message": message}
