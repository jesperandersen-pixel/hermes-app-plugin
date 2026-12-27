"""Rooms and the staff library (features "rooms" and "library"). With a
feature off, its routes answer 404, as if they were not there, and the app
asks GET /v1/capabilities what the agent can do."""

from __future__ import annotations

import asyncio
import base64
import binascii
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..deps import Auth
from ..errors import ApiError, not_found
from ..find import Find
from ..library import Library, LibraryError, summary
from ..rooms import MAX_SENT_BYTES, ROOM_FILE_TYPES, RoomService, in_words

router = APIRouter(tags=["rooms"])
FILES_NOTE = "1: the app shows files and `issues` itself. Without it they are said in the text."
TEST_DELAY = 10  # seconds, to lock the phone in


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
    out = {"version": __version__, "features": features, "scope": auth.user["scope"]}
    if "rooms" in features:
        out["stop"] = True  # POST /rooms/{id}/stop (0.16.0)
        out["reply_alerts"] = True  # my own answers, told to my phones (0.20.0)
    if "files" in features:  # the rules the server holds an upload to
        out["files"] = {"types": list(ROOM_FILE_TYPES), "max_bytes": settings.max_attachment_bytes,
                        "max_message_bytes": MAX_SENT_BYTES, "max_count": settings.max_attachments_per_message}
    return out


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
    files: Annotated[int, Query(description=FILES_NOTE)] = 0,
) -> dict:
    rooms = _rooms(request)
    rooms.room_for(auth.user_id, room_id)
    items = rooms.messages_after(room_id, after, limit)
    if not files:
        items = [in_words(m) for m in items]
    return {"items": items, "rev": items[-1]["rev"] if items else after}


class RoomPost(BaseModel):
    text: str = Field(default="", max_length=20_000)
    idempotency_key: str = Field(min_length=1, max_length=100)
    to_agent: bool = False
    shared: dict[str, Any] | None = None
    # The message this one answers, in the same room.
    reply_to: str | None = Field(default=None, max_length=100)
    # Who the person saw would get it: refused when the staff has changed.
    audience: list[str] | None = Field(default=None, max_length=100)
    # A voice note, photos or PDF files from POST /attachments, in a direct room only.
    attachments: list[str] | None = Field(default=None, max_length=20)


@router.post("/rooms/{room_id}/messages", summary="Say something in the room")
async def post_message(room_id: str, body: RoomPost, request: Request, auth: Auth):
    from fastapi.responses import JSONResponse

    message, new = _rooms(request).post(
        auth.user_id, room_id, body.text, body.idempotency_key, to_agent=body.to_agent, shared=body.shared,
        reply_to=body.reply_to, audience=body.audience, attachments=body.attachments
    )
    return JSONResponse(message, status_code=201 if new else 200)


@router.get("/rooms/{room_id}/events", summary="Server-sent events: messages with rev > after, then live")
async def room_events(
    room_id: str, request: Request, auth: Auth, after: Annotated[int, Query(ge=0)] = 0,
    files: Annotated[int, Query(description=FILES_NOTE)] = 0,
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
        rooms.stream(room_id, after, still_allowed, request.app.state.settings.sse_keepalive_seconds, user_id,
                     files_known=bool(files)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class StopReply(BaseModel):
    # The reply being written, so that a late tap never stops the next one.
    message_id: str = Field(min_length=1, max_length=100)


class SeenRev(BaseModel):
    rev: int = Field(ge=0)


@router.put("/rooms/{room_id}/seen", summary="How far I have had this room on my screen; it never goes back")
async def room_seen(room_id: str, body: SeenRev, request: Request, auth: Auth) -> dict:
    rooms = _rooms(request)
    rooms.room_for(auth.user_id, room_id)
    return {"seen": rooms.seen(room_id, auth.user_id, body.rev)}


@router.get("/staffs/{staff_id}/reply-alerts", tags=["alerts"],
            summary="Whether my phones are told when my own answer from the agent is ready")
async def reply_alerts(staff_id: str, request: Request, auth: Auth) -> dict:
    return {"reply_alerts": _rooms(request).replies_wanted(_staff_of(request, auth, staff_id), auth.user_id)}


@router.put("/staffs/{staff_id}/reply-alerts", tags=["alerts"],
            summary="Be told, or not, when my own answer is ready and I am not looking at it")
async def set_reply_alerts(staff_id: str, body: Notify, request: Request, auth: Auth) -> dict:
    return {"reply_alerts": _rooms(request).want_replies(_staff_of(request, auth, staff_id), auth.user_id, body.enabled)}


@router.post("/rooms/{room_id}/stop", status_code=204, summary="Stop the reply being written to me, in Hermes too")
async def stop_reply(room_id: str, body: StopReply, request: Request, auth: Auth) -> Response:
    _rooms(request).stop(auth.user_id, room_id, body.message_id)
    return Response(status_code=204)


@router.post("/rooms/{room_id}/dialog/end", summary="Stop the agent answering my messages without being addressed")
async def end_dialog(room_id: str, request: Request, auth: Auth) -> dict:
    rooms = _deciding(request)
    rooms.end_dialog(auth.user_id, room_id)
    return rooms.state(rooms.room_for(auth.user_id, room_id), auth.user_id)


# ---- games and staff decisions (feature "decisions")


def _deciding(request: Request) -> RoomService:
    rooms = _rooms(request)
    if not rooms.deciding:
        raise not_found()
    return rooms


@router.get("/staffs/{staff_id}/games", tags=["decisions"], summary="The staff's games, with or without a scout")
async def games(staff_id: str, request: Request, auth: Auth) -> list[dict]:
    rooms = _deciding(request)
    return rooms.decisions.games(_staff_of(request, auth, staff_id))


class NewGame(BaseModel):
    opponent: str = Field(min_length=1, max_length=120)
    starts_at: str = Field(min_length=10, max_length=40)
    home: bool | None = None


@router.post("/staffs/{staff_id}/games", status_code=201, tags=["decisions"],
             summary="Write down a game there is no scout for; the same opponent and day is the same game")
async def new_game(staff_id: str, body: NewGame, request: Request, auth: Auth) -> dict:
    rooms = _deciding(request)
    return rooms.decisions.add_game(_staff_of(request, auth, staff_id), auth.user_id, opponent=body.opponent,
                                    starts_at=body.starts_at, home=body.home)


@router.get("/staffs/{staff_id}/games/{game_id}/players", tags=["decisions"], summary="The players in the game's scout")
async def game_players(staff_id: str, game_id: str, request: Request, auth: Auth) -> list[dict]:
    book = _deciding(request).decisions
    game = book.game(_staff_of(request, auth, staff_id), game_id)
    if game is None:
        raise not_found("Game")
    return [{k: p[k] for k in ("id", "number", "name")} for p in book.players(staff_id, game)]


@router.get("/staffs/{staff_id}/decisions", tags=["decisions"], summary="Every decision and proposal, newest first")
async def decisions(staff_id: str, request: Request, auth: Auth, game_id: str | None = None) -> list[dict]:
    rooms = _deciding(request)
    return rooms.decisions.all(_staff_of(request, auth, staff_id), game_id)


class Call(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    side: str = Field(max_length=20)
    game_id: str = Field(min_length=1, max_length=100)
    subject_id: str | None = Field(default=None, max_length=100)
    subject_label: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=120)


class RecordCall(Call):
    source_message_id: str | None = Field(default=None, max_length=100)
    replaces: str | None = Field(default=None, max_length=100)
    replaces_version: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/rooms/{room_id}/staff-decisions", status_code=201, tags=["decisions"],
             summary="Record a decision myself, without a proposal")
async def record_decision(room_id: str, body: RecordCall, request: Request, auth: Auth) -> dict:
    call = body.model_dump(exclude={"idempotency_key"})
    rooms = _deciding(request)
    d = rooms.record_decision(auth.user_id, room_id, body.idempotency_key, **call)
    _tell(rooms, d, auth.user_id)
    return d


class ConfirmCall(BaseModel):
    # What the person saw; another version means someone was first.
    version: int = Field(ge=1)
    replaces_version: int | None = Field(default=None, ge=1)
    edit: Call | None = None


class SeenVersion(BaseModel):
    version: int = Field(ge=1)


def _acted(request: Request, decision: dict, user_id: str) -> dict:
    rooms = request.app.state.rooms
    rooms.show(decision)
    _tell(rooms, decision, user_id)
    return decision


def _tell(rooms: RoomService, decision: dict, user_id: str) -> None:
    if rooms.alerting:
        rooms.alerts.acted(decision, user_id)


@router.post("/staffs/{staff_id}/decisions/{decision_id}/confirm", tags=["decisions"],
             summary="Confirm a proposal, as it is or edited: it becomes the staff's decision")
async def confirm(staff_id: str, decision_id: str, body: ConfirmCall, request: Request, auth: Auth) -> dict:
    book = _deciding(request).decisions
    edit = body.edit.model_dump() if body.edit else None
    return _acted(request, book.confirm(_staff_of(request, auth, staff_id), decision_id, auth.user_id, body.version,
                                        edit, body.replaces_version), auth.user_id)


@router.post("/staffs/{staff_id}/decisions/{decision_id}/dismiss", tags=["decisions"], summary="Dismiss a proposal")
async def dismiss(staff_id: str, decision_id: str, body: SeenVersion, request: Request, auth: Auth) -> dict:
    book = _deciding(request).decisions
    return _acted(request, book.close(_staff_of(request, auth, staff_id), decision_id, auth.user_id, body.version, "dismissed"), auth.user_id)


@router.post("/staffs/{staff_id}/decisions/{decision_id}/withdraw", tags=["decisions"],
             summary="Withdraw a decision; it stays in the history")
async def withdraw(staff_id: str, decision_id: str, body: SeenVersion, request: Request, auth: Auth) -> dict:
    book = _deciding(request).decisions
    return _acted(request, book.close(_staff_of(request, auth, staff_id), decision_id, auth.user_id, body.version, "withdrawn"), auth.user_id)


@router.post("/staffs/{staff_id}/decisions/{decision_id}/keep", tags=["decisions"],
             summary="The source was corrected and the decision still stands")
async def keep(staff_id: str, decision_id: str, body: SeenVersion, request: Request, auth: Auth) -> dict:
    book = _deciding(request).decisions
    return _acted(request, book.keep(_staff_of(request, auth, staff_id), decision_id, body.version,
                                     auth.user_id), auth.user_id)


# ---- the season (feature "season")


def _season(request: Request):
    rooms = _deciding(request)
    if "season" not in request.app.state.settings.features:
        raise not_found()
    return rooms.decisions.season


@router.get("/staffs/{staff_id}/season", tags=["season"],
            summary="The season the staff follows, what has changed (newest first) and whether I get notifications")
async def season(staff_id: str, request: Request, auth: Auth) -> dict:
    book = _season(request)
    _staff_of(request, auth, staff_id)
    return {"season": book.about(staff_id), "changes": book.changes(staff_id),
            "notify": book.notify(staff_id, auth.user_id)}


class Notify(BaseModel):
    enabled: bool


@router.put("/staffs/{staff_id}/notify", tags=["season"], summary="Turn my notifications for this staff on or off")
async def notify(staff_id: str, body: Notify, request: Request, auth: Auth) -> dict:
    book = _season(request)
    return {"notify": book.set_notify(_staff_of(request, auth, staff_id), auth.user_id, body.enabled)}


def _alerting(request: Request) -> RoomService:
    rooms = _deciding(request)
    if not rooms.alerting:
        raise not_found()
    return rooms


@router.get("/staffs/{staff_id}/alerts", tags=["alerts"], summary="Whether I am told when the gameplan changes")
async def alerts(staff_id: str, request: Request, auth: Auth) -> dict:
    return {"alerts": _alerting(request).alerts.wanted(_staff_of(request, auth, staff_id), auth.user_id)}


@router.put("/staffs/{staff_id}/alerts", tags=["alerts"], summary="Be told, or not, when others change the gameplan")
async def set_alerts(staff_id: str, body: Notify, request: Request, auth: Auth) -> dict:
    return {"alerts": _alerting(request).alerts.want(_staff_of(request, auth, staff_id), auth.user_id, body.enabled)}


@router.post("/staffs/{staff_id}/notify/test", status_code=202, tags=["season"],
             summary="Send a test notification to my own phones, and to nobody else")
async def notify_test(staff_id: str, request: Request, auth: Auth) -> dict:
    """It is sent after a moment, so the phone can be locked first."""
    book, state, rooms = _season(request), request.app.state, _deciding(request)
    _staff_of(request, auth, staff_id)
    if any(t.get_name() == f"notify-test-{auth.user_id}" for t in state.background):
        return {"seconds": TEST_DELAY}  # tapped twice: one is on its way
    ahead = next((g["id"] for g in rooms.decisions.games(staff_id) if g.get("next")), None)
    if not book.tell_me(state.push, staff_id, auth.user_id, ahead):
        raise ApiError(409, "no_phone", "Notifications are not on for this phone yet")

    async def send() -> None:
        await asyncio.sleep(TEST_DELAY)
        await state.push.dispatch_pending()

    task = asyncio.create_task(send(), name=f"notify-test-{auth.user_id}")
    state.background.add(task)
    task.add_done_callback(state.background.discard)
    return {"seconds": TEST_DELAY}


@router.post("/staffs/{staff_id}/games/{game_id}/scout", status_code=202, tags=["season"],
             summary="Have the agent prepare this game's scout now instead of on its planned day")
async def request_scout(staff_id: str, game_id: str, request: Request, auth: Auth) -> dict:
    """Returns the game at once; the agent works on without the app. Asking
    again, or by another coach, is the same order. From then on the scout is
    kept up to date until tip-off."""
    book, rooms = _season(request), _deciding(request)
    _staff_of(request, auth, staff_id)
    game = rooms.decisions.game(staff_id, game_id)
    if game is None:
        raise not_found("Game")
    if game["report"] is None:
        if not game.get("official") or game["status"] != "scheduled" or game["past"] or not game["starts_at"]:
            raise ApiError(409, "no_scout_possible", "A scout can only be prepared for a confirmed upcoming game")
        if book.request(staff_id, game["id"], auth.user_id):
            request.app.state.season_runner.start(staff_id)
    return rooms.decisions.game(staff_id, game_id)


# ---- the gameplan (feature "gameplan")


def _planning(request: Request, auth, staff_id: str) -> RoomService:
    rooms = _deciding(request)
    if not rooms.planning:
        raise not_found()
    _staff_of(request, auth, staff_id)
    return rooms


def _planned(rooms: RoomService, staff_id: str, game_id: str, decision: dict, user_id: str) -> dict:
    """The decision that was made or changed, and the plan it left."""
    plan = rooms.plans.read(staff_id, game_id)
    rooms.planned(decision)
    _tell(rooms, decision, user_id)
    return {"decision": decision, "plan": plan}


@router.get("/staffs/{staff_id}/games/{game_id}/plan", tags=["gameplan"],
            summary="The game's plan: its active decisions in the staff's order, and its PDF editions")
async def plan(staff_id: str, game_id: str, request: Request, auth: Auth) -> dict:
    return _planning(request, auth, staff_id).plans.read(staff_id, game_id)


class Basis(BaseModel):
    via: str = Field(max_length=20)
    proposed: str | None = Field(default=None, max_length=500)
    check: str | None = Field(default=None, max_length=100)
    # The instruction of an earlier plan it was taken from (via "reuse").
    source: str | None = Field(default=None, max_length=100)


class NewPoint(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    section: str = Field(default="other", max_length=20)
    players: list[str] | None = Field(default=None, max_length=20)
    player_label: str | None = Field(default=None, max_length=120)
    for_players: bool = False
    basis: Basis | None = None
    replaces: str | None = Field(default=None, max_length=100)
    replaces_version: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/games/{game_id}/plan", status_code=201, tags=["gameplan"],
             summary="Add one instruction: a staff decision, in my name")
async def plan_add(staff_id: str, game_id: str, body: NewPoint, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    d = rooms.plans.add(rooms.plan_room(staff_id), auth.user_id, game_id, key=body.idempotency_key,
                        **body.model_dump(exclude={"idempotency_key"}))
    return _planned(rooms, staff_id, game_id, d, auth.user_id)


class PlanOrder(BaseModel):
    order: list[str] = Field(max_length=200)
    revision: int = Field(ge=0)


@router.put("/staffs/{staff_id}/games/{game_id}/plan/order", tags=["gameplan"],
            summary="Put the instructions in another order; not a new decision")
async def plan_order(staff_id: str, game_id: str, body: PlanOrder, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    rooms.plans.order(staff_id, auth.user_id, game_id, body.order, body.revision)
    now = rooms.plans.read(staff_id, game_id)
    rooms._changed(rooms.plan_room(staff_id)["id"])
    return now


class ChangePoint(BaseModel):
    version: int = Field(ge=1)
    mark: int = Field(ge=1)
    text: str | None = Field(default=None, min_length=1, max_length=500)
    section: str | None = Field(default=None, max_length=20)
    players: list[str] | None = Field(default=None, max_length=20)
    player_label: str | None = Field(default=None, max_length=120)
    # Left out while the wording changes: for the staff only again.
    for_players: bool | None = None
    basis: Basis | None = None
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.patch("/staffs/{staff_id}/games/{game_id}/plan/{decision_id}", tags=["gameplan"],
              summary="Change one instruction; new words or another player replace the decision, with history")
async def plan_change(staff_id: str, game_id: str, decision_id: str, body: ChangePoint, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    d = rooms.plans.change(rooms.plan_room(staff_id), auth.user_id, game_id, decision_id, key=body.idempotency_key,
                           **body.model_dump(exclude={"idempotency_key"}))
    return _planned(rooms, staff_id, game_id, d, auth.user_id)


@router.post("/staffs/{staff_id}/games/{game_id}/plan/{decision_id}/remove", tags=["gameplan"],
             summary="Take one instruction out; it stays in the history")
async def plan_remove(staff_id: str, game_id: str, decision_id: str, body: SeenVersion, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    d = rooms.plans.remove(staff_id, auth.user_id, game_id, decision_id, body.version)
    return _planned(rooms, staff_id, game_id, d, auth.user_id)


class RestorePoint(BaseModel):
    instead_of: str | None = Field(default=None, max_length=100)
    instead_version: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/games/{game_id}/plan/{decision_id}/restore", status_code=201, tags=["gameplan"],
             summary="Undo: decide a removed or replaced instruction again as it stood")
async def plan_restore(staff_id: str, game_id: str, decision_id: str, body: RestorePoint, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    d = rooms.plans.restore(rooms.plan_room(staff_id), auth.user_id, game_id, decision_id, key=body.idempotency_key,
                            instead_of=body.instead_of, instead_version=body.instead_version)
    return _planned(rooms, staff_id, game_id, d, auth.user_id)


class NewEdition(BaseModel):
    number: int = Field(ge=1)
    revision: int = Field(ge=1)
    audience: str = Field(max_length=20)
    points: list[str] = Field(min_length=1, max_length=200)
    pages: int = Field(ge=1, le=100)
    # The number counts only this audience's editions (0.12.0); left out by an app that counts them all.
    own_series: bool = False
    pdf: str = Field(max_length=14_000_000)  # base64
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/games/{game_id}/plan/editions", status_code=201, tags=["gameplan"],
             summary="Keep a finished PDF for good; refused when the plan has changed since it was made")
async def plan_publish(staff_id: str, game_id: str, body: NewEdition, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    try:
        pdf = base64.b64decode(body.pdf, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(422, "validation_error", "pdf is base64") from None
    edition = rooms.plans.publish(staff_id, auth.user_id, game_id, pdf=pdf, key=body.idempotency_key,
                                  **body.model_dump(exclude={"idempotency_key", "pdf"}))
    rooms._changed(rooms.plan_room(staff_id)["id"])
    return edition


@router.get("/staffs/{staff_id}/plan-editions/{edition_id}/file", tags=["gameplan"], summary="The edition's file, byte for byte",
            response_class=Response)
async def plan_file(staff_id: str, edition_id: str, request: Request, auth: Auth) -> Response:
    content, sha = _planning(request, auth, staff_id).plans.pdf(staff_id, edition_id)
    return Response(content, media_type="application/pdf", headers={
        "ETag": f'"{sha}"', "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


class AskPlan(BaseModel):
    revision: int = Field(ge=0)
    question: str | None = Field(default=None, max_length=1000)
    # The answer it follows up on.
    follows: str | None = Field(default=None, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/games/{game_id}/plan/checks", status_code=202, tags=["gameplan"],
             summary="Have the agent look at the plan: what am I missing? It changes nothing")
async def plan_check(staff_id: str, game_id: str, body: AskPlan, request: Request, auth: Auth) -> dict:
    rooms = _planning(request, auth, staff_id)
    check, new = rooms.plans.ask(staff_id, auth.user_id, game_id, revision=body.revision, key=body.idempotency_key,
                                 question=body.question, follows=body.follows)
    if new:
        request.app.state.plan_checks.start(check["id"])
    return check


@router.get("/staffs/{staff_id}/plan-checks/{check_id}", tags=["gameplan"],
            summary="My check; waits up to `wait` seconds for the answer")
async def plan_check_answer(staff_id: str, check_id: str, request: Request, auth: Auth,
                            wait: Annotated[float, Query(ge=0, le=25)] = 0) -> dict:
    plans = _planning(request, auth, staff_id).plans
    for _ in range(int(wait * 4)):
        if plans.check(staff_id, auth.user_id, check_id)["status"] != "running":
            break
        await asyncio.sleep(0.25)
    return plans.check(staff_id, auth.user_id, check_id)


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


# ---- earlier plans, open questions and team principles (feature "coaching")

def _coaching(request: Request, auth, staff_id: str) -> RoomService:
    rooms = _planning(request, auth, staff_id)
    if not rooms.coached:
        raise not_found()
    return rooms


def _told(rooms: RoomService, staff_id: str, out: dict) -> dict:
    """Every open phone reads again."""
    rooms._changed(rooms.plan_room(staff_id)["id"])
    return out


@router.get("/staffs/{staff_id}/games/{game_id}/plan/sources", tags=["coaching"],
            summary="Earlier games with a plan that can be used again; the same opponent first")
async def plan_sources(staff_id: str, game_id: str, request: Request, auth: Auth) -> dict:
    return {"sources": _coaching(request, auth, staff_id).coaching.sources(staff_id, game_id)}


@router.get("/staffs/{staff_id}/games/{game_id}/plan/reuse/{source_id}", tags=["coaching"],
            summary="An earlier plan's points and what does not fit in this game; changes nothing")
async def plan_reuse(staff_id: str, game_id: str, source_id: str, request: Request, auth: Auth) -> dict:
    return _coaching(request, auth, staff_id).coaching.reuse(staff_id, game_id, source_id)


@router.get("/staffs/{staff_id}/questions", tags=["coaching"], summary="The staff's questions, open ones first")
async def questions(staff_id: str, request: Request, auth: Auth) -> dict:
    return {"questions": _coaching(request, auth, staff_id).coaching.questions(staff_id)}


class NewQuestion(BaseModel):
    text: str | None = Field(default=None, max_length=500)
    game_id: str | None = Field(default=None, max_length=100)
    # What was said in the staff's room.
    message_id: str | None = Field(default=None, max_length=100)
    player_ids: list[str] | None = Field(default=None, max_length=6)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/questions", status_code=201, tags=["coaching"], summary="Write down an open question")
async def new_question(staff_id: str, body: NewQuestion, request: Request, auth: Auth) -> dict:
    rooms = _coaching(request, auth, staff_id)
    return _told(rooms, staff_id, rooms.coaching.ask(
        rooms.plan_room(staff_id), auth.user_id, key=body.idempotency_key, **body.model_dump(exclude={"idempotency_key"})))


class SettleQuestion(BaseModel):
    version: int = Field(ge=0)
    reopen: bool = False
    reason: str | None = Field(default=None, max_length=300)
    decision_id: str | None = Field(default=None, max_length=100)


@router.post("/staffs/{staff_id}/questions/{question_id}/settle", tags=["coaching"],
             summary="Close a question, with a reason or the decision that answered it, or open it again")
async def settle_question(staff_id: str, question_id: str, body: SettleQuestion, request: Request, auth: Auth) -> dict:
    rooms = _coaching(request, auth, staff_id)
    return _told(rooms, staff_id, rooms.coaching.settle(staff_id, auth.user_id, question_id, **body.model_dump()))


@router.get("/staffs/{staff_id}/principles", tags=["coaching"], summary="The team's principles with their versions")
async def principles(staff_id: str, request: Request, auth: Auth) -> dict:
    return {"principles": _coaching(request, auth, staff_id).coaching.principles(staff_id)}


class DraftPrinciple(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    category: str = Field(max_length=20)
    scope: str | None = Field(default=None, max_length=120)
    source: str | None = Field(default=None, max_length=400)
    # A change to this one; `seen` is its newest version number then.
    principle_id: str | None = Field(default=None, max_length=100)
    seen: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/principles", status_code=201, tags=["coaching"],
             summary="Draft a principle or a change to one; the one that stands keeps standing")
async def draft_principle(staff_id: str, body: DraftPrinciple, request: Request, auth: Auth) -> dict:
    rooms = _coaching(request, auth, staff_id)
    return _told(rooms, staff_id, rooms.coaching.draft(staff_id, auth.user_id, key=body.idempotency_key,
                                                       **body.model_dump(exclude={"idempotency_key"})))


class DecidePrinciple(BaseModel):
    how: Literal["adopt", "retire", "discard"]
    number: int = Field(ge=1)  # the version the coach saw
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/principles/{principle_id}/decide", tags=["coaching"],
             summary="Adopt or retire a principle for this team, or take back a draft")
async def decide_principle(staff_id: str, principle_id: str, body: DecidePrinciple, request: Request, auth: Auth) -> dict:
    rooms = _coaching(request, auth, staff_id)
    return _told(rooms, staff_id, rooms.coaching.decide(staff_id, auth.user_id, principle_id, body.how, body.number,
                                                        body.idempotency_key))


@router.get("/staffs/{staff_id}/games/{game_id}/principle-reviews", tags=["coaching"],
            summary="Principles that changed after this coming game's plan was written")
async def principle_reviews(staff_id: str, game_id: str, request: Request, auth: Auth) -> dict:
    return {"reviews": _coaching(request, auth, staff_id).coaching.reviews(staff_id, game_id)}


class SeenPrinciple(BaseModel):
    principle_id: str = Field(min_length=1, max_length=100)
    number: int = Field(ge=1)


@router.post("/staffs/{staff_id}/games/{game_id}/principle-reviews", tags=["coaching"],
             summary="I looked at the plan after this change; the plan stays")
async def principle_reviewed(staff_id: str, game_id: str, body: SeenPrinciple, request: Request, auth: Auth) -> dict:
    rooms = _coaching(request, auth, staff_id)
    return _told(rooms, staff_id, {"reviews": rooms.coaching.reviewed(staff_id, auth.user_id, game_id, body.principle_id,
                                                                      body.number)})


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


# ---- finding things again (feature "find")


def _finding(request: Request, auth, staff_id: str) -> Find:
    rooms = _deciding(request)
    _library(request)
    if "find" not in request.app.state.settings.features:
        raise not_found()
    _staff_of(request, auth, staff_id)
    return rooms.intelligence._find


@router.get("/staffs/{staff_id}/find", tags=["find"],
            summary="The staff's players, clubs, games and shared observations, for the app to search in")
async def find(staff_id: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).everything(staff_id, auth.user_id)


@router.get("/staffs/{staff_id}/compare", tags=["find"],
            summary="Two players side by side; for a played game only what was known before it")
async def compare(staff_id: str, a: str, b: str, request: Request, auth: Auth, game_id: str | None = None) -> dict:
    return _finding(request, auth, staff_id).compare(staff_id, a, b, game_id)


@router.get("/staffs/{staff_id}/saved", tags=["find"], summary="My own favorites and watchlists in this staff")
async def saved(staff_id: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).saved(staff_id, auth.user_id)


@router.put("/staffs/{staff_id}/saved/{kind}/{ref}", tags=["find"], summary="Make a player, club or game my favorite")
async def star(staff_id: str, kind: str, ref: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).star(staff_id, auth.user_id, kind, ref, True)


@router.delete("/staffs/{staff_id}/saved/{kind}/{ref}", tags=["find"], summary="No longer my favorite")
async def unstar(staff_id: str, kind: str, ref: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).star(staff_id, auth.user_id, kind, ref, False)


class NewList(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    kind: str | None = Field(default=None, max_length=20)
    ref: str | None = Field(default=None, max_length=100)
    idempotency_key: str = Field(min_length=1, max_length=100)


@router.post("/staffs/{staff_id}/watchlists", status_code=201, tags=["find"],
             summary="A new watchlist of my own, with something in it or empty")
async def new_list(staff_id: str, body: NewList, request: Request, auth: Auth) -> dict:
    item = (body.kind, body.ref) if body.kind and body.ref else None
    return _finding(request, auth, staff_id).new_list(staff_id, auth.user_id, body.name, body.idempotency_key, item)


class ChangeList(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    # true removes it, false brings a removed one back.
    removed: bool | None = None


@router.patch("/staffs/{staff_id}/watchlists/{list_id}", tags=["find"], summary="Rename, remove or bring back my watchlist")
async def change_list(staff_id: str, list_id: str, body: ChangeList, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).change_list(staff_id, auth.user_id, list_id, body.name, body.removed)


@router.put("/staffs/{staff_id}/watchlists/{list_id}/{kind}/{ref}", tags=["find"], summary="Put something in my watchlist, once")
async def list_add(staff_id: str, list_id: str, kind: str, ref: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).in_list(staff_id, auth.user_id, list_id, kind, ref, True)


@router.delete("/staffs/{staff_id}/watchlists/{list_id}/{kind}/{ref}", tags=["find"], summary="Take something out of my watchlist")
async def list_remove(staff_id: str, list_id: str, kind: str, ref: str, request: Request, auth: Auth) -> dict:
    return _finding(request, auth, staff_id).in_list(staff_id, auth.user_id, list_id, kind, ref, False)


# ---- what has changed in the league (feature "intelligence")


def _knowing(request: Request, auth, staff_id: str):
    rooms = _deciding(request)
    if not rooms.knowing:
        raise not_found()
    _staff_of(request, auth, staff_id)
    return rooms.intelligence


@router.get("/staffs/{staff_id}/intelligence", tags=["intelligence"],
            summary="What has changed: around one game, in the league, or about those in my own watchlists")
def intelligence(staff_id: str, request: Request, auth: Auth, scope: Literal["game", "league", "following"] = "league",
                 game_id: str | None = None, team: Annotated[str | None, Query(max_length=100)] = None, list_id: str | None = None,
                 cursor: Annotated[str | None, Query(max_length=1000)] = None) -> dict:
    return _knowing(request, auth, staff_id).feed(staff_id, auth.user_id, scope, game_id=game_id, team=team, list_id=list_id, cursor=cursor)


@router.get("/staffs/{staff_id}/intelligence/{event_id}", tags=["intelligence"],
            summary="One update as it is now, with its evidence, sources and earlier revisions")
def intelligence_event(staff_id: str, event_id: str, request: Request, auth: Auth, game_id: str | None = None) -> dict:
    return _knowing(request, auth, staff_id).event(staff_id, auth.user_id, event_id, game_id)


class SeenThrough(BaseModel):
    seen_through: str = Field(max_length=40)
    game_id: str | None = Field(default=None, max_length=100)


@router.put("/staffs/{staff_id}/intelligence-seen", tags=["intelligence"], summary="How far I have looked; it never goes back")
def intelligence_seen(staff_id: str, body: SeenThrough, request: Request, auth: Auth) -> dict:
    return {"seen_through": _knowing(request, auth, staff_id).look(staff_id, auth.user_id, body.seen_through, body.game_id)}


@router.put("/staffs/{staff_id}/intelligence-notify", tags=["intelligence"],
            summary="Be told, or not, when a verified change touches what the staff has decided")
def intelligence_notify(staff_id: str, body: Notify, request: Request, auth: Auth) -> dict:
    return {"notify": _knowing(request, auth, staff_id).want(staff_id, auth.user_id, body.enabled)}
