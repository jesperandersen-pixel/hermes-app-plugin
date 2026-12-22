"""Health, pairing, the signed-in user's own devices, and admin user management."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from .. import API_VERSION, __version__
from ..db import Database, new_id, now_iso
from ..deps import Admin, Auth
from ..errors import ApiError, not_found
from ..schemas import (
    AdminUser,
    ClaimPairing,
    CreatedUser,
    CreateUser,
    Device,
    Health,
    Me,
    PairingCode,
    PairingResult,
    SetAgent,
    SetPushToken,
    User,
)
from ..vpn import VpnManager
from ..security import (
    format_pairing_code,
    hash_secret,
    new_device_token,
    new_pairing_code,
    normalize_pairing_code,
)

router = APIRouter()


def create_user(db: Database, name: str, age_tier: str, role: str) -> str:
    if role == "admin" and age_tier != "adult":
        raise ApiError(422, "validation_error", "An admin must be an adult")
    user_id = new_id()
    db.execute(
        "INSERT INTO users (id, name, age_tier, role, created_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, name.strip(), age_tier, role, now_iso()),
    )
    return user_id


def issue_pairing_code(
    db: Database, user_id: str, created_by: str | None, ttl_seconds: int, vpn: VpnManager | None = None
) -> PairingCode:
    """Make a new one-time code. Earlier unused codes for the user stop working.
    With the VPN on, the code also gets a tunnel key of its own."""
    code = new_pairing_code()
    code_id, pairing_uri = new_id(), None
    expires_at = now_iso(ttl_seconds)
    with db.transaction():
        db.execute(
            "UPDATE pairing_codes SET used_at = ? WHERE user_id = ? AND used_at IS NULL", (now_iso(), user_id)
        )
        db.execute(
            "INSERT INTO pairing_codes (id, user_id, code_hash, created_by, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (code_id, user_id, hash_secret(code), created_by, now_iso(), expires_at),
        )
        if vpn is not None and vpn.enabled:
            pairing_uri = vpn.allocate(code_id, expires_at).pairing_uri(format_pairing_code(code))
    if pairing_uri:
        vpn.sync()
    return PairingCode(
        code=format_pairing_code(code), expires_at=expires_at, user_id=user_id, pairing_uri=pairing_uri
    )


def _admin_user(db: Database, user_id: str) -> AdminUser:
    row = db.one(
        "SELECT u.*, b.agent_name FROM users u LEFT JOIN agent_bindings b ON b.user_id = u.id WHERE u.id = ?",
        (user_id,),
    )
    if row is None:
        raise not_found("User")
    return AdminUser(**User.from_row(row).model_dump(), agent_name=row["agent_name"])


# --- Health -----------------------------------------------------------------


@router.get("/health", response_model=Health, tags=["health"], summary="Liveness check, no login")
async def health() -> Health:
    return Health(status="ok", server_version=__version__, api_version=API_VERSION)


# --- Pairing ----------------------------------------------------------------


@router.post(
    "/pairing/claim",
    response_model=PairingResult,
    status_code=201,
    tags=["pairing"],
    summary="Exchange a one-time pairing code for a device token",
)
async def claim_pairing(body: ClaimPairing, request: Request) -> PairingResult:
    state = request.app.state
    db: Database = state.db
    client = request.client.host if request.client else "unknown"
    for limiter, key in ((state.pairing_limiter, client), (state.pairing_limiter_global, "all")):
        wait = limiter.retry_after(key)
        if wait is not None:
            raise ApiError(
                429, "rate_limited", "Too many wrong pairing codes. Try again later.", {"Retry-After": str(wait)}
            )

    token = new_device_token()
    device_id, now = new_id(), now_iso()
    # Claiming is a single UPDATE, so two requests cannot use the same code.
    with db.transaction():
        claimed = db.one(
            "UPDATE pairing_codes SET used_at = ? WHERE code_hash = ? AND used_at IS NULL AND expires_at > ?"
            " RETURNING user_id, id",
            (now, hash_secret(normalize_pairing_code(body.code)), now),
        )
        user = claimed and db.one(
            "SELECT * FROM users WHERE id = ? AND disabled_at IS NULL", (claimed["user_id"],)
        )
        if user:
            db.execute(
                "INSERT INTO devices (id, user_id, name, token_hash, created_at, pairing_code_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (device_id, user["id"], body.device_name.strip(), hash_secret(token), now, claimed["id"]),
            )
            state.vpn.bind(claimed["id"], device_id)
    if not user:
        state.pairing_limiter.record_failure(client)
        state.pairing_limiter_global.record_failure("all")
        # One answer for wrong, used and expired codes: nothing to learn from it.
        raise ApiError(400, "invalid_pairing_code", "The pairing code is wrong, used or expired")
    state.vpn.sync()
    device = db.one("SELECT * FROM devices WHERE id = ?", (device_id,))
    return PairingResult(token=token, user=User.from_row(user), device=Device.from_row(device, device_id))


# --- Me and my devices ------------------------------------------------------


@router.get("/me", response_model=Me, tags=["me"], summary="The signed-in user and this device")
async def me(auth: Auth) -> Me:
    return Me(user=User.from_row(auth.user), device=Device.from_row(auth.device, auth.device["id"]))


@router.put("/me/push-token", status_code=204, tags=["me"], summary="Set or clear this device's push token")
async def set_push_token(body: SetPushToken, auth: Auth, request: Request) -> Response:
    request.app.state.db.execute(
        "UPDATE devices SET push_token = ?, push_topic = ? WHERE id = ?",
        (body.push_token, body.topic if body.push_token else None, auth.device["id"])
    )
    return Response(status_code=204)


@router.get("/devices", response_model=list[Device], tags=["me"], summary="My devices")
async def my_devices(auth: Auth, request: Request) -> list[Device]:
    rows = request.app.state.db.all(
        "SELECT * FROM devices WHERE user_id = ? AND revoked_at IS NULL ORDER BY created_at", (auth.user_id,)
    )
    return [Device.from_row(r, auth.device["id"]) for r in rows]


@router.delete(
    "/devices/{device_id}",
    status_code=204,
    tags=["me"],
    summary="Revoke one of my devices (sign out). Its token stops working at once.",
)
async def revoke_my_device(device_id: str, auth: Auth, request: Request) -> Response:
    done = request.app.state.db.execute(
        "UPDATE devices SET revoked_at = ?, push_token = NULL WHERE id = ? AND user_id = ? AND revoked_at IS NULL",
        (now_iso(), device_id, auth.user_id),
    )
    if done.rowcount == 0:
        raise not_found("Device")
    request.app.state.vpn.sync()
    return Response(status_code=204)


# --- Admin ------------------------------------------------------------------


@router.post(
    "/admin/users",
    response_model=CreatedUser,
    status_code=201,
    tags=["admin"],
    summary="Create a user and get the pairing code for their first device",
)
async def admin_create_user(body: CreateUser, admin: Admin, request: Request) -> CreatedUser:
    db: Database = request.app.state.db
    user_id = create_user(db, body.name, body.age_tier, body.role)
    ttl = request.app.state.settings.pairing_code_ttl_seconds
    pairing = issue_pairing_code(db, user_id, admin.user_id, ttl, request.app.state.vpn)
    return CreatedUser(user=_admin_user(db, user_id), pairing=pairing)


@router.get("/admin/users", response_model=list[AdminUser], tags=["admin"], summary="All users")
async def admin_list_users(admin: Admin, request: Request) -> list[AdminUser]:
    db: Database = request.app.state.db
    return [_admin_user(db, r["id"]) for r in db.all("SELECT id FROM users ORDER BY created_at")]


@router.post(
    "/admin/users/{user_id}/pairing-codes",
    response_model=PairingCode,
    status_code=201,
    tags=["admin"],
    summary="New pairing code for an existing user (another or a replaced device)",
)
async def admin_new_pairing_code(user_id: str, admin: Admin, request: Request) -> PairingCode:
    db: Database = request.app.state.db
    _admin_user(db, user_id)
    ttl = request.app.state.settings.pairing_code_ttl_seconds
    return issue_pairing_code(db, user_id, admin.user_id, ttl, request.app.state.vpn)


@router.put(
    "/admin/users/{user_id}/agent",
    response_model=AdminUser,
    tags=["admin"],
    summary="Bind a user to a configured agent",
)
async def admin_set_agent(user_id: str, body: SetAgent, admin: Admin, request: Request) -> AdminUser:
    db: Database = request.app.state.db
    settings = request.app.state.settings
    _admin_user(db, user_id)
    if body.agent_name not in request.app.state.agents.names():
        raise ApiError(422, "unknown_agent", "No agent with that name is configured on the server")
    config = settings.agents.get(body.agent_name)
    if config is not None and config.kind != "fake":
        # A real agent is one person's memory and files. Never share it.
        taken = db.one(
            "SELECT 1 FROM agent_bindings WHERE agent_name = ? AND user_id != ?", (body.agent_name, user_id)
        )
        taken = taken or db.one("SELECT 1 FROM agent_links WHERE agent_name = ?", (body.agent_name,))
        if taken:
            raise ApiError(409, "agent_in_use", "That agent already belongs to another user")
    db.execute(
        "INSERT INTO agent_bindings (user_id, agent_name, updated_at) VALUES (?, ?, ?)"
        " ON CONFLICT(user_id) DO UPDATE SET agent_name = excluded.agent_name, updated_at = excluded.updated_at",
        (user_id, body.agent_name, now_iso()),
    )
    return _admin_user(db, user_id)


@router.put(
    "/admin/users/{user_id}/agents/{agent_name}",
    status_code=204,
    tags=["admin"],
    summary="Let a user also talk to another configured agent",
)
async def admin_link_agent(user_id: str, agent_name: str, admin: Admin, request: Request) -> Response:
    """For an existing Hermes the server only points at. The user keeps
    their own agent; this one is added beside it. One person per agent."""
    db: Database = request.app.state.db
    _admin_user(db, user_id)
    if agent_name not in request.app.state.agents.names():
        raise ApiError(422, "unknown_agent", "No agent with that name is configured on the server")
    taken = db.one("SELECT 1 FROM agent_bindings WHERE agent_name = ?", (agent_name,)) or db.one(
        "SELECT 1 FROM agent_links WHERE agent_name = ? AND user_id != ?", (agent_name, user_id)
    )
    if taken:
        raise ApiError(409, "agent_in_use", "That agent already belongs to a user")
    db.execute(
        "INSERT OR IGNORE INTO agent_links (user_id, agent_name, added_at) VALUES (?, ?, ?)",
        (user_id, agent_name, now_iso()),
    )
    return Response(status_code=204)


@router.delete(
    "/admin/users/{user_id}/agents/{agent_name}",
    status_code=204,
    tags=["admin"],
    summary="Take an extra agent away from a user",
)
async def admin_unlink_agent(user_id: str, agent_name: str, admin: Admin, request: Request) -> Response:
    """The conversations with it stay, but can no longer be continued."""
    db: Database = request.app.state.db
    _admin_user(db, user_id)
    db.execute("DELETE FROM agent_links WHERE user_id = ? AND agent_name = ?", (user_id, agent_name))
    return Response(status_code=204)


@router.get(
    "/admin/users/{user_id}/devices", response_model=list[Device], tags=["admin"], summary="A user's devices"
)
async def admin_list_devices(user_id: str, admin: Admin, request: Request) -> list[Device]:
    db: Database = request.app.state.db
    _admin_user(db, user_id)
    rows = db.all("SELECT * FROM devices WHERE user_id = ? ORDER BY created_at", (user_id,))
    return [Device.from_row(r, admin.device["id"]) for r in rows]


@router.delete("/admin/devices/{device_id}", status_code=204, tags=["admin"], summary="Revoke any device")
async def admin_revoke_device(device_id: str, admin: Admin, request: Request) -> Response:
    done = request.app.state.db.execute(
        "UPDATE devices SET revoked_at = ?, push_token = NULL WHERE id = ? AND revoked_at IS NULL",
        (now_iso(), device_id),
    )
    if done.rowcount == 0:
        raise not_found("Device")
    request.app.state.vpn.sync()
    return Response(status_code=204)
