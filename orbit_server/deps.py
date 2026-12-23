"""Authentication. Every route except health and pairing depends on
`current_principal`, and every query below it filters on `principal.user.id`."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .db import now_iso
from .errors import ApiError
from .security import hash_secret

ROOMS_SCOPE = tuple(
    f"/v1/{p}" for p in ("rooms", "library", "staffs", "capabilities", "me", "devices", "health")
)
# What they send the agent in their own conversation (features
# "media" and "files"); every
# upload belongs to the person who made it.
MEDIA_SCOPE = ("/v1/attachments",)

_bearer = HTTPBearer(auto_error=False, description="Device token from POST /v1/pairing/claim")


@dataclass(frozen=True)
class Principal:
    user: sqlite3.Row
    device: sqlite3.Row

    @property
    def user_id(self) -> str:
        return self.user["id"]

    @property
    def is_admin(self) -> bool:
        return self.user["role"] == "admin"


async def current_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    unauthorized = ApiError(
        401, "unauthorized", "Missing or invalid device token", {"WWW-Authenticate": "Bearer"}
    )
    if credentials is None or not credentials.credentials:
        raise unauthorized
    db = request.app.state.db
    device = db.one(
        "SELECT * FROM devices WHERE token_hash = ? AND revoked_at IS NULL",
        (hash_secret(credentials.credentials),),
    )
    if device is None:
        raise unauthorized
    user = db.one("SELECT * FROM users WHERE id = ? AND disabled_at IS NULL", (device["user_id"],))
    if user is None:
        raise unauthorized
    reach = ROOMS_SCOPE + (MEDIA_SCOPE if request.app.state.rooms.hearing or request.app.state.rooms.filing else ())
    if user["scope"] == "rooms" and not request.url.path.startswith(reach):
        # A staff member reaches the rooms, the staff library and their own
        # devices; nothing of the agent's owner.
        raise ApiError(403, "forbidden", "This device reaches only the staff's rooms")
    db.execute("UPDATE devices SET last_seen_at = ? WHERE id = ?", (now_iso(), device["id"]))
    return Principal(user=user, device=device)


async def current_admin(principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
    if not principal.is_admin:
        raise ApiError(403, "forbidden", "Only an admin can do this")
    return principal


Auth = Annotated[Principal, Depends(current_principal)]
Admin = Annotated[Principal, Depends(current_admin)]
