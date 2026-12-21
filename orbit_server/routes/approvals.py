"""The approval queue.

Rules:
- A minor's request for a new access (MCP) or a new scheduled job waits as
  `pending` until an admin approves or rejects it. Every admin is notified.
- An adult's request is approved on the spot (`auto_approved`), so the app can
  use one flow for everyone.
- Any admin can decide any pending request. Nobody else can decide, and nobody
  but the requester and the admins can see a request.

This phase builds the queue and the rules only. Acting on an approved request
(turning the access on, creating the job) comes with phase 6.
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Request

from ..db import Database, new_id, now_iso
from ..deps import Admin, Auth, Principal
from ..errors import ApiError, not_found
from ..schemas import Approval, ApprovalList, ApprovalStatus, CreateApproval, Decision

router = APIRouter(tags=["approvals"])

_SELECT = "SELECT a.*, u.name AS requester_name FROM approvals a JOIN users u ON u.id = a.requester_id"
_KIND_LABELS = {"mcp_access": "en ny adgang", "scheduled_job": "en fast opgave"}


def _visible(db: Database, approval_id: str, principal: Principal):
    row = db.one(f"{_SELECT} WHERE a.id = ?", (approval_id,))
    if row is None or (row["requester_id"] != principal.user_id and not principal.is_admin):
        raise not_found("Approval")
    return row


@router.post(
    "/approvals", response_model=Approval, status_code=201, summary="Ask for a new access or scheduled job"
)
async def create_approval(body: CreateApproval, auth: Auth, request: Request) -> Approval:
    state = request.app.state
    db: Database = state.db
    details = json.dumps(body.details, ensure_ascii=False)
    if len(details) > 8000:
        raise ApiError(413, "payload_too_large", "The details are too large")
    approval_id, now = new_id(), now_iso()
    needs_parent = auth.user["age_tier"] == "minor"
    db.execute(
        "INSERT INTO approvals (id, requester_id, kind, title, details, status, auto_approved, decided_at, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            approval_id,
            auth.user_id,
            body.kind,
            body.title,
            details,
            "pending" if needs_parent else "approved",
            0 if needs_parent else 1,
            None if needs_parent else now,
            now,
        ),
    )
    if needs_parent:
        for admin in db.all("SELECT id FROM users WHERE role = 'admin' AND disabled_at IS NULL"):
            state.push.enqueue(
                admin["id"],
                "approval_requested",
                "Godkendelse ønskes",
                f"{auth.user['name']} beder om {_KIND_LABELS[body.kind]}: {body.title}",
                {"approval_id": approval_id},
            )
        await state.push.dispatch_pending()
    return Approval.from_row(_visible(db, approval_id, auth))


@router.get("/approvals", response_model=ApprovalList, summary="My requests, or everyone's for an admin")
async def list_approvals(
    auth: Auth,
    request: Request,
    scope: Literal["mine", "all"] = "mine",
    status: ApprovalStatus | None = None,
) -> ApprovalList:
    if scope == "all" and not auth.is_admin:
        raise ApiError(403, "forbidden", "Only an admin can list everyone's requests")
    rows = request.app.state.db.all(
        f"{_SELECT} WHERE (? = 'all' OR a.requester_id = ?) AND (? IS NULL OR a.status = ?)"
        " ORDER BY a.created_at DESC LIMIT 200",
        (scope, auth.user_id, status, status),
    )
    return ApprovalList(items=[Approval.from_row(r) for r in rows])


@router.get("/approvals/{approval_id}", response_model=Approval, summary="One request")
async def get_approval(approval_id: str, auth: Auth, request: Request) -> Approval:
    return Approval.from_row(_visible(request.app.state.db, approval_id, auth))


async def _decide(request: Request, approval_id: str, admin: Principal, status: str, note: str | None) -> Approval:
    state = request.app.state
    db: Database = state.db
    row = _visible(db, approval_id, admin)
    # The status check is in the UPDATE, so two admins cannot both decide.
    done = db.execute(
        "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ?, decision_note = ?"
        " WHERE id = ? AND status = 'pending'",
        (status, admin.user_id, now_iso(), note, approval_id),
    )
    if done.rowcount == 0:
        raise ApiError(409, "approval_not_pending", "This request has already been decided or withdrawn")
    verdict = "godkendt" if status == "approved" else "afvist"
    state.push.enqueue(
        row["requester_id"],
        f"approval_{status}",
        f"Din anmodning er {verdict}",
        row["title"],
        {"approval_id": approval_id},
    )
    await state.push.dispatch_pending()
    return Approval.from_row(_visible(db, approval_id, admin))


@router.post("/approvals/{approval_id}/approve", response_model=Approval, summary="Approve (admin)")
async def approve(approval_id: str, body: Decision, admin: Admin, request: Request) -> Approval:
    return await _decide(request, approval_id, admin, "approved", body.note)


@router.post("/approvals/{approval_id}/reject", response_model=Approval, summary="Reject (admin)")
async def reject(approval_id: str, body: Decision, admin: Admin, request: Request) -> Approval:
    return await _decide(request, approval_id, admin, "rejected", body.note)


@router.post("/approvals/{approval_id}/cancel", response_model=Approval, summary="Withdraw my own pending request")
async def cancel(approval_id: str, auth: Auth, request: Request) -> Approval:
    db: Database = request.app.state.db
    done = db.execute(
        "UPDATE approvals SET status = 'cancelled', decided_at = ? WHERE id = ? AND requester_id = ?"
        " AND status = 'pending'",
        (now_iso(), approval_id, auth.user_id),
    )
    if done.rowcount == 0:
        _visible(db, approval_id, auth)  # 404 unless it is mine or I am an admin
        raise ApiError(409, "approval_not_pending", "Only your own pending request can be withdrawn")
    return Approval.from_row(_visible(db, approval_id, auth))
