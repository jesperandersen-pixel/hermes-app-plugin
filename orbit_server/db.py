"""SQLite storage. Plain SQL, one connection, no ORM.

All access happens on the event loop thread and each call is sub-millisecond
at family scale, so the calls are synchronous. The lock is there in case a
caller ever runs in a worker thread.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    age_tier    TEXT NOT NULL CHECK (age_tier IN ('minor', 'adult')),
    role        TEXT NOT NULL CHECK (role IN ('member', 'admin')),
    created_at  TEXT NOT NULL,
    disabled_at TEXT,
    CHECK (NOT (role = 'admin' AND age_tier = 'minor'))
);

-- Which configured agent serves the user. The name refers to the agents file;
-- URLs and keys are never stored in the database.
CREATE TABLE IF NOT EXISTS agent_bindings (
    user_id    TEXT PRIMARY KEY REFERENCES users(id),
    agent_name TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- The conversation where an agent's own messages to a person land (scheduled
-- tasks delivered to the app channel's home chat), and that chat's id.
CREATE TABLE IF NOT EXISTS agent_homes (
    user_id         TEXT NOT NULL REFERENCES users(id),
    agent_name      TEXT NOT NULL,
    chat_id         TEXT NOT NULL,
    conversation_id TEXT NOT NULL UNIQUE REFERENCES conversations(id),
    PRIMARY KEY (user_id, agent_name, chat_id)
);

-- Other agents the user may also talk to, besides their own (agent_bindings):
-- an existing Hermes the server only points at. One person per agent.
CREATE TABLE IF NOT EXISTS agent_links (
    user_id    TEXT NOT NULL REFERENCES users(id),
    agent_name TEXT NOT NULL UNIQUE,
    added_at   TEXT NOT NULL,
    PRIMARY KEY (user_id, agent_name)
);

-- A Hermes a user added from the app. The key is in a file beside the
-- database, never here. Who may talk to it is in agent_links.
CREATE TABLE IF NOT EXISTS added_agents (
    name       TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id),
    title      TEXT NOT NULL,
    base_url   TEXT NOT NULL,
    key_file   TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pairing_codes (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id),
    code_hash  TEXT NOT NULL UNIQUE,
    created_by TEXT REFERENCES users(id),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used_at    TEXT
);

CREATE TABLE IF NOT EXISTS devices (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL REFERENCES users(id),
    name         TEXT NOT NULL,
    token_hash   TEXT NOT NULL UNIQUE,
    push_token   TEXT,
    created_at   TEXT NOT NULL,
    last_seen_at TEXT,
    revoked_at   TEXT
);
CREATE INDEX IF NOT EXISTS devices_user ON devices(user_id);

CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id),
    title      TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS conversations_user ON conversations(user_id, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    id              TEXT NOT NULL UNIQUE,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    user_id         TEXT NOT NULL REFERENCES users(id),
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('complete', 'streaming', 'failed', 'cancelled')),
    error_code      TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id, seq);

CREATE TABLE IF NOT EXISTS attachments (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL REFERENCES users(id),
    message_id  TEXT REFERENCES messages(id),
    filename    TEXT NOT NULL,
    media_type  TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS attachments_message ON attachments(message_id);

CREATE TABLE IF NOT EXISTS approvals (
    id            TEXT PRIMARY KEY,
    requester_id  TEXT NOT NULL REFERENCES users(id),
    kind          TEXT NOT NULL CHECK (kind IN ('mcp_access', 'scheduled_job')),
    title         TEXT NOT NULL,
    details       TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'cancelled')),
    auto_approved INTEGER NOT NULL DEFAULT 0,
    decided_by    TEXT REFERENCES users(id),
    decided_at    TEXT,
    decision_note TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS approvals_status ON approvals(status, created_at);

-- When each scheduled task last ran, as the server last saw it, so a new run
-- is announced once.
CREATE TABLE IF NOT EXISTS task_runs_seen (
    user_id     TEXT NOT NULL REFERENCES users(id),
    task_id     TEXT NOT NULL,
    last_run_at TEXT NOT NULL,
    PRIMARY KEY (user_id, task_id)
);

CREATE TABLE IF NOT EXISTS push_queue (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id),
    kind       TEXT NOT NULL,
    title      TEXT NOT NULL,
    body       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN ('queued', 'sent', 'failed')),
    provider   TEXT,
    attempts   INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    sent_at    TEXT
);
CREATE INDEX IF NOT EXISTS push_queue_status ON push_queue(status, created_at);

-- WireGuard peers. Only the public key is kept; the private key leaves the
-- server once, inside the pairing link.
CREATE TABLE IF NOT EXISTS vpn_peers (
    id              TEXT PRIMARY KEY,
    public_key      TEXT NOT NULL UNIQUE,
    address         TEXT NOT NULL,
    pairing_code_id TEXT REFERENCES pairing_codes(id),
    device_id       TEXT REFERENCES devices(id),
    created_at      TEXT NOT NULL,
    expires_at      TEXT NOT NULL,
    removed_at      TEXT
);
CREATE INDEX IF NOT EXISTS vpn_peers_live ON vpn_peers(removed_at, address);

-- Rooms (off unless the agent has the "rooms" feature, see config.py).
-- A staff is a group of people around one agent; a person can be in several
-- staffs without their data mixing. A room belongs to one staff, and every
-- member of the staff may read and write in it.
CREATE TABLE IF NOT EXISTS staffs (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS staff_members (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    role       TEXT NOT NULL CHECK (role IN ('coach', 'staff')),
    added_at   TEXT NOT NULL,
    removed_at TEXT,
    PRIMARY KEY (staff_id, user_id)
);

CREATE TABLE IF NOT EXISTS rooms (
    id         TEXT PRIMARY KEY,
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    title      TEXT NOT NULL,
    match_id   TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS rooms_staff ON rooms(staff_id, updated_at);

-- One message in a room. `rev` grows with every insert and change in the
-- whole database, so a phone that asks for rev > N misses nothing.
CREATE TABLE IF NOT EXISTS room_messages (
    rev             INTEGER NOT NULL UNIQUE,
    id              TEXT PRIMARY KEY,
    room_id         TEXT NOT NULL REFERENCES rooms(id),
    sender_id       TEXT REFERENCES users(id),
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('complete', 'streaming', 'failed', 'queued')),
    to_agent        INTEGER NOT NULL DEFAULT 0,
    reply_to        TEXT,
    shared          TEXT,
    decision_id     TEXT,
    idempotency_key TEXT,
    created_at      TEXT NOT NULL,
    UNIQUE (room_id, sender_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS room_messages_room ON room_messages(room_id, rev);

-- Voice notes and pictures in a person's own conversation with the agent.
-- `heard` is what Hermes made of a voice note.
CREATE TABLE IF NOT EXISTS room_media (
    attachment_id TEXT PRIMARY KEY REFERENCES attachments(id),
    message_id    TEXT NOT NULL REFERENCES room_messages(id),
    room_id       TEXT NOT NULL REFERENCES rooms(id),
    place         INTEGER NOT NULL,
    heard         TEXT
);
CREATE INDEX IF NOT EXISTS room_media_message ON room_media(message_id, place);

-- What a coach told the staff's agent about a player, a team or a match,
-- saved by the agent with the coach taken from the conversation (never from
-- the text). Never changed: a correction is a new note.
CREATE TABLE IF NOT EXISTS staff_notes (
    id            TEXT PRIMARY KEY,
    staff_id      TEXT NOT NULL REFERENCES staffs(id),
    author_id     TEXT NOT NULL REFERENCES users(id),
    subject_type  TEXT NOT NULL CHECK (subject_type IN ('player', 'team', 'match', 'other')),
    subject_id    TEXT,
    subject_label TEXT NOT NULL,
    kind          TEXT NOT NULL,
    text          TEXT NOT NULL,
    match_id      TEXT,
    clip          TEXT,
    source        TEXT NOT NULL CHECK (source IN ('direct', 'staff')),
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS staff_notes_subject ON staff_notes(staff_id, subject_id, created_at);

-- A game a coach wrote down because there is no published report for it.
CREATE TABLE IF NOT EXISTS staff_games (
    id          TEXT PRIMARY KEY,
    staff_id    TEXT NOT NULL REFERENCES staffs(id),
    opponent    TEXT NOT NULL,
    starts_at   TEXT NOT NULL,
    home        INTEGER,
    venue       TEXT,
    official_id TEXT,
    created_by  TEXT REFERENCES users(id),
    created_at  TEXT NOT NULL
);

-- What a staff has agreed for a game, and what was proposed (decisions.py).
CREATE TABLE IF NOT EXISTS staff_decisions (
    id                TEXT PRIMARY KEY,
    staff_id          TEXT NOT NULL REFERENCES staffs(id),
    room_id           TEXT NOT NULL REFERENCES rooms(id),
    message_id        TEXT,
    source_message_id TEXT,
    game_id           TEXT NOT NULL,
    side              TEXT NOT NULL CHECK (side IN ('offense', 'defense', 'other')),
    text              TEXT NOT NULL,
    subject_id        TEXT,
    subject_label     TEXT,
    source            TEXT,
    reported_by       TEXT REFERENCES users(id),
    passive           INTEGER NOT NULL DEFAULT 0,
    refs              TEXT,
    view              TEXT,
    reviewed          TEXT,
    origin            TEXT NOT NULL CHECK (origin IN ('agent', 'person')),
    status            TEXT NOT NULL CHECK (status IN
                      ('proposed', 'dismissed', 'superseded', 'active', 'replaced', 'withdrawn')),
    version           INTEGER NOT NULL,
    replaces          TEXT REFERENCES staff_decisions(id),
    recorded_by       TEXT REFERENCES users(id),
    recorded_at       TEXT,
    follow_up         INTEGER NOT NULL DEFAULT 0,
    closed_by         TEXT REFERENCES users(id),
    closed_at         TEXT,
    idempotency_key   TEXT,
    created_at        TEXT NOT NULL,
    -- Only a person records.
    CHECK (status NOT IN ('active', 'replaced', 'withdrawn') OR recorded_by IS NOT NULL),
    UNIQUE (room_id, recorded_by, idempotency_key)
);
CREATE INDEX IF NOT EXISTS staff_decisions_staff ON staff_decisions(staff_id, status);
CREATE INDEX IF NOT EXISTS staff_decisions_message ON staff_decisions(message_id);

-- Who is talking to the agent in a room with several people, without
-- naming it each time.
CREATE TABLE IF NOT EXISTS room_dialogs (
    room_id TEXT NOT NULL REFERENCES rooms(id),
    user_id TEXT NOT NULL REFERENCES users(id),
    last_at TEXT NOT NULL,
    PRIMARY KEY (room_id, user_id)
);

-- The season a staff follows (season.py): one row per staff, written by the
-- agent's own job. Without a row the staff has only its own games.
CREATE TABLE IF NOT EXISTS staff_seasons (
    staff_id       TEXT PRIMARY KEY REFERENCES staffs(id),
    season         TEXT NOT NULL,
    competition_id TEXT NOT NULL,
    competition    TEXT NOT NULL,
    source         TEXT NOT NULL,
    source_url     TEXT,
    checked_at     TEXT NOT NULL,
    problem        TEXT,
    problem_at     TEXT,
    job            TEXT  -- the agent's own task that keeps it, by name
);

-- The official games. starts_at is a day when the time is not confirmed and
-- empty when there is no date.
CREATE TABLE IF NOT EXISTS staff_fixtures (
    staff_id       TEXT NOT NULL REFERENCES staffs(id),
    competition_id TEXT NOT NULL,
    id             TEXT NOT NULL,
    opponent       TEXT NOT NULL,
    opponent_id    TEXT,
    home           INTEGER NOT NULL,
    venue          TEXT,
    starts_at      TEXT,
    status         TEXT NOT NULL,
    score_for      INTEGER,
    score_against  INTEGER,
    conflict       TEXT,
    source_url     TEXT,
    seen_at        TEXT NOT NULL,
    changed_at     TEXT,
    PRIMARY KEY (staff_id, competition_id, id)
);

-- The rules of a competition a staff plays in, as its organiser gives them
-- (season.py, rules.py). Without a row a game has no rules of its own.
CREATE TABLE IF NOT EXISTS staff_competitions (
    staff_id       TEXT NOT NULL REFERENCES staffs(id),
    competition_id TEXT NOT NULL,
    name           TEXT NOT NULL,
    rules          TEXT,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (staff_id, competition_id)
);

-- How far the scout of a game is, as the job last said.
CREATE TABLE IF NOT EXISTS staff_scouts (
    staff_id    TEXT NOT NULL REFERENCES staffs(id),
    game_id     TEXT NOT NULL,
    state       TEXT NOT NULL,
    problem     TEXT,
    checked_at  TEXT NOT NULL,
    verified_at TEXT,
    planned_on   TEXT,  -- the day the job begins by itself
    requested_by TEXT REFERENCES users(id),
    requested_at TEXT,  -- a coach asked for it now; it holds until tip-off
    PRIMARY KEY (staff_id, game_id)
);

-- Something that changed for a game: its place in the schedule, or a new
-- version of its scout. The event key makes the same event one row.
CREATE TABLE IF NOT EXISTS staff_changes (
    id           TEXT PRIMARY KEY,
    staff_id     TEXT NOT NULL REFERENCES staffs(id),
    game_id      TEXT NOT NULL,
    kind         TEXT NOT NULL,
    event_key    TEXT NOT NULL,
    report_item  TEXT,
    from_version INTEGER,
    to_version   INTEGER,
    data         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    UNIQUE (staff_id, event_key)
);

-- A change asks the staff to look at one recorded decision again.
CREATE TABLE IF NOT EXISTS staff_reviews (
    id          TEXT PRIMARY KEY,
    staff_id    TEXT NOT NULL REFERENCES staffs(id),
    change_id   TEXT NOT NULL REFERENCES staff_changes(id),
    decision_id TEXT NOT NULL REFERENCES staff_decisions(id),
    question    TEXT NOT NULL,
    reason      TEXT NOT NULL,
    data        TEXT,
    status      TEXT NOT NULL CHECK (status IN ('open', 'kept', 'closed', 'superseded')),
    closed_by   TEXT REFERENCES users(id),
    closed_at   TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE (change_id, decision_id)
);

-- Who wants notifications for a staff (nobody until they ask), and which
-- events each has been told.
CREATE TABLE IF NOT EXISTS staff_notify (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    enabled    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id)
);
-- The same for changes to the staff's decisions (alerts.py), asked for on
-- its own, and what has happened to tell about.
CREATE TABLE IF NOT EXISTS staff_alerts_on (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    enabled    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id)
);
-- The same for a finished answer in my own room with the agent (rooms.py,
-- 0.20.0), and how far I have had each room on screen.
CREATE TABLE IF NOT EXISTS staff_replies_on (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    enabled    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id)
);
CREATE TABLE IF NOT EXISTS room_seen (
    room_id    TEXT NOT NULL REFERENCES rooms(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    rev        INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (room_id, user_id)
);
CREATE TABLE IF NOT EXISTS staff_alerts (
    decision_id TEXT NOT NULL REFERENCES staff_decisions(id),
    status      TEXT NOT NULL CHECK (status IN ('active', 'withdrawn')),
    staff_id    TEXT NOT NULL REFERENCES staffs(id),
    game_id     TEXT NOT NULL,
    actor_id    TEXT NOT NULL REFERENCES users(id),
    created_at  TEXT NOT NULL,
    done_at     TEXT,
    PRIMARY KEY (decision_id, status)
);
CREATE TABLE IF NOT EXISTS staff_told (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    event_key  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id, event_key)
);

-- What the gameplan adds to a decision (plan.py): its place, its section,
-- further players and whether the players' copy may have it.
CREATE TABLE IF NOT EXISTS staff_plan_points (
    decision_id TEXT PRIMARY KEY REFERENCES staff_decisions(id),
    section     TEXT NOT NULL,
    for_players INTEGER NOT NULL,
    more        TEXT NOT NULL,
    position    REAL NOT NULL,
    basis       TEXT,
    mark        INTEGER NOT NULL,
    updated_by  TEXT REFERENCES users(id),
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staff_plan_revisions (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    game_id    TEXT NOT NULL,
    number     INTEGER NOT NULL,
    hash       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, game_id, number)
);
-- A finished PDF. The file is written once and never again.
CREATE TABLE IF NOT EXISTS staff_plan_editions (
    id              TEXT PRIMARY KEY,
    staff_id        TEXT NOT NULL REFERENCES staffs(id),
    game_id         TEXT NOT NULL,
    number          INTEGER NOT NULL,
    audience        TEXT NOT NULL CHECK (audience IN ('players', 'staff', 'quick')),
    revision        INTEGER NOT NULL,
    points          TEXT NOT NULL,
    scout           TEXT,
    pages           INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    size            INTEGER NOT NULL,
    created_by      TEXT NOT NULL REFERENCES users(id),
    idempotency_key TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    UNIQUE (staff_id, game_id, audience, number),
    UNIQUE (staff_id, created_by, idempotency_key)
);
-- A coach asked the agent to look at the plan.
CREATE TABLE IF NOT EXISTS staff_plan_checks (
    id              TEXT PRIMARY KEY,
    thread_id       TEXT NOT NULL,
    staff_id        TEXT NOT NULL REFERENCES staffs(id),
    game_id         TEXT NOT NULL,
    user_id         TEXT NOT NULL REFERENCES users(id),
    revision        INTEGER NOT NULL,
    question        TEXT,
    scout           TEXT,
    status          TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed')),
    answer          TEXT,
    idempotency_key TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    done_at         TEXT,
    UNIQUE (staff_id, user_id, idempotency_key)
);

-- The staff's open questions and its principles (coaching.py). `ref` is what
-- a question came from, so the same source is one question.
CREATE TABLE IF NOT EXISTS staff_questions (
    id              TEXT PRIMARY KEY,
    staff_id        TEXT NOT NULL REFERENCES staffs(id),
    game_id         TEXT,
    text            TEXT NOT NULL,
    origin          TEXT NOT NULL CHECK (origin IN ('coach', 'message', 'scout')),
    ref             TEXT,
    message_id      TEXT,
    refs            TEXT NOT NULL,
    players         TEXT NOT NULL,
    said_by         TEXT REFERENCES users(id),
    status          TEXT NOT NULL CHECK (status IN ('open', 'resolved')),
    version         INTEGER NOT NULL,
    created_by      TEXT REFERENCES users(id),
    created_at      TEXT NOT NULL,
    idempotency_key TEXT,
    UNIQUE (staff_id, ref),
    UNIQUE (staff_id, created_by, idempotency_key)
);
CREATE TABLE IF NOT EXISTS staff_question_events (
    staff_id    TEXT NOT NULL REFERENCES staffs(id),
    question_id TEXT NOT NULL REFERENCES staff_questions(id),
    kind        TEXT NOT NULL CHECK (kind IN ('resolved', 'reopened')),
    user_id     TEXT NOT NULL REFERENCES users(id),
    reason      TEXT,
    decision_id TEXT REFERENCES staff_decisions(id),
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staff_principles (
    id         TEXT PRIMARY KEY,
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    seed       TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (staff_id, seed)
);
-- A version is never rewritten. The one without a closed_at that is not a
-- draft is the one that stands.
CREATE TABLE IF NOT EXISTS staff_principle_versions (
    principle_id    TEXT NOT NULL REFERENCES staff_principles(id),
    staff_id        TEXT NOT NULL REFERENCES staffs(id),
    number          INTEGER NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('draft', 'earlier', 'active', 'retired')),
    text            TEXT NOT NULL,
    category        TEXT NOT NULL,
    scope           TEXT,
    source          TEXT,
    based_on        INTEGER,
    created_by      TEXT REFERENCES users(id),
    created_at      TEXT NOT NULL,
    decided_by      TEXT REFERENCES users(id),
    decided_at      TEXT,
    closed_by       TEXT REFERENCES users(id),
    closed_at       TEXT,
    idempotency_key TEXT,
    PRIMARY KEY (principle_id, number),
    UNIQUE (staff_id, created_by, idempotency_key),
    -- Only a person adopts or retires.
    CHECK (status NOT IN ('active', 'retired') OR decided_by IS NOT NULL OR created_by IS NOT NULL)
);
-- A coach looked at a coming plan after a principle changed.
CREATE TABLE IF NOT EXISTS staff_principle_reviews (
    staff_id     TEXT NOT NULL REFERENCES staffs(id),
    principle_id TEXT NOT NULL REFERENCES staff_principles(id),
    number       INTEGER NOT NULL,
    game_id      TEXT NOT NULL,
    user_id      TEXT NOT NULL REFERENCES users(id),
    created_at   TEXT NOT NULL,
    PRIMARY KEY (principle_id, number, game_id)
);

-- A person's own favorites and watchlists in one staff (find.py). Taken out
-- ones stay with a time, so an undo puts them back where they were.
CREATE TABLE IF NOT EXISTS staff_favorites (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    kind       TEXT NOT NULL CHECK (kind IN ('player', 'club', 'game')),
    ref        TEXT NOT NULL,
    label      TEXT NOT NULL,
    added_at   TEXT NOT NULL,
    removed_at TEXT,
    PRIMARY KEY (staff_id, user_id, kind, ref)
);
CREATE TABLE IF NOT EXISTS staff_lists (
    id              TEXT PRIMARY KEY,
    staff_id        TEXT NOT NULL REFERENCES staffs(id),
    user_id         TEXT NOT NULL REFERENCES users(id),
    name            TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    removed_at      TEXT,
    UNIQUE (staff_id, user_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS staff_list_items (
    list_id    TEXT NOT NULL REFERENCES staff_lists(id),
    kind       TEXT NOT NULL CHECK (kind IN ('player', 'club', 'game')),
    ref        TEXT NOT NULL,
    label      TEXT NOT NULL,
    added_at   TEXT NOT NULL,
    removed_at TEXT,
    PRIMARY KEY (list_id, kind, ref)
);

CREATE TABLE IF NOT EXISTS room_revs (
    id  INTEGER PRIMARY KEY CHECK (id = 1),
    rev INTEGER NOT NULL
);

-- The "intelligence" feature: how far a person has looked, who wants to be
-- told, and what waits to be sent. One row per person, game, event and
-- revision, so nothing is sent twice.
CREATE TABLE IF NOT EXISTS staff_intel_seen (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    game_id    TEXT NOT NULL DEFAULT '',  -- '' is the whole league
    claims     INTEGER NOT NULL,
    signals    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id, game_id)
);

CREATE TABLE IF NOT EXISTS staff_intel_on (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    enabled    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (staff_id, user_id)
);

CREATE TABLE IF NOT EXISTS staff_intel_out (
    staff_id   TEXT NOT NULL REFERENCES staffs(id),
    user_id    TEXT NOT NULL REFERENCES users(id),
    game_id    TEXT NOT NULL,
    event_id   TEXT NOT NULL,
    revision   INTEGER NOT NULL,
    change_id  TEXT NOT NULL REFERENCES staff_changes(id),
    correction INTEGER NOT NULL DEFAULT 0,
    state      TEXT NOT NULL CHECK (state IN ('queued', 'sent', 'cancelled')),
    reason     TEXT,
    send_after TEXT NOT NULL,
    created_at TEXT NOT NULL,
    done_at    TEXT,
    PRIMARY KEY (staff_id, user_id, game_id, event_id, revision)
);
"""

SCHEMA_VERSION = 1


def new_id() -> str:
    return uuid.uuid4().hex


def now_iso(offset_seconds: float = 0) -> str:
    """UTC timestamp in a fixed-width format, so strings compare like times."""
    t = datetime.now(UTC) + timedelta(seconds=offset_seconds)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Database:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        # Case-blind comparison that also knows æ, ø and å (SQLite's own
        # lower() only knows A-Z).
        self._conn.create_function("fold", 1, lambda v: v.casefold() if isinstance(v, str) else v, deterministic=True)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        # Which agent a conversation is with. NULL is the user's own agent.
        if "agent_name" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(conversations)")}:
            self._conn.execute("ALTER TABLE conversations ADD COLUMN agent_name TEXT")
        # An added agent can talk through its app channel (an address on the
        # same machine as its API, set by an admin).
        if "channel_url" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(added_agents)")}:
            self._conn.execute("ALTER TABLE added_agents ADD COLUMN channel_url TEXT")
        # Which pairing code a device came in with, so its tunnel access can
        # be found again (the app plugin's own entrance).
        if "pairing_code_id" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(devices)")}:
            self._conn.execute("ALTER TABLE devices ADD COLUMN pairing_code_id TEXT")
        # Who a person is to the agent: "own" (the person whose agent it is,
        # as before) or "rooms" (a member of a staff, who reaches only the
        # rooms, the staff's library and their own devices).
        if "scope" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(users)")}:
            self._conn.execute("ALTER TABLE users ADD COLUMN scope TEXT NOT NULL DEFAULT 'own'")
        # A direct room belongs to one member of the staff: only they open it.
        if "member_id" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(rooms)")}:
            self._conn.execute("ALTER TABLE rooms ADD COLUMN member_id TEXT REFERENCES users(id)")
        # How far the agent has read in a room: a message's own `rev` moves
        # when it changes, so it cannot tell.
        if "seen_rev" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(rooms)")}:
            self._conn.execute("ALTER TABLE rooms ADD COLUMN seen_rev INTEGER")
        # A notification being sent: the app's server and the agent's own job
        # both empty the queue, and each row is taken by one of them.
        if "busy_until" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(push_queue)")}:
            self._conn.execute("ALTER TABLE push_queue ADD COLUMN busy_until TEXT")
        # Which app the phone's push address belongs to, when it says so.
        if "push_topic" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(devices)")}:
            self._conn.execute("ALTER TABLE devices ADD COLUMN push_topic TEXT")
        # Why something is missing from a message: a file, or the reply itself.
        if "issues" not in {r["name"] for r in self._conn.execute("PRAGMA table_info(room_messages)")}:
            self._conn.execute("ALTER TABLE room_messages ADD COLUMN issues TEXT")
        # A scout a coach asked for before its time (0.10.0).
        for table, columns in (("staff_seasons", ("job TEXT",)),
                               ("staff_scouts", ("planned_on TEXT", "requested_by TEXT", "requested_at TEXT"))):
            have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for column in columns:
                if column.split()[0] not in have:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        # PDF editions are numbered per audience since 0.12.0. The saved ones
        # keep the number that is printed in them.
        made = self._conn.execute("SELECT sql FROM sqlite_master WHERE name = 'staff_plan_editions'").fetchone()["sql"]
        if "UNIQUE (staff_id, game_id, number)" in made:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(made.replace("staff_plan_editions", "staff_plan_editions_new", 1).replace(
                    "UNIQUE (staff_id, game_id, number)", "UNIQUE (staff_id, game_id, audience, number)"))
                self._conn.execute("INSERT INTO staff_plan_editions_new SELECT * FROM staff_plan_editions")
                self._conn.execute("DROP TABLE staff_plan_editions")
                self._conn.execute("ALTER TABLE staff_plan_editions_new RENAME TO staff_plan_editions")
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS rooms_direct ON rooms(staff_id, member_id)"
                           " WHERE member_id IS NOT NULL")
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        return self.execute(sql, params).fetchone()

    def all(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        return self.execute(sql, params).fetchall()

    def scalar(self, sql: str, params: tuple | dict = ()) -> Any:
        row = self.one(sql, params)
        return row[0] if row else None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
