"""The phone app as a Hermes channel.

The app's server talks to this adapter over HTTP:

    POST /v1/messages        a message from the person: {chat_id, text, files,
                             voice}; voice: the one file is a voice message
    GET  /v1/events?after=N&boot=B  what Hermes sends, as server-sent events
    GET  /v1/files/<id>      a file Hermes sent
    DELETE /v1/chats/<chat_id>  forget a chat: Hermes' session for it is
                             deleted, the way `hermes sessions delete` does

Every request needs `Authorization: Bearer <APP_KEY>` (by default the
profile's API_SERVER_KEY). The adapter keeps the last events in memory so a
reconnecting listener misses nothing; it stores no conversation itself.
Each start of the adapter has its own `boot` id: a listener that gives an old
one gets everything the new start has kept.

Events (each carries chat_id, and in_turn: whether Hermes was answering a
message in that chat when it was sent):

    turn.started   Hermes began answering
    text           reply text; final=false for a preview still being written,
                   true for a finished piece. `interim` marks a note written
                   before the agent goes on working
    tool           the agent's tool progress, one line
    file           a file: file_id, name, media_type, size
    turn.done      Hermes finished: outcome success, failure or cancelled
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import datetime
import hmac
import json
import logging
import mimetypes
import os
import shutil
import sys
import time
import uuid
from collections import deque
from typing import Any, Optional

from aiohttp import web

from gateway.config import Platform, PlatformConfig
from gateway.platforms._shared import get_scoped_secret, seed_extra_from_env
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
    cache_audio_from_bytes,
    cache_document_from_bytes,
    cache_image_from_bytes,
)
from gateway.platforms.event import MessageEvent, MessageType

from . import vpn as _vpn

# What this Hermes' MessageEvent takes: channel_context came with group
# backfill; an older Hermes gets the room's messages without it.
try:
    _EVENT_FIELDS = {f.name for f in dataclasses.fields(MessageEvent)}
except TypeError:
    import inspect

    _EVENT_FIELDS = set(inspect.signature(MessageEvent).parameters)

logger = logging.getLogger(__name__)

NAME = "app"
DEFAULT_PORT = 8650
KEEP_EVENTS = 2000
KEEP_FILES_SECONDS = 3600
MAX_BODY = 64 * 1024 * 1024
KEEPALIVE_SECONDS = 15


def _secret(name: str, default: str = "") -> str:
    return str(get_scoped_secret(name, default) or "").strip()


def _key() -> str:
    """APP_KEY, else the profile's API_SERVER_KEY, else a key of the plugin's
    own, made once and kept in <Hermes home>/app/channel.key."""
    found = _secret("APP_KEY") or _secret("API_SERVER_KEY")
    if found:
        return found
    import secrets

    from hermes_constants import get_hermes_home

    path = get_hermes_home() / "app" / "channel.key"
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_urlsafe(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(key + "\n")
        return key


class AppAdapter(BasePlatformAdapter):
    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform(NAME))
        # Restart notices are for chat networks; the app shows the agent's state itself.
        config.gateway_restart_notification = False
        self.host = _secret("APP_HOST") or "127.0.0.1"
        self.port = int(_secret("APP_PORT") or DEFAULT_PORT)
        self._events: deque[dict] = deque(maxlen=KEEP_EVENTS)
        self._seq = 0
        self._boot = uuid.uuid4().hex[:12]
        self._changed = asyncio.Condition()
        self._busy: set[str] = set()  # chats Hermes is answering right now
        self._tool_messages: set[str] = set()  # message ids that are tool progress
        self._files: dict[str, tuple[float, str, str, str]] = {}  # id -> (time, path, name, type)
        self._runner: Optional[web.AppRunner] = None
        self._api: Optional[asyncio.Task] = None

    # ---- lifecycle

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if not _key():
            logger.error("app: no APP_KEY or API_SERVER_KEY; not starting")
            return False
        app = web.Application(client_max_size=MAX_BODY, middlewares=[self._auth])
        app.router.add_get("/v1/health", self._health)
        app.router.add_post("/v1/messages", self._inbound)
        app.router.add_get("/v1/events", self._stream)
        app.router.add_get("/v1/files/{file_id}", self._file)
        app.router.add_delete("/v1/chats/{chat_id}", self._forget_chat)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()
        self._mark_connected()
        logger.info("app: listening on %s:%s", self.host, self.port)
        # ---- Orbit VPN hook (vpn.py): start this Hermes' WireGuard entrance.
        self._vpn_proc = None
        try:
            # This profile's own settings: one gateway can serve several.
            listen, api = _secret("APP_VPN_PORT"), _secret("APP_API_PORT") or str(self.port)
            self._vpn_proc = _vpn.start_endpoint(int(listen) if listen else None, int(api))
        except Exception:  # the chat must work even if the entrance does not
            logger.exception("app: WireGuard entrance not started")
        # ---- end Orbit VPN hook
        self._start_app_api()
        return True

    def _start_app_api(self) -> None:
        """The app's own API (topics, files, pairing, the agent's pages),
        when APP_API_PORT is set and the Orbit code lies next to this file.
        It talks to Hermes through this channel, in the same process."""
        port = _secret("APP_API_PORT")
        if not port:
            return
        here = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isdir(os.path.join(here, "orbit_server")):
            logger.warning("app: APP_API_PORT is set, but orbit_server is not next to the plugin")
            return
        if here not in sys.path:
            sys.path.insert(0, here)
        from orbit_server import embedded

        channel = f"http://127.0.0.1:{self.port}"
        host = _secret("APP_API_HOST") or "0.0.0.0"
        self._api = asyncio.create_task(embedded.serve(host, int(port), channel, _key()))
        self._api.add_done_callback(_report_end)

    async def disconnect(self) -> None:
        # ---- Orbit VPN hook (vpn.py): stop the WireGuard entrance.
        _vpn.stop_endpoint(getattr(self, "_vpn_proc", None))
        self._vpn_proc = None
        # ---- end Orbit VPN hook
        if self._api is not None:
            self._api.cancel()
            self._api = None
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self._mark_disconnected()

    # ---- HTTP

    @web.middleware
    async def _auth(self, request: web.Request, handler):
        given = request.headers.get("Authorization", "")
        expected = f"Bearer {_key()}"
        if not hmac.compare_digest(given.encode(), expected.encode()):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def _health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "seq": self._seq, "boot": self._boot})

    async def _inbound(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            chat_id = str(body["chat_id"]).strip()
            text = str(body.get("text") or "")
            files = list(body.get("files") or [])
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "bad_request"}, status=400)
        if not chat_id or (not text.strip() and not files):
            return web.json_response({"error": "bad_request"}, status=400)
        media_urls, media_types = [], []
        try:
            for f in files:
                data = base64.b64decode(f["data"], validate=True)
                name = str(f.get("name") or "file")
                kind = str(f.get("media_type") or mimetypes.guess_type(name)[0] or "application/octet-stream")
                if kind.startswith("image/"):
                    ext = mimetypes.guess_extension(kind) or ".jpg"
                    media_urls.append(cache_image_from_bytes(data, ext))
                elif kind.startswith("audio/"):
                    ext = os.path.splitext(name)[1] or mimetypes.guess_extension(kind) or ".m4a"
                    media_urls.append(cache_audio_from_bytes(data, ext))
                else:
                    media_urls.append(cache_document_from_bytes(data, name))
                media_types.append(kind)
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "bad_file"}, status=400)
        kind = MessageType.TEXT
        if media_types:
            if all(t.startswith("image/") for t in media_types):
                kind = MessageType.PHOTO
            elif bool(body.get("voice")) and any(t.startswith("audio/") for t in media_types):
                # A voice message: Hermes transcribes it, as on Telegram. Photos
                # and documents that came along keep their own type.
                kind = MessageType.VOICE
            else:
                kind = MessageType.DOCUMENT
        # A room (several people, one session) comes as a group chat with the
        # sender's id and name, as from Hermes' other group channels; what was
        # said there without addressing the agent comes as channel_context.
        # Without these fields a message is the owner's, as before.
        group = body.get("chat_type") == "group"
        source = self.build_source(
            chat_id=chat_id, chat_name=str(body.get("chat_name") or chat_id), chat_type="group" if group else "dm",
            user_id=str(body.get("user_id") or "member") if group else "owner",
            user_name=str(body.get("user_name") or ("Member" if group else "Owner")))
        message_id = uuid.uuid4().hex
        extra: dict[str, Any] = {}
        context = str(body.get("channel_context") or "").strip()
        if group and context and "channel_context" in _EVENT_FIELDS:
            extra["channel_context"] = context
        event = MessageEvent(
            text=text, message_type=kind, source=source, message_id=message_id,
            timestamp=datetime.datetime.now(), media_urls=media_urls, media_types=media_types, **extra)
        seq = self._seq
        asyncio.create_task(self.handle_message(event))
        return web.json_response({"accepted": True, "message_id": message_id, "seq": seq}, status=202)

    async def _forget_chat(self, request: web.Request) -> web.Response:
        """Deletes Hermes' session for a chat the person deleted in the app.
        The chat gets a fresh, empty session, so a message to it later starts
        over. What the agent chose to remember stays in its memory."""
        chat_id = request.match_info["chat_id"].strip()
        if not chat_id:
            return web.json_response({"error": "bad_request"}, status=400)
        if chat_id in self._busy:
            return web.json_response({"error": "busy"}, status=409)
        store = getattr(self, "_session_store", None)
        if store is None:
            return web.json_response({"error": "no_sessions"}, status=503)
        group = chat_id.startswith("room-")
        source = self.build_source(chat_id=chat_id, chat_name=chat_id, chat_type="group" if group else "dm",
                                   user_id="member" if group else "owner", user_name="Owner")
        key = self._source_session_key(source)
        old = store.peek_session_id(key)
        if not old:
            return web.json_response({"deleted": False})
        store.reset_session(key)
        hermes = shutil.which("hermes")
        if hermes is None:
            return web.json_response({"error": "no_cli"}, status=500)
        proc = await asyncio.create_subprocess_exec(
            hermes, "sessions", "delete", "--yes", old,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        _, err = await proc.communicate()
        if proc.returncode != 0:
            logger.warning("app: session %s not deleted: %s", old, err.decode(errors="replace")[-300:])
            return web.json_response({"error": "not_deleted"}, status=500)
        return web.json_response({"deleted": True})

    async def _stream(self, request: web.Request) -> web.StreamResponse:
        after = request.query.get("after", "")
        chat = request.query.get("chat_id") or None
        try:
            cursor = self._seq if after in ("", "now") else int(after)
        except ValueError:
            return web.json_response({"error": "bad_request"}, status=400)
        if request.query.get("boot") not in (None, self._boot):
            cursor = 0  # the listener's place was in an earlier start
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        if self._events and cursor < self._events[0]["seq"] - 1:
            await resp.write(b"event: gap\ndata: {}\n\n")  # older events are gone
        while True:
            pending = [e for e in self._events if e["seq"] > cursor and (chat is None or e["chat_id"] == chat)]
            for e in pending:
                line = f"id: {e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                await resp.write(line.encode())
            if self._events:
                cursor = max(cursor, self._events[-1]["seq"])
            async with self._changed:
                try:
                    await asyncio.wait_for(self._changed.wait(), KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")

    async def _file(self, request: web.Request) -> web.StreamResponse:
        self._forget_old_files()
        entry = self._files.get(request.match_info["file_id"])
        if entry is None or not os.path.isfile(entry[1]):
            return web.json_response({"error": "not_found"}, status=404)
        _, path, name, kind = entry
        return web.FileResponse(path, headers={
            "Content-Type": kind, "Content-Disposition": f'attachment; filename="{name}"'})

    # ---- events

    async def _emit(self, kind: str, chat_id: str, **fields: Any) -> None:
        self._seq += 1
        self._events.append({
            "seq": self._seq, "boot": self._boot, "type": kind, "chat_id": str(chat_id),
            "in_turn": str(chat_id) in self._busy, "at": round(time.time(), 3), **fields})
        async with self._changed:
            self._changed.notify_all()

    def _forget_old_files(self) -> None:
        cutoff = time.time() - KEEP_FILES_SECONDS
        for file_id in [k for k, v in self._files.items() if v[0] < cutoff]:
            self._files.pop(file_id, None)

    async def _offer_file(self, chat_id: str, path: str, name: Optional[str], caption: Optional[str]) -> SendResult:
        if not os.path.isfile(path):
            return SendResult(success=False, error="file not found")
        self._forget_old_files()
        file_id = uuid.uuid4().hex
        name = name or os.path.basename(path)
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self._files[file_id] = (time.time(), path, name, kind)
        await self._emit("file", chat_id, file_id=file_id, name=name, media_type=kind,
                         size=os.path.getsize(path), caption=caption or "")
        if caption and chat_id in self._busy:
            # In a reply the caption is part of the text; on its own it
            # stays with the file, as one message.
            await self._emit("text", chat_id, text=caption, final=True, interim=False, message_id=file_id)
        return SendResult(success=True, message_id=file_id)

    # ---- what Hermes sends

    async def on_processing_start(self, event: MessageEvent) -> None:
        chat_id = event.source.chat_id
        self._busy.add(chat_id)
        await self._emit("turn.started", chat_id)

    async def on_processing_complete(self, event: MessageEvent, outcome) -> None:
        chat_id = event.source.chat_id
        await self._emit("turn.done", chat_id, outcome=str(getattr(outcome, "value", outcome)))
        self._busy.discard(chat_id)

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        meta = metadata or {}
        message_id = uuid.uuid4().hex
        interim = bool(meta.get("_interim_send"))
        if chat_id in self._busy and not interim and not meta.get("notify"):
            # Inside a turn, a send that is neither a note nor a finished
            # reply is Hermes' tool progress (the "💻 Running …" lines).
            self._tool_messages.add(message_id)
            await self._emit("tool", chat_id, label=_last_line(content), message_id=message_id)
        else:
            await self._emit("text", chat_id, text=content, final=True, interim=interim, message_id=message_id)
        return SendResult(success=True, message_id=message_id)

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False,
                           metadata: Optional[dict[str, Any]] = None) -> SendResult:
        if message_id in self._tool_messages:
            await self._emit("tool", chat_id, label=_last_line(content), message_id=message_id)
        else:
            await self._emit("text", chat_id, text=content, final=finalize, interim=False, message_id=message_id)
        return SendResult(success=True, message_id=message_id)

    def supports_draft_streaming(self, chat_type=None, metadata=None, chat_id=None) -> bool:
        return True

    async def send_draft(self, chat_id: str, draft_id: int, content: str,
                         metadata: Optional[dict[str, Any]] = None) -> SendResult:
        await self._emit("text", chat_id, text=content, final=False, interim=False, draft_id=draft_id)
        return SendResult(success=True)

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None,
                            file_name: Optional[str] = None, reply_to: Optional[str] = None,
                            metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._offer_file(chat_id, file_path, file_name, caption)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                              **kwargs) -> SendResult:
        return await self._offer_file(chat_id, image_path, None, caption)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._offer_file(chat_id, audio_path, None, caption)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._offer_file(chat_id, video_path, None, caption)

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None  # The app shows its own "working" state for a turn.

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": chat_id, "type": "dm"}


def _report_end(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("app: the app API stopped: %r", task.exception())


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def check_requirements() -> bool:
    return True


def validate_config(config) -> bool:
    return bool(_key())


def _env_enablement() -> dict | None:
    if not _secret("APP_PORT"):
        return None
    seed = seed_extra_from_env((("APP_PORT", "port", None),), home_env="APP_HOME_CHANNEL", home_default="home")
    return seed


def register(ctx):
    kwargs: dict[str, Any] = dict(
        name=NAME,
        label="App",
        adapter_factory=AppAdapter,
        check_fn=check_requirements,
        validate_config=validate_config,
        env_enablement_fn=_env_enablement,
        cron_deliver_env_var="APP_HOME_CHANNEL",
        max_message_length=0,
        emoji="📱",
        pii_safe=False,
        platform_hint=(
            "You are talking with the person through their own phone app. It shows markdown, "
            "pictures and files. Files you send with MEDIA: arrive in the app."),
    )
    from gateway.platform_registry import PlatformEntry
    known = {f.name for f in dataclasses.fields(PlatformEntry)}
    # The app's server authenticates the phone; there is no unknown sender to pair.
    for key, value in (("trusted_inbound", True), ("display_tier", "high"),
                       ("display_overrides", {"streaming": True})):
        if key in known:
            kwargs[key] = value
    ctx.register_platform(**kwargs)
    _register_tools(ctx)
    if hasattr(ctx, "register_cli_command"):
        ctx.register_cli_command(name=NAME, help="The phone app: set it up, pair a phone, tidy its access",
                                 setup_fn=_cli_setup, handler_fn=_cli)


def _register_tools(ctx) -> None:
    """The staff tools (notes, library) for agents with rooms; see
    orbit_server/tools.py. They refuse outside a staff conversation."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isdir(os.path.join(here, "orbit_server")):
        return
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        from orbit_server import tools
        tools.register(ctx)
    except Exception:  # never stop the channel for the tools
        logger.exception("app: the staff tools could not be registered")


def _cli_setup(subparser) -> None:
    """`hermes app setup` writes the settings and fetches the tunnel program;
    `hermes app pair` shows a pairing code; `hermes app tidy` removes the
    tunnel access of phones that can no longer use it."""
    subs = subparser.add_subparsers(dest="app_command")
    setup = subs.add_parser("setup", help="write the app's settings and fetch its tunnel program")
    setup.add_argument("--endpoint", default="",
                       help="the host or address phones dial (default: this machine's public address)")
    setup.add_argument("--port", type=int, default=None, help="the UDP port to listen on (default: a free one)")
    pair = subs.add_parser("pair", help="show a pairing code (a QR code) for the owner's phone")
    pair.add_argument("--name", default="", help="what the app calls this Hermes")
    pair.add_argument("--link", action="store_true", help="print the link instead of a QR code")
    pair.add_argument("--member", default="", help="pair a staff member (APP_FEATURES=rooms) instead of the owner")
    pair.add_argument("--staff", default="", help="the member's staff (lowercase, dashes)")
    pair.add_argument("--role", default="staff", choices=("coach", "staff"))
    subs.add_parser("tidy", help="remove the tunnel access of phones that can no longer use it")
    subs.add_parser("members", help="list staffs, members and rooms (APP_FEATURES=rooms)")
    remove = subs.add_parser("member-remove", help="take a member out of a staff")
    remove.add_argument("--staff", required=True)
    remove.add_argument("--member", required=True)
    room = subs.add_parser("room-add", help="a new room for a staff")
    room.add_argument("--staff", required=True)
    room.add_argument("--title", required=True)
    room.add_argument("--match", default=None)
    lib = subs.add_parser("library-add", help="a new version of a library item from a JSON file (APP_FEATURES=library)")
    lib.add_argument("--staff", required=True)
    lib.add_argument("--item", required=True)
    lib.add_argument("--file", required=True)
    lib.add_argument("--by", default="")
    subparser.set_defaults(func=_cli)


def _cli(args) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from orbit_server import embedded

    command = getattr(args, "app_command", None)
    if command == "setup":
        _setup(args)
        return
    if command == "pair":
        argv = ["pair", "--name", args.name] + (["--link"] if args.link else ["--qr"])
        if getattr(args, "member", ""):
            argv += ["--member", args.member, "--staff", args.staff, "--role", args.role]
    elif command == "tidy":
        argv = ["tidy"]
    elif command == "members":
        argv = ["members"]
    elif command == "member-remove":
        argv = ["member-remove", "--staff", args.staff, "--member", args.member]
    elif command == "room-add":
        argv = ["room-add", "--staff", args.staff, "--title", args.title] + (["--match", args.match] if args.match else [])
    elif command == "library-add":
        argv = ["library-add", "--staff", args.staff, "--item", args.item, "--file", args.file, "--by", args.by]
    else:
        print("Usage: hermes app setup [--endpoint HOST] [--port N] | "
              "hermes app pair [--name NAME] [--link] [--member NAME --staff STAFF --role coach|staff] | "
              "hermes app tidy | hermes app members | hermes app member-remove --staff S --member NAME | "
              "hermes app room-add --staff S --title T [--match ID] | "
              "hermes app library-add --staff S --item ID --file F.json")
        return
    try:
        embedded.main(argv)
    except Exception as err:  # the tunnel module is loaded by path, so match by name
        if type(err).__name__ not in ("VpnUnavailable", "VpnFull"):
            raise
        print(f"No pairing code: {err}. Run `hermes app setup` first.")
        raise SystemExit(1)


def _setup(args) -> None:
    from pathlib import Path

    from hermes_constants import get_hermes_home

    from . import setup

    try:
        setup.run(Path(get_hermes_home()), _vpn, endpoint=args.endpoint, port=args.port)
    except setup.SetupError as err:
        print(f"Not set up: {err}")
        raise SystemExit(1)
