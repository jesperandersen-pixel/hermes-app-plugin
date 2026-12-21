"""Looking after a person's agent: its personality, what it remembers and the
tasks it does on its own.

Orbit adds nothing of its own here. Everything is Hermes' own files and
commands inside the person's container:

- personality: `SOUL.md`
- memory: `memories/USER.md` and `memories/MEMORY.md`, entries split by `§`
- tasks: `hermes cron ...`, read back from `cron/jobs.json`
- abilities: `hermes tools ...` for the platform the app talks to
- connections: `hermes mcp ...`

The server reaches the container with `docker exec`. Nothing a person sends
goes through a shell: arguments are passed as a list and file contents on
standard input.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import sys
from urllib.parse import parse_qsl, urlsplit
from dataclasses import dataclass
from typing import Protocol

from .errors import ApiError

log = logging.getLogger("orbit.manage")

SEPARATOR = "\n§\n"
MEMORY_FILES = {"user": "memories/USER.md", "agent": "memories/MEMORY.md"}
_JOB_ID = re.compile(r"^[0-9a-f]{6,40}$")
_NAME = re.compile(r"^[a-z][a-z0-9_-]{1,30}$")
PLATFORM = "api_server"  # the Hermes platform the Orbit server talks to
APP_PLATFORM = "app"  # the app channel (profile-template/plugins/app)
_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


class Container(Protocol):
    """The three things the server does inside a person's container."""

    async def read(self, path: str) -> str: ...

    async def write(self, path: str, text: str) -> None: ...

    async def hermes(self, *args: str, timeout: float = 60, answers: str | None = None) -> str:
        """Run a Hermes command. `answers` is typed in for its questions."""
        ...

    async def latest(self, folder: str) -> tuple[str, str] | None:
        """Name and contents of the newest file in a folder, if there is one."""
        ...

    @property
    def data_dir(self) -> str:
        """Hermes' home inside the container, as the agent sees it."""
        ...

    async def put_file(self, path: str, data: bytes) -> str:
        """Place a file under Hermes' home. Returns the path the agent sees."""
        ...

    async def remove_upload(self, folder: str) -> None:
        """Remove one folder of files sent from the app (`uploads/<id>`)."""
        ...

    async def get_file(self, path: str, max_bytes: int) -> tuple[str, bytes] | None:
        """A regular file the agent named, by its absolute path in the
        container: (resolved path, contents). None when it is not there, is
        not a plain file or is larger than `max_bytes`."""
        ...


def unavailable(detail: str) -> ApiError:
    log.warning("agent management failed: %s", detail)
    return ApiError(503, "agent_unavailable", "The agent cannot be reached right now")


# Runs a command in a pseudo-terminal and relays it to stdin and stdout.
PTY_RELAY = r'''
import os, pty, select, sys
pid, fd = pty.fork()
if pid == 0:
    os.execvp(sys.argv[1], sys.argv[1:])
streams = [fd, 0]
while True:
    ready, _, _ = select.select(streams, [], [])
    if fd in ready:
        try:
            data = os.read(fd, 4096)
        except OSError:
            break
        if not data:
            break
        os.write(1, data)
    if 0 in ready:
        data = os.read(0, 4096)
        if not data:
            streams = [fd]
        else:
            os.write(fd, data)
_, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
'''


class Interactive(Protocol):
    async def read(self, timeout: float) -> str | None:
        """The next output, "" when nothing came in time, None once it has ended."""
        ...

    async def write(self, text: str) -> None: ...

    def stop(self) -> None: ...


class ProcessRun:
    def __init__(self, process):
        self._process = process

    async def read(self, timeout: float) -> str | None:
        try:
            data = await asyncio.wait_for(self._process.stdout.read(4096), timeout)
        except asyncio.TimeoutError:
            return ""
        return data.decode(errors="replace") if data else None

    async def write(self, text: str) -> None:
        self._process.stdin.write(text.encode())
        await self._process.stdin.drain()

    def stop(self) -> None:
        if self._process.returncode is None:
            self._process.kill()


class DockerContainer:
    """Runs commands in one container. `data_dir` is Hermes' home in it."""

    def __init__(self, docker: str, container: str, data_dir: str = "/opt/data"):
        self._docker, self._container, self._data = docker, container, data_dir.rstrip("/")
        self._python = "python3"

    @property
    def data_dir(self) -> str:
        return self._data

    async def _exec(self, args: list[str], stdin: bytes | None, timeout: float) -> str:
        return (await self._exec_bytes(args, stdin, timeout)).decode(errors="replace")

    def _command(self, args: list[str]) -> list[str]:
        return [self._docker, "exec", "-i", self._container, *args]

    async def _exec_bytes(self, args: list[str], stdin: bytes | None, timeout: float) -> bytes:
        try:
            process = await asyncio.create_subprocess_exec(
                *self._command(args),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(process.communicate(stdin or b""), timeout)
        except (OSError, asyncio.TimeoutError) as exc:
            raise unavailable(type(exc).__name__) from exc
        if process.returncode != 0:
            raise unavailable(f"exit {process.returncode}: {err.decode(errors='replace')[:200]}")
        return out

    async def read(self, path: str) -> str:
        # A file that is not there yet reads as empty.
        script = 'if [ -f "$1" ]; then cat "$1"; fi'
        return await self._exec(["sh", "-c", script, "sh", f"{self._data}/{path}"], None, 20)

    async def write(self, path: str, text: str) -> None:
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1.orbit-tmp" && mv "$1.orbit-tmp" "$1"'
        await self._exec(["sh", "-c", script, "sh", f"{self._data}/{path}"], text.encode(), 20)

    async def hermes(self, *args: str, timeout: float = 60, answers: str | None = None) -> str:
        return await self._exec(["hermes", *args], answers.encode() if answers else None, timeout)

    async def interactive(self, *args: str) -> "Interactive":
        """Starts a command in a pseudo-terminal in the container, for a
        program that only asks its questions when a person could answer."""
        try:
            process = await asyncio.create_subprocess_exec(
                *self._command([self._python, "-c", PTY_RELAY, *args]),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as exc:
            raise unavailable(type(exc).__name__) from exc
        return ProcessRun(process)

    async def put_file(self, path: str, data: bytes) -> str:
        target = f"{self._data}/{path}"
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1.orbit-tmp" && mv "$1.orbit-tmp" "$1"'
        await self._exec_bytes(["sh", "-c", script, "sh", target], data, 60)
        return target

    async def remove_upload(self, folder: str) -> None:
        if not re.fullmatch(r"uploads/[0-9a-f]{12}", folder):
            raise ValueError("not an upload folder")
        await self._exec_bytes(["rm", "-rf", "--", f"{self._data}/{folder}"], None, 20)

    async def get_file(self, path: str, max_bytes: int) -> tuple[str, bytes] | None:
        # Resolve links first, so a link cannot dress up another file, then
        # send the resolved path on the first line and the bytes after it.
        script = (
            'p=$(readlink -f -- "$1") || exit 0; [ -f "$p" ] || exit 0; '
            's=$(wc -c < "$p"); [ "$s" -le "$2" ] || exit 0; printf "%s\\n" "$p"; cat -- "$p"'
        )
        out = await self._exec_bytes(["sh", "-c", script, "sh", path, str(max_bytes)], None, 60)
        if not out:
            return None
        resolved, _, data = out.partition(b"\n")
        return resolved.decode(errors="replace"), data

    async def latest(self, folder: str) -> tuple[str, str] | None:
        script = 'f=$(ls -1 "$1" 2>/dev/null | sort | tail -1); if [ -n "$f" ]; then echo "$f"; cat "$1/$f"; fi'
        listing = await self._exec(["sh", "-c", script, "sh", f"{self._data}/{folder}"], None, 20)
        if not listing.strip():
            return None
        name, _, body = listing.partition("\n")
        return name, body


# The container name that means "here": code running inside the agent's Hermes.
LOCAL = "local"


class LocalContainer(DockerContainer):
    """The same, for code that runs inside the agent's own Hermes (the app
    plugin): commands run here, without docker."""

    def __init__(self, data_dir: str, hermes: str | None = None):
        super().__init__("", "", data_dir)
        self._hermes = hermes or shutil.which("hermes") or "hermes"
        self._python = sys.executable

    def _command(self, args: list[str]) -> list[str]:
        return [self._hermes, *args[1:]] if args and args[0] == "hermes" else args


# --- Memory -------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryEntry:
    id: str
    kind: str  # "user": about the person. "agent": the agent's own notes.
    text: str


def split_entries(text: str) -> list[str]:
    return [part.strip() for part in text.split("§") if part.strip()]


def _entry_id(kind: str, index: int, text: str) -> str:
    return f"{kind}-{index}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


async def list_memories(box: Container) -> list[MemoryEntry]:
    found: list[MemoryEntry] = []
    for kind, path in MEMORY_FILES.items():
        for index, text in enumerate(split_entries(await box.read(path))):
            found.append(MemoryEntry(_entry_id(kind, index, text), kind, text))
    return found


async def change_memory(box: Container, entry_id: str, new_text: str | None) -> None:
    """Replace one entry, or remove it when `new_text` is None. The id carries
    a fingerprint of the entry, so a list that changed in between is noticed."""
    kind = entry_id.split("-", 1)[0]
    if kind not in MEMORY_FILES:
        raise ApiError(404, "not_found", "Memory not found")
    entries = split_entries(await box.read(MEMORY_FILES[kind]))
    for index, text in enumerate(entries):
        if _entry_id(kind, index, text) == entry_id:
            if new_text is None:
                del entries[index]
            else:
                entries[index] = new_text.replace("§", "").strip()
            await box.write(MEMORY_FILES[kind], SEPARATOR.join(entries) + ("\n" if entries else ""))
            return
    raise ApiError(404, "not_found", "Memory not found")


# --- Tasks --------------------------------------------------------------------


def cron_expression(time: str, days: list[int]) -> str:
    """`07:00` on days 1-5 becomes `0 7 * * 1,2,3,4,5`. Days are 0 (Sunday) to
    6 (Saturday); none means every day."""
    match = _TIME.match(time)
    if not match or any(d not in range(7) for d in days):
        raise ApiError(422, "validation_error", "Give a time as HH:MM and days as 0-6")
    which = ",".join(str(d) for d in sorted(set(days))) if days and len(set(days)) < 7 else "*"
    return f"{int(match.group(2))} {int(match.group(1))} * * {which}"


def parse_expression(expr: str) -> tuple[str, list[int]] | None:
    """The reverse of `cron_expression`, for tasks made in the app. Other
    schedules (made in chat) return None and are shown as written."""
    match = re.fullmatch(r"(\d{1,2}) (\d{1,2}) \* \* (\*|[0-6](?:,[0-6])*|[0-6]-[0-6])", expr.strip())
    if not match or int(match.group(1)) > 59 or int(match.group(2)) > 23:
        return None
    field = match.group(3)
    if field == "*":
        days: list[int] = []
    elif "-" in field:
        low, high = (int(x) for x in field.split("-"))
        days = list(range(low, high + 1))
    else:
        days = [int(x) for x in field.split(",")]
    return f"{int(match.group(2)):02d}:{int(match.group(1)):02d}", days


async def list_tasks(box: Container) -> list[dict]:
    raw = await box.read("cron/jobs.json")
    try:
        jobs = json.loads(raw)["jobs"] if raw.strip() else []
    except (ValueError, KeyError, TypeError) as exc:
        raise unavailable("jobs.json could not be read") from exc
    tasks = []
    for job in jobs:
        expr = (job.get("schedule") or {}).get("expr") or job.get("schedule_display") or ""
        parsed = parse_expression(expr)
        tasks.append(
            {
                "id": job["id"],
                "name": job.get("name") or "",
                "prompt": job.get("prompt") or "",
                "schedule": expr,
                "time": parsed[0] if parsed else None,
                "days": parsed[1] if parsed else None,
                "enabled": bool(job.get("enabled")),
                "next_run_at": job.get("next_run_at"),
                "last_run_at": job.get("last_run_at"),
                "last_status": job.get("last_status"),
                "silent": bool(job.get("last_run_silent")),
                "deliver": str(job.get("deliver") or ""),
            }
        )
    return tasks


async def require_task(box: Container, task_id: str) -> dict:
    if _JOB_ID.match(task_id):
        for task in await list_tasks(box):
            if task["id"] == task_id:
                return task
    raise ApiError(404, "not_found", "Task not found")


async def create_task(box: Container, name: str, prompt: str, time: str, days: list[int], timezone: str) -> None:
    # Inside the Hermes (the app plugin) nothing watches the task's runs, so
    # the result goes to the app's home chat, which tells the phone. Through
    # the Orbit server it stays local and the server's watcher reports it.
    deliver = "app" if isinstance(box, LocalContainer) else "local"
    # `--` ends the options, so a prompt that starts with a dash stays a prompt.
    await box.hermes(
        "cron", "create", "--name", name, "--deliver", deliver, "--timezone", timezone,
        "--", cron_expression(time, days), prompt,
    )


async def last_result(box: Container, task_id: str) -> dict:
    """The text of the task's latest run, from the file Hermes writes for it."""
    await require_task(box, task_id)
    latest = await box.latest(f"cron/output/{task_id}")
    if latest is None:
        return {"ran_at": None, "text": ""}
    filename, body = latest
    marker = body.rfind("## Response")
    text = body[marker:].split("\n", 1)[1] if marker >= 0 and "\n" in body[marker:] else body
    return {"ran_at": filename.removesuffix(".md"), "text": text.strip()}


# --- Abilities and connections ------------------------------------------------

_TOOLSET = re.compile(r"^\s*[✓✗]\s+(enabled|disabled)\s+(\S+)\s+(.*)$")
_SERVER = re.compile(r"^\s+(\S+)\s+(\S+)\s+.*?[✓✗]\s+(enabled|disabled)\s*$")


async def list_abilities(box: Container, platform: str = PLATFORM) -> list[dict]:
    """Hermes' own toolsets for the app's platform, as `hermes tools list` gives them."""
    found = []
    for line in (await box.hermes("tools", "list", "--platform", platform)).splitlines():
        if line.startswith("MCP servers"):
            break
        match = _TOOLSET.match(line)
        if match:
            # The description starts with an emoji; keep the words.
            words = re.sub(r"^[^A-Za-z]+", "", match.group(3)).strip()
            found.append({"name": match.group(2), "title": words, "enabled": match.group(1) == "enabled"})
    return found


async def set_ability(box: Container, name: str, enabled: bool, platform: str = PLATFORM) -> None:
    if name not in {a["name"] for a in await list_abilities(box)}:
        raise ApiError(404, "not_found", "Ability not found")
    await box.hermes("tools", "enable" if enabled else "disable", "--platform", platform, name)


async def list_connections(box: Container) -> list[dict]:
    found = []
    for line in (await box.hermes("mcp", "list")).splitlines():
        match = _SERVER.match(line)
        if match and _NAME.match(match.group(1)):
            found.append({"name": match.group(1), "target": match.group(2), "enabled": match.group(3) == "enabled"})
    return found


async def require_connection(box: Container, name: str) -> None:
    if not _NAME.match(name) or name not in {c["name"] for c in await list_connections(box)}:
        raise ApiError(404, "not_found", "Connection not found")


async def _check_new_connection(box: Container, name: str, url: str) -> None:
    if not _NAME.match(name):
        raise ApiError(422, "validation_error", "Use a short name of small letters, digits, - and _")
    if not re.fullmatch(r"https://[^\s]{3,500}", url):
        raise ApiError(422, "validation_error", "The address must start with https://")
    if name in {c["name"] for c in await list_connections(box)}:
        raise ApiError(409, "conflict", "A connection with that name already exists")


async def _keep_only_if_working(box: Container, name: str) -> None:
    saved = {c["name"]: c for c in await list_connections(box)}.get(name)
    if saved is None or not saved["enabled"]:
        # Hermes keeps a service that did not answer, switched off. Take it
        # away again, so a mistyped address leaves nothing behind.
        if saved is not None:
            await box.hermes("mcp", "remove", name, answers="y\n")
        raise ApiError(422, "connection_failed", "The service did not answer, or it refused the key")


async def add_connection(box: Container, name: str, url: str, token: str | None) -> None:
    """`hermes mcp add` asks whether the server needs a key, then which tools
    to switch on. The key is typed in as an answer, never given as an argument."""
    if token is not None and ("\n" in token or "\r" in token):
        raise ApiError(422, "validation_error", "The key must be one line")
    await _check_new_connection(box, name, url)
    answers = f"y\n{token}\ny\n" if token else "n\ny\n"
    try:
        await box.hermes("mcp", "add", name, "--url", url, timeout=90, answers=answers)
    except ApiError:
        pass  # Judged below by whether the connection now exists.
    await _keep_only_if_working(box, name)


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_CALLBACK = re.compile(r"http://(127\.0\.0\.1|localhost):(\d{2,5})/callback")


class ConnectionLogin:
    """A connection that needs the person to sign in (OAuth), done by
    Hermes' own `hermes mcp add --auth oauth`.

    Hermes prints the address to sign in at and waits for the service to send
    the person's browser back to a callback on 127.0.0.1 in the container. The
    phone cannot reach that, so the app catches the redirect on the phone's
    own 127.0.0.1 and hands it over; it is pasted into Hermes, which also
    accepts it that way. Hermes stores the tokens and refreshes them itself.
    """

    def __init__(self, box: Container, name: str, url: str):
        self.box, self.name, self.url = box, name, url
        self.authorize_url = ""
        self.port = 0
        self._run: Interactive | None = None
        self._seen = ""

    async def start(self, timeout: float = 60) -> str:
        await _check_new_connection(self.box, self.name, self.url)
        self._run = await self.box.interactive("hermes", "mcp", "add", self.name, "--url", self.url, "--auth", "oauth")
        try:
            found = await self._converse(timeout, until_url=True)
            if not found:
                self.stop()
                await _keep_only_if_working(self.box, self.name)
                return ""  # It needed no sign-in after all, and is connected.
        except ApiError:
            await self.forget()
            raise
        return self.authorize_url

    async def finish(self, redirect_url: str, timeout: float = 120) -> None:
        match = _CALLBACK.match(redirect_url)
        if not match or int(match.group(2)) != self.port or "\n" in redirect_url or "\r" in redirect_url:
            raise ApiError(422, "validation_error", "Not the sign-in answer this connection waits for")
        try:
            await self._run.write(redirect_url + "\n")
            await self._converse(timeout, until_url=False)
            self.stop()
            await _keep_only_if_working(self.box, self.name)
        except ApiError:
            await self.forget()
            raise

    async def forget(self) -> None:
        """After a sign-in that did not end in a connection: drop what Hermes
        kept of it (its registration with the service, any tokens)."""
        self.stop()
        try:
            await self.box.hermes("mcp", "logout", self.name, timeout=30)
        except ApiError:
            pass

    def stop(self) -> None:
        if self._run:
            self._run.stop()

    async def _converse(self, timeout: float, until_url: bool) -> bool:
        """Reads Hermes' output and answers its questions. Returns True when
        the sign-in address appeared (with until_url), False when it ended."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            chunk = await self._run.read(min(5, deadline - loop.time()))
            if chunk is None:
                return False
            self._seen = (self._seen + _ANSI.sub("", chunk))[-8000:]
            tail = self._seen.rstrip()
            if until_url and not self.authorize_url:
                for candidate in re.findall(r"https://\S+", self._seen.split("Open this URL", 1)[-1]):
                    query = dict(parse_qsl(urlsplit(candidate).query))
                    callback = _CALLBACK.match(query.get("redirect_uri", ""))
                    if callback:
                        self.authorize_url, self.port = candidate, int(callback.group(2))
                        return True
            answer = None
            if tail.endswith("[Y/n/select]:"):
                answer = "y"  # Switch on all the service's tools, as with a key.
            elif "Continue without authentication?" in tail[-200:] and tail.endswith("[Y/n]:"):
                answer = "n"
            elif tail.endswith("[Y/n]:"):
                answer = "y"
            elif tail.endswith("[y/N]:"):
                answer = "n"  # Never keep a service that did not connect.
            if answer:
                self._seen += "\n"
                await self._run.write(answer + "\n")
        self.stop()
        raise ApiError(504, "connection_failed", "The service took too long")
