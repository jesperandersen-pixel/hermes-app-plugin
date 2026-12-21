"""Files between the app and a person's agent, both ways.

To the agent: a file sent from the app is placed in the agent's own home in
its container (`uploads/<id>/<name>`), and the message tells the agent where
it is, so the agent opens it with its own tools as with any other file.

From the agent: Hermes' own way of handing over a file is a `MEDIA:<path>` tag
in the reply. Hermes' API server turns small pictures into inline data URLs
itself and tells the agent to give other files as a plain path. The server
picks up all three, fetches the file from the person's own container, keeps
it as an attachment of the reply and takes the tag or path out of the text.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
from dataclasses import dataclass

from .attachments import clean_filename
from .manage import Container

log = logging.getLogger("orbit.files")

UPLOADS = "uploads"
MAX_FILES_PER_REPLY = 10

_MEDIA = re.compile(
    r"""[`"'*_]{0,3}MEDIA:\s*(?:`(?P<q1>[^`\n]+)`|"(?P<q2>[^"\n]+)"|'(?P<q3>[^'\n]+)'|(?P<bare>/\S+))[`"'*_]{0,3}"""
)
_DATA_IMAGE = re.compile(r"!\[[^\]\n]*\]\(data:(?P<type>image/[a-z0-9.+-]+);base64,(?P<data>[A-Za-z0-9+/=\s]+)\)")
# A plain path to a file the agent made, in its home or its scratch space.
_PLAIN_PATH = re.compile(
    r"""(?<![\w/:.])(?P<path>/(?:opt/data|opt/hermes|tmp|workspace|home|root)/[^\s`'"<>()\[\]{}|]+\.[A-Za-z0-9]{1,8})"""
)
_TRAILING = ".,;:!?)]}"

# Never handed out, whatever the agent writes: keys and logins.
_SECRET_NAMES = re.compile(r"^(\.env.*|auth\.json|config\.ya?ml|credentials.*|.*\.(key|pem|p8|p12))$", re.I)
_SECRET_DIRS = ("/proc/", "/sys/", "/dev/", "/etc/", "/run/")
_SECRET_PARTS = ("/mcp-tokens/", "/.ssh/", "/.gnupg/")


@dataclass(frozen=True)
class OutFile:
    filename: str
    data: bytes


def upload_path(attachment_id: str, filename: str) -> str:
    """Where a file from the app goes, relative to Hermes' home."""
    return f"{UPLOADS}/{attachment_id[:12]}/{clean_filename(filename)}"


def is_secret(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if _SECRET_NAMES.match(name):
        return True
    if path.startswith(_SECRET_DIRS):
        return True
    return any(part in path for part in _SECRET_PARTS)


def _clean(path: str) -> str:
    return path.strip().rstrip(_TRAILING)


async def collect(box: Container, text: str, max_bytes: int) -> tuple[str, list[OutFile]]:
    """Find the files the reply hands over. Returns the text without the
    hand-over marks, and the files. A file that cannot be fetched leaves the
    text as it was, so the person still sees what the agent meant."""
    files: list[OutFile] = []
    seen: set[str] = set()

    async def fetch(raw: str, *, explicit: bool) -> OutFile | None:
        if len(files) >= MAX_FILES_PER_REPLY:
            return None
        path = _clean(raw)
        if not path.startswith("/"):
            return None
        if not explicit and path.startswith(f"{box.data_dir}/{UPLOADS}/"):
            return None  # a file the person sent: they have it already
        try:
            found = await box.get_file(path, max_bytes)
        except Exception as exc:  # the container is out of reach
            log.info("file not fetched: %s", type(exc).__name__)
            return None
        if found is None:
            return None
        resolved, data = found
        if is_secret(resolved) or is_secret(path) or not data:
            log.warning("file from the agent refused")
            return None
        if resolved in seen:
            return OutFile("", b"")  # already attached: just take the mark away
        seen.add(resolved)
        out = OutFile(clean_filename(resolved.rsplit("/", 1)[-1]), data)
        files.append(out)
        return out

    # 1. MEDIA: tags, Hermes' own hand-over.
    parts: list[str] = []
    last = 0
    for m in _MEDIA.finditer(text):
        raw = m.group("q1") or m.group("q2") or m.group("q3") or m.group("bare")
        got = await fetch(raw, explicit=True)
        parts.append(text[last : m.start()])
        if got is None:
            parts.append(m.group(0))
        last = m.end()
    parts.append(text[last:])
    text = "".join(parts)

    # 2. Pictures Hermes already put inline as data URLs.
    parts, last = [], 0
    for m in _DATA_IMAGE.finditer(text):
        parts.append(text[last : m.start()])
        try:
            data = base64.b64decode(re.sub(r"\s", "", m.group("data")), validate=True)
        except (binascii.Error, ValueError):
            data = b""
        if data and len(data) <= max_bytes and len(files) < MAX_FILES_PER_REPLY:
            ext = m.group("type").split("/")[1].split("+")[0].replace("jpeg", "jpg")
            files.append(OutFile(f"billede-{len(files) + 1}.{ext}", data))
        last = m.end()
    parts.append(text[last:])
    text = "".join(parts)

    # 3. Plain paths to a file, as Hermes tells the agent to give non-pictures.
    parts, last = [], 0
    for m in _PLAIN_PATH.finditer(text):
        raw = m.group("path")
        path = _clean(raw)
        got = await fetch(path, explicit=False)
        parts.append(text[last : m.start()])
        if got is None:
            parts.append(raw)
        else:
            # Keep the sentence readable: the name stays, the path goes.
            parts.append(path.rsplit("/", 1)[-1] + raw[len(path) :])
        last = m.end()
    parts.append(text[last:])
    text = "".join(parts)

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, [f for f in files if f.data]
