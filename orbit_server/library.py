"""The staff library: reports, player profiles, statistics and adopted
decisions, every one kept in versions.

Each staff has a folder that is an ordinary Hermes skills folder, so the
staff's private profiles read it with Hermes' own `skills.external_dirs`
and their own `skill_view` tool; nothing is added to Hermes:

    <library>/<staff>/                    the folder a profile lists in skills.external_dirs
      <staff>/SKILL.md                    what is in the library, newest version of each item
      <staff>/references/<item>.md        the newest version, for reading
      <staff>/references/<item>/v<N>.md   every version, never changed afterwards
      <staff>/references/<item>/v<N>.json the same version with its facts, for the app
      <staff>/assets/<item>               the item's picture, when it has one (JPEG or PNG)

A version has an id (item and number), a hash of its content, a source, a
time and, for a decision, what it was based on. A new version never changes
an old one: a decision keeps pointing at the version it was made on. A
picture is not part of a version: it can be added or replaced at any time.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .db import now_iso

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
IMAGE_TYPES = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}
MAX_IMAGE = 2_000_000
KINDS = ("report", "player", "stats", "decision", "note")


class LibraryError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def check_slug(value: str, what: str) -> str:
    if not SLUG.fullmatch(value or ""):
        raise LibraryError("validation_error", f"{what} must be lowercase letters, digits and dashes")
    return value


def content_hash(body: str, data: Any) -> str:
    canonical = json.dumps({"body": body, "data": data}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)

    def staff_dir(self, staff: str) -> Path:
        """The folder to list in a profile's skills.external_dirs."""
        return self.root / check_slug(staff, "staff")

    def _skill(self, staff: str) -> Path:
        return self.staff_dir(staff) / staff

    def _refs(self, staff: str) -> Path:
        return self._skill(staff) / "references"

    @contextmanager
    def _locked(self, staff: str) -> Iterator[None]:
        self._refs(staff).mkdir(parents=True, exist_ok=True)
        with open(self.staff_dir(staff) / ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    # ---- reading

    def versions(self, staff: str, item: str) -> list[dict]:
        folder = self._refs(staff) / check_slug(item, "item")
        found = []
        for path in folder.glob("v*.json") if folder.is_dir() else []:
            if re.fullmatch(r"v\d+\.json", path.name):
                found.append(json.loads(path.read_text()))
        return sorted(found, key=lambda v: v["version"])

    def get(self, staff: str, item: str, version: int | None = None) -> dict | None:
        found = self.versions(staff, item)
        if version is not None:
            found = [v for v in found if v["version"] == version]
        return found[-1] if found else None

    def items(self, staff: str) -> list[dict]:
        refs = self._refs(staff)
        out = []
        for folder in sorted(refs.iterdir()) if refs.is_dir() else []:
            if folder.is_dir() and SLUG.fullmatch(folder.name):
                latest = self.get(staff, folder.name)
                if latest:
                    out.append(summary(latest))
        return sorted(out, key=lambda i: i["created_at"], reverse=True)

    def image(self, staff: str, item: str) -> tuple[bytes, str, str] | None:
        """The item's picture: (bytes, media type, short hash)."""
        path = self._skill(staff) / "assets" / check_slug(item, "item")
        try:
            content = path.read_bytes()
        except OSError:
            return None
        kind = image_type(content)
        return (content, kind, hashlib.sha256(content).hexdigest()[:16]) if kind else None

    # ---- writing

    def put_image(self, staff: str, item: str, content: bytes) -> bool:
        """Sets the item's picture. False when it is the one already there."""
        check_slug(item, "item")
        if len(content) > MAX_IMAGE or image_type(content) is None:
            raise LibraryError("validation_error", "a picture is a JPEG or PNG of at most 2 MB")
        with self._locked(staff):
            now = self.image(staff, item)
            if now and now[0] == content:
                return False
            folder = self._skill(staff) / "assets"
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f".{item}.tmp"
            tmp.write_bytes(content)
            os.replace(tmp, folder / item)
        return True

    def put(self, staff: str, item: str, *, kind: str, title: str, body: str, data: Any = None,
            source: str, created_by: str, match_id: str | None = None, based_on: dict | None = None,
            expected_version: int | None = None) -> dict:
        """Adds a new version. With `expected_version`, only when that is
        still the newest (0: only when there is none): of two writers on the
        same version, one wins and the other gets `version_conflict`."""
        check_slug(item, "item")
        if kind not in KINDS:
            raise LibraryError("validation_error", f"kind must be one of {', '.join(KINDS)}")
        title = " ".join((title or "").split())
        if not title:
            raise LibraryError("validation_error", "an item needs a title")
        with self._locked(staff):
            current = self.get(staff, item)
            number = current["version"] if current else 0
            if expected_version is not None and expected_version != number:
                raise LibraryError("version_conflict", "Someone changed it first")
            version = {
                "id": item, "staff": staff, "kind": kind, "title": title, "match_id": match_id,
                "version": number + 1, "sha256": content_hash(body, data), "source": source,
                "created_at": now_iso(), "created_by": created_by, "based_on": based_on,
                "body": body, "data": data,
            }
            folder = self._refs(staff) / item
            folder.mkdir(parents=True, exist_ok=True)
            # O_EXCL: a version file is written once and never again.
            fd = os.open(folder / f"v{number + 1}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "w") as f:
                json.dump(version, f, ensure_ascii=False, indent=1)
            (folder / f"v{number + 1}.md").write_text(as_markdown(version))
            _replace(self._refs(staff) / f"{item}.md", as_markdown(version))
            self._write_index(staff)
        return version

    def _write_index(self, staff: str) -> None:
        lines = [
            "---",
            f"name: {staff}",
            f"description: The staff library of {staff}: scout reports, player profiles, statistics and the"
            " decisions the coaches adopted, each in versions with its source.",
            "---",
            "",
            f"# Library: {staff}",
            "",
            "Each item below is a file in references/. Read it with skill_view and the file path. A newer",
            "version never changes an older one; a decision names the version it was based on.",
            "",
        ]
        for kind in KINDS:
            items = [i for i in self.items(staff) if i["kind"] == kind]
            if not items:
                continue
            lines += [f"## {kind.capitalize()}s", ""]
            for i in items:
                line = (f"- {i['title']}: references/{i['id']}.md (version {i['version']},"
                        f" {i['created_at'][:10]}, sha256 {i['sha256'][:12]})")
                if i.get("based_on"):
                    b = i["based_on"]
                    line += f", based on {b.get('item')} version {b.get('version')}"
                lines.append(line)
            lines.append("")
        _replace(self._skill(staff) / "SKILL.md", "\n".join(lines))


def image_type(content: bytes) -> str | None:
    return next((kind for magic, kind in IMAGE_TYPES.items() if content.startswith(magic)), None)


def summary(version: dict) -> dict:
    return {k: version.get(k) for k in (
        "id", "staff", "kind", "title", "match_id", "version", "sha256", "source", "created_at", "created_by",
        "based_on")}


def as_markdown(v: dict) -> str:
    head = [
        f"<!-- {v['id']} version {v['version']} · sha256 {v['sha256']} · {v['created_at']} -->",
        f"Source: {v['source']}. Version {v['version']} of {v['id']}, {v['created_at'][:10]}.",
    ]
    if v.get("based_on"):
        b = v["based_on"]
        head.append(f"Based on {b.get('item')} version {b.get('version')} (sha256 {str(b.get('sha256'))[:12]}).")
    return "\n".join(head) + "\n\n" + (v.get("body") or "").rstrip() + "\n"


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
