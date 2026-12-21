"""Attachment checks and storage.

The type is decided from the file's own bytes, not from what the client says,
and the stored name is generated, so nothing the client sends ends up in a
path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .errors import ApiError

_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "application/json": ".json",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}
# Office files are zip archives; which kind is told by the name or the label.
_OFFICE = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
_HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heif"}
_M4A_BRANDS = {b"M4A ", b"mp42", b"isom"}
_TEXT_TYPES = ("text/plain", "text/markdown", "text/csv", "application/json")
_TEXT_EXTENSIONS = {".md": "text/markdown", ".csv": "text/csv", ".json": "application/json"}


def _suffix(filename: str | None) -> str:
    name = (filename or "").lower()
    return name[name.rfind("."):] if "." in name else ""


def sniff_media_type(data: bytes, declared: str, filename: str | None = None) -> str | None:
    """Return the real media type, or None when it cannot be recognised."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp" and data[8:12] in _HEIC_BRANDS:
        return "image/heic"
    if data[4:8] == b"ftyp" and data[8:12] in _M4A_BRANDS and (
        declared.startswith("audio/") or _suffix(filename) == ".m4a"
    ):
        return "audio/mp4"  # a voice message recorded in the app
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"PK\x03\x04") and b"[Content_Types].xml" in data[:4096]:
        # An Office document: a zip with Office's own table of contents.
        if declared in _OFFICE.values():
            return declared
        return _OFFICE.get(_suffix(filename))
    if b"\x00" not in data:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return None
        # Text has no signature; keep the declared text subtype.
        if declared in _TEXT_TYPES:
            return declared
        return _TEXT_EXTENSIONS.get(_suffix(filename), "text/plain")
    return None


def clean_filename(name: str | None) -> str:
    name = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    return name[:200] or "file"


def check_upload(
    data: bytes, declared: str | None, allowed: tuple[str, ...], max_bytes: int, filename: str | None = None
) -> str:
    if len(data) > max_bytes:
        raise ApiError(413, "attachment_too_large", f"Attachments can be at most {max_bytes} bytes")
    if not data:
        raise ApiError(422, "attachment_empty", "The file is empty")
    declared = (declared or "").split(";")[0].strip().lower()
    media_type = sniff_media_type(data, declared, filename)
    if media_type is None or media_type not in allowed:
        raise ApiError(415, "attachment_type_not_allowed", "This file type is not allowed")
    return media_type


# What a file the agent hands over is, when its bytes do not say: by its name.
_BY_EXTENSION = {
    **{ext: t for t, ext in _EXTENSIONS.items()},
    ".jpeg": "image/jpeg",
    ".html": "text/html",
    ".htm": "text/html",
    ".svg": "image/svg+xml",
    ".xml": "application/xml",
    ".zip": "application/zip",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".ics": "text/calendar",
    ".epub": "application/epub+zip",
    ".rtf": "application/rtf",
    ".py": "text/plain",
    ".log": "text/plain",
}


def media_type_of_output(data: bytes, filename: str) -> str:
    """The type of a file from the agent. Anything goes, as for a file sent
    on any other Hermes platform; the type only helps the phone show it."""
    sniffed = sniff_media_type(data, "", filename)
    if sniffed and sniffed != "text/plain":
        return sniffed
    return _BY_EXTENSION.get(_suffix(filename), sniffed or "application/octet-stream")


def store(root: Path, user_id: str, attachment_id: str, media_type: str, data: bytes) -> tuple[str, str]:
    """Write the file into the user's own folder. Returns (stored name, sha256)."""
    folder = root / user_id
    folder.mkdir(parents=True, exist_ok=True)
    extensions = {t: e for e, t in _BY_EXTENSION.items()} | _EXTENSIONS
    stored_name = attachment_id + extensions.get(media_type, ".bin")
    (folder / stored_name).write_bytes(data)
    return stored_name, hashlib.sha256(data).hexdigest()
