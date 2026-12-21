"""The staff's shared basketball knowledge: notes the agent saves from what a
coach tells it, and the staff's published library, both for the agent's own
tools (see tools.py).

Who a note is from and which staff it belongs to come from the conversation
the agent is in (the room's member and staff), never from the text. A note
keeps the observation as the agent wrote it, not the coach's message, so
looking it up from another conversation never shows that conversation.
"""

from __future__ import annotations

from .db import Database, new_id, now_iso
from .errors import ApiError

SUBJECTS = ("player", "team", "match", "other")
KINDS = ("observation", "film", "hypothesis", "suggestion", "question", "disagreement", "correction")
MAX_NOTE = 2_000


class Notes:
    def __init__(self, db: Database):
        self._db = db

    def add(self, staff_id: str, author_id: str, *, subject_type: str, subject_label: str, text: str,
            kind: str = "observation", subject_id: str | None = None, match_id: str | None = None,
            clip: str | None = None, source: str = "direct") -> dict:
        if subject_type not in SUBJECTS:
            raise ApiError(422, "validation_error", f"subject_type is one of {', '.join(SUBJECTS)}")
        if kind not in KINDS:
            raise ApiError(422, "validation_error", f"kind is one of {', '.join(KINDS)}")
        text, label = " ".join((text or "").split()), " ".join((subject_label or "").split())
        if not text or not label:
            raise ApiError(422, "validation_error", "A note needs a subject and a text")
        if len(text) > MAX_NOTE:
            raise ApiError(413, "note_too_long", f"A note can be at most {MAX_NOTE} characters")
        note_id, now = new_id(), now_iso()
        self._db.execute(
            "INSERT INTO staff_notes (id, staff_id, author_id, subject_type, subject_id, subject_label, kind, text,"
            " match_id, clip, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (note_id, staff_id, author_id, subject_type, subject_id or None, label, kind, text,
             match_id or None, clip or None, source, now),
        )
        return self.get(note_id)

    def get(self, note_id: str) -> dict:
        return _note(self._db.one(_SELECT + " WHERE n.id = ?", (note_id,)))

    def find(self, staff_id: str, *, subject_id: str | None = None, query: str | None = None,
             limit: int = 50) -> list[dict]:
        """The staff's notes, newest first: about one subject, or whose
        subject or text contains the words."""
        sql, params = _SELECT + " WHERE n.staff_id = ?", [staff_id]
        if subject_id:
            sql += " AND n.subject_id = ?"
            params.append(subject_id)
        for word in (query or "").split()[:6]:
            sql += " AND (fold(n.subject_label) LIKE fold(?) OR fold(n.text) LIKE fold(?))"
            params += [f"%{word}%", f"%{word}%"]
        sql += " ORDER BY n.created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 200)))
        return [_note(r) for r in self._db.all(sql, tuple(params))]


_SELECT = ("SELECT n.*, u.name AS author_name FROM staff_notes n JOIN users u ON u.id = n.author_id")


def _note(row) -> dict:
    return {
        "id": row["id"], "subject": {"type": row["subject_type"], "id": row["subject_id"], "label": row["subject_label"]},
        "kind": row["kind"], "text": row["text"], "match_id": row["match_id"], "clip": row["clip"],
        "by": row["author_name"], "source": row["source"], "created_at": row["created_at"],
    }
