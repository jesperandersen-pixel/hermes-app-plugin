"""The one way in for a plugin of its own that answers a staff's questions.

The app plugin knows who is talking and in which staff; what the staff's sport
is about belongs to another plugin. This is all such a plugin may use of this
one. The rest of `orbit_server` can change without notice.

    from orbit_server import staff_context

    def handler(args, **_):
        try:
            staff = staff_context.current()
        except staff_context.NotHere as err:
            return json.dumps({"error": str(err)})
        staff.staff_id            # the conversation's, never the model's word for it
        staff.shared              # True in Staff, False in a coach's own conversation
        staff.games()             # this staff's games only: id, opponent, opponent_id, starts_at, ...
        staff.item(name, version) # a version from this staff's published library, or None
        staff.decisions()         # what the staff has decided and proposed
        staff.reviews()           # what the intelligence feature has asked, and the answers

`current()` refuses outside a staff conversation in the app, for one who is no
longer a member, and where rooms are off. Everything here reads and nothing
writes. API goes up when something here is taken away or changes meaning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .db import Database
from .tools import NotHere, where

API = 1
__all__ = ["API", "NotHere", "StaffContext", "current"]
GAME = ("id", "opponent", "opponent_id", "starts_at", "home", "status", "past", "report")


@dataclass(frozen=True)
class StaffContext:
    staff_id: str
    shared: bool
    _db: Database = field(repr=False)
    _library: Path | None = field(repr=False)

    def games(self) -> list[dict]:
        from .decisions import Decisions

        return [{k: g.get(k) for k in GAME} for g in Decisions(self._db, self._library).games(self.staff_id)]

    def decisions(self) -> list[dict]:
        """Every decision and proposal: id, text, side, status, subject, game, version, ..."""
        from .decisions import Decisions

        return Decisions(self._db, self._library).all(self.staff_id)

    def reviews(self) -> list[dict]:
        """What changes of the intelligence feature have asked the staff,
        newest first: the event and revision, the decision, and the answer."""
        from .season import Season

        return [{**r, "event_id": c["data"]["event_id"], "revision": c["data"]["revision"], "game_id": c["game_id"]}
                for c in Season(self._db).changes(self.staff_id, every=True) if c["kind"] == "intelligence" for r in c["reviews"]]

    def item(self, name: str, version: int | None = None) -> dict | None:
        from .library import Library, LibraryError

        try:
            return Library(self._library).get(self.staff_id, name, version) if self._library else None
        except LibraryError:
            return None


def current() -> StaffContext:
    db, room, _member, library = where()
    return StaffContext(room["staff_id"], room["member_id"] is None, db, library)
