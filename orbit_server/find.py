"""Finding things again (the "find" feature): what the staff's library holds,
in one list the app searches in itself, a person's own favorites and
watchlists, and two players' statistics side by side.

Nothing here asks the model. The list is what a member of the staff may see
already: players, clubs, games, and observations the staff shared. What a
coach told the agent alone is only in that coach's own list. Favorites and
watchlists belong to one person in one staff and change nothing for others.

A saved thing is kept by its id, never by a name or a shirt number, with the
words it had, so one that is gone says so instead of becoming somebody else.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, timedelta

from .db import Database, new_id, now_iso
from .decisions import Decisions
from .errors import ApiError, not_found
from .library import Library, LibraryError

KINDS = ("player", "club", "game")
MAX_NAME = 60
MAX_OBSERVATIONS = 1000
MAX_WORDS = 4000
AVERAGES = ("minutes", "pts", "reb", "ast", "stl", "blk", "tov", "pf")
SHOTS = {"twos": "twos", "three": "three", "free_throws": "free_throws"}


def plain(text: str | None) -> str:
    """The same for "Hørsholm", "Hoersholm" and "Horsholm"."""
    text = (text or "").casefold().replace("æ", "ae").replace("ø", "o").replace("å", "a")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text.replace("aa", "a").replace("oe", "o")))


def slug(name: str) -> str:
    return plain(name).replace(" ", "-") or "club"


def _season_of(day: str | None) -> str | None:
    """2026-27 for a day from July 2026 to June 2027."""
    try:
        d = date.fromisoformat((day or "")[:10])
    except ValueError:
        return None
    first = d.year if d.month >= 7 else d.year - 1
    return f"{first}-{(first + 1) % 100:02d}"


class Find:
    def __init__(self, db: Database, decisions: Decisions, league=None):
        self._db = db
        self._decisions, self._league = decisions, league

    @property
    def _library(self) -> Library:
        if self._decisions._library is None:
            raise not_found()
        return self._decisions._library

    # ---- what there is

    def everything(self, staff_id: str, user_id: str) -> dict:
        found = self._things(staff_id)
        return {k: found[k] for k in ("players", "clubs", "games", *(("league",) if self._league else ()))} | {"observations": self._observations(staff_id, user_id, found)}

    def _things(self, staff_id: str) -> dict:
        library, games = self._library, self._decisions.games(staff_id)
        items = library.items(staff_id)
        reports, teams = [], {}
        for i in items:
            if i["kind"] != "report":
                continue
            v = library.get(staff_id, i["id"])
            data = v.get("data") or {}
            match = data.get("match") or {}
            if data.get("status", "published") != "published" or not match.get("id"):
                continue
            reports.append((v, match))
            for side in (match.get("home"), match.get("away")):
                if side and side.get("id"):
                    teams[str(side["id"])] = side.get("name")

        clubs: dict[str, dict] = {}

        def club(name: str | None, *ids: str | None) -> dict | None:
            if not name:
                return None
            c = clubs.setdefault(slug(name), {"id": slug(name), "ids": [slug(name)], "name": name, "games": [], "players": 0})
            c["ids"] += [i for i in ids if i and i not in c["ids"]]
            return c

        for g in games:
            c = club(g.get("opponent"), g.get("opponent_id"))
            if c:
                c["games"].append(g["id"])
            if g.get("opponent_id"):
                teams.setdefault(str(g["opponent_id"]), g["opponent"])

        # A report's own reference is the exact version it was made on.
        reports.sort(key=lambda r: str(r[1].get("tipoff") or ""), reverse=True)
        named: dict[str, tuple] = {}
        for v, match in reports:
            for ref in (v.get("data") or {}).get("players") or []:
                if isinstance(ref, dict) and ref.get("item"):
                    named.setdefault(ref["item"], (v, match, ref))
        stats = self._stats(staff_id, items)

        players = []
        for i in items:
            if i["kind"] != "player":
                continue
            data = library.get(staff_id, i["id"]).get("data") or {}
            report, match, ref = named.get(i["id"], (None, {}, None))
            lines = data.get("roster") or []
            line = next((r for r in lines if r.get("season_id") == match.get("season_id")), lines[-1] if lines else {})
            team = str(line.get("team_id") or "")
            c = club(teams.get(team), team) if teams.get(team) else None
            if c:
                c["players"] += 1
            newest = next(iter(stats.get(str(data.get("player_id")), [])), None)
            players.append({
                "id": i["id"], "version": i["version"], "name": data.get("name") or i["title"],
                "aliases": [a for a in data.get("aliases") or [] if isinstance(a, str)],
                "people": sorted({str(data.get("player_id") or i["id"])}
                                 | {f"{k}:{v}" for k, v in (data.get("official_ids") or {}).items() if v}),
                "number": line.get("number"), "position": line.get("position"), "season": line.get("season_id"),
                "club": {"id": c["id"], "name": c["name"]} if c else None,
                "report": {"item": report["id"], "version": report["version"], "player": ref["version"],
                           "stats": ref.get("stats")} if report else None,
                "stats": {"item": newest["id"], "version": newest["version"]} if newest else None,
                "as_of": (newest or {}).get("data", {}).get("as_of"),
                "source": (newest or i)["source"],
            })
        return {
            "players": sorted(players, key=lambda p: (plain(p["name"]), p["id"])),
            "clubs": sorted(clubs.values(), key=lambda c: plain(c["name"])),
            "league": self._public(staff_id, {p["id"] for p in players}, clubs),
            "games": [{"id": g["id"], "ids": g["ids"], "club": slug(g["opponent"]) if g.get("opponent") else None,
                       "season": _season_of(g["starts_at"])} for g in reversed(games)],
        }

    def _public(self, staff_id: str, players: set[str], clubs: dict[str, dict]) -> dict:
        """Clubs and players of the league that no scout has yet, by their
        official ids: enough to find and follow, and nothing more is said."""
        known = self._league.known(staff_id) if self._league else {"clubs": [], "players": [], "season": None}
        at = {i: c for c in clubs.values() for i in c["ids"]}
        name = {}
        for c in known["clubs"]:
            mine = at.get(c["id"]) or clubs.get(slug(c["name"]))
            name[c["id"]] = {"id": mine["id"] if mine else slug(c["name"]), "name": mine["name"] if mine else c["name"], "scouted": mine is not None}
        return {"clubs": [{"id": c["id"], "ids": [c["id"], i], "name": c["name"], "games": [], "players": 0} for i, c in name.items() if not c["scouted"]],
                "players": [{"id": p["id"], "version": 0, "name": p["name"], "aliases": [], "people": [p["id"]], "number": p["number"], "position": None, "season": known["season"],
                             "club": {k: name[p["club_id"]][k] for k in ("id", "name")} if p["club_id"] in name else None, "report": None, "stats": None, "as_of": None,
                             "source": None} for p in known["players"] if p["id"] not in players]}

    def club_ids(self, staff_id: str) -> dict[str, list[str]]:
        """Every id a club is known by, by the one it is saved with."""
        things = self._things(staff_id)
        known = self._league.known(staff_id)["clubs"] if self._league else []
        out = {c["id"]: list(c["ids"]) for c in [*things["clubs"], *things["league"]["clubs"]]}
        for c in known:
            if c["id"] not in out.get(slug(c["name"]), [c["id"]]):
                out[slug(c["name"])].append(c["id"])
        return out

    def _stats(self, staff_id: str, items: list[dict]) -> dict[str, list[dict]]:
        """Each player's statistics by the player's id, the newest season first."""
        out: dict[str, list[dict]] = {}
        for i in items:
            if i["kind"] == "stats":
                v = self._library.get(staff_id, i["id"])
                data = v.get("data") or {}
                if data.get("player_id"):
                    out.setdefault(str(data["player_id"]), []).append(v)
        for found in out.values():
            found.sort(key=lambda v: (str(v["data"].get("season_id") or ""), str(v["data"].get("as_of") or "")), reverse=True)
        return out

    def _observations(self, staff_id: str, user_id: str, found: dict) -> list[dict]:
        """What the staff wrote down or said to each other. A note from a
        coach's own conversation with the agent is only in that coach's list."""
        people = {i: p["id"] for p in found["players"] for i in [p["id"], *p["people"]]}
        games = {i: g["id"] for g in found["games"] for i in g["ids"]}
        clubs = {i: c["id"] for c in found["clubs"] for i in c["ids"]}
        notes = [{
            "id": r["id"], "kind": "note", "text": r["text"], "subject": r["subject_label"], "by": r["name"],
            "player": people.get(r["subject_id"]) if r["subject_type"] == "player" else None,
            "club": clubs.get(r["subject_id"]) or (clubs.get(slug(r["subject_label"])) if r["subject_type"] == "team" else None),
            "game": games.get(r["match_id"]), "created_at": r["created_at"],
        } for r in self._db.all(
            "SELECT n.*, u.name FROM staff_notes n JOIN users u ON u.id = n.author_id WHERE n.staff_id = ?"
            " AND (n.source = 'staff' OR n.author_id = ?) ORDER BY n.created_at DESC LIMIT ?",
            (staff_id, user_id, MAX_OBSERVATIONS))]
        said = []
        for r in self._db.all(
                "SELECT m.*, u.name FROM room_messages m JOIN rooms r ON r.id = m.room_id JOIN users u ON u.id = m.sender_id"
                " WHERE r.staff_id = ? AND r.member_id IS NULL AND m.role = 'user' AND m.decision_id IS NULL"
                " ORDER BY m.created_at DESC LIMIT ?", (staff_id, MAX_OBSERVATIONS)):
            shared = json.loads(r["shared"]) if r["shared"] else {}
            refs = [people[x["item"]] for x in shared.get("refs") or [] if x.get("item") in people]
            said.append({"id": r["id"], "kind": "message", "text": r["content"][:MAX_WORDS], "subject": None, "by": r["name"],
                         "player": refs[0] if len(refs) == 1 else None, "club": None,
                         "game": games.get(shared.get("match_id")), "created_at": r["created_at"]})
        return sorted(notes + said, key=lambda o: o["created_at"], reverse=True)[:MAX_OBSERVATIONS]

    # ---- a person's own: favorites and watchlists

    def _match(self, things: dict, kind: str, ref: str) -> tuple[str, str, set] | None:
        """(the id it has now, its words, every id it is known by)."""
        if kind == "player":
            p = next((p for p in [*things["players"], *things["league"]["players"]] if p["id"] == ref), None)
            if p is None:
                return None
            who = " ".join(x for x in (f"#{p['number']}" if p["number"] else None, p["name"]) if x)
            return p["id"], " · ".join(x for x in (who, (p["club"] or {}).get("name"), p["season"]) if x), {p["id"]}
        if kind == "club":
            c = next((c for c in [*things["clubs"], *things["league"]["clubs"]] if ref in c["ids"]), None)
            return (c["id"], c["name"], set(c["ids"])) if c else None
        g = next((g for g in things["games"] if ref in g["ids"]), None)
        if g is None:
            return None
        club = next((c["name"] for c in things["clubs"] if c["id"] == g["club"]), "Game")
        return g["id"], club, set(g["ids"])

    def saved(self, staff_id: str, user_id: str) -> dict:
        things = self._things(staff_id)

        def shown(rows) -> list[dict]:
            out = []
            for r in rows:
                now = self._match(things, r["kind"], r["ref"])
                out.append({"kind": r["kind"], "id": now[0] if now else r["ref"], "label": now[1] if now else r["label"],
                            "available": now is not None, "added_at": r["added_at"]})
            return out

        return {
            "favorites": shown(self._db.all(
                "SELECT * FROM staff_favorites WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL ORDER BY added_at DESC",
                (staff_id, user_id))),
            "lists": [{"id": x["id"], "name": x["name"], "items": shown(self._db.all(
                "SELECT * FROM staff_list_items WHERE list_id = ? AND removed_at IS NULL ORDER BY added_at", (x["id"],)))}
                for x in self._db.all("SELECT * FROM staff_lists WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL"
                                      " ORDER BY created_at", (staff_id, user_id))],
        }

    def _known(self, staff_id: str, kind: str, ref: str) -> tuple[str, str, set]:
        found = self._match(self._things(staff_id), kind, ref) if kind in KINDS else None
        if found is None:
            raise not_found("What you want to save")
        return found

    def star(self, staff_id: str, user_id: str, kind: str, ref: str, on: bool) -> dict:
        self._put("staff_favorites", {"staff_id": staff_id, "user_id": user_id}, staff_id, kind, ref, on)
        return self.saved(staff_id, user_id)

    def _put(self, table: str, owner: dict, staff_id: str, kind: str, ref: str, on: bool) -> None:
        """In or out, once. One taken out keeps its place for an undo."""
        where, mine = " AND ".join(f"{k} = ?" for k in owner), tuple(owner.values())
        rows = self._db.all(f"SELECT * FROM {table} WHERE {where} AND kind = ?", (*mine, kind))
        if on:
            now_id, label, ids = self._known(staff_id, kind, ref)
        else:  # also what is no longer there can be taken out
            found = self._match(self._things(staff_id), kind, ref) if kind in KINDS else None
            now_id, label, ids = found or (ref, "", {ref})
        same = [r for r in rows if r["ref"] in ids]
        with self._db.transaction():
            if on and not same:
                self._db.execute(f"INSERT INTO {table} ({', '.join(owner)}, kind, ref, label, added_at)"
                                 f" VALUES ({', '.join('?' * len(owner))}, ?, ?, ?, ?)", (*mine, kind, now_id, label, now_iso()))
            for r in same[:1] if on else same:
                self._db.execute(f"UPDATE {table} SET removed_at = ? WHERE {where} AND kind = ? AND ref = ?"
                                 + ("" if on else " AND removed_at IS NULL"),
                                 (None if on else now_iso(), *mine, kind, r["ref"]))

    def _list(self, staff_id: str, user_id: str, list_id: str, gone: bool = False):
        row = self._db.one("SELECT * FROM staff_lists WHERE id = ? AND staff_id = ? AND user_id = ?", (list_id, staff_id, user_id))
        if row is None or (row["removed_at"] and not gone):
            raise not_found("Watchlist")
        return row

    def _name(self, staff_id: str, user_id: str, name: str, but: str = "") -> str:
        name = " ".join((name or "").split())
        if not name or len(name) > MAX_NAME:
            raise ApiError(422, "validation_error", f"A watchlist has a name of at most {MAX_NAME} characters")
        if self._db.one("SELECT 1 FROM staff_lists WHERE staff_id = ? AND user_id = ? AND removed_at IS NULL AND id != ?"
                        " AND fold(name) = fold(?)", (staff_id, user_id, but, name)):
            raise ApiError(409, "name_taken", "You already have a watchlist with that name")
        return name

    def new_list(self, staff_id: str, user_id: str, name: str, key: str, item: tuple[str, str] | None = None) -> dict:
        if self._db.one("SELECT 1 FROM staff_lists WHERE staff_id = ? AND user_id = ? AND idempotency_key = ?",
                        (staff_id, user_id, key)) is None:
            name = self._name(staff_id, user_id, name)
            known = self._known(staff_id, *item) if item else None
            list_id, now = new_id(), now_iso()
            with self._db.transaction():
                self._db.execute("INSERT INTO staff_lists (id, staff_id, user_id, name, idempotency_key, created_at)"
                                 " VALUES (?, ?, ?, ?, ?, ?)", (list_id, staff_id, user_id, name, key, now))
                if known:
                    self._db.execute("INSERT INTO staff_list_items (list_id, kind, ref, label, added_at) VALUES (?, ?, ?, ?, ?)",
                                     (list_id, item[0], known[0], known[1], now))
        return self.saved(staff_id, user_id)

    def change_list(self, staff_id: str, user_id: str, list_id: str, name: str | None, removed: bool | None) -> dict:
        row = self._list(staff_id, user_id, list_id, gone=removed is False)
        if removed is not True:
            name = self._name(staff_id, user_id, name if name is not None else row["name"], but=list_id)
        self._db.execute("UPDATE staff_lists SET name = ?, removed_at = ? WHERE id = ?",
                         (name or row["name"], now_iso() if removed else None, list_id))
        return self.saved(staff_id, user_id)

    def in_list(self, staff_id: str, user_id: str, list_id: str, kind: str, ref: str, on: bool) -> dict:
        self._list(staff_id, user_id, list_id)
        self._put("staff_list_items", {"list_id": list_id}, staff_id, kind, ref, on)
        return self.saved(staff_id, user_id)

    # ---- two players side by side

    def compare(self, staff_id: str, a: str, b: str, game_id: str | None = None) -> dict:
        """Season and the team's last three, for both. For a game that is
        played, both only as far as the day before it."""
        things = self._things(staff_id)
        two = [next((p for p in things["players"] if p["id"] == x), None) for x in (a, b)]
        if None in two:
            raise not_found("Player")
        one, other = two
        names = [{plain(n) for n in (p["name"], *p["aliases"])} for p in two]
        if set(one["people"]) & set(other["people"]) or (names[0] & names[1] and one["club"] == other["club"]):
            raise ApiError(422, "same_player", "That is the same player")
        game = self._decisions.game(staff_id, game_id) if game_id else None
        if game_id and game is None:
            raise not_found("Game")
        until = None
        if game and game["past"] and game["starts_at"]:
            until = (date.fromisoformat(game["starts_at"][:10]) - timedelta(days=1)).isoformat()
        stats = self._stats(staff_id, self._library.items(staff_id))
        return {"until": until, "game_id": game["id"] if game else None,
                "players": [p | self._numbers(staff_id, p, stats, until) for p in two]}

    def _numbers(self, staff_id: str, player: dict, stats: dict, until: str | None) -> dict:
        own = next((stats[i] for i in player["people"] if i in stats), [])
        if until:
            own = [v for v in own if v["data"].get("season_id") in (None, _season_of(until))]
        nothing = {"stats": None, "as_of": None, "season_window": None, "last_three_window": None, "counted": False}
        if not own:
            return nothing
        versions = [own[0]]
        if until:
            versions = list(reversed(self._library.versions(staff_id, own[0]["id"])))
        # As published, when a version says nothing from after the day.
        for v in versions:
            data = v["data"]
            if until and not (str(data.get("as_of") or "9") <= until and all(str(g.get("date")) <= until for g in data.get("games") or [])):
                continue
            season, three = data.get("season"), data.get("last_three")
            if season is None:
                break
            return {"stats": {"item": v["id"], "version": v["version"]}, "as_of": data.get("as_of"), "counted": False,
                    "season_window": season | {"team_games": data.get("team_games")},
                    "last_three_window": three | {"team_games": len(three.get("match_ids") or [])} if three else None}
        # Else counted here from the games up to then; the team's games are
        # those any of its players has a line in.
        v, data = versions[0], versions[0]["data"]
        played = sorted({(str(g["date"]), str(g["match_id"])) for all_ in stats.values() for s in all_
                         if s["data"].get("team_id") == data.get("team_id") and s["data"].get("season_id") == data.get("season_id")
                         for g in s["data"].get("games") or [] if g.get("date") and g.get("match_id")
                         and (until is None or str(g["date"]) <= until)})
        lines = [g for g in data.get("games") or [] if (str(g.get("date")), str(g.get("match_id"))) in played]
        three = [m for _, m in played[-3:]]
        return {"stats": {"item": v["id"], "version": v["version"]}, "as_of": until or data.get("as_of"), "counted": True,
                "season_window": _window(lines) | {"team_games": len(played)},
                "last_three_window": _window([g for g in lines if str(g["match_id"]) in three])
                | {"team_games": len(three), "match_ids": three}}


def _minutes(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    m = re.fullmatch(r"(\d+):(\d\d)", str(value or ""))
    return int(m[1]) + int(m[2]) / 60 if m else None


def _window(lines: list[dict]) -> dict:
    """Averages per appearance and shots as totals, as the scouts give them.
    What a line does not say is unknown, not nothing."""
    out: dict = {"games": len(lines)}
    for key in AVERAGES:
        values = [_minutes(g.get(key)) if key == "minutes" else g.get(key) for g in lines]
        out[key] = round(sum(values) / len(values), 1) if values and None not in values else None
    for key, name in SHOTS.items():
        made, tried = [g.get(f"{name}_made") for g in lines], [g.get(f"{name}_attempted") for g in lines]
        out[key] = {"made": sum(made), "attempted": sum(tried)} if lines and None not in made + tried else None
    return out
