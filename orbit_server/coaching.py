"""What a staff knows, in the game where it is needed (the "coaching" feature,
on top of "gameplan"):

- An earlier game's plan as a draft for this one. Nothing is stored for it:
  the app keeps the draft, and each point is approved like any instruction a
  coach writes, with a reference to where it came from.
- The staff's open questions, about one game or all of them.
- The team's principles, in versions.

Nothing here asks the model, and only a person writes, closes or adopts. The
agent reads the questions and the principles with the staff's decisions.
"""

from __future__ import annotations

import hashlib
import json
import re

from .db import Database, new_id, now_iso
from .decisions import _clean, _same
from .errors import ApiError, not_found
from .find import Find, plain
from .plan import SECTIONS, Plans

SHIRT = re.compile(r"#(\d{1,2})\b")
MAX_QUESTION, MAX_REASON, MAX_PRINCIPLE = 500, 300, 500
CATEGORIES = tuple(s for s in SECTIONS if s != "matchups")


def _changed_since(what: str) -> ApiError:
    return ApiError(409, f"{what}_changed", f"Someone changed the {what} first")


class Coaching:
    def __init__(self, db: Database, plans: Plans):
        self._db, self.plans, self.decisions = db, plans, plans.decisions
        self._find = Find(db, plans.decisions)

    def _person(self, user_id: str | None) -> dict | None:
        return {"id": user_id, "name": self._db.scalar("SELECT name FROM users WHERE id = ?", (user_id,))} \
            if user_id else None

    def tick(self, staff_id: str) -> int:
        """Grows with every question asked or closed and every principle."""
        return sum(self._db.scalar(f"SELECT COUNT(*) FROM {t} WHERE staff_id = ?", (staff_id,)) for t in
                   ("staff_questions", "staff_question_events", "staff_principle_versions", "staff_principle_reviews")) \
            + self._db.scalar("SELECT COUNT(*) FROM staff_principle_versions WHERE staff_id = ? AND closed_at IS NOT NULL",
                              (staff_id,))

    # ---- an earlier plan, used again

    def _before(self, a: dict, b: dict) -> bool:
        x, y = self.decisions._time(a["starts_at"]), self.decisions._time(b["starts_at"])
        return bool(x and y and x < y)

    @staticmethod
    def _same_opponent(a: dict, b: dict) -> bool:
        if a.get("opponent_id") and a.get("opponent_id") == b.get("opponent_id"):
            return True
        return bool(a["opponent"]) and plain(a["opponent"]) == plain(b["opponent"])

    @staticmethod
    def _game(g: dict) -> dict:
        return {k: g[k] for k in ("id", "opponent", "starts_at", "home", "past")}

    def sources(self, staff_id: str, game_id: str) -> list[dict]:
        """Plans of games before this one: the same opponent first, then the
        newest."""
        game, out = self.plans._game(staff_id, game_id), []
        for g in self.decisions.games(staff_id):
            if g["id"] == game["id"] or not self._before(g, game):
                continue
            with self._db.transaction():
                plan, _ = self.plans._rows(staff_id, g)
            if plan:
                out.append({"game": self._game(g), "same_opponent": self._same_opponent(g, game), "instructions": len(plan)})
        out.sort(key=lambda s: self.decisions._time(s["game"]["starts_at"]), reverse=True)
        return sorted(out, key=lambda s: not s["same_opponent"])

    def reuse(self, staff_id: str, game_id: str, source_id: str) -> dict:
        """The points of an earlier plan, each with what no longer fits in
        this game. Players are the same by id only, never by number."""
        game, source = self.plans._game(staff_id, game_id), self.plans._game(staff_id, source_id)
        if game["past"]:
            raise ApiError(409, "game_played", "The game has begun: its plan stays as it was")
        if source["id"] == game["id"] or not self._before(source, game):
            raise ApiError(422, "not_earlier", "Only the plan of an earlier game can be used again")
        then, now = self.plans.read(staff_id, source["id"]), self.plans.read(staff_id, game["id"])
        roster = {p["id"]: p for p in self.decisions.players(staff_id, game)}
        old_roster = self.decisions.players(staff_id, source)
        known = self._find._things(staff_id)["players"] if self.decisions._library else []
        people = {x: p for p in known for x in p["people"]}
        jobs: dict[str, list] = {}
        for i in now["items"]:
            for p in i["players"]:
                jobs.setdefault(p["id"], []).append(i)

        def fit(p: dict) -> dict:
            out = {"id": p["id"], "number": p["number"], "name": p["name"], "now": None, "team": None}
            who = people.get(p["id"])
            here = roster.get(p["id"]) or next(
                (roster[x] for x in (who or {}).get("people", []) if x in roster), None)
            if here:
                same = here["number"] == p["number"]
                return out | {"fit": "same" if same else "number", "now": {k: here[k] for k in ("id", "number", "name")}}
            if p["id"] is None:
                return out | {"fit": "unnamed"}
            club = (who or {}).get("club")
            if club and plain(club["name"]) != plain(game["opponent"]):
                return out | {"fit": "other_team", "team": club["name"]}
            return out | {"fit": "gone" if roster else "no_scout"}

        items = []
        for i in then["items"]:
            d, players = i["decision"], [fit(p) for p in i["players"]]
            # A shirt number in the words that is not one of the point's own
            # players: whoever wore it then.
            mine, others = {str(p["number"]) for p in i["players"]}, []
            for number in dict.fromkeys(SHIRT.findall(d["text"])):
                if number in mine:
                    continue
                worn = [p for p in old_roster if str(p["number"]) == number]
                others += [fit(p) for p in worn] or [
                    {"id": None, "number": number, "name": None, "now": None, "team": None, "fit": "unnamed"}]
            ids = {p["now"]["id"] for p in players if p["now"]}
            overlap = [o for o in now["items"] if _same(o["decision"]["text"], d["text"])
                       or any(o in jobs.get(x, []) for x in ids)]
            items.append({
                "source": {"decision": d["id"], "version": d["version"]}, "text": d["text"], "section": i["section"],
                "players": players, "mentioned": others,
                "overlaps": [{"id": o["decision"]["id"], "text": o["decision"]["text"]} for o in overlap],
                "used": any(((o["basis"] or {}).get("source") or {}).get("decision") == d["id"] for o in now["items"]),
            })
        return {"game": self._game(source), "revision": now["revision"], "has_scout": bool(roster), "items": items}

    # ---- open questions

    def _scout_questions(self, staff_id: str, games: list[dict]) -> list[dict]:
        """What a coming game's scout asks the staff. It is the same question
        in the next version while it has its id, or is about the same
        players; written down only when somebody does something with it."""
        out = []
        for g in games:
            if g["past"] or g.get("status") == "cancelled":
                continue
            report = self.decisions._version(staff_id, g.get("report"))
            asked = ((report or {}).get("data") or {}).get("staff_question") or {}
            text = " ".join(str(asked.get("text") or "").split())
            if not text:
                continue
            about = asked.get("id") or "+".join(sorted(map(str, asked.get("player_ids") or []))) or plain(text)
            ref = f"scout:{report['id']}:{about}"
            out.append({"id": "scout-" + hashlib.sha256(f"{staff_id}:{ref}".encode()).hexdigest()[:24], "ref": ref,
                        "text": text[:MAX_QUESTION], "game_id": g["id"], "created_at": report["created_at"],
                        "refs": [{"item": report["id"], "version": report["version"], "kind": "report", "title": report["title"]}],
                        "players": [str(p) for p in asked.get("player_ids") or []]})
        return out

    def questions(self, staff_id: str) -> list[dict]:
        """Every question of the staff, the open ones first."""
        games = self.decisions.games(staff_id)
        rows = self._db.all("SELECT * FROM staff_questions WHERE staff_id = ? ORDER BY created_at DESC, id", (staff_id,))
        have = {r["ref"] for r in rows if r["ref"]}
        found = [self._question(r, games) for r in rows]
        for q in self._scout_questions(staff_id, games):
            if q["ref"] not in have:
                found.append(self._question({
                    "id": q["id"], "staff_id": staff_id, "game_id": q["game_id"], "text": q["text"], "origin": "scout",
                    "message_id": None, "refs": json.dumps(q["refs"]), "players": json.dumps(q["players"]), "said_by": None,
                    "status": "open", "version": 0, "created_by": None, "created_at": q["created_at"]}, games))
        return sorted(found, key=lambda q: q["status"] != "open")

    def _question(self, r, games: list[dict]) -> dict:
        game = next((g for g in games if r["game_id"] in g["ids"]), None) if r["game_id"] else None
        events = self._db.all("SELECT * FROM staff_question_events WHERE question_id = ? ORDER BY rowid", (r["id"],))
        history = []
        for e in events:
            d = self._db.one("SELECT id, text, status FROM staff_decisions WHERE id = ?", (e["decision_id"],)) \
                if e["decision_id"] else None
            history.append({"kind": e["kind"], "by": self._person(e["user_id"]), "at": e["created_at"], "reason": e["reason"],
                            "decision": dict(d) if d else None})
        return {k: r[k] for k in ("id", "text", "origin", "message_id", "status", "version", "created_at")} | {
            "game": self._game(game) if game else None, "refs": json.loads(r["refs"]), "player_ids": json.loads(r["players"]),
            "said_by": self._person(r["said_by"]), "created_by": self._person(r["created_by"]), "history": history}

    def question(self, staff_id: str, question_id: str) -> dict:
        found = next((q for q in self.questions(staff_id) if q["id"] == question_id), None)
        if found is None:
            raise not_found("Question")
        return found

    def ask(self, room, user_id: str, *, key: str, text: str | None = None, game_id: str | None = None,
            message_id: str | None = None, player_ids: list[str] | None = None) -> dict:
        """A coach writes a question down, or marks what was said in Staff as
        one. The same message is one question, however often it is marked."""
        staff_id, said = room["staff_id"], None
        earlier = self._db.one("SELECT id FROM staff_questions WHERE staff_id = ? AND created_by = ? AND idempotency_key = ?",
                               (staff_id, user_id, key))
        if earlier:
            return self.question(staff_id, earlier["id"])
        if message_id:
            said = self._db.one("SELECT m.* FROM room_messages m JOIN rooms r ON r.id = m.room_id WHERE m.id = ?"
                                " AND r.staff_id = ? AND r.member_id IS NULL", (message_id, staff_id))
            if said is None:  # also somebody's own conversation
                raise ApiError(422, "unknown_reference", "That message is not in the staff's room")
            earlier = self._db.one("SELECT id FROM staff_questions WHERE staff_id = ? AND ref = ?",
                                   (staff_id, f"message:{message_id}"))
            if earlier:
                return self.question(staff_id, earlier["id"])
        text = _clean(text or (said["content"][:MAX_QUESTION] if said else None), MAX_QUESTION, "The question", required=True)
        game = self.plans._game(staff_id, game_id) if game_id else None
        players = list(dict.fromkeys(player_ids or []))[:6]
        if players and not (game and set(players) <= {p["id"] for p in self.decisions.players(staff_id, game)}):
            raise ApiError(422, "unknown_player", "That id is not a player in this game's scout")
        refs = [game["report"]] if game and game.get("report") else []
        question_id = new_id()
        self._db.execute(
            "INSERT INTO staff_questions (id, staff_id, game_id, text, origin, ref, message_id, refs, players, said_by,"
            " status, version, created_by, created_at, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', 1, ?, ?, ?)",
            (question_id, staff_id, game["id"] if game else None, text, "message" if said else "coach",
             f"message:{message_id}" if said else None, message_id, json.dumps(refs), json.dumps(players),
             said["sender_id"] if said else None, user_id, now_iso(), key))
        return self.question(staff_id, question_id)

    def settle(self, staff_id: str, user_id: str, question_id: str, version: int, *, reopen: bool = False,
               reason: str | None = None, decision_id: str | None = None) -> dict:
        """A coach closes a question, with a few words or the decision that
        answered it, or opens it again."""
        reason = _clean(reason, MAX_REASON, "The reason")
        to = "open" if reopen else "resolved"
        with self._db.transaction():
            q = self.question(staff_id, question_id)
            last = q["history"][-1] if q["history"] else None
            if q["status"] == to and last and last["by"]["id"] == user_id and q["version"] == version + 1:
                return q  # sent again after a lost answer
            if q["status"] == to or q["version"] != version:
                raise _changed_since("question")
            if decision_id:
                d = self.decisions.get(staff_id, decision_id)
                if d["status"] != "active":
                    raise ApiError(422, "not_decided", "Only a confirmed decision answers a question")
            if q["version"] == 0:  # the scout's: written down now
                s = next(s for s in self._scout_questions(staff_id, self.decisions.games(staff_id)) if s["id"] == question_id)
                self._db.execute(
                    "INSERT INTO staff_questions (id, staff_id, game_id, text, origin, ref, refs, players, status, version,"
                    " created_at) VALUES (?, ?, ?, ?, 'scout', ?, ?, ?, 'open', 0, ?)",
                    (s["id"], staff_id, s["game_id"], s["text"], s["ref"], json.dumps(s["refs"]), json.dumps(s["players"]),
                     s["created_at"]))
            self._db.execute("UPDATE staff_questions SET status = ?, version = version + 1 WHERE id = ?", (to, question_id))
            self._db.execute("INSERT INTO staff_question_events (staff_id, question_id, kind, user_id, reason, decision_id,"
                             " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (staff_id, question_id, "reopened" if reopen else "resolved", user_id, reason,
                              None if reopen else decision_id, now_iso()))
        return self.question(staff_id, question_id)

    # ---- the team's principles

    def _seed(self, staff_id: str) -> None:
        """The library starts with what the staff's newest scout documents as
        earlier practice, with its source. Only once, and adopted by nobody."""
        if self._db.one("SELECT 1 FROM staff_principles WHERE staff_id = ?", (staff_id,)):
            return
        for g in reversed(self.decisions.games(staff_id)):
            report = self.decisions._version(staff_id, g.get("report"))
            found = (((report or {}).get("data") or {}).get("gameplan") or {}).get("principles") or []
            found = [p for p in found if isinstance(p, dict) and str(p.get("text") or "").strip()]
            if not found:
                continue
            with self._db.transaction():
                for p in found:
                    pid, side = new_id(), p.get("side")
                    cursor = self._db.execute("INSERT OR IGNORE INTO staff_principles (id, staff_id, seed, created_at) VALUES (?, ?, ?, ?)",
                                              (pid, staff_id, plain(p["text"]), now_iso()))
                    if self._db.one("SELECT 1 FROM staff_principles WHERE id = ?", (pid,)):
                        self._version(pid, staff_id, 1, "earlier", str(p["text"]).strip()[:MAX_PRINCIPLE],
                                      side if side in CATEGORIES else "other", None, str(p.get("source") or "")[:400] or None, None, None)
            return

    def _version(self, pid, staff_id, number, status, text, category, scope, source, user_id, key, based_on=None) -> None:
        self._db.execute(
            "INSERT INTO staff_principle_versions (principle_id, staff_id, number, status, text, category, scope, source,"
            " created_by, created_at, idempotency_key, based_on) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pid, staff_id, number, status, text, category, scope, source, user_id, now_iso(), key, based_on))

    def principles(self, staff_id: str) -> list[dict]:
        self._seed(staff_id)
        out = []
        for p in self._db.all("SELECT * FROM staff_principles WHERE staff_id = ? ORDER BY rowid", (staff_id,)):
            versions = [self._shown(v) for v in self._db.all(
                "SELECT * FROM staff_principle_versions WHERE principle_id = ? ORDER BY number DESC", (p["id"],))]
            draft = next((v for v in versions if v["status"] == "draft" and not v["closed_at"]), None)
            current = next((v for v in versions if v["status"] != "draft" and not v["closed_at"]), None)
            if current is None and draft is None:
                continue  # a draft somebody took back
            out.append({"id": p["id"], "current": current, "draft": draft,
                        "history": [v for v in versions if v is not current and v is not draft and v["status"] != "draft"]})
        return out

    def _shown(self, v) -> dict:
        return {k: v[k] for k in ("number", "status", "text", "category", "scope", "source", "created_at", "decided_at", "closed_at")} \
            | {"created_by": self._person(v["created_by"]), "decided_by": self._person(v["decided_by"])}

    def principle(self, staff_id: str, principle_id: str) -> dict:
        found = next((p for p in self.principles(staff_id) if p["id"] == principle_id), None)
        if found is None:
            raise not_found("Principle")
        return found

    def _made(self, staff_id: str, user_id: str, key: str) -> dict | None:
        row = self._db.one("SELECT principle_id FROM staff_principle_versions WHERE staff_id = ? AND created_by = ?"
                           " AND idempotency_key = ?", (staff_id, user_id, key))
        return self.principle(staff_id, row["principle_id"]) if row else None

    @staticmethod
    def _latest(p: dict) -> int:
        return max(v["number"] for v in [p["current"], p["draft"], *p["history"]] if v)

    def draft(self, staff_id: str, user_id: str, *, key: str, text: str, category: str, scope: str | None = None,
              source: str | None = None, principle_id: str | None = None, seen: int | None = None) -> dict:
        """A new principle, or a change to one: a draft until somebody adopts
        it. The one that stands keeps standing."""
        self._seed(staff_id)
        made = self._made(staff_id, user_id, key)
        if made:
            return made
        text = _clean(text, MAX_PRINCIPLE, "The principle", required=True)
        scope, source = _clean(scope, 120, "Where it applies"), _clean(source, 400, "The source")
        if category not in CATEGORIES:
            raise ApiError(422, "validation_error", f"category is one of {', '.join(CATEGORIES)}")
        with self._db.transaction():
            number, based_on = 1, None
            if principle_id:
                p = self.principle(staff_id, principle_id)
                if seen != self._latest(p):
                    raise _changed_since("principle")
                number = 1 + self._db.scalar("SELECT MAX(number) FROM staff_principle_versions WHERE principle_id = ?", (principle_id,))
                based_on = p["current"]["number"] if p["current"] else None
                self._close(principle_id, "draft", user_id)
            else:
                same = next((p for p in self.principles(staff_id) if any(v and _same(v["text"], text) for v in (p["current"], p["draft"]))), None)
                if same:
                    raise ApiError(409, "already_a_principle", "The team already has that principle")
                principle_id = new_id()
                self._db.execute("INSERT INTO staff_principles (id, staff_id, created_at) VALUES (?, ?, ?)",
                                 (principle_id, staff_id, now_iso()))
            self._version(principle_id, staff_id, number, "draft", text, category, scope, source, user_id, key, based_on)
        return self.principle(staff_id, principle_id)

    def _close(self, principle_id: str, which: str, user_id: str) -> None:
        self._db.execute("UPDATE staff_principle_versions SET closed_at = ?, closed_by = ? WHERE principle_id = ?"
                         f" AND closed_at IS NULL AND status {'=' if which == 'draft' else '!='} 'draft'",
                         (now_iso(), user_id, principle_id))

    def decide(self, staff_id: str, user_id: str, principle_id: str, how: str, number: int, key: str) -> dict:
        """adopt: the version the coach saw stands for the team from now on.
        retire: it no longer does. discard: the draft is taken back. Every
        version stays as it was written."""
        made = self._made(staff_id, user_id, key)
        if made:
            return made
        with self._db.transaction():
            p = self.principle(staff_id, principle_id)
            draft, current = p["draft"], p["current"]
            seen = draft if how == "discard" or (how == "adopt" and draft and draft["number"] == number) else current
            if seen is None or seen["number"] != number or (how == "adopt" and seen["status"] == "active") \
                    or (how == "retire" and seen["status"] == "retired"):
                last = current if how != "discard" else None
                if last and last["status"] == {"adopt": "active", "retire": "retired"}.get(how) \
                        and (last["decided_by"] or {}).get("id") == user_id and last["number"] == number:
                    return p
                raise _changed_since("principle")
            if how == "discard":
                self._close(principle_id, "draft", user_id)
                return next((x for x in self.principles(staff_id) if x["id"] == principle_id),
                            {"id": principle_id, "current": None, "draft": None, "history": []})
            self._close(principle_id, "current", user_id)
            now = now_iso()
            if seen is draft:
                self._db.execute("UPDATE staff_principle_versions SET status = 'active', decided_by = ?, decided_at = ?"
                                 " WHERE principle_id = ? AND number = ?", (user_id, now, principle_id, number))
            else:
                latest = self._db.scalar("SELECT MAX(number) FROM staff_principle_versions WHERE principle_id = ?", (principle_id,))
                self._version(principle_id, staff_id, latest + 1, "active" if how == "adopt" else "retired", seen["text"],
                              seen["category"], seen["scope"], seen["source"], user_id, key, number)
                self._db.execute("UPDATE staff_principle_versions SET decided_by = ?, decided_at = ? WHERE principle_id = ?"
                                 " AND number = ?", (user_id, now, principle_id, latest + 1))
        return self.principle(staff_id, principle_id)

    def reviews(self, staff_id: str, game_id: str) -> list[dict]:
        """Principles that changed after this coming game's plan was written:
        the points of the same section a coach should look at again. The plan
        itself is never changed."""
        game = self.plans._game(staff_id, game_id)
        if game["past"]:
            return []
        items, out = self.plans.read(staff_id, game["id"])["items"], []
        for p in self.principles(staff_id):
            now = p["current"]
            if not now or not now["decided_at"]:
                continue
            older = [i for i in items if i["section"] == now["category"] and i["decision"]["recorded_at"] < now["decided_at"]]
            if older and not self._db.one("SELECT 1 FROM staff_principle_reviews WHERE principle_id = ? AND number = ?"
                                          " AND game_id = ?", (p["id"], now["number"], game["id"])):
                before = next((v for v in p["history"]), None)
                out.append({"principle_id": p["id"], "number": now["number"], "status": now["status"], "text": now["text"],
                            "before": before["text"] if before else None, "decided_by": now["decided_by"],
                            "decided_at": now["decided_at"],
                            "instructions": [{"id": i["decision"]["id"], "text": i["decision"]["text"]} for i in older]})
        return out

    def reviewed(self, staff_id: str, user_id: str, game_id: str, principle_id: str, number: int) -> list[dict]:
        game, p = self.plans._game(staff_id, game_id), self.principle(staff_id, principle_id)
        if not p["current"] or p["current"]["number"] != number:
            raise _changed_since("principle")
        self._db.execute("INSERT OR IGNORE INTO staff_principle_reviews (staff_id, principle_id, number, game_id, user_id,"
                         " created_at) VALUES (?, ?, ?, ?, ?, ?)", (staff_id, principle_id, number, game["id"], user_id, now_iso()))
        return self.reviews(staff_id, game_id)

    # ---- for the agent

    def for_agent(self, staff_id: str, game_id: str | None = None) -> dict:
        """What it may refer to: the versions that stand, and what is open."""
        def line(p, v):
            return {k: x for k, x in {"id": p["id"], "version": v["number"], "principle": v["text"], "category": v["category"],
                                      "applies_to": v["scope"], "source": v["source"]}.items() if x is not None}

        found = self.principles(staff_id)
        game = self.decisions.game(staff_id, game_id) if game_id else None
        return {
            "team_principles_adopted": [line(p, p["current"]) for p in found if p["current"] and p["current"]["status"] == "active"],
            "earlier_staff_practice_not_adopted": [line(p, p["current"]) for p in found
                                                   if p["current"] and p["current"]["status"] == "earlier"],
            "open_questions_for_the_staff": [
                {"question": q["text"], "game_id": (q["game"] or {}).get("id"), "since": q["created_at"][:10]}
                for q in self.questions(staff_id)
                if q["status"] == "open" and (game is None or not q["game"] or q["game"]["id"] == game["id"])][:30]}
