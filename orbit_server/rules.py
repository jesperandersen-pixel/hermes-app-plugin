"""The rules of a competition, as its organiser gives them, held against one
instruction of a gameplan. Only what the words say for certain is found: a
defence the competition does not allow, and more players than it has on the
floor. A staff without such rules is not touched by any of this.

    rules = {"players_on_court": 4, "zone_defense": False, "game": "2 x 15 minutes", ...}
"""
from __future__ import annotations

import re

ZONE = re.compile(r"\b(?:zone\w*|zoneforsvar\w*|zonepres\w*)", re.I)
SHAPE = re.compile(r"(?<![\d-])(?:2-3|3-2|1-3-1|1-2-2|2-1-2|2-2-1|1-2-1-1)(?![\d-])")
# Words just before it that make it somebody else's defence, or a no.
NOT_OURS = re.compile(r"\b(?:no|not|never|without|instead of|their|they|opponents?|against|versus|vs|beat|attack|break|"
                      r"ingen|ikke|aldrig|uden|deres|de|mod)\b[^.;:!?]{0,28}$", re.I)
FIVE = re.compile(r"\b(?:starting five|start(?:ing)? 5|five on the (?:floor|court)|all five|5[ -]?(?:v|vs|on|mod)[ -]?5|"
                  r"5[- ]out|five[- ]out|fem på banen|alle fem)\b", re.I)
WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def label(rules: dict | None) -> str | None:
    """One line a coach reads on the bench: "4 v 4 · 2 x 15 minutes · No zone defence"."""
    if not rules:
        return None
    n, parts = rules.get("players_on_court"), []
    if n:
        parts.append(f"{n} v {n}")
    if rules.get("game"):
        parts.append(str(rules["game"]))
    if rules.get("zone_defense") is False:
        parts.append("No zone defence")
    if rules.get("personal_fouls"):
        parts.append(f"{rules['personal_fouls']} fouls")
    if rules.get("timeouts_per_half"):
        parts.append(f"{rules['timeouts_per_half']} timeout per half" if rules["timeouts_per_half"] == 1
                     else f"{rules['timeouts_per_half']} timeouts per half")
    return " · ".join(parts) or None


def conflict(text: str, rules: dict | None, *, side: str | None = None, section: str | None = None,
             players: int = 0, competition: str | None = None) -> str | None:
    """What in this instruction the competition's rules do not allow, in one
    sentence, or None. `players` is how many of our own it names."""
    if not rules or not text:
        return None
    here = competition or "This competition"
    if rules.get("zone_defense") is False and side != "offense":
        found = [m for m in ZONE.finditer(text)] + ([m for m in SHAPE.finditer(text)] if side == "defense" or section == "defense" else [])
        if any(not NOT_OURS.search(text[:m.start()]) for m in found):
            return f"{here} does not allow zone defence."
    n = rules.get("players_on_court")
    if isinstance(n, int) and n < 5:
        if FIVE.search(text) or (section == "matchups" and players > n):
            return f"{here} is played {WORDS.get(n, n)} against {WORDS.get(n, n)}."
    return None
