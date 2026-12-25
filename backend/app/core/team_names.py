"""Suggest which of the model's teams a typed name means ("Manchester Utd" -> "Man United").

Only ever a SUGGESTION: the user confirms it, because a wrong team would give confident
nonsense. difflib compares spellings, which goes wrong in two known ways, so we help it:
  - words shared by many clubs mislead it ("Leeds United" looks like "Man United"), so names
    are also compared without them;
  - some clubs go by an unrelated or misleading name ("Inter Milan" looks like "Milan"), so
    those are listed by hand.

Pure logic: no database, no web.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher

# Words that don't identify a club.
GENERIC = {
    "1", "04", "05", "ac", "afc", "albion", "as", "bc", "borussia", "ca", "calcio", "cf", "city", "club", "de",
    "deportivo",    "fc", "hotspur", "olympique", "osc", "rc", "rcd", "sc", "ss", "ssc", "stade", "sv", "town", "ud", "united",
    "us", "utd", "vfb", "vfl", "wanderers",
}

# Typed name -> how Football-Data writes it (both normalized).
ALIASES = {
    "athletic": "ath bilbao",
    "athletic club": "ath bilbao",
    "atletico": "ath madrid",
    "bayern": "bayern munich",
    "deportivo": "la coruna",
    "gladbach": "m gladbach",
    "inter milan": "inter",
    "internazionale": "inter",
    "man utd": "man united",
    "manchester city": "man city",
    "manchester united": "man united",
    "olympique lyonnais": "lyon",
    "psg": "paris sg",
    "spurs": "tottenham",
    "wolverhampton": "wolves",
    "wolverhampton wanderers": "wolves",
}

MIN_SCORE = 0.55  # below this we'd rather suggest nothing


@dataclass(frozen=True)
class MatchSuggestion:
    league: str
    home: str
    away: str


def normalize(name: str) -> str:
    """Lower case, no accents, no punctuation: "Atlético  de Madrid" -> "atletico de madrid"."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", plain.casefold()).split())


def _core(normalized: str) -> str:
    words = [w for w in normalized.split() if w not in GENERIC]
    return " ".join(words) or normalized


def similarity(typed: str, team: str) -> float:
    a, b = normalize(typed), normalize(team)
    a = ALIASES.get(a, a)
    if a == b:
        return 1.0
    whole = SequenceMatcher(None, a, b).ratio()
    core = SequenceMatcher(None, _core(a), _core(b)).ratio()
    # Mostly the identifying words; the whole name separates "Man City" from "Man United".
    return 0.35 * whole + 0.65 * core


def suggest_team(typed: str, teams: Iterable[str]) -> tuple[str, float] | None:
    best = max(((similarity(typed, t), t) for t in sorted(teams)), default=None)
    return None if best is None or best[0] < MIN_SCORE else (best[1], best[0])


def suggest_match(home: str, away: str, leagues: Mapping[str, Iterable[str]]) -> MatchSuggestion | None:
    """The league where BOTH names fit best, or None (e.g. a Champions League match)."""
    options: list[tuple[float, MatchSuggestion]] = []
    for league, teams in leagues.items():
        teams = list(teams)
        h, a = suggest_team(home, teams), suggest_team(away, teams)
        if h and a and h[0] != a[0]:
            options.append((h[1] + a[1], MatchSuggestion(league, h[0], a[0])))
    return max(options, key=lambda o: o[0])[1] if options else None
