"""Are the match statistics (shots, corners, cards ...) complete and believable enough to learn from?

Only counts and averages, no model. Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

# Name -> its (home, away) columns in the Football-Data files.
STATS: dict[str, tuple[str, str]] = {
    "Shots": ("HS", "AS"),
    "On target": ("HST", "AST"),
    "Corners": ("HC", "AC"),
    "Fouls": ("HF", "AF"),
    "Yellows": ("HY", "AY"),
    "Reds": ("HR", "AR"),
}
STAT_COLUMNS = tuple(column for pair in STATS.values() for column in pair)
# Red cards are left out: there are so few that a season's average jumps around by chance.
AVERAGED = ("Shots", "On target", "Corners", "Fouls", "Yellows")
JUMP = 0.15    # a season this far from the one before suggests the way of counting changed

# Match details, and goals under other names. Not statistics to learn from.
_DETAILS = {"Div", "Date", "Time", "HomeTeam", "AwayTeam", "Referee", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR"}
# <bookmaker><C for closing><what the price is for>, plus the handicap lines and Betbrain's counts.
_ODDS = re.compile(
    r"(B365|BFD|BFE|BF|BMGM|BV|BW|CL|IW|LB|PS|PP|P|SKB|VC|WH|1XB|Max|Avg|BbMx|BbAv)C?(H|D|A|[<>]2\.5|AHH|AHA)"
    r"|AHC?h|Bb1X2|BbOU|BbAHh?"
)

Problem = Literal["missing", "unreadable", "odd"]


def other_statistics(columns: Iterable[str]) -> list[str]:
    """Columns that are neither known statistics, match details nor odds. An unknown bookmaker
    would show up here too: better one name too many than a statistic nobody notices."""
    return [c for c in columns if c and c not in STAT_COLUMNS and c not in _DETAILS and not _ODDS.fullmatch(c)]


@dataclass(frozen=True)
class StatsRow:
    """One match: the text of each statistics cell ("" if blank or the file has no such column)."""

    cells: Mapping[str, str]
    goals: tuple[int, int] | None    # None where goals are unknown or mustn't be looked at


def read_number(text: str) -> tuple[int | None, Problem | None]:
    """A cell's count, or what's wrong with it. "odd" is a number that can't be a count."""
    if not text.strip():
        return None, "missing"
    try:
        number = float(text)
    except ValueError:
        return None, "unreadable"
    if not math.isfinite(number):    # float() also reads "nan" and "inf"
        return None, "unreadable"
    if number < 0 or number != int(number):
        return None, "odd"
    return int(number), None


@dataclass(frozen=True)
class SeasonStats:
    """One league's season. Averages use only the matches where both teams' numbers are fine."""

    matches: int
    missing: dict[str, int]            # matches where either team's cell is blank
    unreadable: dict[str, int]         # ... where neither is blank but one isn't a number
    target_above_shots: int            # teams
    both_without_shots: int            # matches
    odd_numbers: int                   # cells that are negative or not whole
    goals_above_target: int | None     # teams; None where goals mustn't be looked at
    averages: dict[str, float | None]  # both teams together, per match


def season_stats(rows: Sequence[StatsRow], *, use_goals: bool) -> SeasonStats:
    missing, unreadable = Counter[str](), Counter[str]()
    totals: dict[str, list[int]] = {name: [] for name in STATS}
    above = without = odd = goals_above = 0
    for row in rows:
        numbers = {}
        for name, columns in STATS.items():
            pair = [read_number(row.cells[c]) for c in columns]
            problems = [problem for _, problem in pair]
            missing[name] += "missing" in problems
            unreadable[name] += "unreadable" in problems and "missing" not in problems
            odd += problems.count("odd")
            numbers[name] = [value for value, _ in pair]
            if None not in numbers[name]:
                totals[name].append(sum(numbers[name]))
        shots, on_target = numbers["Shots"], numbers["On target"]
        without += shots == [0, 0]
        above += sum(s is not None and t is not None and t > s for s, t in zip(shots, on_target))
        if use_goals and row.goals is not None:
            goals_above += sum(t is not None and g > t for g, t in zip(row.goals, on_target))
    return SeasonStats(
        matches=len(rows),
        missing={name: missing[name] for name in STATS},
        unreadable={name: unreadable[name] for name in STATS},
        target_above_shots=above,
        both_without_shots=without,
        odd_numbers=odd,
        goals_above_target=goals_above if use_goals else None,
        averages={name: sum(t) / len(t) if (t := totals[name]) else None for name in AVERAGED},
    )


@dataclass(frozen=True)
class Jump:
    season: str
    stat: str
    before: float
    after: float

    @property
    def change(self) -> float:
        return self.after / self.before - 1


def jumps(averages: Mapping[str, Mapping[str, float | None]], limit: float = JUMP) -> list[Jump]:
    """Season averages more than `limit` away from the season before, in one league.

    Only seasons that follow each other are compared: after a gap, a slow drift could look like a
    jump. `averages` goes from a season's code ("2526") to its averages.
    """
    found = []
    for season in sorted(averages):
        previous = averages.get(f"{int(season[:2]) - 1:02d}{season[:2]}", {})
        for stat, after in averages[season].items():
            before = previous.get(stat)
            if before and after is not None and abs(after / before - 1) > limit:
                found.append(Jump(season, stat, before, after))
    return found
