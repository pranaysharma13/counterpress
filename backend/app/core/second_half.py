"""Do teams score as much after half-time as the in-play code assumes without its adjustment?

Without its adjustment, in_play.py gives both teams their normal scoring rate for the rest of the
match, whatever the score. If teams in the lead really sit back, that overrates them. This module
measures it, always WITHOUT the adjustment, whose multipliers came from here. (The "adjusted"
numbers below use ratios measured on the spot instead.)

For every match, the predicted second-half goals of a team are its pre-match expected goals times
the share still to come at half-time, as the app has them before adjusting. Each team is then put
in a group by its OWN half-time state, and each group's actual goals are divided by its predicted
ones.

HOW TO READ THE RATIOS
  all teams   The check on the first-half share and the overall number of goals. Should be about 1.
  level       NOT a clean control. If leaders slow down, fewer goals fall after half-time, so the
              measured first-half share rises and every prediction drops. In a simulation where
              only leaders slowed down (to 0.8 times), "level" came out between 1.03 and 1.07.
  compared    A group's ratio divided by the level group's ratio. What moved every prediction
  with level  cancels out, so in that same simulation this did find 0.8.

WHAT BECAME OF THE LEADS
If leaders win less often than the chance they were given, the missing wins became draws or
defeats, and which one says something about why. Take a one-goal lead. If the trailing team pushes
only until it equalises, about two thirds of the missing wins become draws; the rest become defeats, because an
early equaliser leaves time to lose. If it pushes for the whole half, defeats are the larger part.
So it's the split that tells the two apart, not whether there are any extra defeats.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.backtest import (
    AWAY,
    DRAW,
    HOME,
    BacktestMatch,
    HistoryRun,
    MarketGoals,
    ModelRun,
    share_left_at_half_time,
)
from app.core.backtest_report import MODEL_BASELINE, Pool, half_time_forecasts, leader_rows, usable
from app.core.scoring import Interval, WeekBootstrap

# A team's own half-time lead. Two or more goals are one group: bigger leads are too rare to split.
GROUPS = {-2: "behind by 2+", -1: "behind by 1", 0: "level", 1: "ahead by 1", 2: "ahead by 2+"}
LEVEL = GROUPS[0]
ALL = "all teams"
ALL_LEADERS, ALL_LEVEL = "all leaders", "all level"


@dataclass(frozen=True)
class GroupRow:
    group: str
    team_matches: int
    predicted: float           # second-half goals, summed
    actual: int
    ratio: Interval            # actual / predicted
    versus_level: Interval | None    # its ratio / the level group's; None for level and all teams


@dataclass(frozen=True)
class ChanceRow:
    """How often something happened, next to the average chance it was given."""

    given: float
    happened: float
    difference: Interval       # given - happened


@dataclass(frozen=True)
class LeadRow:
    """One final result for the teams that led by some margin at half-time."""

    lead: str
    matches: int
    result: str                # win, draw or defeat, for the team that led
    given: ChanceRow           # without an adjustment
    adjusted: ChanceRow        # after multiplying by each group's own ratio


@dataclass(frozen=True)
class LevelRow:
    """Matches level at half-time, by whether there had been goals."""

    score: str
    matches: int
    predicted: float           # second-half goals of both teams, summed
    actual: int
    ratio: Interval            # actual / predicted
    draw: ChanceRow | None     # a draw at full time, without an adjustment; None without matches


@dataclass(frozen=True)
class SourceResult:
    """Everything measured with one source of pre-match goals."""

    rows: list[GroupRow]
    by_season: dict[str, list[GroupRow]]
    leaders: dict[str, Any]             # the chance without an adjustment, see leader_rows
    leaders_adjusted: dict[str, Any]    # the same after multiplying by each group's own ratio
    leads: list[LeadRow]
    level: list[LevelRow]


@dataclass(frozen=True)
class SecondHalf:
    matches: int
    dropped: dict[str, int]
    sources: dict[str, SourceResult]


def second_half_goals(goals: ModelRun | MarketGoals, history: HistoryRun) -> np.ndarray:
    """Predicted goals after half-time, one row per match: [home, away]."""
    left = np.array([share_left_at_half_time(share) for share in history.first_half_share])
    return np.column_stack([goals.lam * left, goals.mu * left])


def team_groups(matches: Sequence[BacktestMatch]) -> np.ndarray:
    """Each team's half-time state (a key of GROUPS), one row per match: [home, away]."""
    lead = np.array([m.half_time[0] - m.half_time[1] for m in matches if m.half_time is not None], dtype=int)
    return np.clip(np.column_stack([lead, -lead]), min(GROUPS), max(GROUPS))


def actual_goals(matches: Sequence[BacktestMatch]) -> np.ndarray:
    return np.array([
        (m.result.home_goals - m.half_time[0], m.result.away_goals - m.half_time[1])
        for m in matches if m.half_time is not None
    ], dtype=float).reshape(-1, 2)


def group_rows(matches: Sequence[BacktestMatch], predicted: np.ndarray) -> list[GroupRow]:
    actual, states = actual_goals(matches), team_groups(matches)
    # One bootstrap over MATCHES for every group, with a match's two teams added up. So both teams
    # are always redrawn together, and all groups are compared on the same redrawn weeks.
    bootstrap = WeekBootstrap([m.result.day for m in matches])

    def per_match(values: np.ndarray, members: np.ndarray) -> np.ndarray:
        return (values * members).sum(axis=1)

    level = states == 0
    rows = []
    for name, members in [*((name, states == state) for state, name in GROUPS.items()),
                          (ALL, np.ones_like(level))]:
        top, bottom = per_match(actual, members), per_match(predicted, members)
        rows.append(GroupRow(
            name, int(members.sum()), float(bottom.sum()), int(top.sum()), bootstrap.ratio(top, bottom),
            None if name in (LEVEL, ALL) else
            bootstrap.ratio_of_ratios(top, bottom, per_match(actual, level), per_match(predicted, level)),
        ))
    return rows


def group_factors(states: np.ndarray, rows: Sequence[GroupRow]) -> np.ndarray:
    """The ratio of each team's own group. A group without a ratio is left as it is (1)."""
    ratios = {r.group: r.ratio.value for r in rows}
    factor = {state: 1.0 if ratios[name] is None else ratios[name] for state, name in GROUPS.items()}
    return np.vectorize(factor.__getitem__, otypes=[float])(states)


def lead_rows(matches: Sequence[BacktestMatch], given: np.ndarray, adjusted: np.ndarray) -> list[LeadRow]:
    """Win, draw and defeat for teams leading at half-time. `given` and `adjusted` are
    [home, draw, away] per match. Leads nobody had are left out."""
    states = team_groups(matches)[:, 0]    # the home team's; the away team's is the opposite
    outcomes = np.array([m.outcome for m in matches], dtype=int)
    leader, other = np.where(states > 0, HOME, AWAY), np.where(states > 0, AWAY, HOME)
    every = np.arange(len(matches))
    rows = []
    for name, members in ((ALL_LEADERS, states != 0), (GROUPS[1], abs(states) == 1), (GROUPS[2], abs(states) == 2)):
        if not members.any():
            continue
        # Only the weeks with such a lead are redrawn, as in leader_rows, so the wins of all
        # leaders are the same numbers as there.
        bootstrap = WeekBootstrap([m.result.day for m, member in zip(matches, members) if member])
        for result, column in (("win", leader), ("draw", np.full(len(matches), DRAW)), ("defeat", other)):
            happened = (outcomes == column)[members]

            def chance(probs: np.ndarray) -> ChanceRow:
                p = probs[every, column][members]
                return ChanceRow(float(p.mean()), float(happened.mean()), bootstrap.mean(p - happened))

            rows.append(LeadRow(name, int(members.sum()), result, chance(given), chance(adjusted)))
    return rows


def level_rows(matches: Sequence[BacktestMatch], predicted: np.ndarray, given: np.ndarray) -> list[LevelRow]:
    """Matches level at half-time. If only 0-0 has too few goals afterwards, a level score is a
    sign of a slow match, not something that slows teams down."""
    level = team_groups(matches)[:, 0] == 0
    goalless = np.array([m.half_time == (0, 0) for m in matches], dtype=bool)
    actual, expected = actual_goals(matches).sum(axis=1), predicted.sum(axis=1)
    drawn = np.array([m.outcome == DRAW for m in matches], dtype=bool)
    # Every week is redrawn, as in group_rows, so the "all level" ratio is the level group's there.
    bootstrap = WeekBootstrap([m.result.day for m in matches])
    rows = []
    for score, members in (("0-0", goalless), ("1-1 or higher", level & ~goalless), (ALL_LEVEL, level)):
        p = given[:, DRAW]
        rows.append(LevelRow(
            score, int(members.sum()), float(expected[members].sum()), int(actual[members].sum()),
            bootstrap.ratio(actual * members, expected * members),
            ChanceRow(float(p[members].mean()), float(drawn[members].mean()),
                      bootstrap.ratio((p - drawn) * members, members)) if members.any() else None,
        ))
    return rows


def measure_second_half(pool: Pool, seasons: Sequence[str]) -> SecondHalf:
    """The goals model and Pinnacle on exactly the same matches. If both show the same pattern,
    the team ratings aren't what causes it."""
    keep, dropped = usable(pool.matches, ("pinnacle",), "result", half_time=True)
    p = pool.select(keep)
    if not p.matches:
        return SecondHalf(0, dropped, {})
    states, share = team_groups(p.matches), p.history.first_half_share
    season = np.array([m.season for m in p.matches])

    sources = {}
    goals: Mapping[str, ModelRun | MarketGoals] = {MODEL_BASELINE: p.models[MODEL_BASELINE], "pinnacle": p.goals["pinnacle"]}
    for name, run in goals.items():
        predicted = second_half_goals(run, p.history)
        rows = group_rows(p.matches, predicted)
        # Multiplying the pre-match goals multiplies the goals still to come by the same number.
        factors = group_factors(states, rows)
        given = half_time_forecasts(run.lam, run.mu, p.matches, share, adjust=False)
        adjusted = half_time_forecasts(run.lam * factors[:, 0], run.mu * factors[:, 1], p.matches, share, adjust=False)
        leaders, leaders_adjusted = leader_rows(p.matches, {"given": given, "adjusted": adjusted}) or ({}, {})
        sources[name] = SourceResult(
            rows,
            {s: group_rows([m for m in p.matches if m.season == s], predicted[season == s])
             for s in seasons if (season == s).any()},
            leaders, leaders_adjusted,
            lead_rows(p.matches, given, adjusted), level_rows(p.matches, predicted, given),
        )
    return SecondHalf(len(p.matches), dropped, sources)
