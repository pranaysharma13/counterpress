"""Do teams score as much after half-time as the in-play code assumes?

in_play.py gives both teams their normal scoring rate for the rest of the match, whatever the
score. If teams in the lead really sit back, it overrates them. This module measures that. It
changes nothing: no probability in the app depends on it.

For every match, the predicted second-half goals of a team are its pre-match expected goals times
the share still to come at half-time, exactly as the app has them. Each team is then put in a
group by its OWN half-time state, and each group's actual goals are divided by its predicted ones.

HOW TO READ THE RATIOS
  all teams   The check on the first-half share and the overall number of goals. Should be about 1.
  level       NOT a clean control. If leaders slow down, fewer goals fall after half-time, so the
              measured first-half share rises and every prediction drops. In a simulation where
              only leaders slowed down (to 0.8 times), "level" came out between 1.03 and 1.07.
  compared    A group's ratio divided by the level group's ratio. What moved every prediction
  with level  cancels out, so in that same simulation this did find 0.8.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.backtest import BacktestMatch, HistoryRun, MarketGoals, ModelRun, share_left_at_half_time
from app.core.backtest_report import MODEL_TODAY, Pool, half_time_forecasts, leader_rows, usable
from app.core.scoring import Interval, WeekBootstrap

# A team's own half-time lead. Two or more goals are one group: bigger leads are too rare to split.
GROUPS = {-2: "behind by 2+", -1: "behind by 1", 0: "level", 1: "ahead by 1", 2: "ahead by 2+"}
LEVEL = GROUPS[0]
ALL = "all teams"


@dataclass(frozen=True)
class GroupRow:
    group: str
    team_matches: int
    predicted: float           # second-half goals, summed
    actual: int
    ratio: Interval            # actual / predicted
    versus_level: Interval | None    # its ratio / the level group's; None for level and all teams


@dataclass(frozen=True)
class SourceResult:
    """Everything measured with one source of pre-match goals."""

    rows: list[GroupRow]
    by_season: dict[str, list[GroupRow]]
    leaders: dict[str, Any]             # the chance as the app gives it, see leader_rows
    leaders_adjusted: dict[str, Any]    # the same after multiplying by each group's own ratio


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
    goals: Mapping[str, ModelRun | MarketGoals] = {MODEL_TODAY: p.models[MODEL_TODAY], "pinnacle": p.goals["pinnacle"]}
    for name, run in goals.items():
        predicted = second_half_goals(run, p.history)
        rows = group_rows(p.matches, predicted)
        # Multiplying the pre-match goals multiplies the goals still to come by the same number.
        factors = group_factors(states, rows)
        given, adjusted = leader_rows(p.matches, {
            "given": half_time_forecasts(run.lam, run.mu, p.matches, share),
            "adjusted": half_time_forecasts(run.lam * factors[:, 0], run.mu * factors[:, 1], p.matches, share),
        }) or ({}, {})
        sources[name] = SourceResult(
            rows,
            {s: group_rows([m for m in p.matches if m.season == s], predicted[season == s])
             for s in seasons if (season == s).any()},
            given, adjusted,
        )
    return SecondHalf(len(p.matches), dropped, sources)
