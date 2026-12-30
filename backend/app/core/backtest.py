"""Backtest, part 1: what would each forecast have said BEFORE every past match?

WALK FORWARD. For each match date, everything is worked out from matches strictly before that
date, and then that date's matches are predicted. That goes for the goals model, the share of
goals before half-time, and the simple baselines. `matches_before` is the only place that decides
what "earlier" means: every forecast here gets its past from it, and so does the app.

THE SEASONS HAVE FIXED JOBS, so no result can be used twice:
    learning   only ever "earlier matches", never scored
    tuning     for choosing the settings
    exam       scored with settings that were already chosen
    extra      newer seasons, reported apart

One league at a time. Part 2 (backtest_report.py) pools the leagues and keeps score.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from itertools import groupby
from typing import Literal

import numpy as np

from app.core.goals_model import (
    PRIOR_SD,
    XI_PER_DAY,
    GoalsModel,
    GoalsModelError,
    MatchResult,
    fit_goals_model,
    score_matrix,
)
from app.core.implied_goals import MarketInputs, solve_implied_goals, table_probabilities
from app.core.in_play import (
    DEFAULT_ADDED_TIME,
    DEFAULT_FIRST_HALF_SHARE,
    LiveScore,
    goals_still_to_come,
    in_play_score_matrix,
    measure_first_half_share,
)
from app.core.odds import fair_probabilities, overround

# Seasons are named like their folders: "1920" = 2019/20.
LEARNING = ("1718", "1819")
TUNING = ("1920", "2021", "2122")
EXAM = ("2223", "2324", "2425")
FIRST_EXTRA = "2526"    # this season and everything after it

TOTAL_LINE = 2.5
HOME, DRAW, AWAY = 0, 1, 2

Source = Literal["pinnacle", "average"]
Market = Literal["result", "over_under"]
Problem = Literal["missing", "unreadable", "margin"]

# A margin outside this range is far more likely to be a typo in the file than a real price.
MIN_MARGIN, MAX_MARGIN = -0.02, 0.20

# Half-time baseline: a lead of 3 and a lead of 5 end the same way, and 5 is too rare to count.
MAX_HALF_TIME_LEAD = 3


def sources_for(season: str) -> tuple[Source, ...]:
    """Which closing odds a season is compared with.

    Football-Data.co.uk reports that Pinnacle's odds in their files have been out of date since
    23 July 2025, so Pinnacle stops with 2024/25.
    """
    if season in LEARNING:
        return ()
    return ("average",) if season >= FIRST_EXTRA else ("pinnacle", "average")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Prices:
    """One market's closing odds with the margin removed, or why they can't be used."""

    fair: tuple[float, ...] | None
    problem: Problem | None = None


def read_prices(cells: Sequence[str]) -> Prices:
    """Decimal odds as written in the file, one cell per outcome."""
    if any(not c.strip() for c in cells):
        return Prices(None, "missing")
    try:
        decimals = [float(c) for c in cells]
        margin = overround(decimals)
    except ValueError:    # not a number, or not above 1.0 (OddsError)
        return Prices(None, "unreadable")
    if not MIN_MARGIN <= margin <= MAX_MARGIN:
        return Prices(None, "margin")
    return Prices(tuple(fair_probabilities(decimals)))


@dataclass(frozen=True)
class BacktestMatch:
    season: str
    result: MatchResult
    half_time: tuple[int, int] | None = None
    prices: Mapping[tuple[Source, Market], Prices] = field(default_factory=dict)

    def price(self, source: Source, market: Market) -> Prices:
        return self.prices.get((source, market), Prices(None, "missing"))

    @property
    def outcome(self) -> int:
        r = self.result
        return HOME if r.home_goals > r.away_goals else DRAW if r.home_goals == r.away_goals else AWAY

    @property
    def is_over(self) -> bool:
        return self.result.home_goals + self.result.away_goals > TOTAL_LINE


@dataclass(frozen=True)
class Settings:
    xi: float         # time decay per day
    prior_sd: float

    @property
    def half_life_days(self) -> float:
        """After this many days a match counts half."""
        return math.log(2) / self.xi

    @staticmethod
    def from_half_life(days: float, prior_sd: float) -> Settings:
        return Settings(math.log(2) / days, prior_sd)


# The settings the app had when the backtest was built: what tuned settings have to beat. Written
# out here on purpose, NOT read from the app. The exam's lock saves them, so if they followed the
# app, adopting the tuned settings would look like a changed exam and it could never be rerun.
BASELINE = Settings(xi=0.0065 / 3.5, prior_sd=0.3)
# What the app uses now. Only for telling the user which is which: no score depends on it.
APP_SETTINGS = Settings(XI_PER_DAY, PRIOR_SD)

# The grid `tune` tries. The original decay is kept exact rather than rounded to 373 days, so
# those settings are one of the cells.
GRID_DECAYS = (*(math.log(2) / d for d in (180, 270)), BASELINE.xi, *(math.log(2) / d for d in (550, 900)))
GRID_PRIOR_SDS = (0.15, 0.2, BASELINE.prior_sd, 0.45, 0.6)
GRID = tuple(Settings(xi, sd) for xi in GRID_DECAYS for sd in GRID_PRIOR_SDS)


# ---------------------------------------------------------------------------
# Walking forward
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchDay:
    day: date
    earlier: Sequence[BacktestMatch]    # strictly before `day`, from every season
    today: Sequence[BacktestMatch]


def scored_matches(matches: Sequence[BacktestMatch], seasons: Collection[str]) -> list[BacktestMatch]:
    """The matches to predict, in the order every forecast below uses."""
    # The names make the order (and so every result) independent of the order in the file.
    return sorted((m for m in matches if m.season in seasons), key=_by_day)


def _by_day(m: BacktestMatch) -> tuple[date, str, str]:
    return m.result.day, m.result.home, m.result.away


def matches_before(matches: Sequence[BacktestMatch], day: date) -> list[BacktestMatch]:
    """What was known before `day`, oldest first."""
    ordered = sorted(matches, key=_by_day)
    # bisect_left: the first match ON this day, so nothing from the same day gets in.
    return ordered[:bisect_left(ordered, day, key=lambda m: m.result.day)]


def walk_forward(matches: Sequence[BacktestMatch], seasons: Collection[str]) -> Iterator[MatchDay]:
    ordered = sorted(matches, key=_by_day)    # once here, so that sorting it again every day is quick
    for day, group in groupby(scored_matches(matches, seasons), key=lambda m: m.result.day):
        yield MatchDay(day, matches_before(ordered, day), list(group))


# ---------------------------------------------------------------------------
# The goals model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelRun:
    """One model's forecast per match. table = [home, draw, away, over 2.5]."""

    lam: np.ndarray
    mu: np.ndarray
    rho: np.ndarray
    table: np.ndarray


def expected_goals(model: GoalsModel, home: str, away: str) -> tuple[float, float]:
    """Like GoalsModel.expected_goals, but a team it has never seen counts as average.

    The app refuses such a team instead. Here that would mean dropping exactly the matches the
    model is worst at, which would make it look better than it is.
    """
    attack, defence = model.attack, model.defence
    return (
        math.exp(model.base + model.home_adv + attack.get(home, 0.0) - defence.get(away, 0.0)),
        math.exp(model.base + attack.get(away, 0.0) - defence.get(home, 0.0)),
    )


def model_for_day(earlier: Sequence[BacktestMatch], day: date, settings: Settings) -> GoalsModel:
    """as_of: how much a past match counts depends on its age on THIS day."""
    return fit_goals_model([m.result for m in earlier], settings.xi, settings.prior_sd, as_of=day)


def run_model(matches: Sequence[BacktestMatch], seasons: Collection[str], settings: Settings) -> ModelRun:
    rates: list[tuple[float, float, float]] = []
    tables: list[np.ndarray] = []
    for d in walk_forward(matches, seasons):
        try:
            model = model_for_day(d.earlier, d.day, settings)
        except GoalsModelError as exc:    # one of thousands of fits: say which
            raise GoalsModelError(f"Predicting {d.day}, {d.today[0].result.home}'s league: {exc}") from exc
        for m in d.today:
            lam, mu = expected_goals(model, m.result.home, m.result.away)
            rates.append((lam, mu, model.rho))
            tables.append(table_probabilities(score_matrix(lam, mu, model.rho).probs, TOTAL_LINE))
    columns = np.array(rates, dtype=float).reshape(-1, 3)
    return ModelRun(columns[:, 0], columns[:, 1], columns[:, 2], np.array(tables, dtype=float).reshape(-1, 4))


# ---------------------------------------------------------------------------
# Everything else that is learned from earlier matches
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HistoryRun:
    naive: np.ndarray              # [home, draw, away, over 2.5]: the league's shares so far
    half_time_naive: np.ndarray    # [home, draw, away] after this half-time lead; NaN if unknown
    first_half_share: np.ndarray
    home_weight: np.ndarray        # each team's weighted matches, always with the BASELINE decay
    away_weight: np.ndarray
    new_teams: np.ndarray          # how many of the two teams had never played before


def half_time_lead(half_time: tuple[int, int]) -> int:
    """+2 = home leads by two. Big leads are grouped."""
    return max(-MAX_HALF_TIME_LEAD, min(MAX_HALF_TIME_LEAD, half_time[0] - half_time[1]))


def weighted_matches(earlier: Sequence[BacktestMatch], day: date) -> dict[str, float]:
    """How much history each team has on `day`, always with the BASELINE decay. Teams that never
    played before aren't listed."""
    weights: dict[str, float] = {}
    for m in earlier:
        weight = math.exp(-BASELINE.xi * (day - m.result.day).days)
        for team in (m.result.home, m.result.away):
            weights[team] = weights.get(team, 0.0) + weight
    return weights


def run_history(matches: Sequence[BacktestMatch], seasons: Collection[str]) -> HistoryRun:
    rows: dict[str, list] = defaultdict(list)
    for d in walk_forward(matches, seasons):
        naive = np.zeros(4)
        # One extra match per outcome in every group: a comeback from three down may never have
        # happened yet, but it isn't impossible.
        by_lead = {lead: np.ones(3) for lead in range(-MAX_HALF_TIME_LEAD, MAX_HALF_TIME_LEAD + 1)}
        for m in d.earlier:
            naive[m.outcome] += 1
            naive[3] += m.is_over
            if m.half_time is not None:
                by_lead[half_time_lead(m.half_time)][m.outcome] += 1
        weights = weighted_matches(d.earlier, d.day)
        naive /= max(1, len(d.earlier))
        share = measure_first_half_share(m.result for m in d.earlier)
        for m in d.today:
            rows["naive"].append(naive)
            counts = np.full(3, np.nan) if m.half_time is None else by_lead[half_time_lead(m.half_time)]
            rows["half_time_naive"].append(counts / counts.sum())
            rows["first_half_share"].append(DEFAULT_FIRST_HALF_SHARE if share is None else share)
            rows["home_weight"].append(weights.get(m.result.home, 0.0))
            rows["away_weight"].append(weights.get(m.result.away, 0.0))
            rows["new_teams"].append((m.result.home not in weights) + (m.result.away not in weights))
    return HistoryRun(**{name: np.array(values, dtype=float) for name, values in rows.items()})


# ---------------------------------------------------------------------------
# Half-time
# ---------------------------------------------------------------------------

def _at_half_time(half_time: tuple[int, int]) -> LiveScore:
    return LiveScore(*half_time, phase="half_time", minute=None, added_time=DEFAULT_ADDED_TIME,
                     # Only used to tell how old an entry is, which doesn't matter here.
                     entered_at=datetime(2000, 1, 1, tzinfo=timezone.utc))


def share_left_at_half_time(first_half_share: float) -> float:
    """The share of a match's goals the app expects after half-time, whatever the score."""
    return goals_still_to_come(_at_half_time((0, 0)), first_half_share)


def half_time_forecast(
    lam: float, mu: float, half_time: tuple[int, int], first_half_share: float, *, adjust: bool
) -> np.ndarray:
    """[home, draw, away] at full time, with the same code the app uses for a live match, with or
    without its adjustment for who is ahead."""
    live = _at_half_time(half_time)
    left = goals_still_to_come(live, first_half_share)
    return table_probabilities(in_play_score_matrix(lam, mu, live, left, adjust=adjust).probs, None)


@dataclass(frozen=True)
class MarketGoals:
    """The pre-match goals behind one bookmaker's closing odds; NaN where there are none."""

    lam: np.ndarray
    mu: np.ndarray
    used_total: np.ndarray    # False = no usable over/under, so from 1X2 alone


def run_market_goals(matches: Sequence[BacktestMatch], source: Source, rho: np.ndarray) -> MarketGoals:
    """`rho` comes from the model fitted before each match, as in the app."""
    lam, mu = np.full(len(matches), np.nan), np.full(len(matches), np.nan)
    used_total = np.zeros(len(matches), dtype=bool)
    for i, m in enumerate(matches):
        result, total = m.price(source, "result").fair, m.price(source, "over_under").fair
        if result is None:
            continue
        inputs = MarketInputs(*result, *((TOTAL_LINE, total[0]) if total else (None, None)))
        goals = solve_implied_goals(inputs, float(rho[i]))
        lam[i], mu[i], used_total[i] = goals.lam, goals.mu, total is not None
    return MarketGoals(lam, mu, used_total)
