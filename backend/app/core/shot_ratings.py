"""How many shots, shots on target and corners should each team have in a match?

The goals model rates teams by their goals. Goals are rare, so luck blurs those ratings. There are
many more shots than goals, so they may show sooner how strong a team is. This module gives each
team an ATTACK and a DEFENCE rating per statistic, in the same way as the goals model:

    home shots ~ exp(base + home_adv + attack[home] - defence[away])      (and likewise for away)

1. NORMALISE. Files don't count shots in the same way in every league and season. So each number is
   divided by its league's average for that season so far, home and away teams separately. After
   that, 1.2 means "20% more than usual", whatever was being counted. This fixes the level only: if
   a season left out blocked shots, its numbers still measure something slightly different.

2. FIT with time decay, on matches before the prediction day only.

3. THE PULL TOWARDS AVERAGE. The belief is the goals model's: a team is average, give or take about
   a third (PRIOR_SD). That works for every statistic, because they are all relative to 1 now. What
   differs is how much one match tells us. For goals, Poisson says how noisy a match is. For
   normalised shots we MEASURE it: fit once, see how far the matches scatter around the fit,

       noise = average of (actual - expected)^2 / expected,

   and fit again with every match's weight divided by the noise. Noisy statistics then count for
   less, so their ratings are pulled harder towards average. (For plain Poisson counts the noise is
   1, and this is exactly the goals model without its low-score correction.)

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import minimize

from app.core.backtest import BASELINE, BacktestMatch, scored_matches, walk_forward
from app.core.goals_model import FitData, loss_and_gradient

STATISTICS = ("Shots", "On target", "Corners")    # names from match_stats.STATS

Team = int | str    # a number while fitting, a name afterwards
# (day, home, away) -> the statistics whose two numbers (home, away) could both be read.
MatchKey = tuple[date, str, str]
MatchStats = Mapping[str, tuple[int, int]]

# The original goals model's prior, written into the backtest rather than taken from the app.
PRIOR_SD = BASELINE.prior_sd
# Only where the first of the two fits starts from. It is measured before the second one.
FIRST_NOISE = 0.15
# With a handful of matches the fit can be almost perfect. That isn't knowledge, so the measured
# noise can't drop below this.
MIN_NOISE = 0.05


class ShotRatingsError(ValueError):
    """The ratings can't be fitted."""


@dataclass(frozen=True)
class Ratings:
    """Relative to average: 0 is average. Teams that aren't listed have no history."""

    attack: dict[Team, float]
    defence: dict[Team, float]
    noise: float

    def log_expected(self, home: Team, away: Team) -> tuple[float, float]:
        """log(expected / average) for each side. The base and the home advantage are left out:
        after normalising, an average home team and an average away team both stand at 1."""
        return (self.attack.get(home, 0.0) - self.defence.get(away, 0.0),
                self.attack.get(away, 0.0) - self.defence.get(home, 0.0))


def normalise(numbers: np.ndarray, season: np.ndarray) -> np.ndarray:
    """Each column (home, away) divided by its own average within the same season.

    NaN where that average is 0: then nothing is known about who is above or below it. The order,
    times the count and only then divided, matters. For whole numbers it makes the result exactly
    the same if a whole season is multiplied by a whole number."""
    _, group = np.unique(season, return_inverse=True)
    count = np.bincount(group)
    totals = np.column_stack([np.bincount(group, numbers[:, side]) for side in (0, 1)])[group]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(totals > 0, numbers * count[group][:, None] / totals, np.nan)


def fit_ratings(relative: np.ndarray, home: np.ndarray, away: np.ndarray, weights: np.ndarray) -> Ratings:
    """`relative` = [home, away] per match, normalised; home and away are team numbers."""
    if len(relative) == 0:
        return Ratings({}, {}, math.nan)
    teams, index = np.unique(np.concatenate([home, away]), return_inverse=True)
    n, h, a = len(teams), index[:len(home)], index[len(home):]
    # rho, the third parameter, is held at 0: the low-score correction is only about goals.
    bounds = [(None, None), (None, None), (0.0, 0.0)] + [(None, None)] * (2 * n)

    params, noise = np.zeros(3 + 2 * n), FIRST_NOISE
    for _ in range(2):
        data = FitData(tuple(map(str, teams)), h, a, relative[:, 0], relative[:, 1], weights / noise)
        result = minimize(loss_and_gradient, params, args=(data, PRIOR_SD), jac=True, method="L-BFGS-B",
                          bounds=bounds, options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-6})
        params = result.x
        slope = np.delete(result.jac, 2)
        # Like in the goals model: what counts is whether the slope is flat, not the solver's message.
        if not np.all(np.isfinite(params)) or np.max(np.abs(slope)) > 0.01 * max(1.0, data.weights.sum()):
            raise ShotRatingsError(f"The fit didn't converge ({result.message}).")
        attack = params[3:3 + n] - params[3:3 + n].mean()
        defence = params[3 + n:] - params[3 + n:].mean()
        expected = np.exp(np.column_stack([params[0] + params[1] + attack[h] - defence[a],
                                           params[0] + attack[a] - defence[h]]))
        scatter = ((relative - expected) ** 2 / expected).mean(axis=1)
        noise, used = max(MIN_NOISE, float(np.average(scatter, weights=weights))), noise
    return Ratings(dict(zip(teams.tolist(), attack.tolist())), dict(zip(teams.tolist(), defence.tolist())), used)


class ShotHistory:
    """One league's statistics as arrays, ready to rate its teams for any day."""

    def __init__(self, matches: Sequence[BacktestMatch], stats: Mapping[MatchKey, MatchStats]) -> None:
        # The same order as matches_before's, so the matches before a day are the first ones here.
        ordered = scored_matches(matches, {m.season for m in matches})
        self.teams = sorted({t for m in ordered for t in (m.result.home, m.result.away)})
        number = {name: i for i, name in enumerate(self.teams)}
        self.home = np.array([number[m.result.home] for m in ordered])
        self.away = np.array([number[m.result.away] for m in ordered])
        self.season = np.array([m.season for m in ordered])
        self.day = np.array([m.result.day.toordinal() for m in ordered])
        unknown = (math.nan, math.nan)
        self.numbers = {
            name: np.array([stats.get((m.result.day, m.result.home, m.result.away), {}).get(name, unknown)
                            for m in ordered], dtype=float).reshape(-1, 2)
            for name in STATISTICS
        }

    def ratings_for(self, day: date, half_life_days: float) -> dict[str, Ratings]:
        """Per statistic, from the matches strictly before `day`. How much one counts depends on its
        age on that day. A match without a statistic teaches that statistic nothing."""
        earlier = int(np.searchsorted(self.day, day.toordinal()))    # the first match ON the day
        weights = 0.5 ** ((day.toordinal() - self.day[:earlier]) / half_life_days)
        fitted = {}
        for name in STATISTICS:
            known = np.flatnonzero(np.isfinite(self.numbers[name][:earlier]).all(axis=1))
            relative = normalise(self.numbers[name][known], self.season[known])
            usable = np.isfinite(relative).all(axis=1)
            known = known[usable]
            try:
                found = fit_ratings(relative[usable], self.home[known], self.away[known], weights[known])
            except ShotRatingsError as exc:
                raise ShotRatingsError(f"{name} before {day}: {exc}") from exc
            attack, defence = ({self.teams[int(i)]: v for i, v in side.items()} for side in (found.attack, found.defence))
            fitted[name] = Ratings(attack, defence, found.noise)
        return fitted


def log_expected(ratings: Mapping[str, Ratings], home: str, away: str) -> np.ndarray:
    """log(expected / average) as [home or away, statistic]."""
    return np.array([ratings[name].log_expected(home, away) for name in STATISTICS]).T


def run_shot_ratings(
    matches: Sequence[BacktestMatch], stats: Mapping[MatchKey, MatchStats],
    seasons: Collection[str], half_life_days: float,
) -> np.ndarray:
    """Walk forward through one league: log(expected / average) as [match, home or away, statistic],
    in the order of `scored_matches`. A match without statistics is still predicted."""
    history = ShotHistory(matches, stats)
    rows = []
    for d in walk_forward(matches, seasons):
        try:
            ratings = history.ratings_for(d.day, half_life_days)
        except ShotRatingsError as exc:    # one of thousands of fits: say which
            raise ShotRatingsError(f"{d.today[0].result.home}'s league, {exc}") from exc
        rows.extend(log_expected(ratings, m.result.home, m.result.away) for m in d.today)
    return np.array(rows, dtype=float).reshape(-1, 2, len(STATISTICS))
