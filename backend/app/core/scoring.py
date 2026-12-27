"""How good were some probabilities? Scores, intervals and calibration.

Every forecast here is a row of probabilities that sums to 1 (e.g. home / draw / away), and
the outcome is the number of the column that happened.

    LOG LOSS = -ln(probability given to what happened).   0 is perfect; a confident mistake
               costs a lot.
    BRIER    = sum over ALL outcomes of (probability - what happened)^2, where "what happened"
               is 1 for one outcome and 0 for the others.   0 is perfect, 2 is the worst.

Example: (0.5, 0.3, 0.2) and a home win gives -ln 0.5 = 0.6931 and
0.5^2 + 0.3^2 + 0.2^2 = 0.38.

A SCORE ON ITS OWN SAYS LITTLE, because football is mostly luck. What matters is the DIFFERENCE
between two forecasts of the same matches, and whether it could be chance. For that we use a
bootstrap: draw the weeks again at random (some twice, some not at all), work out the
difference each time, and see how much it moves. Whole weeks, not single matches, because the
matches of one week share things (the same fitted model, the same odd weekend).

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

RESAMPLES = 10_000
SEED = 20_261_225     # fixed, so the same matches always give the same interval
MIN_WEEKS = 10        # with fewer weeks, redrawing them says little about luck
Z95 = 1.959964        # 95% of a normal distribution is within this many standard deviations


class ScoringError(ValueError):
    """The probabilities can't be scored."""


def _checked(probs: np.ndarray, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs, outcomes = np.asarray(probs, dtype=float), np.asarray(outcomes, dtype=int)
    if probs.ndim != 2 or len(probs) != len(outcomes):
        raise ScoringError("There must be one row of probabilities per outcome.")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(np.abs(probs.sum(axis=1) - 1) > 1e-6):
        raise ScoringError("Every row of probabilities must sum to 1, with none below 0.")
    return probs, outcomes


def log_losses(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """One log loss per match."""
    probs, outcomes = _checked(probs, outcomes)
    given = probs[np.arange(len(probs)), outcomes]
    # The honest score would be infinite. Quietly capping it would hide a broken forecast.
    if np.any(given <= 0):
        raise ScoringError("Something that was given a 0% chance happened.")
    return -np.log(given)


def brier_scores(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """One Brier score per match, summed over all outcomes."""
    probs, outcomes = _checked(probs, outcomes)
    happened = np.eye(probs.shape[1])[outcomes]
    return ((probs - happened) ** 2).sum(axis=1)


# ---------------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    value: float | None
    low: float | None = None     # None = can't be estimated (too few weeks)
    high: float | None = None


def week_of(day: date) -> int:
    """A number per week. Weeks run Tuesday to Monday, so a Monday night match stays with
    its weekend. (Day 1 of the calendar was a Monday, so day 2 starts week 0.)"""
    return (day.toordinal() - 2) // 7


class WeekBootstrap:
    """Redraws the same weeks for every number asked of it, so all comparisons are paired:
    each resample contains exactly the same matches for every forecast."""

    def __init__(self, days: Sequence[date], resamples: int = RESAMPLES, seed: int = SEED):
        self.weeks, self._week = np.unique([week_of(d) for d in days], return_inverse=True)
        n = len(self.weeks)
        # draws[r, w] = how many times resample r picked week w.
        self._draws = (
            np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples).astype(float)
            if n >= MIN_WEEKS else None
        )

    def ratio(self, top: np.ndarray, bottom: np.ndarray) -> Interval:
        """sum(top) / sum(bottom) with its 95% interval. A mean is the case bottom = 1."""
        top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
        if not bottom.sum() > 0:
            return Interval(None)
        value = float(top.sum() / bottom.sum())
        if self._draws is None:
            return Interval(value)
        return self._interval(value, self._redrawn(top), self._redrawn(bottom))

    def ratio_of_ratios(
        self, top: np.ndarray, bottom: np.ndarray, base_top: np.ndarray, base_bottom: np.ndarray
    ) -> Interval:
        """ratio(top, bottom) / ratio(base_top, base_bottom): how one group compares with another.

        Both ratios are redrawn together, so the interval includes the luck in the base group and
        whatever the two share."""
        ratio, base = self.ratio(top, bottom).value, self.ratio(base_top, base_bottom).value
        if ratio is None or not base:
            return Interval(None)
        if self._draws is None:
            return Interval(ratio / base)
        return self._interval(ratio / base, self._redrawn(top) * self._redrawn(base_bottom),
                              self._redrawn(bottom) * self._redrawn(base_top))

    def _redrawn(self, values: np.ndarray) -> np.ndarray:
        """The sum of `values` in each resample."""
        return self._draws @ np.bincount(self._week, np.asarray(values, dtype=float), len(self.weeks))

    @staticmethod
    def _interval(value: float, tops: np.ndarray, bottoms: np.ndarray) -> Interval:
        usable = bottoms > 0
        if usable.mean() < 0.975:
            return Interval(value)    # the ratio falls apart too often to give a 95% range
        low, high = np.percentile(tops[usable] / bottoms[usable], [2.5, 97.5])
        return Interval(value, float(low), float(high))

    def mean(self, values: np.ndarray) -> Interval:
        return self.ratio(values, np.ones(len(values)))


def gap_closed(naive: np.ndarray, model: np.ndarray, market: np.ndarray, bootstrap: WeekBootstrap) -> Interval:
    """(naive - model) / (naive - market): 0 = no better than the naive guess, 1 = as good as
    the market. Empty if the market doesn't beat the naive guess, as there's no gap to close."""
    return bootstrap.ratio(naive - model, naive - market)


def wilson(successes: int, count: int) -> tuple[float, float]:
    """95% interval for a share, e.g. 7 of 10. Unlike the textbook formula it stays inside
    0-100% and still works when nothing, or everything, happened."""
    if count == 0:
        return 0.0, 1.0
    p, z2 = successes / count, Z95**2
    centre = (p + z2 / (2 * count)) / (1 + z2 / count)
    half = Z95 / (1 + z2 / count) * np.sqrt(p * (1 - p) / count + z2 / (4 * count**2))
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationBin:
    count: int
    predicted: float    # average chance given
    observed: float     # how often it happened
    low: float          # 95% interval around `observed`
    high: float


def calibration(chances: np.ndarray, happened: np.ndarray, bins: int = 10) -> list[CalibrationBin]:
    """Of the matches given about 30%, did about 30% happen?

    Sort by the chance given and cut into groups of equal size, so every group has enough
    matches to say something (equal WIDTHS would leave the ends nearly empty).
    """
    chances, happened = np.asarray(chances, dtype=float), np.asarray(happened, dtype=bool)
    order = np.argsort(chances, kind="stable")
    out = []
    for group in np.array_split(order, bins):
        if len(group) == 0:
            continue
        hits = int(happened[group].sum())
        out.append(CalibrationBin(len(group), float(chances[group].mean()), hits / len(group), *wilson(hits, len(group))))
    return out
