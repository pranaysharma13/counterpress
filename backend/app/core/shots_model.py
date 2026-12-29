"""The model the app uses: the regression with shots, chosen and tested by `python -m scripts.ml`.

Its forecast for a match needs two things, which get old at different speeds:

    WEIGHTS   how much each input says about goals. Learned from years of matches of all leagues,
              so they hardly move: training them again once a month is enough.
    RATINGS   how strong each team is now. They change with every round, so they are worked out
              again at every refit.

TESTED WITH THE SAME CODE. The inputs, one day's ratings and the prediction live here, and the test
(ml_model.py) uses them too. What the app shows is therefore what was tested, not a copy of it.

This module doesn't need scikit-learn, so the server starts without loading it. Only learning the
weights does, and that is in ml_model.py.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from app.core.backtest import (
    BASELINE,
    LEARNING,
    BacktestMatch,
    expected_goals,
    matches_before,
    model_for_day,
    weighted_matches,
)
from app.core.goals_model import GoalsModel
from app.core.shot_ratings import (
    FIRST_NOISE,
    MIN_NOISE,
    PRIOR_SD,
    STATISTICS,
    MatchKey,
    MatchStats,
    Ratings,
    ShotHistory,
    log_expected,
)

# The settings that passed the test. In the code on purpose: the test's results file is not in the
# repository, and running `choose` again must not quietly change what the app shows.
MODEL_HALF_LIFE = 45     # days until a match's shots count half
MODEL_ALPHA = 0.001      # how hard the weights are pulled towards 0

# The first season only feeds the ratings: before it there is nothing to rate teams by.
RATINGS_ONLY = LEARNING[0]

REGRESSION_FIXED: dict[str, Any] = {"solver": "newton-cholesky", "tol": 1e-8, "max_iter": 1000}

INPUTS = (
    "log goals model",             # the goals model's expected goals, original settings
    "log shots",                   # expected / average, from the shot ratings
    "log on target",
    "log corners",
    "at home",                     # 1 or 0
    "log history",                 # log(1 + the team's weighted matches)
    "log opponent history",
)


def model_settings() -> dict[str, Any]:
    """Everything that the stored weights and ratings depend on. It is saved with them, and they are
    only used while it is unchanged: weights learned for other inputs would give wrong numbers."""
    return {
        "half_life": MODEL_HALF_LIFE, "alpha": MODEL_ALPHA, "inputs": list(INPUTS),
        "goals_model": {"xi": BASELINE.xi, "prior_sd": BASELINE.prior_sd},
        "shot_ratings": {"prior_sd": PRIOR_SD, "first_noise": FIRST_NOISE, "min_noise": MIN_NOISE},
        "regression": dict(REGRESSION_FIXED),
    }


def input_table(model_goals: np.ndarray, shots: np.ndarray, history: np.ndarray) -> np.ndarray:
    """[row, input]: all home teams first, then all away teams.

    model_goals and history are [match, side], shots is [match, side, statistic]."""
    n = len(model_goals)
    return np.concatenate([
        np.column_stack([
            np.log(model_goals[:, side]), shots[:, side], np.full(n, 1.0 - side),
            np.log1p(history[:, side]), np.log1p(history[:, 1 - side]),
        ])
        for side in (0, 1)
    ])


# ---------------------------------------------------------------------------
# The weights
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Weights:
    """A trained regression in plain numbers: log(goals) = intercept + sum of
    weight * (input - mean) / scale. Mean and scale belong to the matches it was trained on."""

    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weight: tuple[float, ...]
    intercept: float

    @staticmethod
    def of(mean: Sequence[float], scale: Sequence[float], weight: Sequence[float], intercept: float) -> Weights:
        return Weights(*(tuple(map(float, x)) for x in (mean, scale, weight)), float(intercept))

    def goals(self, inputs: np.ndarray) -> np.ndarray:
        """Expected goals, one per row."""
        prepared = (inputs - np.array(self.mean)) / np.array(self.scale)
        return np.exp(prepared @ np.array(self.weight) + self.intercept)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> Weights:
        return Weights.of(**data)


# ---------------------------------------------------------------------------
# One league's ratings for one day
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LeagueRatings:
    day: date                      # what the ratings are for: they use only matches before it
    goals: GoalsModel              # with the BASELINE settings, counting back from `day`
    shots: Mapping[str, Ratings]
    history: Mapping[str, float]   # each team's weighted matches

    @property
    def data_through(self) -> date:
        return self.goals.data_through

    @property
    def rho(self) -> float:
        return self.goals.rho

    @property
    def missing_statistics(self) -> tuple[str, ...]:
        """Those that no match in the files has. Every team would count as average in them."""
        return tuple(name for name in STATISTICS if not self.shots[name].attack)

    def inputs(self, home: str, away: str) -> np.ndarray:
        """[home or away, input]. A team that never played before counts as average."""
        return input_table(
            np.array([expected_goals(self.goals, home, away)]), log_expected(self.shots, home, away)[None],
            np.array([[self.history.get(home, 0.0), self.history.get(away, 0.0)]]),
        )

    def expected_goals(self, weights: Weights, home: str, away: str) -> tuple[float, float]:
        lam, mu = weights.goals(self.inputs(home, away))
        return float(lam), float(mu)

    def to_json(self) -> dict[str, Any]:
        return {"day": self.day.isoformat(), "goals": self.goals.to_json(), "history": dict(self.history),
                "shots": {name: asdict(r) for name, r in self.shots.items()}}

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> LeagueRatings:
        return LeagueRatings(date.fromisoformat(data["day"]), GoalsModel.from_json(data["goals"]),
                             {name: Ratings(**r) for name, r in data["shots"].items()}, data["history"])


def ratings_day(today: date, newest_result: date) -> date:
    """The day a refit works the ratings out for: today, or the day after the newest result if that
    is later.

    Ratings only use matches before their day. So with today alone, results from today would have
    to wait for tomorrow's refit, and missing a round costs far more than counting its age from the
    wrong day. The test does the same: for a Monday match it uses Sunday's results."""
    return max(today, newest_result + timedelta(days=1))


def rate_league(matches: Sequence[BacktestMatch], stats: Mapping[MatchKey, MatchStats], day: date) -> LeagueRatings:
    """Rate one league's teams for `day`, as the test does before every match day."""
    earlier = matches_before(matches, day)
    return LeagueRatings(day, model_for_day(earlier, day, BASELINE),
                         ShotHistory(earlier, stats).ratings_for(day, MODEL_HALF_LIFE), weighted_matches(earlier, day))
