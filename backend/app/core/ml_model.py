"""Machine-learning models of a team's goals. Question: do shots, shots on target and corners say
more about the next match than past scores alone?

ONE ROW PER TEAM PER MATCH. The target is the goals that team scored; the inputs are what was known
before the match (INPUTS in shots_model.py). Every input is walk-forward, in the rows used for training too:
a rating that already knew the match would look far more useful than it can be in real use.

THREE MODELS, all of the average number of goals:
    regression   Poisson regression: log(goals) = a weighted sum of the inputs
    no_shots     the same without the three shot inputs. The regression beating this one is what
                 shows that shots help, and not just a second look at the goals model's numbers.
    boosting     many small decision trees, each correcting the ones before. It can find bends and
                 combinations that a weighted sum can't, but it also finds patterns in luck.

RETRAINED MONTHLY, for all leagues together, on matches before that month only.

The expected goals then go through the same score table as the goals model's, with the league's own
low-score correction (rho) from the goals model.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from app.core.backtest import (
    BASELINE,
    FIRST_EXTRA,
    LEARNING,
    MAX_MARGIN,
    MIN_MARGIN,
    TOTAL_LINE,
    BacktestMatch,
    HistoryRun,
    ModelRun,
    scored_matches,
)
from app.core.goals_model import score_matrix
from app.core.implied_goals import table_probabilities
from app.core.shot_ratings import FIRST_NOISE, MIN_NOISE, PRIOR_SD, STATISTICS
from app.core.shots_model import INPUTS, REGRESSION_FIXED, Weights, input_table

Kind = Literal["regression", "no_shots", "boosting"]

# The first season only feeds the ratings: before it there is nothing to rate teams by.
RATINGS_ONLY = LEARNING[0]

SHOT_INPUTS = tuple(range(1, 1 + len(STATISTICS)))
USED_INPUTS: dict[Kind, tuple[int, ...]] = {
    "regression": tuple(range(len(INPUTS))),
    "no_shots": tuple(i for i in range(len(INPUTS)) if i not in SHOT_INPUTS),
    "boosting": tuple(range(len(INPUTS))),
}

# What `choose` tries. The half-life is how long until a match's shots count half, the same for all
# three statistics. All are shorter than the goals model's 373 days: there are many more shots than
# goals, so fewer matches are needed to see how strong a team is now.
HALF_LIVES = (30, 45, 60, 90, 180)
# How hard the regression's weights are pulled towards 0. The lowest is practically no pull, so the
# step from 0.01 to 0.001 shows whether there is anything left to gain from pulling less.
ALPHAS = (0.001, 0.01, 0.1)
TREES_AND_LEAVES = ((100, 4), (200, 4), (400, 4), (200, 8))

BOOSTING_FIXED: dict[str, Any] = {
    "loss": "poisson",
    "learning_rate": 0.03,
    "min_samples_leaf": 200,     # goals are mostly luck: smaller groups would learn the luck
    # It would hold out random rows to decide when to stop, which mixes past with future.
    "early_stopping": False,
    "random_state": 0,
}


@dataclass(frozen=True)
class Candidate:
    """One model with its settings. The ones that don't apply are None."""

    kind: Kind
    half_life: int | None = None
    alpha: float | None = None
    trees: int | None = None
    leaves: int | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> Candidate:
        return Candidate(**data)


def candidates() -> list[Candidate]:
    return [
        *(Candidate("regression", h, a) for h in HALF_LIVES for a in ALPHAS),
        *(Candidate("no_shots", alpha=a) for a in ALPHAS),
        *(Candidate("boosting", h, trees=t, leaves=n) for h in HALF_LIVES for t, n in TREES_AND_LEAVES),
    ]


def fixed_settings() -> dict[str, Any]:
    """Everything else that is a choice and could move a number. The test's lock saves it."""
    return {
        "inputs": {kind: [INPUTS[i] for i in used] for kind, used in USED_INPUTS.items()},
        "goals_model": {"xi": BASELINE.xi, "prior_sd": BASELINE.prior_sd},
        "shot_ratings": {"prior_sd": PRIOR_SD, "first_noise": FIRST_NOISE, "min_noise": MIN_NOISE},
        "ratings_only": RATINGS_ONLY,
        "retrained": "monthly, on matches before the month",
        "regression": dict(REGRESSION_FIXED),
        "boosting": dict(BOOSTING_FIXED),
        "total_line": TOTAL_LINE,
        "margins": [MIN_MARGIN, MAX_MARGIN],
        "first_test_season": FIRST_EXTRA,
    }


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rows:
    """Every match with its inputs, one league after the other. Pairs are [home, away]."""

    matches: list[BacktestMatch]
    model_goals: np.ndarray            # [match, side]
    rho: np.ndarray                    # [match]
    history: np.ndarray                # [match, side]: weighted matches
    shots: dict[int, np.ndarray]       # half-life -> [match, side, statistic]

    @staticmethod
    def of_league(
        matches: Sequence[BacktestMatch], seasons: Collection[str],
        model: ModelRun, history: HistoryRun, shots: dict[int, np.ndarray],
    ) -> Rows:
        return Rows(scored_matches(matches, seasons), np.column_stack([model.lam, model.mu]), model.rho,
                    np.column_stack([history.home_weight, history.away_weight]), shots)

    @staticmethod
    def join(leagues: Sequence[Rows]) -> Rows:
        return Rows(
            [m for r in leagues for m in r.matches],
            *(np.concatenate([getattr(r, name) for r in leagues]) for name in ("model_goals", "rho", "history")),
            {h: np.concatenate([r.shots[h] for r in leagues]) for h in leagues[0].shots},
        )

    def in_seasons(self, seasons: Collection[str]) -> np.ndarray:
        return np.array([m.season in seasons for m in self.matches], dtype=bool)

    def goals(self) -> np.ndarray:
        """What the models learn to predict, in the order of `table`."""
        return np.array([(m.result.home_goals, m.result.away_goals) for m in self.matches], dtype=float).T.ravel()

    def days(self) -> np.ndarray:
        return np.array([m.result.day.toordinal() for m in self.matches])

    def table(self, candidate: Candidate) -> np.ndarray:
        """[row, input]: all home teams first, then all away teams."""
        n = len(self.matches)
        shots = self.shots[candidate.half_life] if candidate.half_life is not None else np.zeros((n, 2, len(STATISTICS)))
        return input_table(self.model_goals, shots, self.history)[:, USED_INPUTS[candidate.kind]]


# ---------------------------------------------------------------------------
# Training month by month
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MLRun:
    forecast: ModelRun                       # one row per scored match, in the order of the rows
    weights: dict[str, float] | None         # the last month's regression, per unit of each input


def _fit(candidate: Candidate, inputs: np.ndarray, goals: np.ndarray) -> Weights:
    """The two regressions. Standardised so that alpha pulls every weight equally hard. Mean and
    spread come from the training rows only: those of all rows would already know something about
    the future."""
    scaler = StandardScaler().fit(inputs)
    model = PoissonRegressor(alpha=candidate.alpha, **REGRESSION_FIXED).fit(scaler.transform(inputs), goals)
    return Weights.of(scaler.mean_, scaler.scale_, model.coef_, model.intercept_)


def _known_before(days: np.ndarray, month: int) -> np.ndarray:
    """The rows to learn from, in the order of `Rows.table`. `month` is its first day."""
    known = np.tile(days < month, 2)
    if not known.any():
        raise ValueError(f"There are no matches before {date.fromordinal(month)} to learn from.")
    return known


def train_weights(rows: Rows, candidate: Candidate, month: date) -> Weights:
    """For the app: what `run_candidate` learns for the matches of the month starting on this day."""
    with threadpool_limits(limits=1):    # as below
        known = _known_before(rows.days(), month.toordinal())
        return _fit(candidate, rows.table(candidate)[known], rows.goals()[known])


def run_candidate(rows: Rows, seasons: Collection[str], candidate: Candidate) -> MLRun:
    """Forecast every match of `seasons`, retraining at the start of each month."""
    inputs, goals, days = rows.table(candidate), rows.goals(), rows.days()
    first_of_month = np.array([m.result.day.replace(day=1).toordinal() for m in rows.matches])
    scored = rows.in_seasons(seasons)

    rates = np.full(2 * len(rows.matches), np.nan)
    weights = None
    # One thread: several could add numbers in another order, which changes the last decimals. The
    # speed comes from running several candidates at once instead.
    with threadpool_limits(limits=1):
        for month in np.unique(first_of_month[scored]):
            known = _known_before(days, int(month))
            now = np.tile(scored & (first_of_month == month), 2)
            if candidate.kind == "boosting":    # trees don't care about an input's scale
                model = HistGradientBoostingRegressor(max_iter=candidate.trees, max_leaf_nodes=candidate.leaves, **BOOSTING_FIXED)
                rates[now] = model.fit(inputs[known], goals[known]).predict(inputs[now])
                continue
            learned = _fit(candidate, inputs[known], goals[known])
            rates[now] = learned.goals(inputs[now])
            scale = np.std(inputs[known], axis=0)
            scale[scale == 0] = 1.0      # as StandardScaler does
            weights = {INPUTS[i]: float(w) for i, w in zip(USED_INPUTS[candidate.kind], np.array(learned.weight) / scale)}

    lam, mu = rates.reshape(2, -1)[:, scored]
    rho = rows.rho[scored]
    return MLRun(ModelRun(lam, mu, rho, score_tables(lam, mu, rho)), weights)


def score_tables(lam: np.ndarray, mu: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """[home, draw, away, over 2.5] per match."""
    return np.array([
        table_probabilities(score_matrix(float(a), float(b), float(r)).probs, TOTAL_LINE) for a, b, r in zip(lam, mu, rho)
    ], dtype=float).reshape(-1, 4)


def more_goals(weights: Mapping[str, float], names: Collection[str], increase: float = 0.10) -> float:
    """How many more goals go with `increase` more of these inputs, as a share: 0.02 = 2% more.

    The inputs are logs, so a weight b means (1 + increase)^b times the goals."""
    return math.expm1(sum(weights[name] for name in names) * math.log1p(increase))
