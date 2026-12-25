"""Goals model: how likely is each final score?

The idea (Dixon & Coles, 1997). Each team has an ATTACK and a DEFENCE strength. In a match,

    home goals ~ Poisson(lam),   log lam = base + home_adv + attack[home] - defence[away]
    away goals ~ Poisson(mu),    log mu  = base            + attack[away] - defence[home]

Two independent Poissons get the low scores slightly wrong (real football has more 0-0 and
1-1 draws), so Dixon and Coles multiply four cells of the score table by a correction with
one extra number, rho:

    0-0: 1 - lam*mu*rho     0-1: 1 + lam*rho     1-0: 1 + mu*rho     1-1: 1 - rho

FITTING finds the numbers that make the past results most likely (maximum likelihood), with:
  - time decay: a match `d` days old counts exp(-xi * d), so recent form matters more;
  - shrinkage: a small penalty on every strength pulls teams towards average. A team with
    many matches barely notices; a team with few can't get an extreme rating by luck.

Adding 1 to every attack and taking 1 off `base` would change nothing, and the same goes for
defences, so there would be endless equally good answers. We fix that by making both the
attacks and the defences average 0.

SCORE TABLES: everything downstream only needs a `ScoreMatrix`: probs[h, a] is the
probability that the match ENDS h-a. It doesn't care how the table was made: in_play.py makes
one for a match that's already under way.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOALS = 10  # score tables cover 0..10 goals per team, like portfolio.MAX_GOALS

# Time decay per day. Dixon and Coles found 0.0065 per HALF-WEEK worked best on their data;
# divided by 3.5 that's about 0.00186 per day, so a match loses half its weight in about a
# year (ln 2 / 0.00186 = 373 days). A starting point: tuning it is the backtest's job.
XI_PER_DAY = 0.0065 / 3.5

# Shrinkage, written as a belief: before seeing any results, a team's strength is around
# average, give or take exp(0.3), i.e. scoring or conceding roughly a third more or less.
# As a penalty that's strength**2 / (2 * PRIOR_SD**2). Smaller = stronger pull to average.
PRIOR_SD = 0.3

# A team is "low confidence" with fewer weighted matches than this (a match today counts 1, a
# year-old one about 0.5). With n matches at roughly 1.4 goals each, the uncertainty of a
# strength is about 1 / sqrt(1.4 * n): at n = 20 that's 0.19, about as big as the difference
# between two typical teams. Below that, the rating says little about the team itself.
MIN_WEIGHTED_MATCHES = 20.0

# rho is small in football. The bound keeps the fit away from values where a correction
# factor would turn negative for ordinary scoring rates.
RHO_BOUND = 0.2


class GoalsModelError(ValueError):
    """The model can't be fitted, or was asked about a team it doesn't know."""


# ---------------------------------------------------------------------------
# Score tables
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoreMatrix:
    probs: np.ndarray   # probs[home_goals, away_goals]; sums to 1
    tail_mass: float    # probability of more than max_goals for either team, before rescaling


def valid_rho(lam: float, mu: float, rho: float) -> float:
    """The closest rho that keeps all four corrected cells at 0 or above.

    1 + lam*rho >= 0 and 1 + mu*rho >= 0 give the lower limit;
    1 - lam*mu*rho >= 0 and 1 - rho >= 0 give the upper one.
    """
    low = max(-1 / lam, -1 / mu)
    high = min(1 / (lam * mu), 1.0)
    return min(max(rho, low), high)


def score_matrix(lam: float, mu: float, rho: float = 0.0, max_goals: int = MAX_GOALS) -> ScoreMatrix:
    """The probability of every final score from 0-0 to max_goals-max_goals.

    The few matches with more goals than that are left out, their total is reported as
    `tail_mass`, and the table is scaled back up so it sums to exactly 1.
    """
    if not (lam > 0 and mu > 0 and math.isfinite(lam) and math.isfinite(mu)):
        raise GoalsModelError("Expected goals must be positive numbers.")
    goals = np.arange(max_goals + 1)
    log_factorial = gammaln(goals + 1)
    home = np.exp(goals * math.log(lam) - lam - log_factorial)
    away = np.exp(goals * math.log(mu) - mu - log_factorial)
    grid = np.outer(home, away)

    rho = valid_rho(lam, mu, rho)
    # max(0, ...): at the very edge of the valid range, float rounding can give -1e-17.
    grid[0, 0] *= max(0.0, 1 - lam * mu * rho)
    grid[0, 1] *= max(0.0, 1 + lam * rho)
    grid[1, 0] *= max(0.0, 1 + mu * rho)
    grid[1, 1] *= max(0.0, 1 - rho)

    inside = float(grid.sum())
    # The four corrections cancel out, so the full (infinite) table sums to 1.
    return ScoreMatrix(probs=grid / inside, tail_mass=max(0.0, 1 - inside))


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchResult:
    day: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    first_half_goals: int | None = None   # both teams; None if unknown. Only used by in_play.py


@dataclass(frozen=True)
class GoalsModel:
    base: float                          # log goals of an average away team
    home_adv: float
    rho: float
    attack: Mapping[str, float]
    defence: Mapping[str, float]         # higher = concedes less
    weighted_matches: Mapping[str, float]
    data_through: date                   # the newest match used
    match_count: int

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        for team in (home, away):
            if team not in self.attack:
                raise GoalsModelError(f"The model has no team called {team!r}.")
        return (
            math.exp(self.base + self.home_adv + self.attack[home] - self.defence[away]),
            math.exp(self.base + self.attack[away] - self.defence[home]),
        )

    def low_confidence(self, team: str) -> bool:
        return self.weighted_matches.get(team, 0.0) < MIN_WEIGHTED_MATCHES

    def to_json(self) -> dict[str, Any]:
        return {
            "base": self.base, "home_adv": self.home_adv, "rho": self.rho,
            "attack": dict(self.attack), "defence": dict(self.defence),
            "weighted_matches": dict(self.weighted_matches),
            "data_through": self.data_through.isoformat(), "match_count": self.match_count,
        }

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> GoalsModel:
        return GoalsModel(**{**data, "data_through": date.fromisoformat(data["data_through"])})


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FitData:
    """Every match as arrays, so the likelihood needs no Python loop over matches."""

    teams: tuple[str, ...]
    home: np.ndarray         # index into teams
    away: np.ndarray
    home_goals: np.ndarray
    away_goals: np.ndarray
    weights: np.ndarray


def prepare(matches: Sequence[MatchResult], xi: float = XI_PER_DAY, as_of: date | None = None) -> FitData:
    as_of = as_of or max(m.day for m in matches)
    teams = tuple(sorted({t for m in matches for t in (m.home, m.away)}))
    index = {t: i for i, t in enumerate(teams)}
    days_ago = np.array([(as_of - m.day).days for m in matches], dtype=float)
    return FitData(
        teams=teams,
        home=np.array([index[m.home] for m in matches]),
        away=np.array([index[m.away] for m in matches]),
        home_goals=np.array([m.home_goals for m in matches], dtype=float),
        away_goals=np.array([m.away_goals for m in matches], dtype=float),
        weights=np.exp(-xi * days_ago),
    )


def loss_and_gradient(params: np.ndarray, d: FitData, prior_sd: float) -> tuple[float, np.ndarray]:
    """Minus the weighted log likelihood, plus the shrinkage penalty, and its slope.

    params = [base, home_adv, rho, attack_1..n, defence_1..n]. Giving the solver the exact
    slope (rather than letting it probe every parameter) makes the fit fast and accurate.
    """
    n = len(d.teams)
    base, home_adv, rho = params[:3]
    raw_attack, raw_defence = params[3:3 + n], params[3 + n:]
    # Centred, so attacks and defences each average 0 (see the module docstring).
    attack, defence = raw_attack - raw_attack.mean(), raw_defence - raw_defence.mean()

    log_lam = base + home_adv + attack[d.home] - defence[d.away]
    log_mu = base + attack[d.away] - defence[d.home]
    lam, mu = np.exp(log_lam), np.exp(log_mu)

    # The low-score correction, and its slopes with respect to log lam, log mu and rho.
    x, y = d.home_goals, d.away_goals
    s00, s01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
    s10, s11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau = np.select([s00, s01, s10, s11], [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho], 1.0)
    # The solver may briefly try rates where tau <= 0; a tiny positive floor keeps log() finite.
    safe = np.maximum(tau, 1e-6)
    inside = tau > 1e-6
    tau_lam = np.select([s00, s01], [-lam * mu * rho, lam * rho], 0.0) * inside / safe
    tau_mu = np.select([s00, s10], [-lam * mu * rho, mu * rho], 0.0) * inside / safe
    tau_rho = np.select([s00, s01, s10, s11], [-lam * mu, lam, mu, np.full_like(lam, -1.0)], 0.0) * inside / safe

    w = d.weights
    log_likelihood = np.sum(w * (x * log_lam - lam + y * log_mu - mu + np.log(safe)))
    penalty = (np.sum(raw_attack**2) + np.sum(raw_defence**2)) / (2 * prior_sd**2)

    by_lam = w * (x - lam + tau_lam)
    by_mu = w * (y - mu + tau_mu)
    # bincount adds up each match's contribution per team.
    by_attack = np.bincount(d.home, by_lam, n) + np.bincount(d.away, by_mu, n)
    by_defence = -np.bincount(d.away, by_lam, n) - np.bincount(d.home, by_mu, n)
    gradient = np.concatenate([
        [-(by_lam.sum() + by_mu.sum()), -by_lam.sum(), -np.sum(w * tau_rho)],
        -(by_attack - by_attack.mean()) + raw_attack / prior_sd**2,
        -(by_defence - by_defence.mean()) + raw_defence / prior_sd**2,
    ])
    return float(-log_likelihood + penalty), gradient


def fit_goals_model(
    matches: Sequence[MatchResult],
    xi: float = XI_PER_DAY,
    prior_sd: float = PRIOR_SD,
    as_of: date | None = None,
) -> GoalsModel:
    """Fit one league. "Days ago" counts back from the newest match, so refitting the same
    data always gives the same model, whatever day you do it."""
    if not matches:
        raise GoalsModelError("There are no matches to fit.")
    d = prepare(matches, xi, as_of)
    n = len(d.teams)

    # Start from "every team is average" at the league's own scoring rates.
    average_home = max(0.1, float(np.average(d.home_goals, weights=d.weights)))
    average_away = max(0.1, float(np.average(d.away_goals, weights=d.weights)))
    start = np.concatenate([[math.log(average_away), math.log(average_home / average_away), 0.0], np.zeros(2 * n)])
    bounds = [(None, None), (None, None), (-RHO_BOUND, RHO_BOUND)] + [(None, None)] * (2 * n)
    result = minimize(
        loss_and_gradient, start, args=(d, prior_sd), jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7},
    )
    # The solver can stop with "abnormal" when it's already at the best point floats allow.
    # What matters is whether the slope is flat there, so check that directly.
    slope = result.jac.copy()
    at_bound = abs(result.x[2]) >= RHO_BOUND - 1e-9
    if at_bound:
        slope[2] = 0.0
    if not np.all(np.isfinite(result.x)) or np.max(np.abs(slope)) > 0.05:
        raise GoalsModelError(f"The fit didn't converge ({result.message}).")

    attack = result.x[3:3 + n] - result.x[3:3 + n].mean()
    defence = result.x[3 + n:] - result.x[3 + n:].mean()
    weighted = np.bincount(d.home, d.weights, n) + np.bincount(d.away, d.weights, n)
    return GoalsModel(
        base=float(result.x[0]),
        home_adv=float(result.x[1]),
        rho=float(result.x[2]),
        attack=dict(zip(d.teams, attack.tolist())),
        defence=dict(zip(d.teams, defence.tolist())),
        weighted_matches=dict(zip(d.teams, weighted.tolist())),
        data_through=max(m.day for m in matches),
        match_count=len(matches),
    )
