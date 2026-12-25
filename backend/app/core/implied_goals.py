"""Market-implied goals: which expected goals would produce the bookmaker's prices?

Pinnacle's prices with the margin removed are probabilities for home / draw / away and,
usually, for over / under some number of goals. We look for the expected goals (lam, mu)
whose score table (goals_model.score_matrix) gives the same probabilities, and then use that
whole table: it prices every score, not only the markets we started from.

Which total: over/under 2.5 if Pinnacle prices both sides of it, otherwise the complete
half-goal line (1.5, 3.5, ...) nearest to 2.5. Whole and quarter lines are skipped, because a
push or a half win means their prices aren't plain probabilities.

With 1X2 only there's always an exact answer, but the TOTAL number of goals is then only
guessed from how likely the draw is, which leans heavily on rho. A fit error of 0 doesn't
mean the total is right, so callers should say when no total was used.

rho can't be read from these prices, so it's an input: the league's fitted value if known.

Pure logic: no database, no web.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares

from app.core.goals_model import score_matrix
from app.core.markets import MarketView

PREFERRED_TOTAL = 2.5
# Used when the match isn't mapped to a fitted league: small and negative, as rho usually is.
DEFAULT_RHO = -0.05
# Expected goals per team we search between. Real matches are far inside these.
MIN_RATE, MAX_RATE = 0.05, 8.0


@dataclass(frozen=True)
class MarketInputs:
    """Fair probabilities from one snapshot."""

    home: float
    draw: float
    away: float
    total_line: float | None = None    # e.g. 2.5; None = no usable total
    over: float | None = None
    last_moved: datetime | None = None  # the most recent move of any price used


@dataclass(frozen=True)
class ImpliedGoals:
    lam: float
    mu: float
    rho: float
    total_line: float | None
    fit_error: float   # biggest gap between a market probability and ours (0.01 = 1 point)


def _is_half_line(line: float | None) -> bool:
    return line is not None and line % 1 == 0.5


def market_inputs(markets: Iterable[MarketView]) -> MarketInputs | None:
    """Pinnacle's fair 1X2 and best total, or None without a complete Pinnacle 1X2.

    `fair_prob` is only set when Pinnacle has a usable price for every outcome of a market,
    so "complete" is simply "has fair probabilities".
    """
    views = list(markets)
    result = next((v for v in views if v.kind == "match_result" and _complete(v)), None)
    if result is None:
        return None
    totals = [v for v in views if v.kind == "over_under" and _is_half_line(v.line) and _complete(v)]

    def preference(v: MarketView) -> tuple[float, float, float]:
        assert v.line is not None
        # Nearest to 2.5. For a tie (1.5 and 3.5), the one closest to 50/50 says the most
        # about the total; then the lower line, so the choice never flips by chance.
        return (abs(v.line - PREFERRED_TOTAL), abs(_fair(v, "over") - 0.5), v.line)

    total = min(totals, key=preference, default=None)
    used = [result] + ([total] if total else [])
    moved = [o.pinnacle.changed_at for v in used for o in v.outcomes if o.pinnacle and o.pinnacle.changed_at]
    return MarketInputs(
        home=_fair(result, "home"), draw=_fair(result, "draw"), away=_fair(result, "away"),
        total_line=total.line if total else None,
        over=_fair(total, "over") if total else None,
        last_moved=max(moved, default=None),
    )


def _complete(view: MarketView) -> bool:
    return all(o.fair_prob is not None for o in view.outcomes)


def _fair(view: MarketView, selection: str) -> float:
    prob = next(o.fair_prob for o in view.outcomes if o.selection == selection)
    assert prob is not None
    return prob


def table_probabilities(probs: np.ndarray, total_line: float | None) -> np.ndarray:
    """[home win, draw, away win] from a score table, plus P(over) if there's a line."""
    home, away = np.indices(probs.shape)
    values = [probs[home > away].sum(), probs[home == away].sum(), probs[home < away].sum()]
    if total_line is not None:
        values.append(probs[home + away > total_line].sum())
    return np.array(values)


def solve_implied_goals(inputs: MarketInputs, rho: float = DEFAULT_RHO) -> ImpliedGoals:
    """Least squares on the probabilities. We search over log(goals), so rates stay positive."""
    line = inputs.total_line if inputs.over is not None else None
    target = [inputs.home, inputs.draw, inputs.away] + ([inputs.over] if line is not None else [])
    target_array = np.array(target, dtype=float)

    def gaps(log_rates: np.ndarray) -> np.ndarray:
        lam, mu = np.exp(log_rates)
        return table_probabilities(score_matrix(lam, mu, rho).probs, line) - target_array

    # Start from an ordinary match leaning towards the favourite.
    lean = 0.5 * np.log(max(inputs.home, 0.01) / max(inputs.away, 0.01))
    start = np.clip(np.log(1.35) + np.array([lean, -lean]) / 1.5, np.log(0.1), np.log(6.0))
    solution = least_squares(
        gaps, start, bounds=(np.log(MIN_RATE), np.log(MAX_RATE)), xtol=1e-12, ftol=1e-12, gtol=1e-12
    )
    lam, mu = np.exp(solution.x)
    return ImpliedGoals(float(lam), float(mu), rho, line, float(np.max(np.abs(solution.fun))))
