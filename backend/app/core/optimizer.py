"""Hedge optimizer: how much to put on each hedge candidate.

You list CANDIDATES: single bets you could place now, at the odds on offer. For each
scenario k (from portfolio.py, with the candidates included in the grouping) we know:

    base_k  = total profit of your open bets in scenario k
    r_jk    = profit per $1 staked on candidate j in scenario k
            = (settlement multiplier of the candidate's leg in scenario k) - 1
              e.g. a win at odds 3.0 -> +2, a loss -> -1, a push -> 0

Staking s_j on each candidate gives   after_k = base_k + sum_j s_j * r_jk.

Two modes, each a linear program (solved with scipy's HiGHS solver):

  "protect"  maximize the worst case t, with at most `budget` in hedges:
                 max t   s.t.  base_k + sum_j s_j r_jk >= t   for every k
                               sum_j s_j <= budget,   s_j >= 0
             Then a second pass finds the CHEAPEST stakes that still reach that worst case
             (otherwise a stake that doesn't help could get any value, and "not needed"
             wouldn't mean 0).

  "floor"    the cheapest hedge that guarantees at least F in every scenario:
                 min sum_j s_j   s.t.  base_k + sum_j s_j r_jk >= F   for every k,   s_j >= 0

Hedging at bookmaker odds costs money on average (the bookmaker's margin). The optimizer buys
certainty, not profit.

Stakes are rounded to cents, then every scenario is recomputed from the rounded stakes with
the same rules as portfolio.py (each bet rounded to cents, then summed), so the numbers we
report are exactly what those stakes would pay.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from app.core.portfolio import (
    MAX_GOALS,
    MAX_SCENARIOS,
    Exposure,
    ExposureError,
    PortfolioBet,
    PortfolioLeg,
    Scenario,
    compute_exposure,
    to_cents,
)
from app.core.settlement import bet_payout, multiplier

Mode = Literal["protect", "floor"]

# Stage 2 may give up this much (in dollars) of the best worst case. HiGHS solves to about
# 1e-7, so asking for an exact match could make stage 2 "infeasible" by rounding noise.
# Stakes are rounded to cents afterwards, so a millionth of a dollar changes nothing.
STAGE2_TOLERANCE = 1e-6

# In "floor" mode, rounding stakes to cents can leave the worst case a cent or two short.
# We re-solve with the floor raised by 1 cent at a time, up to this many times.
FLOOR_NUDGES = 5


class OptimizerError(ExposureError):
    """The hedge can't be optimized (no candidates, no open bets, floor out of reach, ...)."""


@dataclass(frozen=True)
class HedgeScenario:
    scenario: Scenario                    # from the exposure (bet profits, candidate results)
    before_cents: int                     # open bets only
    hedge_profit_cents: tuple[int, ...]   # one per candidate, with the recommended stakes
    hedge_total_cents: int
    after_cents: int                      # before + hedges
    binding: bool                         # at (within 1 cent of) the new worst case


@dataclass(frozen=True)
class HedgePlan:
    mode: Mode
    exposure: Exposure                    # includes the candidates (exposure.candidates)
    stakes_cents: tuple[int, ...]         # one per candidate; 0 = not needed
    total_stake_cents: int
    worst_before_cents: int
    best_before_cents: int
    worst_after_cents: int
    best_after_cents: int
    floor_met: bool                       # floor mode: did the rounded stakes reach F? (protect: True)
    scenarios: tuple[HedgeScenario, ...]  # worst "after" first


# ---------------------------------------------------------------------------
# The linear programs (in dollars, as floats)
# ---------------------------------------------------------------------------

def scenario_matrix(exposure: Exposure) -> tuple[np.ndarray, np.ndarray]:
    """base[k] = open bets' total in scenario k;  returns[k, j] = profit per $1 on candidate j."""
    base = np.array([s.total_cents / 100 for s in exposure.scenarios])
    returns = np.array([
        [multiplier(result, c.spec.odds) - 1 for result, c in zip(s.candidate_results, exposure.candidates)]
        for s in exposure.scenarios
    ])
    return base, returns


def solve_protect(base: np.ndarray, returns: np.ndarray, budget: float | None) -> np.ndarray:
    """Stakes that maximize the worst case (then, among those, the cheapest)."""
    k, j = returns.shape
    budget_row = (np.ones((1, j)), np.array([budget])) if budget is not None else None

    # Stage 1. Variables [s_1 .. s_j, t]; linprog minimizes, so minimize -t.
    #   base_k + R_k . s >= t   <=>   -R_k . s + t <= base_k
    a_ub = np.hstack([-returns, np.ones((k, 1))])
    b_ub = base.copy()
    if budget_row is not None:
        a_ub = np.vstack([a_ub, np.hstack([budget_row[0], [[0.0]]])])
        b_ub = np.concatenate([b_ub, budget_row[1]])
    stage1 = linprog(
        c=np.concatenate([np.zeros(j), [-1.0]]),
        A_ub=a_ub, b_ub=b_ub,
        bounds=[(0, None)] * j + [(None, None)],
        method="highs",
    )
    if stage1.status == 3:
        raise OptimizerError(
            "These candidates can make the worst case grow without limit (their odds form an "
            "arbitrage), so there's no single best hedge. Set a budget."
        )
    if stage1.status != 0:
        raise OptimizerError(f"The optimizer couldn't solve this hedge ({stage1.message}).")
    best_worst = -stage1.fun

    # Stage 2: the cheapest stakes that still reach (almost) that worst case.
    #   base_k + R_k . s >= best_worst - tol   <=>   -R_k . s <= base_k - best_worst + tol
    a_ub2 = -returns
    b_ub2 = base - best_worst + STAGE2_TOLERANCE
    if budget_row is not None:
        a_ub2 = np.vstack([a_ub2, budget_row[0]])
        b_ub2 = np.concatenate([b_ub2, budget_row[1]])
    stage2 = linprog(c=np.ones(j), A_ub=a_ub2, b_ub=b_ub2, bounds=[(0, None)] * j, method="highs")
    if stage2.status != 0:
        # Shouldn't happen (stage 1's answer satisfies stage 2), but if the solver stumbles,
        # stage 1's stakes are still a correct answer, just maybe not the cheapest.
        return np.asarray(stage1.x[:j])
    return np.asarray(stage2.x)


def solve_floor(base: np.ndarray, returns: np.ndarray, floor: float) -> np.ndarray | None:
    """Cheapest stakes with every scenario >= floor, or None if no stakes can do it."""
    k, j = returns.shape
    #   base_k + R_k . s >= F   <=>   -R_k . s <= base_k - F
    result = linprog(c=np.ones(j), A_ub=-returns, b_ub=base - floor, bounds=[(0, None)] * j, method="highs")
    if result.status == 2:
        return None
    if result.status != 0:
        raise OptimizerError(f"The optimizer couldn't solve this hedge ({result.message}).")
    return np.asarray(result.x)


# ---------------------------------------------------------------------------
# Rounding and the real numbers
# ---------------------------------------------------------------------------

def _round_stakes(stakes: np.ndarray) -> list[int]:
    """Dollars -> cents. The solver can return tiny negatives like -1e-12; those are 0."""
    return [to_cents(max(0.0, float(s))) for s in stakes]


def _fit_budget(stakes_cents: list[int], budget_cents: int) -> list[int]:
    """Rounding each stake up by half a cent can go a cent or two over the budget.
    Take the extra cents off the largest stakes."""
    stakes_cents = list(stakes_cents)
    excess = sum(stakes_cents) - budget_cents
    while excess > 0:
        i = max(range(len(stakes_cents)), key=lambda n: stakes_cents[n])
        cut = min(excess, stakes_cents[i])
        stakes_cents[i] -= cut
        excess -= cut
    return stakes_cents


def _plan(exposure: Exposure, mode: Mode, stakes_cents: list[int], floor_met: bool = True) -> HedgePlan:
    """Recompute every scenario from the rounded stakes, the same way portfolio.py does."""
    rows: list[tuple[Scenario, tuple[int, ...]]] = []
    for s in exposure.scenarios:
        hedge_profits = []
        for stake_cents, result, c in zip(stakes_cents, s.candidate_results, exposure.candidates):
            stake = stake_cents / 100
            payout = bet_payout(stake, [(c.spec.odds, result)]) if stake_cents else 0.0
            assert payout is not None
            hedge_profits.append(to_cents(payout - stake))
        rows.append((s, tuple(hedge_profits)))

    worst_after = min(s.total_cents + sum(h) for s, h in rows)
    scenarios = sorted(
        (
            HedgeScenario(
                scenario=s,
                before_cents=s.total_cents,
                hedge_profit_cents=h,
                hedge_total_cents=sum(h),
                after_cents=s.total_cents + sum(h),
                # Within a cent: rounding can split scenarios the optimizer had made equal.
                binding=s.total_cents + sum(h) <= worst_after + 1,
            )
            for s, h in rows
        ),
        key=lambda r: (r.after_cents, r.scenario.match_scenarios, r.scenario.events),
    )
    assert exposure.worst_case_cents is not None and exposure.best_case_cents is not None
    return HedgePlan(
        mode=mode,
        exposure=exposure,
        stakes_cents=tuple(stakes_cents),
        total_stake_cents=sum(stakes_cents),
        worst_before_cents=exposure.worst_case_cents,
        best_before_cents=exposure.best_case_cents,
        worst_after_cents=scenarios[0].after_cents,
        best_after_cents=max(r.after_cents for r in scenarios),
        floor_met=floor_met,
        scenarios=tuple(scenarios),
    )


def _money(cents: int) -> str:
    return f"{'-' if cents < 0 else ''}${abs(cents) / 100:,.2f}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def optimize_hedge(
    bets: Sequence[PortfolioBet],
    candidates: Sequence[PortfolioLeg],
    mode: Mode,
    budget: float | None = None,
    floor: float | None = None,
    max_goals: int = MAX_GOALS,
    max_scenarios: int = MAX_SCENARIOS,
    current_scores: Mapping[int, tuple[int, int]] | None = None,
) -> HedgePlan:
    """Recommended stake for each candidate. Raises OptimizerError / ExposureError.

    `current_scores`: goals so far in matches under way (see portfolio.compute_exposure).
    """
    if not candidates:
        raise OptimizerError("Add at least one hedge candidate.")
    if mode == "protect" and (budget is None or not budget > 0):
        raise OptimizerError('"Protect me" needs a budget above $0: the most you\'re willing to put into hedges.')
    if mode == "floor" and floor is None:
        raise OptimizerError('"Guarantee at least" needs an amount.')

    exposure = compute_exposure(bets, max_goals, max_scenarios, candidates, current_scores)
    if not exposure.bets:
        raise OptimizerError("There are no open bets to hedge.")
    base, returns = scenario_matrix(exposure)

    if mode == "protect":
        assert budget is not None
        stakes = _fit_budget(_round_stakes(solve_protect(base, returns, budget)), to_cents(budget))
        return _plan(exposure, mode, stakes)

    assert floor is not None
    floor_cents = to_cents(floor)
    plan: HedgePlan | None = None
    for nudge in range(FLOOR_NUDGES + 1):
        exact = solve_floor(base, returns, floor_cents / 100 + nudge / 100)
        if exact is None:
            if nudge == 0:
                return _best_possible_or_raise(exposure, base, returns, floor_cents)
            break  # F is reachable but F + a few cents isn't: keep the last plan
        plan = _plan(exposure, mode, _round_stakes(exact))
        if plan.worst_after_cents >= floor_cents:
            return plan
    assert plan is not None
    # Rounding to cents kept the worst case just under F. Report the real numbers honestly.
    return _plan(exposure, mode, list(plan.stakes_cents), floor_met=False)


def _best_possible_or_raise(exposure: Exposure, base: np.ndarray, returns: np.ndarray, floor_cents: int) -> HedgePlan:
    """The floor LP is infeasible. Find the best worst case that IS reachable and explain.

    That's "protect" with no budget limit. It's bounded here: if the candidates formed an
    arbitrage, every floor would be reachable and we wouldn't be in this function.

    One edge case: a floor equal to the best worst case rounded to cents (e.g. $37.62 when the
    exact best is $37.619) is "infeasible" for the exact LP but met once stakes are rounded.
    Then the best plan IS the answer, so we return it instead of a confusing error.
    """
    try:
        best = _plan(exposure, "floor", _round_stakes(solve_protect(base, returns, budget=None)))
    except OptimizerError as exc:
        raise OptimizerError(f"Can't guarantee {_money(floor_cents)} with these candidates. {exc}") from exc
    if best.worst_after_cents >= floor_cents:
        return best
    raise OptimizerError(
        f"Can't guarantee {_money(floor_cents)} with these candidates. The best worst case you can reach is "
        f"{_money(best.worst_after_cents)}, with {_money(best.total_stake_cents)} in hedges."
    )
