"""Choosing between the machine-learning models, and judging the chosen one.

`choose` works on seasons that were used before (the BUILDING seasons). Its numbers are flattering:
the same matches pick the winner and score it. The honest score comes from `test`, once, on seasons
no machine-learning model has been scored on.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from scipy.stats import norm

from app.core.backtest import BacktestMatch, Market, Source
from app.core.backtest_report import decide, usable, verdict
from app.core.ml_model import ALPHAS, HALF_LIVES, TREES_AND_LEAVES, Candidate, Kind
from app.core.scoring import Z95, Interval, WeekBootstrap, log_losses

GOALS_MODEL = "goals_model"
MARKETS: tuple[Market, ...] = ("result", "over_under")

# WHEN TO SWITCH FROM THE GOALS MODEL, decided before the models were built and locked with the
# test. Match results have to be clearly better: the whole 95% interval of the difference in log
# loss is below 0. Over/under 2.5 is a safety check: its whole interval may not be above 0.
TEST_RULE: dict[str, Any] = {
    "score": "log_loss",
    "must_be_better": ["result"],
    "must_not_be_worse": ["over_under"],
}

# How many matches the test could have: now, or once more of 2026/27 has been played.
TEST_SIZES = (2_500, 3_500)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def happened(matches: Sequence[BacktestMatch], market: Market) -> np.ndarray:
    """The column of what happened: home/draw/away, or over/under."""
    if market == "result":
        return np.array([m.outcome for m in matches], dtype=int)
    return np.array([0 if m.is_over else 1 for m in matches], dtype=int)


def market_losses(table: np.ndarray, matches: Sequence[BacktestMatch], market: Market) -> np.ndarray:
    """One log loss per match, from [home, draw, away, over 2.5]."""
    probs = table[:, :3] if market == "result" else np.column_stack([table[:, 3], 1 - table[:, 3]])
    return log_losses(probs, happened(matches, market))


def compare(
    matches: Sequence[BacktestMatch], tables: Mapping[str, np.ndarray],
    pairs: Sequence[tuple[str, str]], source: Source | None = None,
) -> dict[str, Any]:
    """Every forecast on the same matches, per market, and the differences of `pairs` (first minus
    second, so below 0 favours the first). With a `source` of closing odds, only matches with
    complete odds count; without one, every match does."""
    found: dict[str, Any] = {}
    for market in MARKETS:
        keep, dropped = usable(matches, (source,) if source else (), market)
        kept = [m for m, k in zip(matches, keep) if k]
        if not kept:
            found[market] = {"count": 0, "dropped": dropped, "log_loss": {}, "differences": []}
            continue
        losses = {name: market_losses(table[keep], kept, market) for name, table in tables.items()}
        if source:
            fair = np.array([m.price(source, market).fair for m in kept], dtype=float)
            losses[source] = log_losses(fair, happened(kept, market))
        bootstrap = WeekBootstrap([m.result.day for m in kept])
        differences = []
        for name, versus in pairs:
            difference = bootstrap.mean(losses[name] - losses[versus])
            differences.append({"forecast": name, "versus": versus, "log_loss": asdict(difference),
                                "verdict": verdict(difference)})
        found[market] = {"count": len(kept), "dropped": dropped, "differences": differences,
                         "log_loss": {name: float(loss.mean()) for name, loss in losses.items()}}
    return found


def difference(comparison: Mapping[str, Any], market: Market, name: str, versus: str) -> Interval:
    return next(Interval(**d["log_loss"]) for d in comparison[market]["differences"]
                if (d["forecast"], d["versus"]) == (name, versus))


def conclusion(comparison: Mapping[str, Any], name: str, rule: Mapping[str, Any] = TEST_RULE) -> str:
    """"switch" or "keep". `comparison` has to be the one on every match."""
    return decide({market: {"log_loss": asdict(difference(comparison, market, name, GOALS_MODEL))} for market in MARKETS}, rule)


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------

def edges(candidate: Candidate) -> list[str]:
    """Settings at the end of the range that was tried, where a better value may lie outside it.

    The lowest alpha isn't one: it is practically no pull at all, so there's nothing beyond it.
    Leaves were tried at only two values, so they have no middle."""
    trees = [t for t, _ in TREES_AND_LEAVES]
    found = {
        "half_life": candidate.half_life in (HALF_LIVES[0], HALF_LIVES[-1]),
        "alpha": candidate.alpha == ALPHAS[-1],
        "trees": candidate.trees in (min(trees), max(trees)),
    }
    return [name for name, on_edge in found.items() if on_edge]


def pick(matches: Sequence[BacktestMatch], tables: Mapping[Candidate, np.ndarray]) -> tuple[dict[Kind, Candidate], Candidate, dict[str, Any]]:
    """(the best of each kind, the chosen one, the numbers behind it), on every match.

    The score is match-result log loss plus over/under 2.5 log loss. Boosting needs more than the
    lowest score: it is chosen only if it is clearly better than the best regression, because it is
    harder to understand and had more settings to get lucky with. `no_shots` can't be chosen: it is
    there to be compared with."""
    losses = {c: {market: market_losses(table, matches, market) for market in MARKETS} for c, table in tables.items()}
    totals = {c: by_market["result"] + by_market["over_under"] for c, by_market in losses.items()}
    best: dict[Kind, Candidate] = {}
    for candidate, total in totals.items():
        if candidate.kind not in best or total.mean() < totals[best[candidate.kind]].mean():
            best[candidate.kind] = candidate

    against = WeekBootstrap([m.result.day for m in matches]).mean(totals[best["boosting"]] - totals[best["regression"]])
    chosen = best["boosting" if verdict(against) == "better" else "regression"]
    return best, chosen, {
        "count": len(matches),
        "candidates": [
            {**c.to_json(), "result": float(losses[c]["result"].mean()), "over_under": float(losses[c]["over_under"].mean()),
             "total": float(total.mean()), "best_of_kind": c == best[c.kind]}
            for c, total in totals.items()
        ],
        "boosting_versus_regression": asdict(against),
        "on_edge": {kind: edges(c) for kind, c in best.items()},
    }


def precision(gain: Interval, count: int, sizes: Sequence[int] = TEST_SIZES) -> list[dict[str, Any]]:
    """What a test on so many matches could show. `gain` = the difference from the goals model in
    match-result log loss on `count` matches (below 0 = better).

    Luck shrinks with the square root of the number of matches. "Clearly better" needs the measured
    difference to be more than one margin (1.96 standard errors) below 0. If the true difference
    were the `gain`, the measured one would land around it, so the chance is that of a normal
    distribution. Empty if there is no interval to start from."""
    if gain.value is None or gain.low is None or gain.high is None or gain.high <= gain.low:
        return []
    error = (gain.high - gain.low) / (2 * Z95)
    found = []
    for size in sizes:
        scaled = error * math.sqrt(count / size)
        found.append({"matches": size, "margin": Z95 * scaled,
                      "chance": float(norm.cdf(-gain.value / scaled - Z95))})
    return found
