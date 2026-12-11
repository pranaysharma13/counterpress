"""How bets settle: one rule for singles, parlays, pushes and Asian lines.

A bet is made of one or more LEGS (a single bet has 1 leg, a parlay has several).
Each leg settles to one of five results, and each result has a RETURN MULTIPLIER:

    win        -> odds
    lose       -> 0
    push       -> 1                  (stake back: e.g. over 2.0 and exactly 2 goals)
    half_win   -> (odds + 1) / 2     (Asian quarter lines like -0.25)
    half_lose  -> 0.5

    bet payout = stake x (product of every leg's multiplier)

This module is pure logic: no database, no web. Milestone 4's exposure table
reuses `settle_leg` with *hypothetical* scores to build every scenario.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

Market = Literal["match_result", "over_under", "btts", "correct_score", "handicap", "custom"]
LegResult = Literal["win", "lose", "push", "half_win", "half_lose"]

MARKETS: tuple[Market, ...] = ("match_result", "over_under", "btts", "correct_score", "handicap", "custom")

# Which selections each market accepts. Correct score is checked separately ("2-1").
SELECTIONS: dict[str, tuple[str, ...]] = {
    "match_result": ("home", "draw", "away"),
    "over_under": ("over", "under"),
    "btts": ("yes", "no"),
    "handicap": ("home", "away"),
    "custom": ("yes", "no"),
}

_SCORE = re.compile(r"^\s*(\d{1,2})\s*-\s*(\d{1,2})\s*$")


class LegError(ValueError):
    """Raised when a leg's market, selection or line don't make sense together."""


@dataclass(frozen=True)
class LegSpec:
    market: Market
    selection: str
    odds: float                     # decimal odds of this leg
    line: float | None = None       # over/under goals line, or handicap for the selected team
    description: str | None = None  # custom yes/no legs only, e.g. "Next corner: Arsenal"


@dataclass(frozen=True)
class MatchOutcome:
    """What we know about how a match went. None means "not known yet"."""

    home_goals: int | None = None
    away_goals: int | None = None
    custom_result: Literal["yes", "no"] | None = None  # for the custom leg being settled

    @property
    def has_score(self) -> bool:
        return self.home_goals is not None and self.away_goals is not None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def parse_score(text: str) -> tuple[int, int]:
    match = _SCORE.match(text)
    if not match:
        raise LegError('Correct score looks like "2-1".')
    return int(match.group(1)), int(match.group(2))


def _is_quarter_step(line: float) -> bool:
    return math.isclose(line * 4, round(line * 4), abs_tol=1e-9)


def validate_leg(leg: LegSpec) -> LegSpec:
    """Raise LegError if the leg is impossible. Returns the leg, normalized."""
    if leg.market not in MARKETS:
        raise LegError(f"Unknown market: {leg.market!r}")
    if not leg.odds > 1:
        raise LegError("Leg odds must be greater than 1.0 (decimal).")

    if leg.market == "correct_score":
        home, away = parse_score(leg.selection)
        selection = f"{home}-{away}"
    else:
        selection = leg.selection.strip().lower()
        if selection not in SELECTIONS[leg.market]:
            allowed = ", ".join(SELECTIONS[leg.market])
            raise LegError(f"Selection for {leg.market} must be one of: {allowed}.")

    needs_line = leg.market in ("over_under", "handicap")
    if needs_line:
        if leg.line is None:
            raise LegError(f"{leg.market} needs a line (e.g. 2.5).")
        if not _is_quarter_step(leg.line):
            raise LegError("Lines must be in steps of 0.25 (e.g. 2.5, 2.25, -0.75).")
        if leg.market == "over_under" and not 0 < leg.line <= 20:
            raise LegError("Over/under line must be between 0.25 and 20.")
        if leg.market == "handicap" and not -10 <= leg.line <= 10:
            raise LegError("Handicap must be between -10 and +10.")
    elif leg.line is not None:
        raise LegError(f"{leg.market} doesn't use a line.")

    description = (leg.description or "").strip() or None
    if leg.market == "custom" and description is None:
        raise LegError("Custom legs need a description (e.g. 'Next corner: Arsenal').")
    if leg.market != "custom" and description is not None:
        raise LegError("Only custom legs have a description.")

    return LegSpec(leg.market, selection, leg.odds, leg.line, description)


# ---------------------------------------------------------------------------
# Settling a leg
# ---------------------------------------------------------------------------

def _line_result(margin: float) -> LegResult:
    """margin > 0 wins, == 0 pushes, < 0 loses. Used for one half/whole line."""
    if math.isclose(margin, 0, abs_tol=1e-9):
        return "push"
    return "win" if margin > 0 else "lose"


def _combine_halves(a: LegResult, b: LegResult) -> LegResult:
    """A quarter line is two half-stakes on the neighbouring lines. Combine their results."""
    if a == b:
        return a
    pair = {a, b}
    if pair == {"win", "push"}:
        return "half_win"
    if pair == {"lose", "push"}:
        return "half_lose"
    # win + lose can't happen: the two lines are only 0.5 apart.
    raise AssertionError(f"Impossible quarter-line combination: {a}, {b}")


def _asian(margin_at_zero: float, line: float) -> LegResult:
    """Settle a line bet. `margin_at_zero` is how far ahead the bet is before the line is applied.

    over/under: margin_at_zero = total goals (over) or -total goals (under), line folded in by caller
    handicap:   margin_at_zero = selected team's goals - other team's goals
    """
    is_half_or_whole = math.isclose(line * 2, round(line * 2), abs_tol=1e-9)
    if not is_half_or_whole:
        # Quarter line, e.g. -0.25 = half on 0 and half on -0.5.
        return _combine_halves(
            _line_result(margin_at_zero + line - 0.25),
            _line_result(margin_at_zero + line + 0.25),
        )
    return _line_result(margin_at_zero + line)


def settle_leg(leg: LegSpec, outcome: MatchOutcome) -> LegResult | None:
    """The leg's result, or None if we don't know enough yet."""
    if leg.market == "custom":
        if outcome.custom_result is None:
            return None
        return "win" if outcome.custom_result == leg.selection else "lose"

    if not outcome.has_score:
        return None
    home, away = outcome.home_goals, outcome.away_goals
    assert home is not None and away is not None  # for the type checker

    if leg.market == "match_result":
        actual = "home" if home > away else "away" if away > home else "draw"
        return "win" if actual == leg.selection else "lose"

    if leg.market == "btts":
        both = home > 0 and away > 0
        return "win" if both == (leg.selection == "yes") else "lose"

    if leg.market == "correct_score":
        return "win" if parse_score(leg.selection) == (home, away) else "lose"

    assert leg.line is not None
    if leg.market == "over_under":
        total = home + away
        # over L  wins when total - L > 0;  under L  wins when L - total > 0
        if leg.selection == "over":
            return _asian(total, -leg.line)
        return _asian(-total, leg.line)

    if leg.market == "handicap":
        diff = home - away if leg.selection == "home" else away - home
        return _asian(diff, leg.line)

    raise LegError(f"Unknown market: {leg.market!r}")


# ---------------------------------------------------------------------------
# Multipliers and bet payout
# ---------------------------------------------------------------------------

def multiplier(result: LegResult, odds: float) -> float:
    return {
        "win": odds,
        "lose": 0.0,
        "push": 1.0,
        "half_win": (odds + 1) / 2,
        "half_lose": 0.5,
    }[result]


def bet_payout(stake: float, legs: list[tuple[float, LegResult | None]]) -> float | None:
    """Total returned for a bet, given each leg's (odds, result).

    - Any leg lost -> the whole bet is lost (0), even if other legs are still open.
    - Otherwise, any leg still open -> None (not settled yet).
    - Otherwise stake x product of multipliers.
    """
    if not legs:
        raise LegError("A bet needs at least one leg.")
    if any(result == "lose" for _, result in legs):
        return 0.0
    if any(result is None for _, result in legs):
        return None
    product = 1.0
    for odds, result in legs:
        assert result is not None
        product *= multiplier(result, odds)
    return stake * product


def combined_odds(leg_odds: list[float]) -> float:
    """Parlay odds = product of leg odds (no bookmaker boosts or reductions)."""
    return math.prod(leg_odds)
