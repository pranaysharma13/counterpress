"""Hedging math for one open bet against one opposite bet.

Setup:
  - You already placed an ORIGINAL bet: `stake` at decimal odds `original_odds`.
    (For a parlay, use the combined parlay odds.)
  - You can now bet on the OPPOSITE outcome at decimal odds `hedge_odds`.
  - Exactly one of the two bets wins.

Profit is always measured on everything you've staked (original + hedge).

Money: calculations run in floats, and every amount we *return* is
rounded to whole cents. Profits are recomputed from the rounded hedge
stake, so the numbers you see are the numbers you'd actually get.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from app.core.odds import validate_decimal


class HedgeError(ValueError):
    """Raised for impossible inputs (negative stake, a floor that can't be reached...)."""


@dataclass(frozen=True)
class HedgeResult:
    hedge_stake: float
    profit_if_original_wins: float
    profit_if_hedge_wins: float
    total_staked: float

    @property
    def worst_case(self) -> float:
        return min(self.profit_if_original_wins, self.profit_if_hedge_wins)

    @property
    def best_case(self) -> float:
        return max(self.profit_if_original_wins, self.profit_if_hedge_wins)


def round_money(amount: float) -> float:
    """Round to cents the way people expect (0.005 -> 0.01), not banker's rounding."""
    return float(Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _validate(stake: float, original_odds: float, hedge_odds: float) -> None:
    if not stake > 0:
        raise HedgeError("Stake must be greater than 0.")
    validate_decimal(original_odds)
    validate_decimal(hedge_odds)


def outcomes(stake: float, original_odds: float, hedge_stake: float, hedge_odds: float) -> HedgeResult:
    """Profit in each outcome for a given hedge stake (rounded to cents)."""
    _validate(stake, original_odds, hedge_odds)
    if hedge_stake < 0:
        raise HedgeError("Hedge stake can't be negative.")

    hedge_stake = round_money(hedge_stake)
    total = stake + hedge_stake
    return HedgeResult(
        hedge_stake=hedge_stake,
        # Original wins: it returns stake * odds; the hedge stake is lost.
        profit_if_original_wins=round_money(stake * original_odds - total),
        # Hedge wins: it returns hedge_stake * odds; the original stake is lost.
        profit_if_hedge_wins=round_money(hedge_stake * hedge_odds - total),
        total_staked=round_money(total),
    )


def full_hedge_stake(stake: float, original_odds: float, hedge_odds: float) -> float:
    """Hedge stake that makes both outcomes pay the same amount.

    Both bets should return the same total:
        hedge_stake * hedge_odds = stake * original_odds
    so  hedge_stake = stake * original_odds / hedge_odds
    """
    _validate(stake, original_odds, hedge_odds)
    return stake * original_odds / hedge_odds


def full_hedge(stake: float, original_odds: float, hedge_odds: float) -> HedgeResult:
    """Lock in the same result whichever side wins.

    The locked result can be NEGATIVE if the odds moved against you.
    Then a full hedge locks in a loss rather than a profit.
    """
    return outcomes(stake, original_odds, full_hedge_stake(stake, original_odds, hedge_odds), hedge_odds)


def partial_hedge(stake: float, original_odds: float, hedge_odds: float, fraction: float) -> HedgeResult:
    """Hedge a fraction of the full hedge: 0 = no hedge, 1 = full hedge.

    Anything in between trades some upside for a better worst case.
    We don't allow > 1 (over-hedging), because that just flips which
    side you're exposed to.
    """
    if not 0 <= fraction <= 1:
        raise HedgeError("Fraction must be between 0 and 1.")
    return outcomes(stake, original_odds, fraction * full_hedge_stake(stake, original_odds, hedge_odds), hedge_odds)


def hedge_for_floor(stake: float, original_odds: float, hedge_odds: float, floor: float) -> HedgeResult:
    """Smallest hedge that guarantees a profit of at least `floor` (can be negative).

    For hedge stakes up to the full hedge, the worst case is "hedge wins":
        hedge_stake * (hedge_odds - 1) - stake = floor
    so  hedge_stake = (floor + stake) / (hedge_odds - 1)

    Examples:
      floor = -5  -> "never lose more than $5"
      floor = 20  -> "guarantee at least $20 profit"
    """
    _validate(stake, original_odds, hedge_odds)

    if floor <= -stake:
        # Without any hedge you can lose at most your stake, so this floor already holds.
        return outcomes(stake, original_odds, 0.0, hedge_odds)

    locked = full_hedge(stake, original_odds, hedge_odds).worst_case
    if floor > locked:
        raise HedgeError(
            f"Can't guarantee {floor:.2f}. The best possible guarantee is {locked:.2f} (a full hedge)."
        )

    needed = (floor + stake) / (hedge_odds - 1)
    # Never exceed the full hedge, even with rounding.
    needed = min(needed, full_hedge_stake(stake, original_odds, hedge_odds))
    result = outcomes(stake, original_odds, needed, hedge_odds)

    # Rounding the stake to cents can leave the floor 1 cent short. Nudge it up.
    if result.worst_case < round_money(floor):
        result = outcomes(stake, original_odds, result.hedge_stake + 0.01, hedge_odds)
    return result
