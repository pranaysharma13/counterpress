"""Helpers shared by more than one route: turning database rows into the core's plain types.

The core (`app.core`) never sees database rows, so every route that settles legs needs the
same conversion. Keeping it here means there's exactly one version of it.
"""

from __future__ import annotations

from app.core import settlement
from app.models import Leg


def leg_spec(leg: Leg) -> settlement.LegSpec:
    """The leg's bet: market, selection, odds, line, description."""
    return settlement.LegSpec(
        market=leg.market,  # type: ignore[arg-type]  (validated when saved)
        selection=leg.selection,
        odds=leg.odds_decimal,
        line=leg.line,
        description=leg.description,
    )


def leg_outcome(leg: Leg) -> settlement.MatchOutcome:
    """What we know so far: the match's final score (if entered) and this leg's custom result."""
    return settlement.MatchOutcome(
        home_goals=leg.match.home_goals,
        away_goals=leg.match.away_goals,
        custom_result=leg.custom_result,  # type: ignore[arg-type]
    )
