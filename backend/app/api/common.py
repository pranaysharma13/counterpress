"""Helpers shared by more than one route.

- Turning database rows into the core's plain types (the core never sees database rows).
- Validating a leg typed by the user (bet slip legs and hedge candidates use the same rules).
- The scenario response shapes that both /api/exposure and /api/hedge-optimizer return.

Keeping these here means there's exactly one version of each, and no route imports another.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.calculator import OddsInput
from app.core import odds as odds_math
from app.core import portfolio, settlement
from app.core.hedge import round_money
from app.models import Bet, Leg, Match


def get_now() -> datetime:
    """The current time in UTC, as a dependency so tests can set the clock."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Rows -> core types
# ---------------------------------------------------------------------------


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


def portfolio_bet(bet: Bet) -> portfolio.PortfolioBet:
    return portfolio.PortfolioBet(
        id=bet.id,
        stake_cents=bet.stake_cents,
        legs=tuple(
            portfolio.PortfolioLeg(
                id=leg.id,
                match_id=leg.match_id,
                match_label=leg.match.label,
                spec=leg_spec(leg),
                known=leg_outcome(leg),
            )
            for leg in bet.legs
        ),
    )


def load_all_bets(db: Session) -> list[Bet]:
    """Every bet with its legs and matches. Which ones are still open is decided by the core."""
    return list(
        db.scalars(
            select(Bet)
            .options(selectinload(Bet.legs).selectinload(Leg.match))
            .order_by(Bet.created_at, Bet.id)
        ).all()
    )


# ---------------------------------------------------------------------------
# A leg typed by the user
# ---------------------------------------------------------------------------


def clean_text(text: str | None) -> str | None:
    """Trim spaces; an empty string becomes None."""
    if text is None:
        return None
    text = text.strip()
    return text or None


class LegIn(BaseModel):
    match_id: int
    market: settlement.Market
    selection: str = Field(min_length=1, max_length=20)
    line: float | None = None
    description: str | None = Field(default=None, max_length=120)
    odds: OddsInput


def parse_leg(db: Session, leg_in: LegIn) -> settlement.LegSpec:
    """Check the match exists, parse the odds and validate the leg. Raises ValueError.

    The returned spec's `odds` is the decimal value.
    """
    if db.get(Match, leg_in.match_id) is None:
        raise ValueError(f"match {leg_in.match_id} doesn't exist.")
    decimal = odds_math.parse_odds(leg_in.odds.value, leg_in.odds.format)
    return settlement.validate_leg(
        settlement.LegSpec(
            market=leg_in.market,
            selection=leg_in.selection,
            odds=decimal,
            line=leg_in.line,
            description=clean_text(leg_in.description),
        )
    )


# ---------------------------------------------------------------------------
# Scenario response shapes (shared by exposure and the hedge optimizer)
# ---------------------------------------------------------------------------


class ExposureLegOut(BaseModel):
    id: int
    match_id: int
    match_label: str
    home_team: str
    away_team: str
    market: str
    selection: str
    line: float | None
    description: str | None


class ExposureBetOut(BaseModel):
    id: int
    stake: float
    legs: list[ExposureLegOut]


class MatchScenarioOut(BaseModel):
    leg_results: dict[int, settlement.LegResult]  # JSON keys are strings: {"12": "win"}
    score_count: int
    example_scores: list[tuple[int, int]]


class UncertainMatchOut(BaseModel):
    match_id: int
    label: str
    leg_ids: list[int]
    scenarios: list[MatchScenarioOut]


class CustomEventOut(BaseModel):
    key: str
    match_id: int
    match_label: str
    description: str
    leg_ids: list[int]


def dollars(cents: float) -> float:
    return round_money(cents / 100)


def leg_out(leg: Leg) -> ExposureLegOut:
    return ExposureLegOut(
        id=leg.id,
        match_id=leg.match_id,
        match_label=leg.match.label,
        home_team=leg.match.home_team,
        away_team=leg.match.away_team,
        market=leg.market,
        selection=leg.selection,
        line=leg.line,
        description=leg.description,
    )


def bets_out(result: portfolio.Exposure, rows: dict[int, Bet]) -> list[ExposureBetOut]:
    return [
        ExposureBetOut(id=b.id, stake=dollars(b.stake_cents), legs=[leg_out(leg) for leg in rows[b.id].legs])
        for b in result.bets
    ]


def matches_out(result: portfolio.Exposure) -> list[UncertainMatchOut]:
    return [
        UncertainMatchOut(
            match_id=m.match_id,
            label=m.match_label,
            leg_ids=list(m.leg_ids),
            scenarios=[
                MatchScenarioOut(
                    leg_results=s.leg_results,
                    score_count=s.score_count,
                    example_scores=list(s.example_scores),
                )
                for s in m.scenarios
            ],
        )
        for m in result.matches
    ]


def events_out(result: portfolio.Exposure) -> list[CustomEventOut]:
    return [
        CustomEventOut(
            key=f"{e.key[0]}:{e.key[1]}",
            match_id=e.match_id,
            match_label=e.match_label,
            description=e.description,
            leg_ids=list(e.leg_ids),
        )
        for e in result.events
    ]
