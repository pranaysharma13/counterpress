"""Route for the Exposure page: profit/loss of all open bets in every remaining scenario.

All the work happens in `app.core.portfolio`. This file loads the bets, converts them to the
core's plain dataclasses, and converts the answer back to JSON (cents -> rounded dollars).
The response is structured (leg ids and results); the frontend writes the sentences.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.betslip import leg_spec
from app.core import portfolio, settlement
from app.core.hedge import round_money
from app.db import get_db
from app.models import Bet, Leg

router = APIRouter(prefix="/api", tags=["exposure"])


# ---------------------------------------------------------------------------
# Response shapes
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


class ScenarioOut(BaseModel):
    match_scenarios: list[int]           # index into matches[i].scenarios
    events: list[portfolio.YesNo]        # one per event, same order as `events`
    bet_profits: list[float]             # one per bet, same order as `bets`
    total: float


class ExposureOut(BaseModel):
    open_bet_count: int
    open_stake: float
    worst_case: float | None             # null when there are no open bets
    best_case: float | None
    scenario_count: int
    max_goals_per_team: int
    bets: list[ExposureBetOut]
    matches: list[UncertainMatchOut]
    events: list[CustomEventOut]
    scenarios: list[ScenarioOut]


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def _dollars(cents: int) -> float:
    return round_money(cents / 100)


def _portfolio_bet(bet: Bet) -> portfolio.PortfolioBet:
    return portfolio.PortfolioBet(
        id=bet.id,
        stake_cents=bet.stake_cents,
        legs=tuple(
            portfolio.PortfolioLeg(
                id=leg.id,
                match_id=leg.match_id,
                match_label=leg.match.label,
                spec=leg_spec(leg),
                known=settlement.MatchOutcome(
                    home_goals=leg.match.home_goals,
                    away_goals=leg.match.away_goals,
                    custom_result=leg.custom_result,  # type: ignore[arg-type]
                ),
            )
            for leg in bet.legs
        ),
    )


def _leg_out(leg: Leg) -> ExposureLegOut:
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


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.get("/exposure", response_model=ExposureOut)
def get_exposure(db: Session = Depends(get_db)) -> ExposureOut:
    # Load every bet: which ones are still open is decided by settlement, in the core.
    bets = db.scalars(
        select(Bet)
        .options(selectinload(Bet.legs).selectinload(Leg.match))
        .order_by(Bet.created_at, Bet.id)
    ).all()
    rows = {bet.id: bet for bet in bets}

    try:
        result = portfolio.compute_exposure([_portfolio_bet(b) for b in bets])
    except portfolio.ExposureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ExposureOut(
        open_bet_count=len(result.bets),
        open_stake=_dollars(result.open_stake_cents),
        worst_case=None if result.worst_case_cents is None else _dollars(result.worst_case_cents),
        best_case=None if result.best_case_cents is None else _dollars(result.best_case_cents),
        scenario_count=result.scenario_count,
        max_goals_per_team=result.max_goals,
        bets=[
            ExposureBetOut(
                id=b.id,
                stake=_dollars(b.stake_cents),
                legs=[_leg_out(leg) for leg in rows[b.id].legs],
            )
            for b in result.bets
        ],
        matches=[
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
        ],
        events=[
            CustomEventOut(
                key=f"{e.key[0]}:{e.key[1]}",
                match_id=e.match_id,
                match_label=e.match_label,
                description=e.description,
                leg_ids=list(e.leg_ids),
            )
            for e in result.events
        ],
        scenarios=[
            ScenarioOut(
                match_scenarios=list(s.match_scenarios),
                events=list(s.events),
                bet_profits=[_dollars(c) for c in s.bet_profit_cents],
                total=_dollars(s.total_cents),
            )
            for s in result.scenarios
        ],
    )
