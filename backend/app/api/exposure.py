"""Route for the Exposure page: profit/loss of all open bets in every remaining scenario.

All the work happens in `app.core.portfolio`. This file loads the bets, converts them to the
core's plain dataclasses, and converts the answer back to JSON (cents -> rounded dollars).
The response is structured (leg ids and results); the frontend writes the sentences.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.common import (
    CustomEventOut,
    ExposureBetOut,
    UncertainMatchOut,
    bets_out,
    dollars,
    events_out,
    load_all_bets,
    matches_out,
    portfolio_bet,
)
from app.core import portfolio
from app.db import get_db

router = APIRouter(prefix="/api", tags=["exposure"])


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


@router.get("/exposure", response_model=ExposureOut)
def get_exposure(db: Session = Depends(get_db)) -> ExposureOut:
    bets = load_all_bets(db)
    try:
        result = portfolio.compute_exposure([portfolio_bet(b) for b in bets])
    except portfolio.ExposureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ExposureOut(
        open_bet_count=len(result.bets),
        open_stake=dollars(result.open_stake_cents),
        worst_case=None if result.worst_case_cents is None else dollars(result.worst_case_cents),
        best_case=None if result.best_case_cents is None else dollars(result.best_case_cents),
        scenario_count=result.scenario_count,
        max_goals_per_team=result.max_goals,
        bets=bets_out(result, {b.id: b for b in bets}),
        matches=matches_out(result),
        events=events_out(result),
        scenarios=[
            ScenarioOut(
                match_scenarios=list(s.match_scenarios),
                events=list(s.events),
                bet_profits=[dollars(c) for c in s.bet_profit_cents],
                total=dollars(s.total_cents),
            )
            for s in result.scenarios
        ],
    )
