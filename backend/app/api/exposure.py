"""Route for the Exposure page: profit/loss of all open bets in every remaining scenario.

All the work happens in `app.core.portfolio`. This file loads the bets, converts them to the
core's plain dataclasses, and converts the answer back to JSON (cents -> rounded dollars).
The response is structured (leg ids and results); the frontend writes the sentences.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.common import (
    CustomEventOut,
    ExposureBetOut,
    UncertainMatchOut,
    bets_out,
    dollars,
    events_out,
    get_now,
    load_all_bets,
    matches_out,
    portfolio_bet,
)
from app.api.probability_block import ProbabilityOut, probability_block
from app.core import portfolio, probabilities
from app.data.live_scores import current_scores
from app.db import get_db

router = APIRouter(prefix="/api", tags=["exposure"])


class ScenarioOut(BaseModel):
    match_scenarios: list[int]           # index into matches[i].scenarios
    events: list[portfolio.YesNo]        # one per event, same order as `events`
    bet_profits: list[float]             # one per bet, same order as `bets`
    total: float


class BarOut(BaseModel):
    low: float                           # the slice of the profit axis it covers, in dollars
    high: float
    probability: float
    min_total: float | None              # the actual totals inside it; null = an empty bar
    max_total: float | None


class ExposureProbabilityOut(ProbabilityOut):
    """The numbers are null unless every match has a probability source."""

    expected: float | None               # average total P/L
    chance_up: float | None              # P(total > 0)
    loss_threshold: float                # X in "chance of losing more than $X"
    chance_lose_more: float | None       # P(total < -X)
    distribution: list[BarOut]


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
    probability: ExposureProbabilityOut | None   # null when there are no open bets


@router.get("/exposure", response_model=ExposureOut)
def get_exposure(
    loss_over: float | None = Query(default=None, ge=0, le=100_000_000),
    db: Session = Depends(get_db),
    now: datetime = Depends(get_now),
) -> ExposureOut:
    """`loss_over` is X in "chance of losing more than $X" (default: half the open stake)."""
    bets = load_all_bets(db)
    try:
        result = portfolio.compute_exposure([portfolio_bet(b) for b in bets], current_scores=current_scores(db, now))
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
        probability=_probability_out(db, result, loss_over, now) if result.bets else None,
    )


def _probability_out(
    db: Session, result: portfolio.Exposure, loss_over: float | None, now: datetime
) -> ExposureProbabilityOut:
    block, probs = probability_block(db, result, now)
    loss_cents = result.open_stake_cents // 2 if loss_over is None else portfolio.to_cents(loss_over)
    totals = [s.total_cents for s in result.scenarios]
    known = probs is not None
    return ExposureProbabilityOut(
        **block.model_dump(),
        expected=dollars(probabilities.expected_cents(totals, probs)) if known else None,
        chance_up=probabilities.chance_above(totals, probs, 0) if known else None,
        loss_threshold=dollars(loss_cents),
        chance_lose_more=probabilities.chance_below(totals, probs, -loss_cents) if known else None,
        distribution=[
            BarOut(
                low=dollars(b.low_cents),
                high=dollars(b.high_cents),
                probability=b.probability,
                min_total=None if b.min_total is None else dollars(b.min_total),
                max_total=None if b.max_total is None else dollars(b.max_total),
            )
            for b in probabilities.distribution(totals, probs)
        ] if known else [],
    )
