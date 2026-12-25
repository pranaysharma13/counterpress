"""Route for the Hedge page: recommended stakes on hedge candidates.

The maths lives in `app.core.optimizer`. This file validates the candidates (same rules as
bet slip legs), runs the optimizer and returns structured data in the same shape as
/api/exposure, plus the before / hedges / after numbers for every scenario.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.common import (
    CustomEventOut,
    ExposureBetOut,
    LegIn,
    UncertainMatchOut,
    bets_out,
    dollars,
    events_out,
    get_now,
    load_all_bets,
    matches_out,
    parse_leg,
    portfolio_bet,
)
from app.api.probability_block import ProbabilityOut, probability_block
from app.core import optimizer, portfolio, probabilities, settlement
from app.data.live_scores import current_scores
from app.db import get_db
from app.models import Match

router = APIRouter(prefix="/api", tags=["hedge optimizer"])

MAX_CANDIDATES = 10


class HedgeRequest(BaseModel):
    mode: optimizer.Mode
    budget: float | None = Field(default=None, gt=0, le=10_000_000)        # "protect" only
    floor: float | None = Field(default=None, ge=-10_000_000, le=10_000_000)  # "floor" only
    # No min_length: the optimizer's own "Add at least one hedge candidate." reads better.
    candidates: list[LegIn] = Field(max_length=MAX_CANDIDATES)


class CandidateOut(BaseModel):
    leg_id: int                  # negative; match scenarios refer to candidates by this id
    match_id: int
    match_label: str
    home_team: str
    away_team: str
    market: str
    selection: str
    line: float | None
    description: str | None
    odds_input: str
    odds_format: str
    odds_decimal: float
    stake: float                 # recommended stake (0 = not needed)


class HedgeScenarioOut(BaseModel):
    match_scenarios: list[int]
    events: list[portfolio.YesNo]
    bet_profits: list[float]     # one per open bet, same order as `bets`
    before: float
    hedge_profits: list[float]   # one per candidate, same order as `candidates`
    hedges: float
    after: float
    binding: bool                # at the new worst case


class HedgeProbabilityOut(ProbabilityOut):
    """The numbers are null unless every match has a probability source."""

    expected_before: float | None
    expected_after: float | None
    average_cost: float | None   # before - after; negative = the hedge gains on average


class HedgeOut(BaseModel):
    mode: Literal["protect", "floor"]
    floor_met: bool              # false only if rounding to cents left the floor a little short
    open_bet_count: int
    open_stake: float
    scenario_count: int
    max_goals_per_team: int
    worst_before: float
    best_before: float
    worst_after: float
    best_after: float
    total_hedge_stake: float
    candidates: list[CandidateOut]
    bets: list[ExposureBetOut]
    matches: list[UncertainMatchOut]
    events: list[CustomEventOut]
    scenarios: list[HedgeScenarioOut]
    probability: HedgeProbabilityOut


@router.post("/hedge-optimizer", response_model=HedgeOut)
def optimize(body: HedgeRequest, db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> HedgeOut:
    candidates: list[portfolio.PortfolioLeg] = []
    matches: list[Match] = []
    for i, cand in enumerate(body.candidates, start=1):
        try:
            spec = parse_leg(db, cand)
        except ValueError as exc:  # OddsError and LegError are ValueErrors too
            raise HTTPException(status_code=422, detail=f"Candidate {i}: {exc}") from exc
        match = db.get(Match, cand.match_id)
        assert match is not None  # parse_leg checked it exists
        matches.append(match)
        candidates.append(
            portfolio.PortfolioLeg(
                id=-i,  # negative, so it can never clash with a real leg id
                match_id=match.id,
                match_label=match.label,
                spec=spec,
                known=settlement.MatchOutcome(home_goals=match.home_goals, away_goals=match.away_goals),
            )
        )

    bets = load_all_bets(db)
    try:
        plan = optimizer.optimize_hedge(
            [portfolio_bet(b) for b in bets], candidates, body.mode, budget=body.budget, floor=body.floor,
            current_scores=current_scores(db, now),
        )
    except portfolio.ExposureError as exc:  # OptimizerError is an ExposureError too
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = plan.exposure
    return HedgeOut(
        mode=plan.mode,
        floor_met=plan.floor_met,
        open_bet_count=len(result.bets),
        open_stake=dollars(result.open_stake_cents),
        scenario_count=result.scenario_count,
        max_goals_per_team=result.max_goals,
        worst_before=dollars(plan.worst_before_cents),
        best_before=dollars(plan.best_before_cents),
        worst_after=dollars(plan.worst_after_cents),
        best_after=dollars(plan.best_after_cents),
        total_hedge_stake=dollars(plan.total_stake_cents),
        candidates=[
            CandidateOut(
                leg_id=c.id,
                match_id=m.id,
                match_label=m.label,
                home_team=m.home_team,
                away_team=m.away_team,
                market=c.spec.market,
                selection=c.spec.selection,
                line=c.spec.line,
                description=c.spec.description,
                odds_input=cand.odds.value.strip(),
                odds_format=cand.odds.format,
                odds_decimal=round(c.spec.odds, 4),
                stake=dollars(stake),
            )
            for c, m, cand, stake in zip(candidates, matches, body.candidates, plan.stakes_cents)
        ],
        bets=bets_out(result, {b.id: b for b in bets}),
        matches=matches_out(result),
        events=events_out(result),
        scenarios=[
            HedgeScenarioOut(
                match_scenarios=list(r.scenario.match_scenarios),
                events=list(r.scenario.events),
                bet_profits=[dollars(c) for c in r.scenario.bet_profit_cents],
                before=dollars(r.before_cents),
                hedge_profits=[dollars(c) for c in r.hedge_profit_cents],
                hedges=dollars(r.hedge_total_cents),
                after=dollars(r.after_cents),
                binding=r.binding,
            )
            for r in plan.scenarios
        ],
        probability=_probability_out(db, plan, now),
    )


def _probability_out(db: Session, plan: optimizer.HedgePlan, now: datetime) -> HedgeProbabilityOut:
    block, probs = probability_block(db, plan.exposure, now)
    if probs is None:
        return HedgeProbabilityOut(**block.model_dump(), expected_before=None, expected_after=None, average_cost=None)

    # The plan lists scenarios by their total AFTER hedging, the exposure by the total before.
    position = {(s.match_scenarios, s.events): i for i, s in enumerate(plan.exposure.scenarios)}
    ordered = probs[[position[(r.scenario.match_scenarios, r.scenario.events)] for r in plan.scenarios]]
    before = dollars(probabilities.expected_cents([r.before_cents for r in plan.scenarios], ordered))
    after = dollars(probabilities.expected_cents([r.after_cents for r in plan.scenarios], ordered))
    fields = {**block.model_dump(), "scenario_probabilities": ordered.tolist()}
    return HedgeProbabilityOut(
        **fields,
        expected_before=before,
        expected_after=after,
        # From the rounded numbers, so the three always add up on the page.
        average_cost=dollars(round((before - after) * 100)),
    )
