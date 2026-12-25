"""The `probability` block that /api/exposure and /api/hedge-optimizer both return.

It says where every match's and event's probability comes from, and either gives one
probability per scenario or names exactly what's missing. It never gives half an answer: one
unknown match makes every scenario's probability unknown.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core import portfolio
from app.core.probabilities import KickoffStatus, scenario_probabilities
from app.data.match_probabilities import (
    Choice,
    EventEstimate,
    MatchProbability,
    Source,
    event_estimates,
    match_probabilities,
)


class MarketDetailsOut(BaseModel):
    fetched_at: datetime
    hours_old: float
    last_moved_hours: float | None
    total_line: float | None        # the over/under line used; null = 1X2 only
    fit_error: float                # biggest gap to Pinnacle's fair probabilities (0.01 = 1 point)


class ModelDetailsOut(BaseModel):
    league: str
    fitted_at: datetime
    data_through: date
    low_confidence: list[str]


class MatchProbabilityOut(BaseModel):
    match_id: int
    label: str
    home_team: str
    away_team: str
    choice: Choice
    source: Source | None
    reason: str | None              # why there's no source
    warnings: list[str]
    kickoff: datetime | None
    kickoff_status: KickoffStatus
    expected_home_goals: float | None
    expected_away_goals: float | None
    tail_mass: float | None         # chance of more goals than the table covers (left out)
    market: MarketDetailsOut | None
    model: ModelDetailsOut | None
    # The saved mapping, if any.
    league: str | None
    model_home_team: str | None
    model_away_team: str | None


class EventProbabilityOut(BaseModel):
    key: str
    match_id: int
    match_label: str
    description: str
    probability: float
    is_default: bool                # still the 50% default
    warning: str | None


class MissingOut(BaseModel):
    match_id: int
    label: str
    reason: str


class ProbabilityOut(BaseModel):
    available: bool
    missing: list[MissingOut]
    matches: list[MatchProbabilityOut]
    events: list[EventProbabilityOut]
    scenario_probabilities: list[float] | None   # same order as `scenarios`


def _match_out(m: MatchProbability) -> MatchProbabilityOut:
    market, model = m.market, m.model
    return MatchProbabilityOut(
        match_id=m.match.id,
        label=m.match.label,
        home_team=m.match.home_team,
        away_team=m.match.away_team,
        choice=m.choice,
        source=m.source,
        reason=m.reason,
        warnings=m.warnings,
        kickoff=m.kickoff,
        kickoff_status=m.status,
        expected_home_goals=None if m.lam is None else round(m.lam, 3),
        expected_away_goals=None if m.mu is None else round(m.mu, 3),
        tail_mass=None if m.table is None else m.table.tail_mass,
        market=None if market is None else MarketDetailsOut(
            fetched_at=market.fetched_at,
            hours_old=round(market.hours_old, 2),
            last_moved_hours=None if market.last_moved_hours is None else round(market.last_moved_hours, 2),
            total_line=market.total_line,
            fit_error=round(market.fit_error, 5),
        ),
        model=None if model is None else ModelDetailsOut(
            league=model.league,
            fitted_at=model.fitted_at,
            data_through=model.data_through,
            low_confidence=list(model.low_confidence),
        ),
        league=m.mapping.league if m.mapping else None,
        model_home_team=m.mapping.home_team if m.mapping else None,
        model_away_team=m.mapping.away_team if m.mapping else None,
    )


def _event_out(e: EventEstimate) -> EventProbabilityOut:
    return EventProbabilityOut(
        key=f"{e.event.key[0]}:{e.event.key[1]}",
        match_id=e.event.match_id,
        match_label=e.event.match_label,
        description=e.event.description,
        probability=e.probability,
        is_default=e.is_default,
        warning=e.warning,
    )


def probability_block(db: Session, exposure: portfolio.Exposure, now: datetime) -> tuple[ProbabilityOut, np.ndarray | None]:
    """The block, plus the probabilities in the order of `exposure.scenarios` (None if any
    match has no source). Callers that show scenarios in another order must reorder them."""
    matches = match_probabilities(db, [m.match_id for m in exposure.matches], now)
    events = event_estimates(db, exposure.events, now)
    missing = [
        MissingOut(match_id=m.match.id, label=m.match.label, reason=m.reason or "no probabilities")
        for m in matches if m.table is None
    ]
    probs = None
    if not missing:
        probs = scenario_probabilities(
            exposure,
            {m.match.id: m.table.probs for m in matches if m.table is not None},
            {e.event.key: e.probability for e in events},
        )
    return ProbabilityOut(
        available=probs is not None,
        missing=missing,
        matches=[_match_out(m) for m in matches],
        events=[_event_out(e) for e in events],
        scenario_probabilities=None if probs is None else probs.tolist(),
    ), probs
