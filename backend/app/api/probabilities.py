"""Routes for score probabilities: the fitted models, and each match's and event's settings.

The probabilities themselves come back with /api/exposure and /api/hedge-optimizer.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from app.api.common import clean_text, get_now
from app.core.goals_model import MIN_WEIGHTED_MATCHES, GoalsModelError
from app.core.portfolio import event_key
from app.core.team_names import suggest_match
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError
from app.data.goal_fits import StoredModel, fit_leagues, stored_models
from app.data.match_probabilities import Choice
from app.db import get_db
from app.models import EventProbability, Match, MatchModel

router = APIRouter(prefix="/api", tags=["probabilities"])


def get_data_dir() -> Path:
    """Where the imported CSVs are (tests point this at synthetic files)."""
    return DATA_DIR


class TeamOut(BaseModel):
    name: str
    low_confidence: bool


class GoalModelOut(BaseModel):
    league: str
    name: str
    season: str                 # newest season used, e.g. "2627"
    fitted_at: datetime
    data_through: date
    match_count: int
    teams: list[TeamOut]        # current season only


class GoalModelsOut(BaseModel):
    models: list[GoalModelOut]
    not_fitted: list[str]       # league names without a fit
    min_weighted_matches: float


class ProbabilitySettingsIn(BaseModel):
    """Replaces everything for the match. League and teams go together, or all stay empty."""

    source: Choice = "auto"
    league: str | None = None
    home_team: str | None = None
    away_team: str | None = None

    @model_validator(mode="after")
    def all_or_nothing(self) -> ProbabilitySettingsIn:
        given = [v is not None for v in (self.league, self.home_team, self.away_team)]
        if any(given) and not all(given):
            raise ValueError("Pick the league and both teams, or none of them.")
        if self.home_team is not None and self.home_team == self.away_team:
            raise ValueError("Home and away teams must be different.")
        return self


class ProbabilitySettingsOut(BaseModel):
    match_id: int
    source: Choice
    league: str | None
    home_team: str | None
    away_team: str | None


class SuggestionOut(BaseModel):
    league: str
    home_team: str
    away_team: str


class EventProbabilityIn(BaseModel):
    match_id: int
    description: str = Field(min_length=1, max_length=120)
    probability: float | None = Field(ge=0, le=1)   # null = back to the 50% default


def _models_out(models: dict[str, StoredModel]) -> GoalModelsOut:
    return GoalModelsOut(
        models=[
            GoalModelOut(
                league=code,
                name=LEAGUES[code],
                season=m.season,
                fitted_at=m.fitted_at,
                data_through=m.data_through,
                match_count=m.model.match_count,
                teams=[TeamOut(name=t, low_confidence=m.model.low_confidence(t)) for t in m.teams],
            )
            for code, m in models.items()
        ],
        not_fitted=[name for code, name in LEAGUES.items() if code not in models],
        min_weighted_matches=MIN_WEIGHTED_MATCHES,
    )


def _match(db: Session, match_id: int) -> Match:
    match = db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found.")
    return match


@router.get("/goal-models", response_model=GoalModelsOut)
def list_models(db: Session = Depends(get_db)) -> GoalModelsOut:
    return _models_out(stored_models(db))


@router.post("/goal-models/refit", response_model=GoalModelsOut)
def refit(db: Session = Depends(get_db), now: datetime = Depends(get_now), data_dir: Path = Depends(get_data_dir)) -> GoalModelsOut:
    """Fit every league again from the imported CSVs (a few seconds, no downloads)."""
    try:
        return _models_out(fit_leagues(db, now, data_dir))
    except (FootballDataError, GoalsModelError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/matches/{match_id}/model-suggestion", response_model=SuggestionOut | None)
def model_suggestion(match_id: int, db: Session = Depends(get_db)) -> SuggestionOut | None:
    """The league and current-season teams that look most like this match's names. Only a
    suggestion: nothing uses it until it's saved."""
    match = _match(db, match_id)
    found = suggest_match(match.home_team, match.away_team, {c: m.teams for c, m in stored_models(db).items()})
    return None if found is None else SuggestionOut(league=found.league, home_team=found.home, away_team=found.away)


@router.put("/matches/{match_id}/probability-settings", response_model=ProbabilitySettingsOut)
def save_settings(match_id: int, body: ProbabilitySettingsIn, db: Session = Depends(get_db)) -> ProbabilitySettingsOut:
    match = _match(db, match_id)
    if body.league is not None:
        stored = stored_models(db).get(body.league)
        if stored is None:
            raise HTTPException(status_code=422, detail="That league has no fitted model yet.")
        for team in (body.home_team, body.away_team):
            if team not in stored.teams:
                raise HTTPException(status_code=422, detail=f"{team} isn't in the {LEAGUES[body.league]}'s current season.")
    db.merge(MatchModel(match_id=match.id, source=body.source, league=body.league,
                        home_team=body.home_team, away_team=body.away_team))
    db.commit()
    return ProbabilitySettingsOut(match_id=match.id, source=body.source, league=body.league,
                                  home_team=body.home_team, away_team=body.away_team)


@router.put("/event-probability", status_code=204)
def save_event_probability(body: EventProbabilityIn, db: Session = Depends(get_db)) -> None:
    """Your estimate that a custom event happens. It applies to every bet on the same event."""
    _match(db, body.match_id)
    if clean_text(body.description) is None:
        raise HTTPException(status_code=422, detail="The event needs a description.")
    match_id, key = event_key(body.match_id, body.description)
    if body.probability is None:
        row = db.get(EventProbability, (match_id, key))
        if row is not None:
            db.delete(row)
    else:
        db.merge(EventProbability(match_id=match_id, event_key=key, probability=body.probability))
    db.commit()
