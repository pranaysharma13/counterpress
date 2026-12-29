"""Routes for score probabilities: the fitted models, each match's and event's settings, and
the live score of a match under way.

The probabilities themselves come back with /api/exposure and /api/hedge-optimizer.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.common import clean_text, get_now, load_all_bets, portfolio_bet
from app.api.probability_block import ProbabilityOut, sources_out
from app.core.goals_model import MIN_WEIGHTED_MATCHES
from app.core.in_play import DEFAULT_ADDED_TIME, MAX_ADDED_TIME, LiveScoreError, Phase
from app.core.portfolio import MAX_GOALS, event_key, find_custom_events, open_bets_with_results
from app.core.team_names import suggest_match
from app.data import live_scores
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError
from app.data.goal_fits import RefitError, fit_leagues, local_date, stored_models
from app.data.match_probabilities import Choice, event_estimates, match_probabilities
from app.data.shots_fits import stored_shots_model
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
    ratings_for: date | None    # the day the shots model's ratings are for
    fallback: str | None        # why this league uses the goals model instead of the shots model


class TrainingOut(BaseModel):
    """The last training of the shots model."""

    trained_at: datetime
    trained_before: date        # on matches before this day
    match_count: int
    last_match: date
    new_matches: int            # above 0: training again is due, and this many are new


class GoalModelsOut(BaseModel):
    models: list[GoalModelOut]
    training: TrainingOut | None    # null: never trained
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


class LiveScoreIn(BaseModel):
    home_goals: int = Field(ge=0, le=MAX_GOALS)
    away_goals: int = Field(ge=0, le=MAX_GOALS)
    phase: Phase
    minute: int | None = None       # on the clock: 47 for 45+2, 93 for 90+3; not used at half-time
    added_time: int = Field(default=DEFAULT_ADDED_TIME, ge=0, le=MAX_ADDED_TIME)


class EventProbabilityIn(BaseModel):
    match_id: int
    description: str = Field(min_length=1, max_length=120)
    probability: float | None = Field(ge=0, le=1)   # null = back to the 50% default


def _models_out(db: Session, now: datetime) -> GoalModelsOut:
    models, shots = stored_models(db), stored_shots_model(db)
    w = shots.weights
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
                ratings_for=shots.ratings[code].ratings.day if code in shots.ratings else None,
                fallback=shots.problem(code),
            )
            for code, m in models.items()
        ],
        training=None if w is None else TrainingOut(
            trained_at=w.trained_at, trained_before=w.month, match_count=w.match_count, last_match=w.last_match,
            new_matches=shots.new_matches(local_date(now)),
        ),
        not_fitted=[name for code, name in LEAGUES.items() if code not in models],
        min_weighted_matches=MIN_WEIGHTED_MATCHES,
    )


def _match(db: Session, match_id: int) -> Match:
    match = db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found.")
    return match


@router.get("/goal-models", response_model=GoalModelsOut)
def list_models(db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> GoalModelsOut:
    return _models_out(db, now)


@router.post("/goal-models/refit", response_model=GoalModelsOut)
def refit(db: Session = Depends(get_db), now: datetime = Depends(get_now), data_dir: Path = Depends(get_data_dir)) -> GoalModelsOut:
    """Rate every league's teams again from the imported CSVs (a few seconds, no downloads). The
    shots model's weights stay: they only change with `python -m scripts.train_ml`."""
    try:
        fit_leagues(db, now, data_dir)
        return _models_out(db, now)
    except RefitError as exc:
        raise HTTPException(status_code=422, detail=f"{exc} All leagues keep what they had.") from exc
    except FootballDataError as exc:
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


@router.get("/probability-sources", response_model=ProbabilityOut)
def probability_sources(
    match_id: list[int] = Query(default=[]), db: Session = Depends(get_db), now: datetime = Depends(get_now)
) -> ProbabilityOut:
    """Where the probabilities would come from, without any scenarios: for every match and event
    your open bets depend on, plus the matches asked for (e.g. those of the hedge candidates)."""
    bets = [portfolio_bet(b) for b in load_all_bets(db)]
    open_bets, results = open_bets_with_results(bets)
    open_legs = {leg.id: leg for bet in open_bets for leg in bet.legs if results[leg.id] is None}
    asked = db.scalars(select(Match.id).where(Match.id.in_(match_id), Match.home_goals.is_(None)))
    matches = {leg.match_id for leg in open_legs.values() if leg.spec.market != "custom"} | set(asked)
    events = [e for e in find_custom_events(bets) if e.result is None and any(i in open_legs for i in e.leg_ids)]
    return sources_out(match_probabilities(db, sorted(matches), now), event_estimates(db, events, now))


@router.put("/matches/{match_id}/live-score", status_code=204)
def save_live_score(match_id: int, body: LiveScoreIn, db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> None:
    """The score and minute right now. Replaces the last entry, so a lower score is fine (VAR)."""
    match = _match(db, match_id)
    try:
        live_scores.save(db, match, body.home_goals, body.away_goals, body.phase, body.minute, body.added_time, now)
    except LiveScoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/matches/{match_id}/live-score", status_code=204)
def clear_live_score(match_id: int, db: Session = Depends(get_db)) -> None:
    live_scores.clear(db, _match(db, match_id).id)
    db.commit()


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
