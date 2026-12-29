"""Refit: rate every league's teams again and keep the result in the database.

That means two things per league: the goals model, and the ratings for the shots model (see
shots_fits.py). The shots model's weights don't change here, only when it is trained.

Used by `python -m scripts.fit_models`, by `python -m scripts.train_ml` and by the "Refit" button.
It only reads the CSVs you imported; it never downloads anything. Fitted numbers live only in the
local database.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.goals_model import GoalsModel, GoalsModelError, fit_goals_model
from app.core.in_play import measure_first_half_share
from app.core.shot_ratings import ShotRatingsError
from app.core.shots_model import LeagueRatings
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError, LeagueData, load_league
from app.data.market_data import utc
from app.data.shots_fits import rate, ratings_row
from app.db import Base
from app.models import GoalModelFit, ShotsModelWeights


class RefitError(ValueError):
    """One league can't be refitted, so none was. The message says which one and why."""


@dataclass(frozen=True)
class StoredModel:
    league: str
    season: str
    teams: tuple[str, ...]      # current-season teams: the only ones offered or used
    fitted_at: datetime
    model: GoalsModel
    first_half_share: float | None = None   # None: too few goals to measure, or an old fit
    share_needs_refit: bool = False         # fitted before the share was measured

    @property
    def data_through(self) -> date:
        return self.model.data_through


def _stored(row: GoalModelFit) -> StoredModel:
    data = json.loads(row.params_json)
    return StoredModel(row.league, row.season, tuple(data["current_teams"]), utc(row.fitted_at),
                       GoalsModel.from_json(data["model"]),
                       first_half_share=data.get("first_half_share"),
                       share_needs_refit="first_half_share" not in data)


def stored_models(db: Session) -> dict[str, StoredModel]:
    """League code -> latest fit, in the usual league order."""
    rows = {r.league: r for r in db.scalars(select(GoalModelFit))}
    return {code: _stored(rows[code]) for code in LEAGUES if code in rows}


def local_date(now: datetime) -> date:
    """Today on this computer's calendar. The backend runs on the user's own computer."""
    return now.astimezone().date()


@dataclass(frozen=True)
class LeagueFit:
    """Everything a refit works out for one league, before any of it is stored."""

    data: LeagueData
    model: GoalsModel               # as it always was: the fallback, and what the odds' solver needs
    first_half_share: float | None
    ratings: LeagueRatings          # for the shots model


def _refuse_future_results(data: LeagueData, today: date) -> None:
    """A result can't be from a day that hasn't come yet, so its date is a typo. It would pull the
    ratings to that day, where every real match counts as long ago. Leaving the match out would
    hide a real result, so the file has to be put right."""
    for season, m in zip(data.seasons, data.matches):
        if m.day > today:
            raise FootballDataError(
                f"{season}/{data.league}.csv has a result dated {m.day:%d %b %Y} ({m.home} vs {m.away}), which is in the "
                f"future. Correct the date in that file, or download and import it again."
            )


def fit_all(today: date, data_dir: Path = DATA_DIR, leagues: Sequence[str] = tuple(LEAGUES)) -> list[LeagueFit]:
    """Fit every league that has files. Stores nothing."""
    fits = []
    for code in leagues:
        try:
            data = load_league(code, data_dir)
            if data is None:
                continue
            _refuse_future_results(data, today)
            fits.append(LeagueFit(data, fit_goals_model(data.matches), measure_first_half_share(data.matches),
                                  rate(data, today, data_dir)))
        except (FootballDataError, GoalsModelError, ShotRatingsError) as exc:
            raise RefitError(f"{LEAGUES[code]} couldn't be refitted: {exc}") from exc
    if not fits:
        raise FootballDataError(
            "No match data imported yet. Download the CSVs by hand and run "
            "`python scripts/import_football_data.py` (see the README)."
        )
    return fits


def store(db: Session, fits: Sequence[LeagueFit], now: datetime, weights: ShotsModelWeights | None = None) -> None:
    """In one commit, so that a failure at any point leaves everything as it was."""
    rows: list[Base] = [] if weights is None else [weights]
    for f in fits:
        params = json.dumps({"current_teams": f.data.current_teams, "model": f.model.to_json(),
                             "first_half_share": f.first_half_share})
        rows.append(GoalModelFit(league=f.data.league, season=f.data.current_season, fitted_at=now,
                                 data_through=f.model.data_through, params_json=params))
        rows.append(ratings_row(f.data, f.ratings, now))
    try:
        for row in rows:
            db.merge(row)
        db.commit()
    except BaseException:
        db.rollback()
        raise


def fit_leagues(db: Session, now: datetime, data_dir: Path = DATA_DIR,
                leagues: Sequence[str] = tuple(LEAGUES)) -> dict[str, StoredModel]:
    """Refit every league that has files. All or nothing: if one fails, no fit is replaced."""
    store(db, fit_all(local_date(now), data_dir, leagues), now)
    return stored_models(db)
