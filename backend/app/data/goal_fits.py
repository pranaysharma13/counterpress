"""Fit the goals model for each league and keep the result in the database.

Used by `python -m scripts.fit_models` and by the "Refit" button. It only reads the CSVs you
imported; it never downloads anything. Fitted numbers live only in the local database.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.goals_model import GoalsModel, fit_goals_model
from app.core.in_play import measure_first_half_share
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError, load_league
from app.data.market_data import utc
from app.models import GoalModelFit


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


def fit_leagues(db: Session, now: datetime, data_dir: Path = DATA_DIR,
                leagues: Sequence[str] = tuple(LEAGUES)) -> dict[str, StoredModel]:
    """Refit every league that has files. All or nothing: if one fails, no fit is replaced."""
    fitted: list[tuple[str, str, date, str]] = []
    for code in leagues:
        data = load_league(code, data_dir)
        if data is None:
            continue
        model = fit_goals_model(data.matches)
        params = json.dumps({"current_teams": data.current_teams, "model": model.to_json(),
                             "first_half_share": measure_first_half_share(data.matches)})
        fitted.append((code, data.current_season, model.data_through, params))
    if not fitted:
        raise FootballDataError(
            "No match data imported yet. Download the CSVs by hand and run "
            "`python scripts/import_football_data.py` (see the README)."
        )
    for code, season, data_through, params in fitted:
        db.merge(GoalModelFit(league=code, season=season, fitted_at=now, data_through=data_through, params_json=params))
    db.commit()
    return stored_models(db)
