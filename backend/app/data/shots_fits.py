"""The shots model in the database: its weights (from training) and each league's ratings (from a
refit), and whether they can be used.

Both are saved with the model's settings. If the code's settings change later, the old numbers
belong to a different model, so they are left alone until they're made again.

Used by goal_fits.py (refit) and scripts/train_ml.py (training). Everything here stays in the
local database.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.backtest import BacktestMatch
from app.core.shots_model import RATINGS_ONLY, LeagueRatings, Weights, model_settings, rate_league, ratings_day
from app.data.football_data import LeagueData
from app.data.market_data import utc
from app.data.match_stats_data import load_match_stats
from app.models import ShotsModelRatings, ShotsModelWeights

TRAIN_COMMAND = "python -m scripts.train_ml"


def model_matches(data: LeagueData) -> list[BacktestMatch]:
    """The matches as the test's code takes them, without odds: this model never needs any.
    Nothing before RATINGS_ONLY, because the test had nothing before it either."""
    return [BacktestMatch(season, m) for season, m in zip(data.seasons, data.matches) if season >= RATINGS_ONLY]


def rate(data: LeagueData, today: date, data_dir: Path) -> LeagueRatings:
    matches = model_matches(data)
    stats = load_match_stats(data.league, sorted({m.season for m in matches}), data_dir)
    return rate_league(matches, stats, ratings_day(today, max(m.result.day for m in matches)))


# ---------------------------------------------------------------------------
# Rows for the database
# ---------------------------------------------------------------------------

def _params(**values: Any) -> str:
    return json.dumps({"settings": model_settings(), **values})


def ratings_row(data: LeagueData, ratings: LeagueRatings, now: datetime) -> ShotsModelRatings:
    # How many matches training could learn from, by month. The page can't open the files, so this
    # is how it knows whether there is anything new to train on.
    months = Counter(f"{m.result.day:%Y-%m}" for m in model_matches(data) if m.season != RATINGS_ONLY)
    return ShotsModelRatings(league=data.league, fitted_at=now, ratings_for=ratings.day,
                             params_json=_params(ratings=ratings.to_json(), matches_by_month=dict(months)))


def weights_row(weights: Weights, month: date, match_count: int, last_match: date, library_version: str, now: datetime) -> ShotsModelWeights:
    return ShotsModelWeights(id=1, trained_at=now, month=month, match_count=match_count, last_match=last_match,
                             params_json=_params(weights=weights.to_json(), library_version=library_version))


# ---------------------------------------------------------------------------
# Reading them back
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StoredWeights:
    trained_at: datetime
    month: date              # learned from matches before this day
    match_count: int
    last_match: date
    weights: Weights
    settings_changed: bool


@dataclass(frozen=True)
class StoredRatings:
    fitted_at: datetime
    ratings: LeagueRatings
    matches_by_month: Mapping[str, int]
    settings_changed: bool


@dataclass(frozen=True)
class ShotsModel:
    weights: StoredWeights | None
    ratings: Mapping[str, StoredRatings]     # by league

    def problem(self, league: str) -> str | None:
        """Why this league can't use the shots model, and what to do about it."""
        if self.weights is None:
            return f"the shots model hasn't been trained yet. Run `{TRAIN_COMMAND}`"
        stored = self.ratings.get(league)
        if self.weights.settings_changed or (stored is not None and stored.settings_changed):
            return f"the shots model's settings have changed since it was trained. Run `{TRAIN_COMMAND}` again"
        if stored is None:
            return "this league has no shot ratings yet. Refit the models"
        missing = ["shots on target" if name == "On target" else name.lower() for name in stored.ratings.missing_statistics]
        if missing:
            return "this league's files have no " + " or ".join(filter(None, [", ".join(missing[:-1]), missing[-1]]))
        return None

    def new_matches(self, today: date) -> int:
        """How many matches from before this month the weights haven't learned from. 0 = training
        now would change nothing. Counted at the last refit, so newly imported files need one."""
        if self.weights is None or self.weights.settings_changed:
            return 0    # not "due" but needed, and `problem` says so
        known = sum(n for r in self.ratings.values() for month, n in r.matches_by_month.items() if month < f"{today:%Y-%m}")
        return max(0, known - self.weights.match_count)


def stored_shots_model(db: Session) -> ShotsModel:
    row = db.get(ShotsModelWeights, 1)
    weights = None
    if row is not None:
        data = json.loads(row.params_json)
        weights = StoredWeights(utc(row.trained_at), row.month, row.match_count, row.last_match,
                                Weights.from_json(data["weights"]), data["settings"] != model_settings())
    ratings = {}
    for r in db.scalars(select(ShotsModelRatings)):
        data = json.loads(r.params_json)
        ratings[r.league] = StoredRatings(utc(r.fitted_at), LeagueRatings.from_json(data["ratings"]),
                                          data["matches_by_month"], data["settings"] != model_settings())
    return ShotsModel(weights, ratings)
