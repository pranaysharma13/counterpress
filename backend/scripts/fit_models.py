"""Refit: rate the teams of every league with imported CSVs, and store it in the database.

Run from the backend/ folder:

    python -m scripts.fit_models

Same as the "Refit" button in the app. No network requests. Run it again after importing
newer files. It doesn't train the shots model: that's `python -m scripts.train_ml`, once a month.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from app.data.football_data import LEAGUES, FootballDataError
from app.data.goal_fits import RefitError, fit_leagues, local_date
from app.data.shots_fits import TRAIN_COMMAND, stored_shots_model
from app.db import SessionLocal, create_tables


def main() -> int:
    create_tables()
    now = datetime.now(timezone.utc)
    with SessionLocal() as db:
        try:
            models = fit_leagues(db, now)
        except (FootballDataError, RefitError) as exc:
            print(f"Nothing was changed. {exc}")
            return 1
        shots = stored_shots_model(db)
    for code, stored in models.items():
        low = sum(stored.model.low_confidence(t) for t in stored.teams)
        print(f"{LEAGUES[code]:<16} {stored.model.match_count:>5} matches, results to {stored.data_through:%d %b %Y}, "
              f"ratings for {shots.ratings[code].ratings.day:%d %b %Y}, {len(stored.teams)} current teams ({low} low confidence)")
        problem = shots.problem(code)
        if problem:
            print(f"{'':<16} uses the goals model: {problem}.")
    for code in LEAGUES:
        if code not in models:
            print(f"{LEAGUES[code]:<16} no files imported")
    new = shots.new_matches(local_date(now))
    if new:
        print(f"Training is due: {new:,} new matches to learn from. Run `{TRAIN_COMMAND}`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
