"""Fit the goals model for every league with imported CSVs, and store it in the database.

Run from the backend/ folder:

    python -m scripts.fit_models

Same as the "Refit" button in the app. No network requests. Run it again after importing
newer files.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from app.core.goals_model import GoalsModelError
from app.data.football_data import LEAGUES, FootballDataError
from app.data.goal_fits import fit_leagues
from app.db import SessionLocal, create_tables


def main() -> int:
    create_tables()
    with SessionLocal() as db:
        try:
            models = fit_leagues(db, datetime.now(timezone.utc))
        except (FootballDataError, GoalsModelError) as exc:
            print(f"Nothing was changed. {exc}")
            return 1
    for code, stored in models.items():
        low = sum(stored.model.low_confidence(t) for t in stored.teams)
        print(f"{LEAGUES[code]:<16} {stored.model.match_count:>5} matches, results to {stored.data_through:%d %b %Y}, "
              f"{len(stored.teams)} current teams ({low} low confidence)")
    for code in LEAGUES:
        if code not in models:
            print(f"{LEAGUES[code]:<16} no files imported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
