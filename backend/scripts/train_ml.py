"""Train the model the app uses, the regression with shots. Once a month, from the backend/ folder:

    python -m scripts.train_ml

It learns from every imported match before the first day of this month, exactly as the test of this
model did, and then refits, so the ratings are up to date too. It takes a few minutes, because every
one of those matches first needs the ratings of its own day. Import the newest results first.

For new results later in the month, a refit is enough (`python -m scripts.fit_models`, or the button
in the app).

No network requests. If anything goes wrong, the app keeps what it had. It has nothing to do with
`python -m scripts.ml`, whose test and results are left alone.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.backtest import LEARNING
from app.core.goals_model import GoalsModelError
from app.core.ml_model import Candidate, train_weights
from app.core.shot_ratings import ShotRatingsError
from app.core.shots_model import MODEL_ALPHA, MODEL_HALF_LIFE
from app.data.backtest_data import imported_seasons, missing_files
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError
from app.data.goal_fits import LeagueFit, RefitError, fit_all, local_date, store
from app.data.shots_fits import model_matches, stored_shots_model, weights_row
from app.db import SessionLocal, create_tables
from scripts.backtest import season_name
from scripts.ml import build_rows, library_version

MODEL = Candidate("regression", MODEL_HALF_LIFE, MODEL_ALPHA)


class CannotTrain(Exception):
    """Something has to be done first. The message says what."""


def missing_for_training(data_dir: Path) -> list[str]:
    """Files that the test had and training lacks. Without them it would be another model than the
    one that was tested. Only the newest season's may be missing: not every league starts at once."""
    newest = imported_seasons(data_dir)[-1]
    first_years = range(int(LEARNING[0][:2]), int(newest[:2]))
    return missing_files([f"{y:02d}{(y + 1) % 100:02d}" for y in first_years], data_dir)


@dataclass(frozen=True)
class Trained:
    month: date
    match_count: int
    last_match: date
    fits: list[LeagueFit]


def train(db: Session, now: datetime, data_dir: Path, workers: int) -> Trained:
    today = local_date(now)
    month = today.replace(day=1)
    # The refit first: it takes a second and reads every file, so a problem shows up at once.
    fits = fit_all(today, data_dir)
    missing = missing_for_training(data_dir)
    if missing:
        raise CannotTrain("These files haven't been imported:\n  " + "\n  ".join(missing))

    leagues = {f.data.league: [m for m in model_matches(f.data) if m.result.day < month] for f in fits}
    print(f"Learning from the matches before {month.day} {month:%b %Y}, from {season_name(LEARNING[1])} on.")
    rows = build_rows(leagues, [MODEL.half_life], data_dir, workers)
    if not rows.matches:
        raise CannotTrain(f"There are no matches from {season_name(LEARNING[1])} on to learn from.")
    weights = train_weights(rows, MODEL, month)
    last_match = max(m.result.day for m in rows.matches)
    store(db, fits, now, weights_row(weights, month, len(rows.matches), last_match, library_version(), now))
    return Trained(month, len(rows.matches), last_match, fits)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def main(argv: Sequence[str] | None = None, data_dir: Path = DATA_DIR) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.train_ml", description="Train the model the app uses.")
    # Two cores stay free, so the computer remains usable meanwhile.
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2), help="processes to use (default: %(default)s)")
    args = parser.parse_args(argv)
    create_tables()
    with SessionLocal() as db:
        try:
            done = train(db, _now(), data_dir, max(1, args.workers))
        except (CannotTrain, RefitError, FootballDataError, GoalsModelError, ShotRatingsError) as exc:
            print(f"Nothing was changed. {exc}")
            return 1
        model = stored_shots_model(db)
    print(f"\nTrained on {done.match_count:,} matches before {done.month.day} {done.month:%b %Y}, the last one on "
          f"{done.last_match.day} {done.last_match:%b %Y}.")
    for f in done.fits:
        day, code = f.ratings.day, f.data.league
        problem = model.problem(code)
        print(f"  {LEAGUES[code]:<16} ratings for {day.day} {day:%b %Y}, results to {f.ratings.data_through:%d %b %Y}"
              + (f". Uses the goals model: {problem}." if problem else ""))
    print("The app uses it from now on. For newer results, refit. Train again next month.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
