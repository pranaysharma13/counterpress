"""The most important test of the shots model: what the app shows IS what was tested.

For several match days, the app is trained and refitted with the files as they were before that day.
Its expected goals and score tables must equal the forecasts that `python -m scripts.ml test` makes
when it walks through the finished files. Made-up leagues only."""

import csv
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy.orm import sessionmaker

from app.core.backtest import scored_matches
from app.core.goals_model import score_matrix
from app.core.ml_model import run_candidate
from app.data.goal_fits import fit_leagues
from app.data.match_probabilities import match_probabilities
from app.data.shots_fits import stored_shots_model
from app.db import create_tables, make_engine
from app.models import Match, MatchModel
from scripts import ml, train_ml
from tests.fake_seasons import cut_files, write_files

SEASONS = ["1718", "1819", "1920"]
TESTED = "1920"

# The rounds of this made-up season are on Sundays and Mondays from 11 August 2019.
FIRST_DAY, SECOND_DAY = date(2019, 8, 11), date(2019, 8, 12)
FIRST_OF_A_MONTH = date(2019, 9, 1)
LATER = date(2019, 10, 7)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("football_data")
    write_files(folder, SEASONS, teams=4, meetings=2)
    # Nobody counted anything in one match of every league, in the second week.
    for path in folder.glob(f"{TESTED}/*.csv"):
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[2] |= dict.fromkeys(("HS", "AS", "HST", "AST", "HC", "AC"), "")
        assert rows[2]["Date"] == "18/08/2019"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return folder


@pytest.fixture(scope="module")
def tested(files):
    """(league, day, home, away) -> (lam, mu, rho), from the test's own functions."""
    leagues = ml.load_all(SEASONS, files)
    rows = ml.build_rows(leagues, [train_ml.MODEL.half_life], files, workers=1)
    run = run_candidate(rows, [TESTED], train_ml.MODEL).forecast
    keys = [(league, m.result.day, m.result.home, m.result.away)
            for league, matches in leagues.items() for m in scored_matches(matches, [TESTED])]
    assert len(keys) == len(run.lam)
    return dict(zip(keys, zip(run.lam, run.mu, run.rho)))


@pytest.fixture
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    create_tables(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session
    engine.dispose()


def at(day, hour):
    return datetime(day.year, day.month, day.day, hour).astimezone(timezone.utc)


@pytest.mark.parametrize("day, evening_before", [
    (FIRST_DAY, False), (SECOND_DAY, False), (SECOND_DAY, True), (FIRST_OF_A_MONTH, False), (LATER, False), (LATER, True),
], ids=lambda x: str(x) if isinstance(x, date) else ("evening before" if x else "same day"))
def test_the_app_shows_the_tests_forecasts(files, tested, db, tmp_path, day, evening_before):
    """`evening_before`: refitted the day before, when that day's results were already in the files."""
    cut_files(files, tmp_path / "data", day)
    now = at(day - timedelta(days=1), 22) if evening_before else at(day, 9)
    train_ml.train(db, now, tmp_path / "data", workers=1)
    fit_leagues(db, now, tmp_path / "data")                 # refitting again must not change anything
    shots = stored_shots_model(db)

    todays = {key: found for key, found in tested.items() if key[1] == day}
    assert {key[0] for key in todays} == set(shots.ratings)
    for number, (league, _, home, away) in enumerate(todays, start=1):
        db.add(Match(id=number, home_team="A", away_team="B", match_date=day))
        db.flush()
        db.add(MatchModel(match_id=number, source="model", league=league, home_team=home, away_team=away))
    db.commit()

    on_the_page = new_teams = 0
    for (key, (lam, mu, rho)), shown in zip(todays.items(), match_probabilities(db, range(1, len(todays) + 1), now)):
        league, _, home, away = key
        ratings = shots.ratings[league].ratings
        assert ratings.day == day and ratings.data_through < day
        new_teams += (home not in ratings.history) + (away not in ratings.history)
        if shown.table is None:
            # Not in the current season's file yet, so it can't be picked. The calculation is still the same.
            assert "current season" in shown.reason and day in (FIRST_DAY, SECOND_DAY)
            got = (*ratings.expected_goals(shots.weights.weights, home, away), ratings.rho)
            table = score_matrix(*got).probs
        else:
            on_the_page += 1
            assert shown.model.kind == "shots" and shown.model.ratings_for == day
            got, table = (shown.lam, shown.mu, ratings.rho), shown.table.probs
        assert got == pytest.approx((lam, mu, rho), abs=1e-9, rel=0)
        np.testing.assert_allclose(table, score_matrix(lam, mu, rho).probs, rtol=0, atol=1e-9)

    if day in (FIRST_DAY, SECOND_DAY):
        assert day != FIRST_DAY or (new_teams > 0 and on_the_page == 0)
    else:
        assert on_the_page == len(todays) and new_teams == 0


def test_the_days_cover_the_special_cases(files, tested):
    """So that a change to the made-up seasons can't quietly empty the test above."""
    days = sorted({day for _, day, _, _ in tested})
    assert days[:2] == [FIRST_DAY, SECOND_DAY] and {FIRST_OF_A_MONTH, LATER} <= set(days)
    for league in ("E0", "SP1", "I1", "D1", "F1"):
        before = {t for s in SEASONS[:2] for r in csv.DictReader((files / s / f"{league}.csv").open()) for t in (r["HomeTeam"], r["AwayTeam"])}
        [promoted] = {t for code, _, *teams in tested if code == league for t in teams} - before
        if any(day in (FIRST_OF_A_MONTH, LATER) and promoted in (home, away) for _, day, home, away in tested):
            break
    else:
        raise AssertionError("No promoted team plays on a day when it can be picked.")
