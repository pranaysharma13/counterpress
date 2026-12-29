"""Refitting and training the shots model: what gets stored, when it's used, and what happens when
something fails. Made-up files and databases only."""

import contextlib
import csv
import io
import shutil
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import sessionmaker

from app.core import shots_model
from app.core.shots_model import ratings_day
from app.data import goal_fits
from app.data.football_data import load_league
from app.data.goal_fits import RefitError, fit_leagues, stored_models
from app.data.shots_fits import stored_shots_model
from app.db import create_tables, make_engine
from app.models import GoalModelFit, ShotsModelRatings, ShotsModelWeights
from scripts import train_ml
from tests.fake_seasons import cut_files, write_files

SEASONS = ["1718", "1819", "1920"]


def noon(day):
    """Noon on this computer's clock, which is the calendar the app goes by."""
    return datetime(day.year, day.month, day.day, 12).astimezone(timezone.utc)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Twelve rounds a season from 11 August, one a week: in 2019 on Sundays and Mondays."""
    folder = tmp_path_factory.mktemp("football_data")
    write_files(folder, SEASONS, teams=4, meetings=2)
    return folder


@pytest.fixture
def data(files, tmp_path):
    """The files on the morning of 10 September 2019."""
    cut_files(files, tmp_path / "data", date(2019, 9, 10))
    return tmp_path / "data"


NOW = noon(date(2019, 9, 10))
SEPTEMBER = date(2019, 9, 1)
ALL = ("E0", "SP1", "I1", "D1", "F1")


@contextlib.contextmanager
def session(path):
    engine = make_engine(f"sqlite:///{path}")
    create_tables(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as db:
        yield db
    engine.dispose()


@pytest.fixture
def db(tmp_path):
    with session(tmp_path / "test.db") as db:
        yield db


def train(db, now, data):
    return train_ml.train(db, now, data, workers=1)


@pytest.fixture(scope="module")
def trained_once(files, tmp_path_factory):
    """Training takes seconds, so it's done once: (the database, what it printed)."""
    folder, printed = tmp_path_factory.mktemp("trained"), io.StringIO()
    cut_files(files, folder / "data", date(2019, 9, 10))
    with session(folder / "trained.db") as db, contextlib.redirect_stdout(printed):
        train(db, NOW, folder / "data")
    return folder / "trained.db", printed.getvalue()


@pytest.fixture
def trained(trained_once, tmp_path):
    shutil.copy(trained_once[0], tmp_path / "trained.db")
    with session(tmp_path / "trained.db") as db:
        yield db


def everything_stored(db):
    """Every row of the three tables, to see whether anything at all changed."""
    db.rollback()
    return [tuple(getattr(row, c.key) for c in inspect(table).columns)
            for table in (GoalModelFit, ShotsModelWeights, ShotsModelRatings) for row in db.scalars(select(table))]


def change_a_row(path, number, **cells):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows[number] |= cells
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# The day the ratings are for
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("today, newest, expected", [
    (date(2019, 11, 5), date(2019, 11, 4), date(2019, 11, 5)),
    (date(2019, 11, 5), date(2019, 10, 28), date(2019, 11, 5)),
    (date(2019, 11, 5), date(2019, 11, 5), date(2019, 11, 6)),      # today's results count at once
    (date(2019, 12, 31), date(2019, 12, 31), date(2020, 1, 1)),
])
def test_the_later_of_today_and_the_day_after_the_newest_result(today, newest, expected):
    assert ratings_day(today, newest) == expected


def test_a_refit_uses_every_result_in_the_files(files, db, tmp_path):
    """Refitted on Sunday evening with Sunday's results: ratings for Monday, as the test has them."""
    sunday = next(m.day for m in load_league("E0", files).matches if m.day > date(2019, 9, 20))
    cut_files(files, tmp_path / "data", sunday + timedelta(days=1))
    # One league is behind: its last results are a week older.
    cut_files(files, tmp_path / "older", sunday)
    (tmp_path / "older/1920/F1.csv").replace(tmp_path / "data/1920/F1.csv")
    fit_leagues(db, noon(sunday), tmp_path / "data")
    ratings = {code: r.ratings for code, r in stored_shots_model(db).ratings.items()}
    assert (ratings["E0"].day, ratings["E0"].data_through) == (sunday + timedelta(days=1), sunday)
    assert ratings["F1"].day == sunday and ratings["F1"].data_through < sunday
    # One rule for all three parts: the ages count from that day everywhere.
    e0 = load_league("E0", tmp_path / "data")
    history = sum(2 * 2 ** (-(ratings["E0"].day - m.day).days / 373.2) for m in e0.matches)
    assert sum(ratings["E0"].history.values()) == pytest.approx(history, rel=1e-3)
    assert sum(ratings["E0"].goals.weighted_matches.values()) == pytest.approx(sum(ratings["E0"].history.values()))
    # The fallback stays as it always was: counted from its newest result.
    assert stored_models(db)["E0"].model.weighted_matches != ratings["E0"].goals.weighted_matches


@pytest.mark.parametrize("wrong", ["10/09/2029", "11/09/2019"])
def test_a_result_from_the_future_is_refused(data, trained, wrong):
    db = trained
    before = everything_stored(db)
    change_a_row(data / "1920" / "I1.csv", -1, Date=wrong)
    for run in (lambda: fit_leagues(db, NOW + timedelta(hours=1), data), lambda: train(db, NOW, data)):
        with pytest.raises(RefitError) as refused:
            run()
        said = str(refused.value)
        assert "Serie A couldn't be refitted" in said and "1920/I1.csv" in said and "in the future" in said
        assert "2019" in said or "2029" in said
        assert everything_stored(db) == before


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def played(folder, seasons=("1819", "1920")):
    """The days of every match that training may learn from."""
    return [m.day for code in ALL for data in [load_league(code, folder)] for season, m in zip(data.seasons, data.matches)
            if season in seasons]


def test_training_stores_weights_and_ratings_together(data, trained, trained_once):
    model = stored_shots_model(trained)
    learned = [day for day in played(data) if day < SEPTEMBER]
    assert (model.weights.month, model.weights.trained_at) == (SEPTEMBER, NOW)
    assert model.weights.match_count == len(learned) and model.weights.last_match == max(learned)
    assert set(model.ratings) == set(stored_models(trained)) == set(ALL)
    assert all(model.problem(code) is None for code in ALL)
    assert "Rating teams" in trained_once[1]


def test_training_is_due_when_there_are_new_matches_from_before_this_month(files, data, trained, tmp_path):
    def due(day):
        return stored_shots_model(trained).new_matches(day)

    in_september = sum(day >= SEPTEMBER for day in played(data))
    assert (due(NOW.date()), due(date(2019, 10, 1))) == (0, in_september) and in_september > 0

    cut_files(files, tmp_path / "later", date(2019, 10, 8))
    fit_leagues(trained, noon(date(2019, 10, 8)), tmp_path / "later")
    new = [day for day in played(tmp_path / "later") if day >= SEPTEMBER]
    in_september = sum(day.month == 9 for day in new)
    assert len(new) > in_september     # October's own matches have to wait for November
    assert (due(date(2019, 9, 30)), due(date(2019, 10, 8)), due(date(2019, 11, 1))) == (0, in_september, len(new))


def test_nothing_is_due_without_new_matches_or_without_any_training(data, db):
    fit_leagues(db, NOW, data)
    assert stored_shots_model(db).new_matches(date(2020, 1, 1)) == 0      # never trained is another notice


def test_training_before_a_months_last_results_arrived_is_due_again(files, data, db, tmp_path):
    cut_files(files, tmp_path / "early", date(2019, 8, 24))
    train(db, NOW, tmp_path / "early")
    assert stored_shots_model(db).new_matches(NOW.date()) == 0
    fit_leagues(db, NOW, data)
    missed = sum(date(2019, 8, 24) <= day < SEPTEMBER for day in played(data))
    assert missed > 0 and stored_shots_model(db).new_matches(NOW.date()) == missed


def test_training_needs_the_same_files_as_the_test(data, db):
    (data / "1920" / "D1.csv").unlink()             # a season that hasn't begun yet is fine
    train(db, NOW, data)
    before = everything_stored(db)
    (data / "1819" / "D1.csv").unlink()
    with pytest.raises(train_ml.CannotTrain, match="1819/D1.csv"):
        train(db, NOW, data)
    assert everything_stored(db) == before


def test_the_command(data, tmp_path, monkeypatch, capsys):
    engine = make_engine(f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setattr(train_ml, "create_tables", lambda: create_tables(engine))
    monkeypatch.setattr(train_ml, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))
    monkeypatch.setattr(train_ml, "_now", lambda: NOW)
    assert train_ml.main(["--workers", "2"], tmp_path / "nothing") == 1
    assert "Nothing was changed" in capsys.readouterr().out
    assert train_ml.main(["--workers", "2"], data) == 0
    out = capsys.readouterr().out
    assert "before 1 Sep 2019" in out and "ratings for 10 Sep 2019" in out and "Premier League" in out
    engine.dispose()


# ---------------------------------------------------------------------------
# When it can't be used
# ---------------------------------------------------------------------------

def test_problems_are_named(data, db, trained, monkeypatch):
    assert "hasn't been trained" in stored_shots_model(db).problem("E0")
    fit_leagues(db, NOW, data)
    assert "hasn't been trained" in stored_shots_model(db).problem("E0")

    for path in data.glob("*/SP1.csv"):
        path.write_text(path.read_text().replace("HC,AC", "XX,YY", 1))
    fit_leagues(trained, NOW, data)
    model = stored_shots_model(trained)
    assert model.problem("E0") is None and "no corners" in model.problem("SP1")

    trained.delete(trained.get(ShotsModelRatings, "F1"))
    trained.commit()
    assert "Refit" in stored_shots_model(trained).problem("F1")
    # Another half-life in the code: the stored numbers belong to a different model.
    monkeypatch.setattr(shots_model, "MODEL_HALF_LIFE", 60)
    assert "settings have changed" in stored_shots_model(trained).problem("E0")
    assert stored_shots_model(trained).new_matches(date(2020, 2, 1)) == 0


# ---------------------------------------------------------------------------
# Failing halfway
# ---------------------------------------------------------------------------

def broken(*args, **kwargs):
    raise RuntimeError("closed laptop")


def test_a_league_that_cant_be_refitted_is_named_and_nothing_changes(data, trained):
    before = everything_stored(trained)
    change_a_row(data / "1920" / "D1.csv", 3, FTHG="two")
    for run in (lambda: fit_leagues(trained, NOW + timedelta(days=1), data), lambda: train(trained, NOW + timedelta(days=1), data)):
        with pytest.raises(RefitError, match=r"Bundesliga couldn't be refitted: 1920/D1\.csv, line 5"):
            run()
        assert everything_stored(trained) == before


@pytest.mark.parametrize("where", [
    (goal_fits, "rate"), (goal_fits, "ratings_row"), (train_ml, "build_rows"), (train_ml, "train_weights"), (train_ml, "weights_row"),
], ids=lambda w: w[1])
def test_a_crash_halfway_changes_nothing(data, trained, monkeypatch, where):
    before = everything_stored(trained)
    module, name = where
    if module is goal_fits:
        # Only at the last league, when the others are done.
        real, calls = getattr(module, name), []
        monkeypatch.setattr(module, name, lambda *a, **k: (calls.append(1), broken() if len(calls) == 5 else real(*a, **k))[1])
        with pytest.raises(RuntimeError):
            fit_leagues(trained, NOW + timedelta(days=1), data)
    else:
        monkeypatch.setattr(module, name, broken)
        with pytest.raises(RuntimeError):
            train(trained, NOW + timedelta(days=1), data)
    assert everything_stored(trained) == before


def test_a_failed_save_changes_nothing(data, trained):
    before = everything_stored(trained)
    trained.execute(text("CREATE TRIGGER full BEFORE UPDATE ON shots_model_ratings WHEN NEW.league = 'F1' "
                         "BEGIN SELECT RAISE(ABORT, 'disk full'); END"))
    trained.commit()
    with pytest.raises(Exception, match="disk full"):
        fit_leagues(trained, NOW + timedelta(days=1), data)
    assert everything_stored(trained) == before
