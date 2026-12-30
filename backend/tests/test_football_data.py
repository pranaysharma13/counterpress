"""Loading CSVs and storing fits. Synthetic files with made-up teams and scores only."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.core.goals_model import MatchResult
from app.data import goal_fits
from app.data.football_data import FootballDataError, load_league, read_matches
from app.db import create_tables, make_engine

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def write_season(folder, season, div, teams, start, rounds=2, seed=0, half_time=False):
    """A made-up season: everyone plays everyone, random scores (40% of goals before half-time)."""
    rng = np.random.default_rng(seed)
    rows, day = [], start
    for _ in range(rounds):
        for h in teams:
            for a in teams:
                if h != a:
                    hg, ag = rng.poisson(1.5), rng.poisson(1.1)
                    row = f"{div},{day:%d/%m/%Y},{h},{a},{hg},{ag}"
                    rows.append(row + (f",{rng.binomial(hg, 0.4)},{rng.binomial(ag, 0.4)}" if half_time else ""))
        day += timedelta(days=30)
    path = folder / season / f"{div}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG" + (",HTHG,HTAG" if half_time else "") + "\n" + "\n".join(rows) + "\n")
    return path


def test_half_time_goals_are_optional_match_by_match(tmp_path):
    path = tmp_path / "E0.csv"
    path.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG\n"
                    "E0,01/08/2026,Reds,Blues,3,1,1,1\n"
                    "E0,02/08/2026,Reds,Blues,2,0,,\n"        # blank: the match still counts for the fit
                    "E0,03/08/2026,Reds,Blues,1,0,2,0\n")     # more goals at half-time than at the end
    assert [m.first_half_goals for m in read_matches(path)] == [2, None, None]


def test_reads_both_date_formats_and_any_set_of_columns(tmp_path):
    old = tmp_path / "1718" / "E0.csv"
    new = tmp_path / "2627" / "E0.csv"
    old.parent.mkdir()
    new.parent.mkdir()
    # Two-digit years, Pinnacle odds, no Time column.
    old.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,PSH,PSD,PSA\nE0,12/08/17,Reds,Blues,2,1,H,2.0,3.0,4.0\n")
    # A BOM, four-digit years, a Time column, no Pinnacle odds, an accent, an unplayed match, empty rows.
    new.write_bytes(
        b"\xef\xbb\xbfDiv,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
        + "E0,15/08/2026,15:00,Málaga Town,Blues,0,0,D\n".encode("cp1252")
        + b"E0,16/08/2026,15:00,Reds,Greens,,,\n,,,,,,,\n"
    )
    assert read_matches(old) == [MatchResult(date(2017, 8, 12), "Reds", "Blues", 2, 1)]
    assert read_matches(new) == [MatchResult(date(2026, 8, 15), "Málaga Town", "Blues", 0, 0)]

    data = load_league("E0", tmp_path)
    assert data is not None and len(data.matches) == 2
    assert data.current_season == "2627"
    assert data.current_teams == ("Blues", "Málaga Town")   # only the newest file's teams
    assert load_league("F1", tmp_path) is None


@pytest.mark.parametrize("content, problem", [
    ("Div,Date,HomeTeam,AwayTeam,FTHG\nE0,12/08/17,A,B,1\n", "no FTAG column"),
    ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,2017-08-12,A,B,1,0\n", "line 2"),
    ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,12/08/17,A,B,one,0\n", "line 2"),
])
def test_unreadable_files_name_the_problem(tmp_path, content, problem):
    path = tmp_path / "1718" / "E0.csv"
    path.parent.mkdir()
    path.write_text(content)
    with pytest.raises(FootballDataError, match=problem) as info:
        read_matches(path)
    assert "1718/E0.csv" in str(info.value)


@pytest.fixture
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_tables(engine)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        yield session
    engine.dispose()


def test_fit_store_and_refit(tmp_path, db):
    data = tmp_path / "data"
    write_season(data, "2526", "E0", ["Reds", "Blues", "Greens", "Relegated"], date(2025, 8, 16))
    write_season(data, "2627", "E0", ["Reds", "Blues", "Greens", "Promoted"], date(2026, 8, 15))
    models = goal_fits.fit_leagues(db, NOW, data)
    assert list(models) == ["E0"]
    e0 = models["E0"]
    assert e0.season == "2627" and e0.fitted_at == NOW and e0.data_through == date(2026, 9, 14)
    assert e0.teams == ("Blues", "Greens", "Promoted", "Reds")
    assert "Relegated" in e0.model.attack                    # still used for fitting
    assert e0.model.low_confidence("Promoted")

    write_season(data, "2627", "SP1", ["Oros", "Platas", "Cobres"], date(2026, 8, 15))
    later = goal_fits.fit_leagues(db, NOW + timedelta(days=1), data)
    assert list(later) == ["E0", "SP1"] and later["E0"].fitted_at == NOW + timedelta(days=1)


def test_a_failed_refit_keeps_the_old_models(tmp_path, db):
    data = tmp_path / "data"
    write_season(data, "2627", "E0", ["Reds", "Blues", "Greens"], date(2026, 8, 15))
    goal_fits.fit_leagues(db, NOW, data)
    bad = write_season(data, "2627", "I1", ["Rossi", "Neri"], date(2026, 8, 15))
    bad.write_text("Div,Date\nI1,nonsense\n")
    with pytest.raises(goal_fits.RefitError, match="Serie A couldn't be refitted: 2627/I1.csv has no HomeTeam"):
        goal_fits.fit_leagues(db, NOW + timedelta(days=1), data)
    assert goal_fits.stored_models(db)["E0"].fitted_at == NOW

    with pytest.raises(FootballDataError, match="No match data imported"):
        goal_fits.fit_leagues(db, NOW, tmp_path / "nothing")


def test_fit_models_command(tmp_path, monkeypatch, capsys):
    from scripts import fit_models

    engine = make_engine(f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setattr(fit_models, "create_tables", lambda: create_tables(engine))
    monkeypatch.setattr(fit_models, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))
    data = tmp_path / "data"
    monkeypatch.setattr(fit_models, "fit_leagues", lambda db, now: goal_fits.fit_leagues(db, now, data))
    assert fit_models.main() == 1
    assert "Nothing was changed" in capsys.readouterr().out

    write_season(data, "2627", "D1", ["Rot", "Blau", "Gelb"], date(2026, 8, 15))
    assert fit_models.main() == 0
    out = capsys.readouterr().out
    assert "Bundesliga" in out and "12 matches" in out and "Premier League   no files imported" in out
    assert "hasn't been trained yet. Run `python -m scripts.train_ml`" in out

    (data / "2627" / "D1.csv").write_text("Div,Date\nD1,nonsense\n")
    assert fit_models.main() == 1
    assert "Nothing was changed. Bundesliga couldn't be refitted: 2627/D1.csv" in capsys.readouterr().out
    engine.dispose()


def test_an_existing_database_gains_the_new_tables_and_keeps_its_data(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    create_tables(engine)
    new = ["match_models", "event_probabilities", "goal_models", "oddspapi_kickoffs",
           "shots_model_weights", "shots_model_ratings"]
    with engine.begin() as c:   # back to how the database looked before this change
        for table in new:
            c.execute(text(f"DROP TABLE {table}"))
        c.execute(text("INSERT INTO matches (home_team, away_team, match_date, created_at) "
                       "VALUES ('Reds', 'Blues', '2026-12-20', '2026-12-13 12:00:00')"))
    create_tables(engine)
    assert set(new) <= set(inspect(engine).get_table_names())
    with engine.connect() as c:
        assert c.execute(text("SELECT home_team FROM matches")).scalar() == "Reds"
    engine.dispose()
