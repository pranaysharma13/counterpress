"""The backtest's files, commands, exam lock and API route. Made-up files only."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.api.model_lab import get_results_path
from app.core.backtest import APP_SETTINGS, BASELINE, EXAM, LEARNING, TUNING, Settings
from app.core.backtest_report import settings_json
from app.core import in_play
from app.data.backtest_data import load_matches, read_season
from app.data.backtest_results import BacktestResultsError, empty_results, load_results
from app.data.football_data import FootballDataError, read_matches
from app.main import app
from scripts import backtest as script
from tests.fake_seasons import fake_league, write_files

ALL = [*LEARNING, *TUNING, *EXAM, "2526"]
OTHER = Settings.from_half_life(900, 0.45)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("football_data")
    write_files(folder, ALL, teams=4)
    return folder


@pytest.fixture
def quick(monkeypatch):
    """Two settings instead of 25, so `tune` finishes in a second or two."""
    monkeypatch.setattr(script, "GRID", (BASELINE, OTHER))


@pytest.fixture
def no_predictions(monkeypatch):
    """For tests about the lock and the results file, which don't care what the scores are."""
    class NoMatches:
        matches = ()

        def select(self, keep):
            return self

    monkeypatch.setattr(script, "predict", lambda leagues, seasons, settings, workers: ({}, {s: {} for s in settings}))
    monkeypatch.setattr(script, "build_pool", lambda *args: NoMatches())
    monkeypatch.setattr(script, "report", lambda pool, seasons: {"seasons": list(seasons)})
    monkeypatch.setattr(script, "tuned_versus_today", lambda pool: None)
    monkeypatch.setattr(script, "in_play_comparison", lambda pool, seasons: {"count": 0, "dropped": {}, "rows": []})


def run(command, files, results, *flags):
    workers = [] if command == "check" else ["--workers", "1"]
    return script.main([command, *workers, *flags], files, results)


@pytest.fixture(scope="module")
def tuned_results(files, tmp_path_factory):
    """A results file after `tune`, made once and copied by the tests that need it."""
    path = tmp_path_factory.mktemp("results") / "results.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script, "GRID", (BASELINE, OTHER))
        assert run("tune", files, path) == 0
    data = json.loads(path.read_text())
    # Which one wins on made-up data is luck, so decide it: the exam then has two to compare.
    data["tuning"] |= {"best": script.settings_json(OTHER), "picked_today": False}
    return json.dumps(data)


@pytest.fixture
def tuned(tuned_results, tmp_path):
    path = tmp_path / "results.json"
    path.write_text(tuned_results)
    return path


# ---------------------------------------------------------------------------
# Reading files
# ---------------------------------------------------------------------------

def test_reads_the_same_matches_as_the_app(files):
    for season in ("1718", "2526"):
        path = files / season / "SP1.csv"
        assert [m.result for m in read_season(path, season)] == read_matches(path)


def test_reads_closing_odds_and_both_teams_half_time_goals(tmp_path):
    path = tmp_path / "E0.csv"
    header = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,PSH,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,AvgCH,AvgCD,AvgCA"
    path.write_text(header + "\n"
                    "E0,12/08/19,Reds,Blues,2,1,1,1,9.99,2.00,3.60,4.00,1.90,2.00,2.0,3.4,x\n"   # dd/mm/yy
                    "E0,13/08/2019,Greens,Golds,0,0,1,0,9.99,,3.60,4.00,1.90,2.00,2.0,3.4,3.9\n"
                    "E0,14/08/2019,Greens,Reds,,,,,,,,,,,,,\n")                                    # not played
    first, second = read_season(path, "1920")
    assert (first.result.day.year, first.half_time, first.result.first_half_goals) == (2019, (1, 1), 2)
    total = 1 / 2.00 + 1 / 3.60 + 1 / 4.00
    assert first.price("pinnacle", "result").fair == pytest.approx((0.5 / total, 1 / 3.6 / total, 0.25 / total))
    assert first.price("average", "result").problem == "unreadable"
    assert first.price("average", "over_under").problem == "missing"    # the file has no such column
    assert second.price("pinnacle", "result").problem == "missing"
    assert second.half_time is None                                     # 1-0 at half-time, 0-0 at the end


def test_unreadable_files_are_named(tmp_path):
    path = tmp_path / "E0.csv"
    path.write_text("Div,Date,HomeTeam,AwayTeam,FTHG\n")
    with pytest.raises(FootballDataError, match="1920/E0.csv has no FTAG"):
        read_season(path, "1920")
    path.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,2019-08-12,A,B,1,0\n")
    with pytest.raises(FootballDataError, match="line 2"):
        read_season(path, "1920")


def test_pinnacle_columns_are_ignored_after_2024_25(files):
    header = (files / "2526" / "E0.csv").read_text().split("\n")[0]
    assert "PSCH" in header    # the file has them
    assert {source for m in load_matches("E0", ["2526"], files) for source, _ in m.prices} == {"average"}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def test_tune_never_opens_a_later_file(files, tmp_path, monkeypatch, quick):
    opened = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (opened.append(self.parent.name), real(self))[1])
    assert run("tune", files, tmp_path / "r.json") == 0
    assert set(opened) == {*LEARNING, *TUNING}


def test_second_half_never_reads_a_later_file_and_saves_nothing(files, tmp_path, capsys):
    folder, results = tmp_path / "files", tmp_path / "results.json"
    shutil.copytree(files, folder)
    for season in (*EXAM, "2526"):
        for path in (folder / season).iterdir():
            path.write_bytes(b"\x00garbage")
    assert run("second-half", folder, results) == 0 and not results.exists()
    out = capsys.readouterr().out
    assert "360 matches, the same for both sources. Left out: none." in out     # 3 seasons, 5 leagues
    for text in ("GOALS MODEL", "PINNACLE'S CLOSING ODDS", "ahead by 2+", "all teams", "2019/20", "2021/22",
                 "WHAT BECAME OF THOSE LEADS", "defeat", "MATCHES LEVEL AT HALF-TIME", "1-1 or higher"):
        assert text in out
    adjusted = [line for line in out.splitlines() if "adjusted (" in line]
    assert len(adjusted) == 2 and all("same matches, so flattering" in line for line in adjusted)
    # The table of results is per source, and its adjusted columns carry the same label.
    assert out.count("Adjusted (same matches, so flattering)") == 2
    # Not even a damaged results file matters, or gets touched.
    results.write_text("not a results file")
    before = results.stat().st_mtime_ns
    assert run("second-half", folder, results) == 0
    assert (results.read_text(), results.stat().st_mtime_ns) == ("not a results file", before)


def test_tune_then_exam(files, tuned, capsys, monkeypatch):
    printed_before_saving = []
    save = script.save_results
    monkeypatch.setattr(script, "save_results",
                        lambda *args: (printed_before_saving.append(capsys.readouterr().out), save(*args))[1])
    assert run("exam", files, tuned) == 0
    results = load_results(tuned)
    exam = results["exam"]
    assert exam["report"]["seasons"] == list(EXAM)
    assert exam["extra"]["report"]["seasons"] == ["2526"]
    assert exam["tuned"]["half_life_days"] == pytest.approx(900)
    # Every match counts when settings are compared: 4 teams, 2 meetings home and away, 5 leagues.
    assert exam["tuned_versus_today"]["count"] == 3 * 24 * 5 == exam["report"]["matches"]
    # Both comparisons for both groups of seasons, but only the exam decides.
    for part in (exam, exam["extra"]):
        assert {"result", "over_under"} < set(part["tuned_versus_today"])
    assert exam["decision"] in ("switch", "keep") and "decision" not in exam["extra"]
    # The adjustment for who is ahead: same matches as the half-time table, and the same story.
    for part, forecasts in ((exam, ["model_today", "model_tuned", "pinnacle", "average"]),
                            (exam["extra"], ["model_today", "model_tuned", "average"])):
        half_time = part["report"]["half_time"]
        table, leaders = ({r["forecast"]: r for r in half_time[key]} for key in ("rows", "leaders"))
        assert [r["forecast"] for r in part["in_play"]["rows"]] == forecasts
        assert part["in_play"]["count"] == half_time["count"]
        for row in part["in_play"]["rows"]:
            assert row["log_loss_without"] == table[row["forecast"]]["log_loss"]
            assert row["leaders"]["without"]["predicted"] == leaders[row["forecast"]]["predicted"]
            assert row["leaders"]["won"] == leaders[row["forecast"]]["won"]
    decided = exam["in_play_decision"]
    assert decided["decision"] in ("turn_on", "keep_off") and "in_play_decision" not in exam["extra"]
    assert decided["voters"] == [{"switch": "model_tuned", "keep": "model_today"}[exam["decision"]], "pinnacle"]
    assert "in_play" not in results["tuning"]    # the multipliers come from those seasons
    assert results["exam_runs"][0]["finished_at"] and not results["exam_runs"][0]["different_settings"]
    assert results["tuning"]["report"]["seasons"] == list(TUNING)
    # Nothing that identifies a team or a match gets saved, and no score is printed on the way.
    assert not re.search(r"(E0|SP1|I1|D1|F1) \d\d", tuned.read_text())
    assert not re.search("log loss|leaders|conclusion", "".join(printed_before_saving).lower())
    out = capsys.readouterr().out
    assert "Match result" in out and "Over/under 2.5" in out
    assert out.count("Conclusion:") == 2 and ("SWITCH" in out) == (exam["decision"] == "switch")
    assert ("TURN ON" in out) == (decided["decision"] == "turn_on")
    voter = "tuned" if exam["decision"] == "switch" else "original"
    assert f"Voted: goals model, {voter} settings and Pinnacle's closing odds." in out


def test_several_cores_give_the_same_results_as_one(files):
    leagues = script.load_all([*LEARNING, "1920"], files)
    alone, together = (script.predict(leagues, ["1920"], [BASELINE], workers) for workers in (1, 2))
    for league in leagues:
        np.testing.assert_array_equal(alone[1][BASELINE][league].table, together[1][BASELINE][league].table)
        np.testing.assert_array_equal(alone[0][league].naive, together[0][league].naive)


def test_exam_needs_tune_first(files, tmp_path, capsys):
    path = tmp_path / "r.json"
    assert run("exam", files, path) == 1
    assert "tune` first" in capsys.readouterr().out and not path.exists()


def change_tuned_settings(path):
    data = json.loads(path.read_text())
    data["tuning"]["best"] = script.settings_json(Settings.from_half_life(180, 0.15))
    path.write_text(json.dumps(data))


def test_exam_refuses_changed_settings_unless_told(files, tuned, capsys, no_predictions):
    assert run("exam", files, tuned) == 0
    assert run("exam", files, tuned) == 0                         # the same settings are fine
    change_tuned_settings(tuned)
    before = tuned.read_text()
    capsys.readouterr()
    assert run("exam", files, tuned) == 1
    assert "Refused" in capsys.readouterr().out and tuned.read_text() == before

    assert run("exam", files, tuned, "--different-settings") == 0
    assert [r["different_settings"] for r in load_results(tuned)["exam_runs"]] == [False, False, True]


def test_a_changed_baseline_is_refused_too(files, tuned, monkeypatch, no_predictions):
    assert run("exam", files, tuned) == 0
    monkeypatch.setattr(script, "BASELINE", Settings(BASELINE.xi, 0.25))
    assert run("exam", files, tuned) == 1


def test_a_changed_switching_rule_is_refused_too(files, tuned, monkeypatch, no_predictions):
    assert run("exam", files, tuned) == 0
    monkeypatch.setattr(script, "SWITCH_RULE", {**script.SWITCH_RULE, "must_not_be_worse": []})
    assert run("exam", files, tuned) == 1


@pytest.mark.parametrize("change", [
    lambda patch: patch.setitem(in_play.LEAD_MULTIPLIERS, 1, 0.9),
    lambda patch: patch.setattr(in_play, "FULL_EFFECT_MINUTE", 45),
    lambda patch: patch.setattr(script, "IN_PLAY_RULE", {**script.IN_PLAY_RULE, "must_not_be_worse": []}),
    lambda patch: patch.setattr(script, "IN_PLAY_RULE", {
        **script.IN_PLAY_RULE, "voters": {**script.IN_PLAY_RULE["voters"], "switch": ["model_today", "pinnacle"]}}),
])
def test_a_changed_adjustment_is_refused_too(files, tuned, monkeypatch, no_predictions, change):
    assert run("exam", files, tuned) == 0
    assert run("exam", files, tuned) == 0
    change(monkeypatch)
    assert run("exam", files, tuned) == 1


# Starts the script as if someone had edited the app's constants in the source files. Patching them
# in a running program wouldn't do: by then everything that copies them has already done so.
WITH_AN_EDITED_APP = """
import importlib.util, sys
from pathlib import Path

def edit(name, *changes):
    spec = importlib.util.find_spec(name)
    source = Path(spec.origin).read_text()
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    exec(compile(source, spec.origin, "exec"), module.__dict__)

edit("app.core.goals_model", ("\\nXI_PER_DAY = 0.0065 / 3.5\\n", "\\nXI_PER_DAY = 0.004\\n"),
     ("\\nPRIOR_SD = 0.3\\n", "\\nPRIOR_SD = 0.6\\n"))
edit("app.core.in_play", ("\\nADJUST_FOR_LEAD = True\\n", "\\nADJUST_FOR_LEAD = False\\n"))

from app.core.backtest import APP_SETTINGS, BASELINE, Settings
from app.data import match_probabilities
from scripts import backtest

assert APP_SETTINGS == Settings(0.004, 0.6) != BASELINE and not match_probabilities.ADJUST_FOR_LEAD
sys.exit(backtest.main(["exam", "--workers", "1"], Path(sys.argv[1]), Path(sys.argv[2])))
"""


def test_the_exam_can_be_rerun_after_the_apps_own_constants_change(files, tuned):
    assert run("exam", files, tuned) == 0
    before = load_results(tuned)
    again = subprocess.run([sys.executable, "-c", WITH_AN_EDITED_APP, str(files), str(tuned)],
                           cwd=Path(script.__file__).parents[1], capture_output=True, text=True)
    assert again.returncode == 0, again.stdout + again.stderr
    after = load_results(tuned)
    assert after["exam"] == before["exam"]                # every number, not just the conclusions
    assert [r["different_settings"] for r in after["exam_runs"]] == [False, False]


def test_second_half_names_the_settings_it_measured(files, tmp_path, capsys, monkeypatch):
    assert script.original_settings_name() == "the app's settings"
    monkeypatch.setattr(script, "APP_SETTINGS", OTHER)
    assert script.original_settings_name() == "the original settings"


def test_a_file_with_only_a_tuning_still_loads(client, tuned):
    """The shape a file has when `tune` was run before either rule was added."""
    data = json.loads(tuned.read_text())
    assert set(data) == {"version", "tuning", "exam", "exam_runs"} and data["version"] == 1
    assert data["exam"] is None and data["exam_runs"] == []
    app.dependency_overrides[get_results_path] = lambda: tuned
    assert client.get("/api/model-lab").json() == {**data, "app_settings": settings_json(APP_SETTINGS)}


def test_a_crashed_exam_still_counts(files, tuned, monkeypatch, no_predictions):
    def crash(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(script, "predict", crash)
        with pytest.raises(KeyboardInterrupt):
            run("exam", files, tuned)
    results = load_results(tuned)
    assert results["exam"] is None and results["exam_runs"][0]["finished_at"] is None
    change_tuned_settings(tuned)
    assert run("exam", files, tuned) == 1


def test_tuning_again_keeps_the_exam(files, tuned, quick):
    data = json.loads(tuned.read_text())
    data |= {"exam": {"kept": True}, "exam_runs": [{"kept": True}]}
    tuned.write_text(json.dumps(data))
    assert run("tune", files, tuned) == 0
    after = load_results(tuned)
    assert (after["exam"], after["exam_runs"]) == (data["exam"], data["exam_runs"])
    assert after["tuning"]["ran_at"] > data["tuning"]["ran_at"]


def test_when_tuning_picks_the_original_settings(files, tuned, capsys):
    data = json.loads(tuned.read_text())
    data["tuning"] |= {"best": script.settings_json(BASELINE), "picked_today": True}
    tuned.write_text(json.dumps(data))
    assert run("exam", files, tuned) == 0
    exam = load_results(tuned)["exam"]
    assert exam["tuned_versus_today"] is None and exam["decision"] is None
    assert [r["forecast"] for r in exam["report"]["result"]["rows"]] == ["naive", "model_today", "pinnacle", "average"]
    assert "nothing to compare" in capsys.readouterr().out


def test_missing_files_stop_the_run_and_are_listed(files, tmp_path, tuned, capsys):
    folder = tmp_path / "some"
    write_files(folder, [*LEARNING, *TUNING, *EXAM], teams=4)
    (folder / "2324" / "I1.csv").unlink()
    assert run("exam", folder, tuned) == 1
    assert "2324/I1.csv" in capsys.readouterr().out
    assert load_results(tuned)["exam_runs"] == []                 # nothing was scored, so nothing to record
    assert run("check", folder, tuned) == 0
    assert "Not imported: 2324/I1.csv" in capsys.readouterr().out


def test_check_flags_a_season_with_many_gaps(tmp_path, capsys):
    write_files(tmp_path, ["2223"], teams=4)
    path = tmp_path / "2223" / "D1.csv"
    header, *rows = path.read_text().strip().split("\n")
    column = header.split(",").index("PC>2.5")
    for i in range(2):
        cells = rows[i].split(",")
        cells[column] = ""
        rows[i] = ",".join(cells)
    path.write_text("\n".join([header, *rows]) + "\n")
    results = tmp_path / "r.json"
    assert run("check", tmp_path, results) == 0
    out = capsys.readouterr().out
    assert "2022/23 Bundesliga: over/under 8.3%" in out and "2022/23 Serie A:" not in out
    assert "2 / 0 / 0" in out and not results.exists()


# ---------------------------------------------------------------------------
# The results file and the API
# ---------------------------------------------------------------------------

def test_a_damaged_file_is_reported_not_forgotten(files, tmp_path):
    path = tmp_path / "r.json"
    for text in ("{", "[]", '{"version": 99}', '{"version": 1}'):
        path.write_text(text)
        with pytest.raises(BacktestResultsError):
            load_results(path)
        assert run("tune", files, path) == 1 and path.read_text() == text


def test_model_lab_route(client, tuned, tmp_path):
    app.dependency_overrides[get_results_path] = lambda: tmp_path / "none.json"
    assert client.get("/api/model-lab").json() == {**empty_results(), "app_settings": settings_json(APP_SETTINGS)}
    app.dependency_overrides[get_results_path] = lambda: tuned
    assert client.get("/api/model-lab").json() == {**json.loads(tuned.read_text()), "app_settings": settings_json(APP_SETTINGS)}
    tuned.write_text("{")
    response = client.get("/api/model-lab")
    assert response.status_code == 422 and "damaged" in response.json()["detail"]


def test_fake_leagues_have_the_shape_the_tests_rely_on():
    league = fake_league(["1718", "1819"], teams=6)
    assert len(league.matches) == 2 * 30
    # One team per summer has never played before.
    old, new = ({m.result.home for m in league.matches if m.season == s} for s in ("1718", "1819"))
    assert len(new - old) == 1
