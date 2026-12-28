"""The two machine-learning commands, their results file and the lock. Made-up files only."""

import contextlib
import io
import json
import re
import shutil
from pathlib import Path

import pytest

from app.core import ml_model
from app.core.backtest import EXAM, LEARNING, TUNING
from app.core.ml_model import Candidate
from app.data.backtest_data import load_matches
from app.data.ml_results import MLResultsError, empty_results, load_results
from scripts import ml as script
from tests.fake_seasons import write_files

BUILDING, TEST = [*LEARNING, *TUNING, *EXAM], ["2526", "2627"]
FEW = [Candidate("regression", 180, 0.01), Candidate("no_shots", alpha=0.01), Candidate("boosting", 180, trees=5, leaves=4)]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("football_data")
    write_files(folder, [*BUILDING, *TEST], teams=4, meetings=1)
    return folder


def run(command, files, results, *flags, workers=1):
    return script.main([command, "--workers", str(workers), *flags], files, results)


@pytest.fixture(scope="module")
def chosen_results(files, tmp_path_factory):
    """`choose` with three candidates instead of 24, while every later file is garbage."""
    folder, path = tmp_path_factory.mktemp("garbage") / "files", tmp_path_factory.mktemp("results") / "ml.json"
    shutil.copytree(files, folder)
    for season in TEST:
        for file in (folder / season).iterdir():
            file.write_bytes(b"\x00garbage")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script, "candidates", lambda: FEW)
        assert run("choose", folder, path) == 0
    return path.read_text()


@pytest.fixture
def chosen(chosen_results, tmp_path):
    path = tmp_path / "ml.json"
    path.write_text(chosen_results)
    return path


@pytest.fixture(scope="module")
def undisturbed(files, chosen_results, tmp_path_factory):
    """One whole test: (its results, what it had printed before each save, everything it printed)."""
    path = tmp_path_factory.mktemp("tested") / "ml.json"
    path.write_text(chosen_results)
    printed, before_saving, save = io.StringIO(), [], script.save_results
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setattr(script, "save_results", lambda *args: (before_saving.append(printed.getvalue()), save(*args))[1])
        assert run("test", files, path) == 0
    return path.read_text(), before_saving, printed.getvalue()


@pytest.fixture
def tested(undisturbed):
    return undisturbed[0]


@pytest.fixture
def opened(monkeypatch):
    """The seasons of every file that gets opened."""
    seasons = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (seasons.append(self.parent.name), real(self))[1])
    return seasons


class Crash(Exception):
    """Like a closed laptop: only what was saved until then stays."""


def crash(*args):
    raise Crash


@pytest.fixture
def crashing(monkeypatch):
    monkeypatch.setattr(script, "build_rows", crash)


def start(files, results, *flags):
    """A run that is allowed to start, and then crashes (with the `crashing` fixture)."""
    with pytest.raises(Crash):
        run("test", files, results, *flags)


def without_time(choice):
    return {k: v for k, v in choice.items() if k != "ran_at"}


# ---------------------------------------------------------------------------
# choose
# ---------------------------------------------------------------------------

def test_choose_again_with_two_workers_gives_the_same(files, tested, tmp_path, monkeypatch, opened, capsys):
    path = tmp_path / "ml.json"
    path.write_text(tested)
    before = load_results(path)
    monkeypatch.setattr(script, "candidates", lambda: FEW)
    assert run("choose", files, path, workers=2) == 0
    after = load_results(path)
    # To the last decimal, and in the same order.
    assert json.dumps(without_time(after["choice"])) == json.dumps(without_time(before["choice"]))
    assert after["choice"]["ran_at"] > before["choice"]["ran_at"]
    assert (after["test"], after["test_runs"]) == (before["test"], before["test_runs"])    # the test's history stays
    assert set(opened) == set(BUILDING)

    out = capsys.readouterr().out
    for text in ("EVERY MODEL TRIED, on 360 matches", "Regression with shots, half-life 180 days, strength 0.01",
                 "Boosting with shots, half-life 180 days, 5 trees with 4 leaves", "Pinnacle, closing", "Goals model",
                 "Regression with shots - regression without shots", "10% more expected shots on target goes with",
                 "This gain is flattering", "With 2,500 matches: precise to about ±", "With 3,500 matches",
                 "test has already been run"):
        assert text in out, text
    assert after["choice"]["count"] == 6 * 12 * 5
    assert [p["matches"] for p in after["choice"]["precision"]] == [2500, 3500]


def test_a_pick_on_the_edge_is_pointed_out(capsys):
    script.print_edges({"regression": ["half_life", "alpha"], "no_shots": [], "boosting": ["trees"]},
                       {"regression": Candidate("regression", 90, 1.0), "boosting": Candidate("boosting", 180, trees=400, leaves=4)})
    first, second = capsys.readouterr().out.splitlines()
    assert "the half-life and the strength are on the edge" in first and "the number of trees is on the edge" in second


# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------

def test_the_test_saves_first_and_then_prints_its_conclusion(files, undisturbed):
    saved, before_saving, out = undisturbed
    assert len(before_saving) == 2 and "Training" in before_saving[1]
    assert not re.search("log loss|conclusion", before_saving[1].lower())
    results = json.loads(saved)
    outcome = results["test"]
    assert outcome["every_match"]["result"]["count"] == 2 * 12 * 5
    kind = outcome["chosen"]["kind"]
    assert set(outcome["every_match"]["result"]["log_loss"]) == {"goals_model", "no_shots", kind}
    assert set(outcome["with_odds"]["result"]["log_loss"]) == {"goals_model", "no_shots", kind, "average"}
    assert [p["every_match"]["result"]["count"] for p in outcome["seasons"].values()] == [60, 60]
    assert outcome["decision"] == script.conclusion(outcome["every_match"], kind)
    assert ("SWITCH to" in out) == (outcome["decision"] == "switch") and out.count("Conclusion:") == 1
    assert "2025/26 ONLY" in out and "2026/27 ONLY" in out

    last = max(m.result.day for m in load_matches("E0", ["2627"], files)).isoformat()
    [recorded] = results["test_runs"]
    assert outcome["last_match"] == recorded["scope"]["last_match"] == last and recorded["finished_at"]
    # Totals only: nothing that names a team.
    assert not re.search(r"(E0|SP1|I1|D1|F1) \d\d", saved)


def with_newer_matches(files, folder):
    """A later download: one league has more matches, before and after the others' last one."""
    shutil.copytree(files, folder)
    path = folder / "2627" / "E0.csv"
    header, *rows = path.read_text().strip().split("\n")
    names = header.split(",")
    teams = [rows[0].split(",")[names.index(c)] for c in ("HomeTeam", "AwayTeam")]
    for day in ("20/12/2026", "24/05/2027"):
        cells = rows[-1].split(",")
        for column, value in zip(("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"), (day, *teams, "9", "0")):
            cells[names.index(column)] = value
        rows.append(",".join(cells))
    path.write_text("\n".join([header, *rows]) + "\n")
    return folder


def test_a_crash_doesnt_use_up_the_test(files, chosen, tested, tmp_path, capsys):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script, "build_rows", crash)
        start(files, chosen)
    [crashed] = load_results(chosen)["test_runs"]
    assert crashed["finished_at"] is None and crashed["scope"] == json.loads(tested)["test_runs"][0]["scope"]

    # The rerun works, and newer matches imported in between make no difference at all.
    assert run("test", with_newer_matches(files, tmp_path / "newer"), chosen) == 0
    results = load_results(chosen)
    assert results["test"] == json.loads(tested)["test"]
    assert [r["scope"] for r in results["test_runs"]] == [crashed["scope"]] * 2
    assert not any(r["different_settings"] or r["different_matches"] for r in results["test_runs"])
    assert "Newer ones in the files are left out" in capsys.readouterr().out


def test_a_league_whose_file_was_behind_stays_where_it_was(files, chosen, tmp_path, crashing):
    """The newer file has a match on a day that the other leagues had already reached."""
    behind = tmp_path / "behind"
    shutil.copytree(files, behind)
    path = behind / "2627" / "E0.csv"
    path.write_text("\n".join(path.read_text().strip().split("\n")[:-4]) + "\n")
    start(behind, chosen)
    scope = load_results(chosen)["test_runs"][0]["scope"]
    assert scope["leagues"]["E0"]["matches"] == 20 and scope["leagues"]["E0"]["last_match"] < scope["last_match"]
    leagues = script.load_all([*BUILDING, *TEST], files)
    assert script.matches_differ(leagues, scope) == []
    kept = script.within_scope(leagues, scope)
    assert sum(m.season in TEST for m in kept["E0"]) == 20 and sum(m.season in TEST for m in kept["F1"]) == 24
    assert sum(m.season in BUILDING for m in kept["E0"]) == 8 * 12


def test_different_matches_up_to_the_same_day_are_refused(files, chosen, tmp_path, crashing, capsys):
    start(files, chosen)
    folder = tmp_path / "changed"
    shutil.copytree(files, folder)
    path = folder / "2526" / "D1.csv"
    path.write_text("\n".join(path.read_text().strip().split("\n")[:-1]) + "\n")
    before = chosen.read_text()
    assert run("test", folder, chosen) == 1
    assert "D1 had 24, now 23" in capsys.readouterr().out and chosen.read_text() == before
    start(folder, chosen, "--different-settings")
    assert [r["different_matches"] for r in load_results(chosen)["test_runs"]] == [False, True]


# ---------------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------------

def test_the_test_needs_a_choice(files, tmp_path, capsys, opened):
    path = tmp_path / "ml.json"
    assert run("test", files, path) == 1
    assert "choose` first" in capsys.readouterr().out and not path.exists() and not opened


def test_another_library_version_is_refused_before_any_test_file_is_opened(files, chosen, monkeypatch, capsys, opened):
    used, before = load_results(chosen)["choice"]["library_version"], chosen.read_text()
    monkeypatch.setattr(script, "library_version", lambda: "9.9.9")
    for flags in ([], ["--different-settings"]):
        assert run("test", files, chosen, *flags) == 1
        out = capsys.readouterr().out
        assert "9.9.9 is installed" in out and f"pip install scikit-learn=={used}" in out
    assert not opened and chosen.read_text() == before


def test_requirements_pin_the_installed_version():
    lines = (Path(script.__file__).parents[1] / "requirements.txt").read_text().splitlines()
    assert f"scikit-learn=={script.library_version()}" in lines


def change_choice(**changes):
    def change(path, patch):
        data = json.loads(path.read_text())
        data["choice"] |= changes
        path.write_text(json.dumps(data))
    return change


def change_library(path, patch):
    patch.setattr(script, "library_version", lambda: "9.9.9")
    change_choice(library_version="9.9.9")(path, patch)


def change_rule(path, patch):
    patch.setattr(script, "TEST_RULE", {**script.TEST_RULE, "must_not_be_worse": []})


def change_inputs(path, patch):
    patch.setitem(ml_model.USED_INPUTS, "regression", (0, 1, 2, 3))
    # As if `choose` had been run again with them. Without that, see the next test.
    change_choice(settings=json.loads(json.dumps(script.fixed_settings())))(path, patch)


@pytest.mark.parametrize("change", [
    change_choice(chosen=Candidate("regression", 90, 0.01).to_json()),
    change_choice(chosen=Candidate("boosting", 180, trees=200, leaves=4).to_json()),
    change_choice(no_shots=Candidate("no_shots", alpha=1.0).to_json()),
    change_library, change_rule, change_inputs,
], ids=["half-life", "model", "no_shots", "library", "rule", "inputs"])
def test_changed_settings_are_refused_unless_forced(files, chosen, monkeypatch, crashing, capsys, opened, change):
    start(files, chosen)
    start(files, chosen)                      # the same settings are fine, although neither run finished
    change(chosen, monkeypatch)
    before = chosen.read_text()
    opened.clear()
    assert run("test", files, chosen) == 1
    out = capsys.readouterr().out
    assert "Refused. The test has already been run with different settings." in out
    assert chosen.read_text() == before and not opened
    start(files, chosen, "--different-settings")
    runs = load_results(chosen)["test_runs"]
    assert [r["different_settings"] for r in runs] == [False, False, True]
    assert runs[2]["scope"] == runs[0]["scope"]      # forcing doesn't open up newer matches either


def test_settings_that_changed_since_choosing_are_refused(files, chosen, monkeypatch, capsys, opened):
    monkeypatch.setitem(ml_model.BOOSTING_FIXED, "learning_rate", 0.1)
    assert run("test", files, chosen) == 1
    assert "`python -m scripts.ml choose` again" in capsys.readouterr().out
    assert not opened and load_results(chosen)["test_runs"] == []


def test_nothing_to_test_on_uses_nothing_up(files, chosen, tmp_path, capsys):
    folder = tmp_path / "some"
    shutil.copytree(files, folder, ignore=shutil.ignore_patterns(*TEST))
    assert run("test", folder, chosen) == 1 and "no files from 2025/26" in capsys.readouterr().out
    (folder / "2526").mkdir()
    shutil.copy(files / "2526" / "E0.csv", folder / "2526")
    assert run("test", folder, chosen) == 1 and "2526/SP1.csv" in capsys.readouterr().out
    assert load_results(chosen)["test_runs"] == []


def test_a_damaged_file_is_reported_not_forgotten(files, tmp_path):
    path = tmp_path / "ml.json"
    assert load_results(path) == empty_results()
    for text in ("{", "[]", '{"version": 99}', '{"version": 1}'):
        path.write_text(text)
        with pytest.raises(MLResultsError):
            load_results(path)
        assert run("test", files, path) == 1 and path.read_text() == text
