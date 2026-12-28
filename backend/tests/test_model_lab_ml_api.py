"""The Model Lab's route for the machine-learning model, in every state its file can be in.

The files are written with the same functions as the real one, but the numbers are made up."""

import json
from datetime import datetime, timezone

import pytest

from app.api.model_lab import get_ml_results_path, get_results_path
from app.data.backtest_results import empty_results as empty_backtest
from app.data.ml_results import empty_results, finish_test_run, save_results, start_test_run
from app.main import app

URL = "/api/model-lab/machine-learning"
NOW = datetime(2030, 1, 2, tzinfo=timezone.utc)
CHOICE = {"chosen": {"kind": "regression", "half_life": 60}, "count": 1000}
SCOPE = {"seasons": ["2526"], "last_match": "2030-01-01", "leagues": {}}


@pytest.fixture
def path(client, tmp_path):
    """Both results files, neither written yet."""
    app.dependency_overrides[get_results_path] = lambda: tmp_path / "backtest.json"
    app.dependency_overrides[get_ml_results_path] = lambda: tmp_path / "ml.json"
    return tmp_path / "ml.json"


def started(results, settings="first", force=False):
    results = start_test_run(results, {"chosen": settings}, {"commit": "abc", "uncommitted_changes": False}, NOW, force)
    results["test_runs"][-1] |= {"scope": SCOPE, "different_matches": False}
    return results


CHOSEN = {**empty_results(), "choice": CHOICE}
CRASHED = started(CHOSEN)
TESTED = finish_test_run(CRASHED, {"decision": "switch"}, NOW)


@pytest.mark.parametrize("saved", [
    CHOSEN, CRASHED, TESTED,
    started(TESTED),                                                                            # a rerun that crashed
    finish_test_run(started(TESTED, "second", force=True), {"decision": "keep"}, NOW),
], ids=["choice only", "crashed", "tested", "rerun crashed", "forced"])
def test_the_file_is_passed_on_as_it_is(client, path, saved):
    save_results(saved, path)
    before = path.read_bytes()
    response = client.get(URL)
    assert response.status_code == 200 and response.json() == saved
    assert path.read_bytes() == before


def test_the_states_look_different_to_the_page():
    """What the page tells them apart by."""
    assert CHOSEN["test"] is None and CHOSEN["test_runs"] == []
    assert CRASHED["test"] is None and CRASHED["test_runs"][-1]["finished_at"] is None
    assert TESTED["test"] == {"decision": "switch"} and TESTED["test_runs"][-1]["finished_at"]
    again = started(TESTED)
    assert again["test"] == TESTED["test"] and [r["finished_at"] is None for r in again["test_runs"]] == [False, True]
    assert [r["different_settings"] for r in started(TESTED, "second", force=True)["test_runs"]] == [False, True]


def test_no_file_yet(client, path):
    assert client.get(URL).json() == empty_results()
    assert not path.exists()


@pytest.mark.parametrize("text", ["{", "[]", '{"version": 99}', '{"version": 1}'])
def test_one_damaged_file_doesnt_hide_the_other(client, path, text):
    backtest = path.with_name("backtest.json")
    path.write_text(text)
    save_results(empty_backtest(), backtest)
    response = client.get(URL)
    assert response.status_code == 422 and "ml.json is damaged" in response.json()["detail"]
    assert client.get("/api/model-lab").status_code == 200

    save_results(TESTED, path)
    backtest.write_text(text)
    assert client.get("/api/model-lab").status_code == 422
    assert client.get(URL).json() == json.loads(path.read_text())


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_the_page_cant_change_anything(client, path, method):
    assert getattr(client, method)(URL).status_code == 405
