"""The machine-learning model's results file, and the lock on its test.

A file of its own, so nothing here can touch the backtest's results or its exam. Like that one it
holds totals only and is git-ignored.

THE LOCK is the exam's (see backtest_results.py): every run is written down before it scores
anything, and a run with other settings is refused unless forced.

ONE DIFFERENCE: THE MATCHES ARE FIXED TOO. The exam may be rerun to add newer matches. Here that
would be looking again and again at a growing test, and it would use up the matches of the spring
that a second test needs. So the first run writes down how far it goes, before scoring, and every
later run stops there. A run that crashed therefore costs nothing: the next one scores exactly the
same matches.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.core.backtest import FIRST_EXTRA, BacktestMatch
from app.data.backtest_results import finish_exam_run, save_results, start_exam_run

ML_RESULTS_PATH = Path(__file__).resolve().parents[2] / "data" / "ml_results.json"
VERSION = 1

Leagues = Mapping[str, list[BacktestMatch]]

__all__ = ["ML_RESULTS_PATH", "MLResultsError", "empty_results", "finish_test_run", "load_results", "matches_differ",
           "save_results", "scope_of", "start_test_run", "tested_scope", "within_scope"]


class MLResultsError(ValueError):
    """The results file can't be read."""


def empty_results() -> dict[str, Any]:
    return {"version": VERSION, "choice": None, "test": None, "test_runs": []}


def load_results(path: Path = ML_RESULTS_PATH) -> dict[str, Any]:
    if not path.is_file():
        return empty_results()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] == VERSION:
            return {key: data[key] for key in empty_results()}
    except (ValueError, KeyError, TypeError):
        pass
    # Not treated as "never run": that would quietly forget that the test was used.
    raise MLResultsError(f"{path.name} is damaged or from another version of this command.")


# ---------------------------------------------------------------------------
# Which matches the test may use
# ---------------------------------------------------------------------------

def _test_matches(matches: list[BacktestMatch]) -> list[BacktestMatch]:
    return [m for m in matches if m.season >= FIRST_EXTRA]


def scope_of(leagues: Leagues) -> dict[str, Any]:
    """How far the test goes: per league, because the files may not be equally recent."""
    found = {league: _test_matches(matches) for league, matches in leagues.items()}
    last = {league: max(m.result.day for m in matches) for league, matches in found.items() if matches}
    return {
        "seasons": sorted({m.season for matches in found.values() for m in matches}),
        "last_match": max(last.values()).isoformat(),
        "leagues": {league: {"last_match": day.isoformat(), "matches": len(found[league])} for league, day in last.items()},
    }


def tested_scope(results: Mapping[str, Any]) -> dict[str, Any] | None:
    """The first run's scope, finished or not, forced or not. None = nothing has been tested."""
    return results["test_runs"][0]["scope"] if results["test_runs"] else None


def within_scope(leagues: Leagues, scope: Mapping[str, Any]) -> dict[str, list[BacktestMatch]]:
    """Without the test-season matches after the scope. Older seasons stay whole."""
    until = {league: date.fromisoformat(s["last_match"]) for league, s in scope["leagues"].items()}
    return {
        league: [m for m in matches if m.season < FIRST_EXTRA or (league in until and m.result.day <= until[league])]
        for league, matches in leagues.items()
    }


def matches_differ(leagues: Leagues, scope: Mapping[str, Any]) -> list[str]:
    """Leagues whose files no longer hold the same number of matches within the scope, e.g. because
    the first run's file was downloaded halfway through a match day."""
    counts = {league: len(_test_matches(matches)) for league, matches in within_scope(leagues, scope).items()}
    return [f"{league} had {s['matches']}, now {counts.get(league, 0)}"
            for league, s in scope["leagues"].items() if counts.get(league, 0) != s["matches"]]


# ---------------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------------

def start_test_run(
    results: Mapping[str, Any], settings: Mapping[str, Any], code: Mapping[str, Any], now: datetime, force: bool = False
) -> dict[str, Any]:
    """Results with this run on record, or ExamLocked. Its scope still has to be filled in, and it
    has to be saved, before anything is scored."""
    runs = start_exam_run({"exam_runs": results["test_runs"]}, settings, code, now, force)["exam_runs"]
    return {**results, "test_runs": runs}


def finish_test_run(results: Mapping[str, Any], outcome: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    finished = finish_exam_run({"exam_runs": results["test_runs"]}, outcome, now)
    return {**results, "test": finished["exam"], "test_runs": finished["exam_runs"]}
