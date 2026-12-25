"""The backtest's results file, and the lock that keeps the exam honest.

The file holds totals only: no matches, no odds, no team ratings. It is git-ignored, because the
numbers come from data that is for private use.

THE LOCK. An exam only means something if the settings were fixed before anyone saw the answers.
Trying settings until the exam looks good would be tuning on the exam. So every run is written
down BEFORE it scores anything (a run that crashes has still been started), and a run with
different settings than the last one is refused unless it is explicitly forced, which stays on
record and is shown on the page.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

RESULTS_PATH = Path(__file__).resolve().parents[2] / "data" / "backtest_results.json"
VERSION = 1


class BacktestResultsError(ValueError):
    """The results file can't be read. The API answers 422."""


class ExamLocked(ValueError):
    """The exam was already run with other settings."""


def empty_results() -> dict[str, Any]:
    return {"version": VERSION, "tuning": None, "exam": None, "exam_runs": []}


def load_results(path: Path = RESULTS_PATH) -> dict[str, Any]:
    if not path.is_file():
        return empty_results()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] == VERSION:
            return {key: data[key] for key in empty_results()}
    except (ValueError, KeyError, TypeError):
        pass
    # Not treated as "never run": that would quietly forget the exam's history.
    raise BacktestResultsError(f"{path.name} is damaged or from another version of the backtest.")


def save_results(results: Mapping[str, Any], path: Path = RESULTS_PATH) -> None:
    """Write a new file and swap it in, so a crash can't leave half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # allow_nan=False: a NaN would be saved as invalid JSON that the browser can't read.
    temporary.write_text(json.dumps(results, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def start_exam_run(
    results: dict[str, Any], settings: Mapping[str, Any], code: Mapping[str, Any], now: datetime, force: bool = False
) -> dict[str, Any]:
    """Results with this run on record, or ExamLocked. Save it before scoring anything."""
    runs = results["exam_runs"]
    changed = bool(runs) and runs[-1]["settings"] != settings
    if changed and not force:
        raise ExamLocked("The exam has already been run with different settings.")
    run = {
        "started_at": now.isoformat(), "finished_at": None,
        "settings": dict(settings), "different_settings": changed, "code": dict(code),
    }
    return {**results, "exam_runs": [*runs, run]}


def finish_exam_run(results: dict[str, Any], exam: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    *earlier, last = results["exam_runs"]
    return {**results, "exam": dict(exam), "exam_runs": [*earlier, {**last, "finished_at": now.isoformat()}]}
