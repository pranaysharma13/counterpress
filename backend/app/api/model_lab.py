"""Routes for the Model Lab page: saved results exactly as the scripts wrote them.

One route per results file, so a problem with one of them can't hide the other's results.

Read-only on purpose. Running a backtest from a button would make it far too easy to look at the
exam again and again. The same goes for the machine-learning model's test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException

from app.core.backtest import APP_SETTINGS
from app.core.backtest_report import settings_json
from app.data import ml_results
from app.data.backtest_results import RESULTS_PATH, BacktestResultsError, load_results

router = APIRouter(prefix="/api", tags=["model lab"])


def get_results_path() -> Path:
    return RESULTS_PATH    # a dependency, so tests never read the real file


def get_ml_results_path() -> Path:
    return ml_results.ML_RESULTS_PATH


@router.get("/model-lab")
def model_lab(path: Annotated[Path, Depends(get_results_path)]) -> dict[str, Any]:
    """The backtest. `tuning` and `exam` are null until their command has been run. Also the
    settings the app uses now, so the page can tell them from the ones the backtest compared."""
    try:
        return {**load_results(path), "app_settings": settings_json(APP_SETTINGS)}
    except BacktestResultsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/model-lab/machine-learning")
def machine_learning(path: Annotated[Path, Depends(get_ml_results_path)]) -> dict[str, Any]:
    """`choice` and `test` are null until their command has finished. A test that stopped halfway is
    listed in `test_runs` without a `finished_at`."""
    try:
        return ml_results.load_results(path)
    except ml_results.MLResultsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
