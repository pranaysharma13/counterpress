"""Route for the Model Lab page: the saved backtest results exactly as the script wrote them, plus
the settings the app uses now, so the page can tell them from the ones the backtest compared.

Read-only on purpose. Running a backtest from a button would make it far too easy to look at the
exam again and again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException

from app.core.backtest import APP_SETTINGS
from app.core.backtest_report import settings_json
from app.data.backtest_results import RESULTS_PATH, BacktestResultsError, load_results

router = APIRouter(prefix="/api", tags=["model lab"])


def get_results_path() -> Path:
    return RESULTS_PATH    # a dependency, so tests never read the real file


@router.get("/model-lab")
def model_lab(path: Annotated[Path, Depends(get_results_path)]) -> dict[str, Any]:
    """`tuning` and `exam` are null until their command has been run."""
    try:
        return {**load_results(path), "app_settings": settings_json(APP_SETTINGS)}
    except BacktestResultsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
