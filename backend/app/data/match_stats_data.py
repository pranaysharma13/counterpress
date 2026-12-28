"""Read the match statistics in the imported Football-Data.co.uk files.

2025/26 and later are the test seasons for the machine-learning model. Their goals are never looked
up here, so nothing built on this can depend on them. That's also why a match is any row with two
team names, unlike in the other readers, which skip rows without a score.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from app.core.backtest import FIRST_EXTRA
from app.core.match_stats import STAT_COLUMNS, StatsRow
from app.data.football_data import FootballDataError, decode


def goals_allowed(season: str) -> bool:
    return season < FIRST_EXTRA    # season codes sort by time


def read_stats(path: Path, season: str) -> tuple[list[str], list[StatsRow]]:
    """The file's column names and its matches."""
    reader = csv.DictReader(io.StringIO(decode(path.read_bytes())))
    columns = [c.strip() for c in reader.fieldnames or []]
    reader.fieldnames = columns
    missing = [c for c in ("HomeTeam", "AwayTeam") if c not in columns]
    if missing:
        raise FootballDataError(f"{season}/{path.name} has no {', '.join(missing)} column.")

    rows = []
    for row in reader:
        def cell(column: str, row: dict = row) -> str:
            return (row.get(column) or "").strip()    # a column the file lacks reads as blank

        if not cell("HomeTeam") or not cell("AwayTeam"):
            continue    # the empty rows some files end with
        goals = None
        if goals_allowed(season):
            home, away = cell("FTHG"), cell("FTAG")
            goals = (int(home), int(away)) if home.isdigit() and away.isdigit() else None
        rows.append(StatsRow({c: cell(c) for c in STAT_COLUMNS}, goals))
    return columns, rows
