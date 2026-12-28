"""Read the match statistics in the imported Football-Data.co.uk files.

`read_stats` is for the data check, `load_match_stats` for the machine-learning model.

2025/26 and later are the test seasons for that model. Their goals are never looked up here, so
nothing built on this can depend on them. That's also why a match is any row with two team names,
unlike in the other readers, which skip rows without a score.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from app.core.backtest import FIRST_EXTRA
from app.core.match_stats import STAT_COLUMNS, STATS, StatsRow, read_number
from app.core.shot_ratings import STATISTICS, MatchKey, MatchStats
from app.data.backtest_data import season_file
from app.data.football_data import DATA_DIR, FootballDataError, decode, parse_match_date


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


def match_stats(cells: dict[str, str]) -> MatchStats:
    """The statistics whose two numbers are both fine."""
    found = {}
    for name in STATISTICS:
        home, away = (read_number(cells.get(column) or "")[0] for column in STATS[name])
        if home is not None and away is not None:
            found[name] = (home, away)
    # A whole match without a shot means that nobody counted, not that nobody shot.
    return {} if found.get("Shots") == (0, 0) else found


def load_match_stats(league: str, seasons: Iterable[str], data_dir: Path = DATA_DIR) -> dict[MatchKey, MatchStats]:
    """One league's shots, shots on target and corners, by match, in exactly these seasons.

    Statistics only: goals and results come from backtest_data."""
    stats = {}
    for season in seasons:
        reader = csv.DictReader(io.StringIO(decode(season_file(league, season, data_dir).read_bytes())))
        reader.fieldnames = [c.strip() for c in reader.fieldnames or []]
        for row in reader:
            home, away = ((row.get(c) or "").strip() for c in ("HomeTeam", "AwayTeam"))
            day = parse_match_date(row.get("Date") or "")
            if home and away and day is not None:
                stats[(day, home, away)] = match_stats(row)
    return stats
