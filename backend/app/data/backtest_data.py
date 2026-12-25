"""Read the imported Football-Data.co.uk files for the backtest, closing odds included.

Separate from football_data.py on purpose: the app never needs an odds column, and its loader
stays unable to read one. The rules for which rows are matches are the same (tests compare the
two).

A caller names the seasons it wants, and no other file is opened. That is how `tune` can't
touch the exam seasons, not even by accident.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from pathlib import Path

from app.core.backtest import BacktestMatch, Market, Prices, Source, read_prices, sources_for
from app.core.goals_model import MatchResult
from app.data.football_data import DATA_DIR, HALF_TIME_COLUMNS, LEAGUES, FootballDataError, decode, parse_match_date

# CLOSING odds (the C): the last price before kick-off, which knows the most.
ODDS_COLUMNS: dict[tuple[Source, Market], tuple[str, ...]] = {
    ("pinnacle", "result"): ("PSCH", "PSCD", "PSCA"),
    ("pinnacle", "over_under"): ("PC>2.5", "PC<2.5"),
    ("average", "result"): ("AvgCH", "AvgCD", "AvgCA"),
    ("average", "over_under"): ("AvgC>2.5", "AvgC<2.5"),
}
MATCH_COLUMNS = ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG")


def season_file(league: str, season: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / season / f"{league}.csv"


def imported_seasons(data_dir: Path = DATA_DIR) -> list[str]:
    """Every season with at least one league's file, oldest first. Looks at names only."""
    return sorted({f.parent.name for league in LEAGUES for f in data_dir.glob(f"[0-9][0-9][0-9][0-9]/{league}.csv")})


def missing_files(seasons: Iterable[str], data_dir: Path = DATA_DIR) -> list[str]:
    return [f"{season}/{league}.csv" for season in seasons for league in LEAGUES
            if not season_file(league, season, data_dir).is_file()]


def read_season(path: Path, season: str) -> list[BacktestMatch]:
    name = f"{season}/{path.name}"
    reader = csv.DictReader(io.StringIO(decode(path.read_bytes())))
    missing = [c for c in MATCH_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise FootballDataError(f"{name} has no {', '.join(missing)} column.")

    matches = []
    for row in reader:
        def cell(column: str, row: dict = row) -> str:
            return (row.get(column) or "").strip()    # a column the file lacks reads as blank

        home, away, home_goals, away_goals = (cell(c) for c in MATCH_COLUMNS[1:])
        if not (home and away and home_goals and away_goals):
            continue    # an empty row, or a match that wasn't played
        day = parse_match_date(cell("Date"))
        if day is None or not home_goals.isdigit() or not away_goals.isdigit():
            raise FootballDataError(f"{name}, line {reader.line_num}: can't read the date or the score.")
        full_time = int(home_goals), int(away_goals)

        half_time = None
        first, second = (cell(c) for c in HALF_TIME_COLUMNS)
        # More goals at half-time than at the end can't be right, so treat it as unknown.
        if first.isdigit() and second.isdigit() and int(first) <= full_time[0] and int(second) <= full_time[1]:
            half_time = int(first), int(second)

        prices: dict[tuple[Source, Market], Prices] = {
            key: read_prices([cell(c) for c in columns])
            for key, columns in ODDS_COLUMNS.items() if key[0] in sources_for(season)
        }
        result = MatchResult(day, home, away, *full_time, None if half_time is None else sum(half_time))
        matches.append(BacktestMatch(season, result, half_time, prices))
    return matches


def load_matches(league: str, seasons: Iterable[str], data_dir: Path = DATA_DIR) -> list[BacktestMatch]:
    """One league's matches in exactly these seasons."""
    return [m for season in seasons for m in read_season(season_file(league, season, data_dir), season)]
