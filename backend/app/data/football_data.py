"""Read imported Football-Data.co.uk CSVs (see scripts/import_football_data.py).

Only seven columns are used: Date, HomeTeam, AwayTeam, the full-time goals FTHG and FTAG, and
the half-time goals HTHG and HTAG (optional: they only measure how many goals come before
half-time, for in-play probabilities).
Everything is read by column NAME, because the files differ:
  - newer seasons add columns (Time, more bookmakers) and drop others, so positions move;
  - dates are dd/mm/yy or dd/mm/yyyy, and that varies by file, not only by season;
  - some files start with a byte-order mark or have Windows-1252 accents.
Odds columns are never read, so it doesn't matter which of them a file has.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from app.core.goals_model import MatchResult

LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "football_data"
COLUMNS = ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG")
HALF_TIME_COLUMNS = ("HTHG", "HTAG")


class FootballDataError(ValueError):
    """The files are missing or can't be read. The API answers 422."""


@dataclass(frozen=True)
class LeagueData:
    league: str
    matches: tuple[MatchResult, ...]
    current_season: str                 # the newest season with a file, e.g. "2627"
    current_teams: tuple[str, ...]      # teams in that file
    seasons: tuple[str, ...]            # each match's season, in the order of `matches`


def decode(content: bytes) -> str:
    """Their files are mostly plain ASCII; some have a BOM or Windows-1252 accents (e.g. Málaga)."""
    content = content.removeprefix(b"\xef\xbb\xbf")   # strip the BOM first, whichever encoding follows
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def parse_match_date(text: str) -> date | None:
    """Their dates are dd/mm/yy in some files and dd/mm/yyyy in others."""
    parts = text.strip().split("/")
    if len(parts) != 3:
        return None
    # Pick the format from the year's length: strptime's %Y would happily read "20" as year 20.
    fmt = {4: "%d/%m/%Y", 2: "%d/%m/%y"}.get(len(parts[2]))
    if fmt is None:
        return None
    try:
        return datetime.strptime(text.strip(), fmt).date()
    except ValueError:
        return None


def _first_half_goals(row: dict[str, str | None], home_goals: int, away_goals: int) -> int | None:
    """Both teams' goals at half-time, or None if they're missing or can't be right."""
    home, away = ((row.get(c) or "").strip() for c in HALF_TIME_COLUMNS)
    if not home.isdigit() or not away.isdigit() or int(home) > home_goals or int(away) > away_goals:
        return None  # the full-time score is still good, so keep the match for the fit
    return int(home) + int(away)


def read_matches(path: Path) -> list[MatchResult]:
    """Every finished match in one season file."""
    name = f"{path.parent.name}/{path.name}"
    reader = csv.DictReader(io.StringIO(decode(path.read_bytes())))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise FootballDataError(f"{name} has no {', '.join(missing)} column.")

    matches: list[MatchResult] = []
    for row in reader:
        home, away = (row["HomeTeam"] or "").strip(), (row["AwayTeam"] or "").strip()
        if not home or not away:
            continue  # the empty rows some files end with
        home_goals, away_goals = (row["FTHG"] or "").strip(), (row["FTAG"] or "").strip()
        if not home_goals or not away_goals:
            continue  # listed but not played (abandoned, postponed)
        day = parse_match_date(row["Date"] or "")
        if day is None or not home_goals.isdigit() or not away_goals.isdigit():
            raise FootballDataError(f"{name}, line {reader.line_num}: can't read the date or the score.")
        full_time = int(home_goals), int(away_goals)
        matches.append(MatchResult(day, home, away, *full_time, _first_half_goals(row, *full_time)))
    return matches


def load_league(league: str, data_dir: Path = DATA_DIR) -> LeagueData | None:
    """Every imported season of a league, or None if there isn't a single file."""
    # Season folders are "1718".."2627", so sorting by name is sorting by time.
    files = sorted(data_dir.glob(f"[0-9][0-9][0-9][0-9]/{league}.csv"))
    seasons = [(f.parent.name, read_matches(f)) for f in files]
    seasons = [(code, matches) for code, matches in seasons if matches]
    if not seasons:
        return None
    code, newest = seasons[-1]
    return LeagueData(
        league=league,
        matches=tuple(m for _, matches in seasons for m in matches),
        current_season=code,
        current_teams=tuple(sorted({t for m in newest for t in (m.home, m.away)})),
        seasons=tuple(code for code, matches in seasons for _ in matches),
    )
