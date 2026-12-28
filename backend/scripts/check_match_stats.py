"""What's in the match statistics (shots, corners, cards ...)? Run from the backend/ folder:

    python -m scripts.check_match_stats

Counts gaps and odd values per league and season, and compares averages between seasons. It reads
the imported files and prints. It makes no network requests, saves nothing and predicts nothing.
From 2025/26 on, goals and results are never looked at: those are the test seasons for the
machine-learning model.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app.core.backtest import FIRST_EXTRA
from app.core.match_stats import AVERAGED, JUMP, STAT_COLUMNS, STATS, SeasonStats, jumps, other_statistics, season_stats
from app.data.backtest_data import imported_seasons, missing_files, season_file
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError
from app.data.match_stats_data import goals_allowed, read_stats
from scripts.backtest import season_name

Found = dict[tuple[str, str], SeasonStats]    # (league, season) -> its numbers


def print_columns(headers: dict[tuple[str, str], list[str]]) -> None:
    print(f"1. COLUMNS, in {len(headers)} files")

    def where(column: str) -> str:
        without = [f"{season}/{league}" for (league, season), names in headers.items() if column not in names]
        have = f"{len(headers) - len(without)} of {len(headers)}"
        return have + (f"   not in: {', '.join(without)}" if without else "")

    for column in STAT_COLUMNS:
        print(f"  {column:<4} {where(column)}")
    others = list(dict.fromkeys(c for names in headers.values() for c in other_statistics(names)))
    print("  Other columns that aren't odds or match details:" + ("" if others else " none"))
    for column in others:
        files = [f"{season}/{league}" for (league, season), names in headers.items() if column in names]
        print(f"    {column}   {len(files)} of {len(headers)}: {', '.join(files)}")


def label(league: str, season: str) -> str:
    return f"  {LEAGUES[league]:<15} {season_name(season):<8}"


def print_gaps(found: Found) -> None:
    print("\n2. GAPS: matches where a home/away pair is missing / unreadable (- = none)")
    print(f"  {'League':<15} {'Season':<8}{'Matches':>8}" + "".join(f"{name:>11}" for name in STATS))
    for key, s in found.items():
        cells = [f"{s.missing[n]} / {s.unreadable[n]}" if s.missing[n] or s.unreadable[n] else "-" for n in STATS]
        print(label(*key) + f"{s.matches:>8}" + "".join(f"{c:>11}" for c in cells))


def print_oddities(found: Found) -> None:
    print("\n3. ODDITIES (- = none)")
    print("  Target > shots and goals > target count teams, both 0 shots counts matches, odd numbers counts cells")
    print("  that are negative or not whole. Own goals make a few goals > target normal.")
    print(f"  Goals aren't looked at from {season_name(FIRST_EXTRA)} on.")
    print(f"  {'League':<15} {'Season':<8}{'Matches':>8}{'Target > shots':>16}{'Both 0 shots':>14}{'Odd numbers':>13}{'Goals > target':>16}")
    for key, s in found.items():
        goals = "not checked" if s.goals_above_target is None else s.goals_above_target or "-"
        print(label(*key) + f"{s.matches:>8}{s.target_above_shots or '-':>16}{s.both_without_shots or '-':>14}"
              f"{s.odd_numbers or '-':>13}{goals:>16}")


def print_consistency(found: Found) -> None:
    print("\n4. CONSISTENCY: average per match, both teams together")
    print(f"  {'League':<15} {'Season':<8}{'Matches':>8}" + "".join(f"{name:>11}" for name in AVERAGED))
    for key, s in found.items():
        cells = ["-" if (a := s.averages[n]) is None else f"{a:.2f}" for n in AVERAGED]
        print(label(*key) + f"{s.matches:>8}" + "".join(f"{c:>11}" for c in cells))
    lines = [label(league, j.season) + f"  {j.stat}: {j.before:.2f} -> {j.after:.2f} ({j.change:+.0%})"
             for league in LEAGUES for j in jumps({s: v.averages for (l, s), v in found.items() if l == league})]
    print(f"\n  More than {JUMP:.0%} away from the season before:" + ("" if lines else " none"))
    print("\n".join(lines))


def main(data_dir: Path = DATA_DIR) -> int:
    seasons = imported_seasons(data_dir)
    if not seasons:
        print("No imported files. See the README for how to import them.")
        return 1
    absent = missing_files(seasons, data_dir)
    headers: dict[tuple[str, str], list[str]] = {}
    found: Found = {}
    problems = []
    for league in LEAGUES:    # league by league, so a league's seasons stand under each other
        for season in seasons:
            if f"{season}/{league}.csv" in absent:
                continue
            try:
                headers[league, season], rows = read_stats(season_file(league, season, data_dir), season)
            except FootballDataError as exc:
                problems.append(str(exc))
                continue
            found[league, season] = season_stats(rows, use_goals=goals_allowed(season))
    print_columns(headers)
    print_gaps(found)
    print_oddities(found)
    print_consistency(found)
    if absent:
        print("Not imported: " + ", ".join(absent))
    if problems:
        print("Left out: " + " ".join(problems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
