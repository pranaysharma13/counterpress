"""Made-up leagues with known strengths, so tests know the TRUE probability of every match.

Teams, results, odds and match statistics are all invented here. `write_files` saves them with the same column
names as Football-Data.co.uk's files.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np

from app.core.backtest import TOTAL_LINE, BacktestMatch, read_prices, sources_for
from app.core.goals_model import MatchResult, score_matrix
from app.core.implied_goals import table_probabilities
from app.core.match_stats import STATS
from app.core.shot_ratings import MatchKey, MatchStats
from app.data.backtest_data import ODDS_COLUMNS
from app.data.football_data import LEAGUES, parse_match_date

FIRST_HALF_SHARE = 0.45
# Per statistic: an average home and away team's number, and how strongly it follows a team's strength.
SHOTS = {"Shots": (13.0, 11.0, 0.8), "On target": (4.8, 4.0, 1.0), "Corners": (5.5, 4.5, 0.5)}
MARGIN = {"pinnacle": 1.025, "average": 1.06}
NOISE = {"pinnacle": 0.02, "average": 0.05}    # how far each source's goals are from the truth


@dataclass(frozen=True)
class FakeLeague:
    matches: list[BacktestMatch]
    truth: dict[tuple[date, str, str], np.ndarray]     # [home, draw, away, over 2.5]
    cells: list[dict[str, str]]                        # the same matches as rows of a file
    stats: dict[MatchKey, MatchStats]
    strength: dict[MatchKey, tuple[float, float]]      # log(true expected goals / average), home and away


def fake_league(
    seasons: Sequence[str], teams: int = 10, seed: int = 0, prefix: str = "Team", promoted: int = 1, meetings: int = 1,
    leaders_score: float = 1.0, push: float = 1.0, push_lasts: bool = False,
    shots: Literal["strength", "habit"] = "strength", new_strengths: bool = False,
) -> FakeLeague:
    """Everyone plays everyone home and away `meetings` times, one round a week. Each summer
    `promoted` teams that have never played before replace the last ones.

    A team leading at half-time scores `leaders_score` times as much as usual after it. A team
    behind at half-time scores `push` times as much, until it equalises or, with `push_lasts`, until
    the end. The odds and `truth` don't know about either, so `truth` is only true when both are 1.

    Shots follow the teams' `strength`, or only a `habit` that has nothing to do with goals. With
    `new_strengths`, every team's strength is drawn again each summer, so old goals mislead."""
    rng = np.random.default_rng(seed)
    # A second generator, so the statistics never change which goals and odds a seed gives.
    stats_rng = np.random.default_rng([seed, 1])
    habit: dict[str, tuple[float, float]] = {}
    names = [f"{prefix} {i:02d}" for i in range(teams)]
    attack = dict(zip(names, rng.normal(0, 0.3, teams)))
    defence = dict(zip(names, rng.normal(0, 0.25, teams)))
    next_name = teams
    matches, truth, cells, stats, strength = [], {}, [], {}, {}
    for number, season in enumerate(seasons):
        if number:
            for _ in range(promoted):
                gone, new = names.pop(), f"{prefix} {next_name:02d}"
                next_name += 1
                names.insert(0, new)
                # A little weaker than average, as promoted teams usually are.
                attack[new], defence[new] = rng.normal(-0.2, 0.1), rng.normal(-0.2, 0.1)
            if new_strengths:
                attack = dict(zip(names, rng.normal(0, 0.3, teams)))
                defence = dict(zip(names, rng.normal(0, 0.25, teams)))
        day = date(2000 + int(season[:2]), 8, 11)
        for round_number, pairs in enumerate(_rounds(names) * meetings):
            for i, (home, away) in enumerate(pairs):
                kickoff_day = day + timedelta(days=7 * round_number + i % 2)
                lam = math.exp(0.1 + 0.25 + attack[home] - defence[away])
                mu = math.exp(0.1 + attack[away] - defence[home])
                early = rng.poisson(lam * FIRST_HALF_SHARE), rng.poisson(mu * FIRST_HALF_SHARE)
                late = [rate * (1 - FIRST_HALF_SHARE) * (leaders_score if own > other else 1)
                        for rate, own, other in ((lam, *early), (mu, *early[::-1]))]
                if push == 1 or early[0] == early[1]:
                    goals = int(early[0] + rng.poisson(late[0])), int(early[1] + rng.poisson(late[1]))
                else:
                    goals = _with_a_push(rng, early, late, push, push_lasts)
                row = {"Date": f"{kickoff_day:%d/%m/%Y}", "HomeTeam": home, "AwayTeam": away,
                       "FTHG": str(goals[0]), "FTAG": str(goals[1]), "HTHG": str(early[0]), "HTAG": str(early[1])}
                for source in ("pinnacle", "average"):
                    off = np.exp(rng.normal(0, NOISE[source], 2))
                    p = table_probabilities(score_matrix(lam * off[0], mu * off[1]).probs, TOTAL_LINE)
                    odds = [1 / (x * MARGIN[source]) for x in (p[0], p[1], p[2], p[3], 1 - p[3])]
                    columns = ODDS_COLUMNS[(source, "result")] + ODDS_COLUMNS[(source, "over_under")]
                    row |= {c: f"{max(1.01, o):.2f}" for c, o in zip(columns, odds)}
                for team in (home, away):
                    habit.setdefault(team, tuple(stats_rng.normal(0, 0.3, 2)))
                key = (kickoff_day, home, away)
                strength[key] = attack[home] - defence[away], attack[away] - defence[home]
                edge = (strength[key] if shots == "strength"
                        else (habit[home][0] - habit[away][1], habit[away][0] - habit[home][1]))
                stats[key] = {name: tuple(int(stats_rng.poisson(average * math.exp(power * e)))
                                          for average, e in zip(averages, edge))
                              for name, (*averages, power) in SHOTS.items()}
                row |= {c: str(n) for name in SHOTS for c, n in zip(STATS[name], stats[key][name])}
                cells.append({"season": season, **row})
                truth[(kickoff_day, home, away)] = table_probabilities(score_matrix(lam, mu).probs, TOTAL_LINE)
                half_time = int(early[0]), int(early[1])
                matches.append(BacktestMatch(
                    season, MatchResult(kickoff_day, home, away, *goals, sum(half_time)), half_time,
                    {key: read_prices([row[c] for c in columns])
                     for key, columns in ODDS_COLUMNS.items() if key[0] in sources_for(season)},
                ))
    return FakeLeague(matches, truth, cells, stats, strength)


def _with_a_push(
    rng: np.random.Generator, early: Sequence[int], late: Sequence[float], push: float, lasts: bool
) -> tuple[int, int]:
    """The final score when the team behind scores `push` times as much. Played goal by goal,
    because the push can stop during the half. `late` = goals expected in a whole second half."""
    goals, rates = [int(early[0]), int(early[1])], list(late)
    behind = 0 if early[0] < early[1] else 1
    rates[behind] *= push
    clock = rng.exponential(1 / sum(rates))    # the time until the next goal; the half ends at 1
    while clock < 1:
        goals[0 if rng.random() < rates[0] / sum(rates) else 1] += 1
        if goals[0] == goals[1] and not lasts:
            rates = list(late)    # for good: falling behind again doesn't bring the push back
        clock += rng.exponential(1 / sum(rates))
    return goals[0], goals[1]


def _rounds(names: Sequence[str]) -> list[list[tuple[str, str]]]:
    """A round-robin by the circle method: one team stays put, the others move round."""
    circle, half = list(names), len(names) // 2
    first = []
    for number in range(len(names) - 1):
        pairs = list(zip(circle[:half], reversed(circle[half:])))
        first.append([(a, h) if number % 2 else (h, a) for h, a in pairs])
        circle = [circle[0], circle[-1], *circle[1:-1]]
    return first + [[(a, h) for h, a in pairs] for pairs in first]


def write_files(folder, seasons: Sequence[str], teams: int = 6, seed: int = 0, meetings: int = 2) -> None:
    """One file per season for each of the five leagues."""
    for number, league in enumerate(LEAGUES):
        fake = fake_league(seasons, teams, seed + number, prefix=league, meetings=meetings)
        for season in seasons:
            rows = [{k: v for k, v in c.items() if k != "season"} for c in fake.cells if c["season"] == season]
            path = folder / season / f"{league}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join([",".join(rows[0]), *(",".join(r.values()) for r in rows)]) + "\n")


def cut_files(source, target, before: date) -> None:
    """The files as they were on the morning of `before`: later rows aren't there yet, and neither
    is the file of a season that hasn't begun."""
    for path in source.glob("*/*.csv"):
        header, *rows = path.read_text().splitlines()
        rows = [r for r in rows if parse_match_date(r.split(",")[0]) < before]
        if rows:
            new = target / path.parent.name / path.name
            new.parent.mkdir(parents=True, exist_ok=True)
            new.write_text("\n".join([header, *rows]) + "\n")
