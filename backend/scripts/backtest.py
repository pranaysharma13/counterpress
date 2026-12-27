"""How good is the goals model on past seasons? Run from the backend/ folder:

    python -m scripts.backtest check     # gaps in the files; computes no predictions or scores
    python -m scripts.backtest tune      # choose the settings on 2019/20-2021/22
    python -m scripts.backtest exam      # score them once on 2022/23-2024/25

    python -m scripts.backtest second-half   # goals and results after half-time, by half-time score

Run the first three in that order. Their results appear on the Model Lab tab. `second-half` can be
run at any time: it only prints, and saves nothing. `tune` and `second-half` never open a file after
2021/22. `exam` writes down its settings before it scores anything, and refuses to run again
with different ones unless you add --different-settings, which the page then shows.

No network requests, and nothing in the app's database or settings is changed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.core import scoring
from app.core.backtest import (
    APP_SETTINGS,
    BASELINE,
    EXAM,
    FIRST_EXTRA,
    GRID,
    LEARNING,
    MAX_HALF_TIME_LEAD,
    MAX_MARGIN,
    MIN_MARGIN,
    TUNING,
    BacktestMatch,
    Settings,
    Source,
    run_history,
    run_market_goals,
    run_model,
    scored_matches,
    sources_for,
)
from app.core.backtest_report import (
    IN_PLAY_RULE,
    MODEL_BASELINE,
    MODEL_TUNED,
    SWITCH_RULE,
    Pool,
    check_season,
    decide,
    decide_in_play,
    in_play_comparison,
    join_runs,
    pick_settings,
    report,
    settings_from_json,
    settings_json,
    tuned_versus_today,
)
from app.core.goals_model import MIN_WEIGHTED_MATCHES, GoalsModelError
from app.core.in_play import DEFAULT_FIRST_HALF_SHARE, MIN_GOALS_FOR_SHARE, adjustment_settings
from app.core.second_half import SecondHalf, measure_second_half
from app.data.backtest_data import imported_seasons, load_matches, missing_files, read_season, season_file
from app.data.backtest_results import (
    RESULTS_PATH,
    BacktestResultsError,
    ExamLocked,
    finish_exam_run,
    load_results,
    save_results,
    start_exam_run,
)
from app.data.football_data import DATA_DIR, LEAGUES, FootballDataError

SOURCES: tuple[Source, ...] = ("pinnacle", "average")


class CannotRun(Exception):
    """Something has to be done first. The message says what."""


# ---------------------------------------------------------------------------
# Doing the work on several cores
# ---------------------------------------------------------------------------

def run_jobs(what: str, jobs: Mapping[Hashable, tuple[Callable, tuple]], workers: int) -> dict[Hashable, Any]:
    """Run every job and say how far along we are. Which core runs what can't change a result."""
    done: dict[Hashable, Any] = {}

    def finished(key: Hashable, value: Any) -> None:
        done[key] = value
        # A line every tenth of the way, whatever the number of jobs.
        if len(done) * 10 // len(jobs) > (len(done) - 1) * 10 // len(jobs):
            print(f"  {what}: {len(done)} of {len(jobs)}", flush=True)

    if workers == 1:
        for key, (function, args) in jobs.items():
            finished(key, function(*args))
        return done
    with ProcessPoolExecutor(workers) as executor:
        futures = {executor.submit(function, *args): key for key, (function, args) in jobs.items()}
        try:
            for future in as_completed(futures):
                finished(futures[future], future.result())
        except BaseException:
            executor.shutdown(cancel_futures=True)    # don't finish hundreds of fits after a failure
            raise
    return done


Leagues = dict[str, list[BacktestMatch]]


def predict(
    leagues: Leagues, seasons: Sequence[str], settings: Sequence[Settings], workers: int
) -> tuple[dict[str, Any], dict[Settings, dict[str, Any]]]:
    """Walk forward through `seasons`: (history per league, model runs per setting and league)."""
    jobs: dict[Hashable, tuple[Callable, tuple]] = {}
    for league, matches in leagues.items():
        jobs[("history", league)] = (run_history, (matches, seasons))
        for s in settings:
            jobs[(s, league)] = (run_model, (matches, seasons, s))
    done = run_jobs("Predicting", jobs, workers)
    return (
        {league: done[("history", league)] for league in leagues},
        {s: {league: done[(s, league)] for league in leagues} for s in settings},
    )


def build_pool(
    leagues: Leagues, seasons: Sequence[str], history: dict[str, Any],
    models: dict[str, dict[str, Any]], workers: int, sources: Sequence[Source] = SOURCES,
) -> Pool:
    scored = {league: scored_matches(matches, seasons) for league, matches in leagues.items()}
    # rho comes from the model with the original settings, whatever the app uses by now.
    goals = run_jobs("Reading closing odds", {
        (league, source): (run_market_goals, (scored[league], source, models[MODEL_BASELINE][league].rho))
        for league in leagues for source in sources
    }, workers)
    return Pool.join([
        Pool(scored[league], history[league], {name: runs[league] for name, runs in models.items()},
             {source: goals[(league, source)] for source in sources})
        for league in leagues
    ])


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------

def load_all(seasons: Sequence[str], data_dir: Path) -> Leagues:
    missing = missing_files(seasons, data_dir)
    if missing:
        raise CannotRun("These files haven't been imported:\n  " + "\n  ".join(missing))
    return {league: load_matches(league, seasons, data_dir) for league in LEAGUES}


def tune(data_dir: Path, results_path: Path, workers: int) -> None:
    results = load_results(results_path)
    leagues = load_all([*LEARNING, *TUNING], data_dir)
    print(f"Trying {len(GRID)} settings on {', '.join(map(season_name, TUNING))}.")
    history, runs = predict(leagues, TUNING, GRID, workers)

    # The same order Pool.join uses: league by league.
    matches = [m for league in leagues for m in scored_matches(leagues[league], TUNING)]
    best, picked = pick_settings(matches, {s: join_runs(list(runs[s].values())) for s in GRID})
    models = {MODEL_BASELINE: runs[BASELINE]} | ({} if best == BASELINE else {MODEL_TUNED: runs[best]})
    pool = build_pool(leagues, TUNING, history, models, workers)

    tuning = {"ran_at": _now().isoformat(), "code": code_version(), **picked, "report": report(pool, TUNING)}
    save_results({**results, "tuning": tuning}, results_path)

    print(f"\nBest of {len(GRID)}: half-life {best.half_life_days:.0f} days, prior SD {best.prior_sd:g}.")
    if best == BASELINE:
        print("Those are the original settings, so the exam has no tuned-against-original comparison.")
    if picked["on_edge"]:
        print("WARNING: the best value is on the edge of the grid, so an even better one may lie outside it.")
    print("The whole grid is on the Model Lab tab.")


def exam(data_dir: Path, results_path: Path, workers: int, force: bool = False) -> None:
    results = load_results(results_path)
    if results["tuning"] is None:
        raise CannotRun("Run `python -m scripts.backtest tune` first: the exam needs settings that are already chosen.")
    tuned = settings_from_json(results["tuning"]["best"])

    extra = [s for s in imported_seasons(data_dir) if s >= FIRST_EXTRA]
    leagues = load_all([*LEARNING, *TUNING, *EXAM, *extra], data_dir)

    # On record before anything is scored, so a run that stops halfway still counts as a look.
    results = start_exam_run(results, locked_settings(tuned), code_version(), _now(), force)
    save_results(results, results_path)

    print(f"Exam on {', '.join(map(season_name, EXAM))}"
          + (f", and separately {', '.join(map(season_name, extra))}." if extra else "."))
    settings = {MODEL_BASELINE: BASELINE} | ({} if tuned == BASELINE else {MODEL_TUNED: tuned})
    history, runs = predict(leagues, [*EXAM, *extra], list(settings.values()), workers)
    pool = build_pool(leagues, [*EXAM, *extra], history, {name: runs[s] for name, s in settings.items()}, workers)

    def part(seasons: Sequence[str]) -> dict[str, Any]:
        own = pool.select(np.array([m.season in seasons for m in pool.matches]))
        return {"tuned_versus_today": tuned_versus_today(own), "in_play": in_play_comparison(own, seasons),
                "report": report(own, seasons)}

    on_exam = part(EXAM)
    comparison = on_exam["tuned_versus_today"]
    # Decided on the exam alone. The newer seasons get the same comparisons but no say in it.
    decision = None if comparison is None else decide(comparison)
    # After the settings, because they decide which goals model has a vote.
    in_play_decision = decide_in_play(on_exam["in_play"], decision)
    outcome = {"today": settings_json(BASELINE), "tuned": settings_json(tuned), **on_exam,
               "decision": decision, "in_play_decision": in_play_decision,
               "extra": part(extra) if extra else None}
    save_results(finish_exam_run(results, outcome, _now()), results_path)

    # Only now that everything is saved: a score seen halfway could tempt you to stop the run.
    print()
    if comparison is None:
        print("The tuned settings are the original settings, so there is nothing to compare.")
    else:
        print_comparison(comparison, str(decision))
    print()
    print_in_play(on_exam["in_play"], in_play_decision)
    print("The results are on the Model Lab tab.")


def print_comparison(comparison: Mapping[str, Any], decision: str) -> None:
    print(f"Tuned settings against the original ones, on all {comparison['count']:,} exam matches (log loss, lower is better):")
    for market, name in (("result", "Match result"), ("over_under", "Over/under 2.5")):
        c = comparison[market]
        print(f"  {name:<15} original {c['today_log_loss']:.4f}   tuned {c['tuned_log_loss']:.4f}   "
              f"tuned - original {interval_text(scoring.Interval(**c['log_loss']), '+.4f')}   {c['verdict'].replace('_', ' ')}")
    print("Conclusion: " + ("SWITCH to the tuned settings." if decision == "switch" else "KEEP the original settings."))
    print("The rule: switch only if match results are clearly better and over/under 2.5 isn't clearly worse.")


FORECAST_NAMES = {
    MODEL_BASELINE: "goals model, original settings", MODEL_TUNED: "goals model, tuned settings",
    "pinnacle": "Pinnacle's closing odds", "average": "market-average closing odds",
}


def print_in_play(comparison: Mapping[str, Any], decided: Mapping[str, Any]) -> None:
    print(f"In-play adjustment for who is ahead, at half-time in {comparison['count']:,} exam matches:")
    for row in comparison["rows"]:
        votes = "votes" if row["forecast"] in decided["voters"] else "no vote"
        print(f"  {FORECAST_NAMES[row['forecast']]} ({votes}): {'passes' if decided['passed'][row['forecast']] else 'fails'}")
        print(f"    log loss {row['log_loss_without']:.4f} without, {row['log_loss_with']:.4f} with; "
              f"with - without {interval_text(scoring.Interval(**row['log_loss']), '+.4f')}   {row['verdict'].replace('_', ' ')}")
        leaders = row["leaders"]
        if leaders is not None:
            print(f"    leaders given {leaders['without']['predicted']:.1%} without, {leaders['with']['predicted']:.1%} with; "
                  f"they won {leaders['won']['value']:.1%}: {'closer' if leaders['closer'] else 'not closer'} with it")
    voters = " and ".join(FORECAST_NAMES[v] for v in decided["voters"])
    print("Conclusion: " + ("TURN ON the adjustment." if decided["decision"] == "turn_on" else "KEEP the adjustment OFF."))
    print(f"Voted: {voters}. The goals model with a vote is the one the app will use after the settings decision.")
    print("The rule: turn it on only if, for both, the leaders' chance gets closer to the share that won")
    print("and the log loss isn't clearly worse. Only half-time was tested.")


def original_settings_name() -> str:
    """The app's settings, for as long as it still uses the original ones."""
    return "the app's settings" if APP_SETTINGS == BASELINE else "the original settings"


def second_half(data_dir: Path, workers: int) -> None:
    """Measure second-half goals by half-time state on the tuning seasons.

    It isn't told where the results file is, so it can't change it."""
    leagues = load_all([*LEARNING, *TUNING], data_dir)
    print(f"Second-half goals on {', '.join(map(season_name, TUNING))}, with {original_settings_name()}.")
    history, runs = predict(leagues, TUNING, [BASELINE], workers)
    pool = build_pool(leagues, TUNING, history, {MODEL_BASELINE: runs[BASELINE]}, workers, sources=("pinnacle",))
    print_second_half(measure_second_half(pool, TUNING))


def print_second_half(found: SecondHalf) -> None:
    left_out = ", ".join(f"{n} {reason.replace('_', ' ')}" for reason, n in found.dropped.items())
    print(f"\n{found.matches:,} matches, the same for both sources. Left out: {left_out or 'none'}.")
    print("Each team is grouped by its own half-time score. Brackets are 95% intervals, for ratios and")
    print("differences from redrawing weeks.")
    print("'All teams' checks the first-half share. 'Level' is no clean control: if leaders slow down, it rises.")

    def compared(ratio: scoring.Interval | None) -> str:
        return "" if ratio is None else interval_text(ratio, ".3f")

    names = {MODEL_BASELINE: f"GOALS MODEL ({original_settings_name().removeprefix('the ')})", "pinnacle": "PINNACLE'S CLOSING ODDS"}
    for source, result in found.sources.items():
        print(f"\n{names[source]}")
        print(f"  {'At half-time':<14}{'Team-matches':>13}{'Predicted':>11}{'Actual':>8}   "
              f"{'Actual / predicted':<23}{'Compared with level'}")
        for r in result.rows:
            print(f"  {r.group:<14}{r.team_matches:>13,}{r.predicted:>11.1f}{r.actual:>8,}   "
                  f"{interval_text(r.ratio, '.3f'):<23}{compared(r.versus_level)}")
        for title, column in (("Actual / predicted, per season", "ratio"), ("Compared with level, per season", "versus_level")):
            print(f"\n  {title}")
            print(f"  {'':<14}" + "".join(f"{season_name(s):<23}" for s in result.by_season))
            for same_group in zip(*result.by_season.values()):
                if getattr(same_group[0], column) is not None:
                    print(f"  {same_group[0].group:<14}"
                          + "".join(f"{compared(getattr(r, column)):<23}" for r in same_group))

    print_leaders(found, names)
    print_level(found, names)


def print_leaders(found: SecondHalf, names: Mapping[str, str]) -> None:
    print("\nTEAMS LEADING AT HALF-TIME")
    print("  Adjusted = each team's remaining goals multiplied by its group's actual / predicted ratio above.")
    print("  SAME MATCHES, SO FLATTERING: it only shows whether this explanation is big enough.")
    leaders = [(names[source], label, row) for source, result in found.sources.items()
               for label, row in (("without an adjustment", result.leaders),
                                  ("adjusted (same matches, so flattering)", result.leaders_adjusted)) if row]
    if not leaders:
        print("  No team led at half-time.")
        return
    first = leaders[0][2]
    print(f"  {first['count']:,} matches with a leader. They won {interval_text(scoring.Interval(**first['won']), '.1%')}.\n")
    print(f"  {'Pre-match goals from':<30}{'Chance':<40}{'Average given':>13}   Given - won, in points")
    for name, label, row in leaders:
        print(f"  {name:<30}{label:<40}{row['predicted']:>13.1%}   {points_text(scoring.Interval(**row['difference']))}")

    print("\nWHAT BECAME OF THOSE LEADS")
    print("  Results are for the team that led. Differences are given - happened, in points: a minus means")
    print("  it happened more often than the chance given.")
    for source, result in found.sources.items():
        print(f"\n  {names[source]}")
        print(f"  {'':<40}{'Without an adjustment':<31}{'Adjusted (same matches, so flattering)'}")
        print(f"  {'Lead':<13}{'Matches':>8}  {'Result':<7}{'Happened':>8}  " + f"{'Given':>6}   {'Difference':<22}" * 2)
        for row in result.leads:
            print(f"  {row.lead:<13}{row.matches:>8,}  {row.result:<7}{row.given.happened:>8.1%}  "
                  + "".join(f"{c.given:>6.1%}   {points_text(c.difference):<22}" for c in (row.given, row.adjusted)))


def print_level(found: SecondHalf, names: Mapping[str, str]) -> None:
    print("\nMATCHES LEVEL AT HALF-TIME")
    print("  Goals are both teams' after half-time. Chances of a draw at full time are without an adjustment.")
    for source, result in found.sources.items():
        print(f"\n  {names[source]}")
        print(f"  {'At half-time':<14}{'Matches':>8}{'Predicted':>11}{'Actual':>8}   {'Actual / predicted':<23}"
              f"{'Draw given':>10}{'Happened':>10}   Given - happened, in points")
        for row in result.level:
            draw = "" if row.draw is None else (
                f"{row.draw.given:>10.1%}{row.draw.happened:>10.1%}   {points_text(row.draw.difference)}")
            print(f"  {row.score:<14}{row.matches:>8,}{row.predicted:>11.1f}{row.actual:>8,}   "
                  f"{interval_text(row.ratio, '.3f'):<23}{draw}")


def check(data_dir: Path) -> None:
    """Counts of gaps in the files. No predictions, scores or outcome frequencies."""
    print("Per market: missing / unreadable / odd margin. Odds a season isn't compared with are shown as -.")
    print(f"An odd margin is outside {MIN_MARGIN:.0%} to {MAX_MARGIN:.0%}. 'Lost' is the most any comparison would drop.\n")
    print(f"{'Season':<8} {'League':<15} {'Matches':>7} {'No HT':>6} {'Pinn 1X2':>10} {'Pinn O/U':>10} {'Avg 1X2':>10} {'Avg O/U':>10} {'Lost':>6}")
    flagged = []
    seasons = sorted({*LEARNING, *TUNING, *EXAM, *imported_seasons(data_dir)})
    missing = missing_files(seasons, data_dir)
    for season in seasons:
        for league, name in LEAGUES.items():
            if f"{season}/{league}.csv" in missing:
                continue
            c = check_season(read_season(season_file(league, season, data_dir), season), season)
            cells = []
            for source in SOURCES:
                for market in ("result", "over_under"):
                    problems = c["prices"].get(f"{source}_{market}")
                    cells.append("-" if problems is None else
                                 " / ".join(str(problems.get(p, 0)) for p in ("missing", "unreadable", "margin")))
            lost = max(c["lost"].values())
            print(f"{season_name(season):<8} {name:<15} {c['matches']:>7} {c['half_time_missing']:>6} "
                  + " ".join(f"{text:>10}" for text in cells) + f" {lost:>6.1%}")
            if c["flagged"]:
                flagged.append(f"{season_name(season)} {name}: "
                               + (", ".join(f"{k} {v:.1%}" for k, v in c["lost"].items() if v) or "no matches"))
    print()
    print("\n".join(["Would lose more than 5% of their matches:", *(f"  {f}" for f in flagged)]) if flagged
          else "No league and season would lose more than 5% of its matches.")
    if missing:
        print("Not imported: " + ", ".join(missing))


# ---------------------------------------------------------------------------
# Details
# ---------------------------------------------------------------------------

def locked_settings(tuned: Settings) -> dict[str, Any]:
    """Everything that is a choice and could move a score."""
    return {
        "today": settings_json(BASELINE),
        "tuned": settings_json(tuned),
        "fixed": {
            "exam_seasons": list(EXAM),
            "min_weighted_matches": MIN_WEIGHTED_MATCHES,
            "first_half_share": [DEFAULT_FIRST_HALF_SHARE, MIN_GOALS_FOR_SHARE],
            "margins": [MIN_MARGIN, MAX_MARGIN],
            "max_half_time_lead": MAX_HALF_TIME_LEAD,
            "sources": {s: list(sources_for(s)) for s in (*EXAM, FIRST_EXTRA)},
            "bootstrap": [scoring.RESAMPLES, scoring.SEED],
            "switch_rule": SWITCH_RULE,
            # Not whether the app has it switched on: the exam scores both either way.
            "in_play_adjustment": {**adjustment_settings(), "rule": IN_PLAY_RULE},
        },
    }


def code_version() -> dict[str, Any]:
    """The lock compares settings, not code. Recording the commit at least makes a change to the
    model between two runs visible."""
    backend = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=backend, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "uncommitted_changes": bool(git("status", "--porcelain", "--", "app", "scripts"))}
    except (OSError, subprocess.CalledProcessError):    # no git, or a copy without its history
        return {"commit": None, "uncommitted_changes": None}


def interval_text(i: scoring.Interval, number: str) -> str:
    """"0.93 (0.88 to 0.98)", or only the value where there is no interval."""
    if i.value is None:
        return "-"
    return f"{i.value:{number}}" + ("" if i.low is None else f" ({i.low:{number}} to {i.high:{number}})")


def points_text(share: scoring.Interval) -> str:
    """A difference between two shares, in percentage points: "+4.0 (+2.8 to +5.3)"."""
    in_points = (None if x is None else 100 * x for x in (share.value, share.low, share.high))
    return interval_text(scoring.Interval(*in_points), "+.1f")


def season_name(code: str) -> str:
    return f"20{code[:2]}/{code[2:]}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def main(argv: Sequence[str] | None = None, data_dir: Path = DATA_DIR, results_path: Path = RESULTS_PATH) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.backtest", description="Score the goals model on past seasons.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="count gaps in the files; no predictions or scores")
    # Two cores stay free, so the computer remains usable meanwhile.
    default_workers = max(1, (os.cpu_count() or 1) - 2)
    for name, text in (("tune", "choose the settings on the tuning seasons"), ("exam", "score them on the exam seasons"),
                       ("second-half", "goals and results after half-time by half-time score; saves nothing")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--workers", type=int, default=default_workers, help="processes to use (default: %(default)s)")
        if name == "exam":
            command.add_argument("--different-settings", action="store_true",
                                 help="run again although the settings changed; the page will show it")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            check(data_dir)
        elif args.command == "tune":
            tune(data_dir, results_path, max(1, args.workers))
        elif args.command == "second-half":
            second_half(data_dir, max(1, args.workers))
        else:
            exam(data_dir, results_path, max(1, args.workers), args.different_settings)
    except ExamLocked as exc:
        print(f"Refused. {exc} Running it until it looks good would make it worthless.\n"
              "If you have a good reason, add --different-settings; the Model Lab page will show that you did.")
        return 1
    except (CannotRun, FootballDataError, BacktestResultsError, GoalsModelError, scoring.ScoringError) as exc:
        print(f"Stopped. {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
