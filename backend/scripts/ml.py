"""Do shots, shots on target and corners predict goals better than past scores? Run from backend/:

    python -m scripts.ml choose     # try the models on 2019/20-2024/25 and save the best one
    python -m scripts.ml test       # score that one ONCE on 2025/26 and later

`choose` never opens a file after 2024/25, and can be run as often as you like. Its numbers are
flattering, because the same matches pick the model and score it.

`test` can only be used once. It writes down its settings and its last match before it scores
anything. After that it refuses other settings (unless you add --different-settings, which stays on
record), and a rerun scores the same matches, never newer ones. If it crashes, just run it again.

No network requests. The app, its database and the backtest's results are left alone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from app.core import scoring
from app.core.backtest import BASELINE, EXAM, FIRST_EXTRA, LEARNING, TUNING, run_history, run_model
from app.core.goals_model import GoalsModelError
from app.core.ml_model import (
    INPUTS,
    RATINGS_ONLY,
    SHOT_INPUTS,
    Candidate,
    Rows,
    candidates,
    fixed_settings,
    more_goals,
    run_candidate,
    score_tables,
)
from app.core.ml_report import (
    GOALS_MODEL,
    MARKETS,
    TEST_RULE,
    compare,
    conclusion,
    difference,
    pick,
    precision,
)
from app.core.shot_ratings import ShotRatingsError, run_shot_ratings
from app.data.backtest_data import imported_seasons
from app.data.backtest_results import ExamLocked
from app.data.football_data import DATA_DIR, FootballDataError
from app.data.match_stats_data import load_match_stats
from app.data.ml_results import (
    ML_RESULTS_PATH,
    MLResultsError,
    finish_test_run,
    load_results,
    matches_differ,
    save_results,
    scope_of,
    start_test_run,
    tested_scope,
    within_scope,
)
from scripts.backtest import CannotRun, Leagues, _now, code_version, interval_text, load_all, run_jobs, season_name

BUILDING = (*TUNING, *EXAM)    # used before, by the backtest; now for building and choosing
LIBRARY = "scikit-learn"

NAMES = {
    GOALS_MODEL: "Goals model", "regression": "Regression with shots", "no_shots": "Regression without shots",
    "boosting": "Boosting with shots", "pinnacle": "Pinnacle, closing", "average": "Market average, closing",
}
MARKET_NAMES = {"result": "Match result", "over_under": "Over/under 2.5"}


def library_version() -> str:
    return version(LIBRARY)


# ---------------------------------------------------------------------------
# From files to forecasts
# ---------------------------------------------------------------------------

def build_rows(leagues: Leagues, half_lives: Collection[int], data_dir: Path, workers: int) -> Rows:
    """Every match after the first season, with everything known before it."""
    rated = sorted({m.season for matches in leagues.values() for m in matches} - {RATINGS_ONLY})
    jobs: dict[Hashable, tuple[Callable, tuple]] = {}
    for league, matches in leagues.items():
        # The league's own seasons: one that hasn't kicked off yet has no file for the newest.
        stats = load_match_stats(league, sorted({m.season for m in matches}), data_dir)
        # The slowest first, so no core is left alone with a long job at the end.
        for h in half_lives:
            jobs[(h, league)] = (run_shot_ratings, (matches, stats, rated, h))
        jobs[(GOALS_MODEL, league)] = (run_model, (matches, rated, BASELINE))
        jobs[("history", league)] = (run_history, (matches, rated))
    done = run_jobs("Rating teams", jobs, workers)
    return Rows.join([
        Rows.of_league(matches, rated, done[(GOALS_MODEL, league)], done[("history", league)],
                       {h: done[(h, league)] for h in half_lives})
        for league, matches in leagues.items()
    ])


def forecasts(rows: Rows, seasons: Sequence[str], tried: Sequence[Candidate], workers: int) -> dict[Candidate, Any]:
    done = run_jobs("Training", {c: (run_candidate, (rows, seasons, c)) for c in tried}, workers)
    # Back in their own order: jobs finish in any order, and the first of two equal scores wins.
    return {c: done[c] for c in tried}


def goals_model_table(rows: Rows, scored: np.ndarray) -> np.ndarray:
    return score_tables(*rows.model_goals[scored].T, rows.rho[scored])


# ---------------------------------------------------------------------------
# choose
# ---------------------------------------------------------------------------

def choose(data_dir: Path, results_path: Path, workers: int) -> None:
    results = load_results(results_path)
    leagues = load_all([*LEARNING, *BUILDING], data_dir)
    tried = candidates()
    print(f"Trying {len(tried)} models on {season_name(BUILDING[0])} to {season_name(BUILDING[-1])}.")
    # The half-lives that the candidates need, each once and in their order.
    rows = build_rows(leagues, list(dict.fromkeys(c.half_life for c in tried if c.half_life)), data_dir, workers)
    runs = forecasts(rows, BUILDING, tried, workers)

    scored = rows.in_seasons(BUILDING)
    matches = [m for m, s in zip(rows.matches, scored) if s]
    best, chosen, picked = pick(matches, {c: run.forecast.table for c, run in runs.items()})

    tables = {GOALS_MODEL: goals_model_table(rows, scored),
              **{kind: runs[best[kind]].forecast.table for kind in ("no_shots", "regression", "boosting")}}
    pairs = [("regression", "no_shots"), ("boosting", "regression"),
             *((kind, GOALS_MODEL) for kind in ("no_shots", "regression", "boosting")),
             *((name, "pinnacle") for name in (chosen.kind, GOALS_MODEL))]
    comparison = compare(matches, tables, pairs, "pinnacle")
    # On every match, because that's what the test does.
    gain = compare(matches, tables, [(chosen.kind, GOALS_MODEL)])
    on_results = difference(gain, "result", chosen.kind, GOALS_MODEL)
    could_show = precision(on_results, len(matches))
    weights = runs[best["regression"]].weights

    choice = {
        "ran_at": _now().isoformat(), "code": code_version(), "library_version": library_version(),
        "settings": fixed_settings(), "seasons": list(BUILDING),
        "chosen": chosen.to_json(), "no_shots": best["no_shots"].to_json(),
        **picked, "comparison": comparison, "gain": gain, "precision": could_show, "weights": weights,
    }
    save_results({**results, "choice": choice}, results_path)

    print_candidates(picked, chosen)
    print_edges(picked["on_edge"], best)
    print("\nTHE BEST OF EACH, ON THE SAME MATCHES")
    print("  Flattering: these matches also picked the models, except for the goals model and Pinnacle.")
    print_comparison(comparison)
    print_weights(weights)
    print_precision(on_results, len(matches), could_show, chosen)
    print(f"\nSaved in {results_path.name}. Nothing in the app changes.")
    if results["test_runs"]:
        print("The test has already been run. If this choice differs from the one it used, it will refuse to run again.")


def describe(c: Candidate) -> str:
    parts = [NAMES[c.kind]]
    if c.half_life is not None:
        parts.append(f"half-life {c.half_life} days")
    parts.append(f"{c.trees} trees with {c.leaves} leaves" if c.kind == "boosting" else f"strength {c.alpha:g}")
    return ", ".join(parts)


def print_candidates(picked: Mapping[str, Any], chosen: Candidate) -> None:
    print(f"\nEVERY MODEL TRIED, on {picked['count']:,} matches (log loss, lower is better)")
    print(f"  {'':<66}{'Result':>8}{'O/U 2.5':>9}{'Sum':>8}")
    for row in picked["candidates"]:
        candidate = Candidate(**{k: row[k] for k in chosen.to_json()})
        print(f"  {describe(candidate):<66}{row['result']:>8.4f}{row['over_under']:>9.4f}{row['total']:>8.4f}"
              + ("   best of its kind" if row["best_of_kind"] else ""))
    against = interval_text(scoring.Interval(**picked["boosting_versus_regression"]), "+.4f")
    print(f"\nChosen: {describe(chosen)}.")
    print(f"Boosting - regression, sum of both: {against}. Boosting is chosen only if that's all below 0.")


def print_edges(on_edge: Mapping[str, Sequence[str]], best: Mapping[Any, Candidate]) -> None:
    words = {"half_life": "half-life", "alpha": "strength", "trees": "number of trees"}
    for kind, names in on_edge.items():
        if names:
            print(f"WARNING: {describe(best[kind])}: the {' and the '.join(words[n] for n in names)} "
                  f"{'is' if len(names) == 1 else 'are'} on the edge of the range, so an even better one may lie outside it.")


def print_comparison(comparison: Mapping[str, Any]) -> None:
    print(f"  {'Log loss (lower is better)':<52}" + "".join(f"{MARKET_NAMES[m]:<30}" for m in MARKETS))
    for name in comparison["result"]["log_loss"]:
        print(f"  {NAMES[name]:<52}" + "".join(f"{_number(comparison[m]['log_loss'].get(name)):<30}" for m in MARKETS))
    print(f"  {'Matches':<52}" + "".join(f"{comparison[m]['count']:<30,}" for m in MARKETS))
    print(f"  {'Differences (below 0 favours the first)':<52}")
    for i, d in enumerate(comparison["result"]["differences"]):
        cells = []
        for m in MARKETS:
            found = comparison[m]["differences"]
            cells.append(interval_text(scoring.Interval(**found[i]["log_loss"]), "+.4f") if found else "-")
        print(f"  {NAMES[d['forecast']] + ' - ' + NAMES[d['versus']].lower():<52}" + "".join(f"{c:<30}" for c in cells))


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def print_weights(weights: Mapping[str, float]) -> None:
    def goes_with(names: Collection[str]) -> str:
        share = more_goals(weights, names)
        return f"{abs(share):.1%} {'more' if share >= 0 else 'fewer'} goals"

    shots = [INPUTS[i] for i in SHOT_INPUTS]
    print("\nWHAT THE REGRESSION WITH SHOTS LEARNED, from its last month of training")
    print("  Each line is with everything else the same.")
    for text, names in (("expected goals from the goals model", [INPUTS[0]]), ("expected shots", shots[:1]),
                        ("expected shots on target", shots[1:2]), ("expected corners", shots[2:]), ("of all three at once", shots)):
        print(f"  10% more {text} goes with {goes_with(names)}")
    at_home = float(np.expm1(weights["at home"]))
    print(f"  Playing at home goes with {abs(at_home):.1%} {'more' if at_home >= 0 else 'fewer'} goals, on top of what the goals model counts")
    for text, name in (("a team's own history", "log history"), ("its opponent's history", "log opponent history")):
        change = float(np.expm1(weights[name] * np.log((1 + 40) / (1 + 10))))
        print(f"  40 weighted matches of {text} instead of 10 goes with {abs(change):.1%} {'more' if change >= 0 else 'fewer'} goals")
    print("  Shots, shots on target and corners rise and fall together, so the split between them is shaky. One can")
    print("  even come out negative without being bad for a team. The line with all three is the one to trust.")


def print_precision(gain: scoring.Interval, count: int, could_show: Sequence[Mapping[str, Any]], chosen: Candidate) -> None:
    print("\nWHAT THE TEST COULD SHOW")
    print(f"  {NAMES[chosen.kind]} - goals model, match results, on all {count:,} matches: {interval_text(gain, '+.4f')}")
    print("  This gain is flattering, because these seasons also picked the model. The true one is probably smaller.")
    if not could_show:
        print("  There are too few weeks to say how precise the test would be.")
        return
    for row in could_show:
        print(f"  With {row['matches']:,} matches: precise to about ±{row['margin']:.4f}. A true difference as large as this one "
              f"would come out as \"clearly better\" about {row['chance']:.0%} of the time.")
    print("  So \"keep\" would mean that no gain was shown, not that shots don't help. To switch, over/under 2.5 also")
    print("  mustn't be clearly worse.")


# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------

def locked_settings(choice: Mapping[str, Any]) -> dict[str, Any]:
    settings = {
        "chosen": choice["chosen"], "no_shots": choice["no_shots"], "fixed": fixed_settings(),
        "rule": TEST_RULE, "bootstrap": [scoring.RESAMPLES, scoring.SEED], "library_version": library_version(),
    }
    return _as_saved(settings)


def _as_saved(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The way it comes back from the file (tuples become lists), so that equal settings compare equal."""
    return json.loads(json.dumps(settings))


def test(data_dir: Path, results_path: Path, workers: int, force: bool = False) -> None:
    results = load_results(results_path)
    choice = results["choice"]
    if choice is None:
        raise CannotRun("Run `python -m scripts.ml choose` first: the test needs a model that is already chosen.")
    # Everything that could stop the test comes before the first test file is opened.
    needed, installed = choice["library_version"], library_version()
    if installed != needed:
        raise CannotRun(f"`choose` used {LIBRARY} {needed}, but {installed} is installed, which could train slightly different\n"
                        f"models. No test file was opened. Install the right one first:\n  pip install {LIBRARY}=={needed}")
    if choice["settings"] != _as_saved(fixed_settings()):
        raise CannotRun("The model's fixed settings have changed since `choose` ran. Run `python -m scripts.ml choose` again.")
    started = start_test_run(results, locked_settings(choice), code_version(), _now(), force)

    scope = tested_scope(results)
    seasons = scope["seasons"] if scope else [s for s in imported_seasons(data_dir) if s >= FIRST_EXTRA]
    if not seasons:
        raise CannotRun(f"There are no files from {season_name(FIRST_EXTRA)} or later.")
    leagues = load_all([*LEARNING, *BUILDING, *seasons], data_dir)
    if scope is None:
        if not any(m.season >= FIRST_EXTRA for matches in leagues.values() for m in matches):
            raise CannotRun(f"No match from {season_name(FIRST_EXTRA)} or later has been played.")
        scope = scope_of(leagues)
    changed = matches_differ(leagues, scope)
    if changed and not force:
        raise ExamLocked("The files no longer hold the same matches as in the first run: " + "; ".join(changed) + ".")
    leagues = within_scope(leagues, scope)

    # On record before anything is scored. If the run stops halfway, the next one uses this scope.
    started["test_runs"][-1] |= {"scope": scope, "different_matches": bool(changed)}
    save_results(started, results_path)

    chosen, no_shots = Candidate.from_json(choice["chosen"]), Candidate.from_json(choice["no_shots"])
    print(f"Testing on {', '.join(map(season_name, scope['seasons']))}, up to {scope['last_match']}: {describe(chosen)}.")
    if results["test_runs"]:
        print("The same matches as in the first run. Newer ones in the files are left out.")
    rows = build_rows(leagues, [chosen.half_life], data_dir, workers)
    runs = forecasts(rows, scope["seasons"], [chosen, no_shots], workers)
    scored = rows.in_seasons(scope["seasons"])
    matches = [m for m, s in zip(rows.matches, scored) if s]
    tables = {GOALS_MODEL: goals_model_table(rows, scored), "no_shots": runs[no_shots].forecast.table,
              chosen.kind: runs[chosen].forecast.table}

    def part(wanted: Collection[str]) -> dict[str, Any]:
        keep = np.array([m.season in wanted for m in matches])
        own, own_tables = [m for m, k in zip(matches, keep) if k], {name: t[keep] for name, t in tables.items()}
        models = [(chosen.kind, GOALS_MODEL), (chosen.kind, "no_shots"), ("no_shots", GOALS_MODEL)]
        return {"every_match": compare(own, own_tables, models),
                "with_odds": compare(own, own_tables, [(chosen.kind, "average"), (GOALS_MODEL, "average")], "average")}

    everything = part(scope["seasons"])
    decision = conclusion(everything["every_match"], chosen.kind)
    outcome = {"chosen": chosen.to_json(), "last_match": scope["last_match"], "decision": decision, **everything,
               "seasons": {s: part([s]) for s in scope["seasons"]}}
    save_results(finish_test_run(started, outcome, _now()), results_path)

    # Only now that everything is saved: a number seen halfway could tempt you to stop the run.
    print_test(outcome, chosen)


def print_test(outcome: Mapping[str, Any], chosen: Candidate) -> None:
    print("\nALL TEST MATCHES. The first difference decides, the rest is for information.")
    print_comparison(outcome["every_match"])
    print("\nTHE SAME, on matches with complete market-average odds")
    print_comparison(outcome["with_odds"])
    if len(outcome["seasons"]) > 1:
        for season, part in outcome["seasons"].items():
            print(f"\n{season_name(season)} ONLY, for information")
            print_comparison(part["every_match"])
            print("  With complete market-average odds:")
            print_comparison(part["with_odds"])
    print("\nConclusion: " + (f"SWITCH to {NAMES[chosen.kind].lower()}." if outcome["decision"] == "switch" else "KEEP the goals model."))
    print("The rule: switch only if match results are clearly better than the goals model's (the whole interval is")
    print("below 0) and over/under 2.5 isn't clearly worse (its whole interval isn't above 0).")
    if outcome["decision"] == "keep":
        print("\"Keep\" means that no clear gain was shown. It doesn't show that shots don't help.")
    print(f"The last match scored was on {outcome['last_match']}. Only later matches are still unused.")


# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, data_dir: Path = DATA_DIR, results_path: Path = ML_RESULTS_PATH) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.ml", description="Do shots predict goals better than past scores?")
    commands = parser.add_subparsers(dest="command", required=True)
    # Two cores stay free, so the computer remains usable meanwhile.
    default_workers = max(1, (os.cpu_count() or 1) - 2)
    for name, text in (("choose", "try the models on the building seasons and save the best one"),
                       ("test", "score the chosen model once on 2025/26 and later")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--workers", type=int, default=default_workers, help="processes to use (default: %(default)s)")
        if name == "test":
            command.add_argument("--different-settings", action="store_true",
                                 help="run again although the settings or the files changed; it stays on record")
    args = parser.parse_args(argv)
    try:
        if args.command == "choose":
            choose(data_dir, results_path, max(1, args.workers))
        else:
            test(data_dir, results_path, max(1, args.workers), args.different_settings)
    except ExamLocked as exc:
        reason = str(exc).replace("The exam has already", "The test has already")
        print(f"Refused. {reason} Testing until it looks good would make the test worthless.\n"
              "If you have a good reason, add --different-settings; it will stay on record.")
        return 1
    except (CannotRun, FootballDataError, MLResultsError, GoalsModelError, ShotRatingsError, scoring.ScoringError) as exc:
        print(f"Stopped. {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
