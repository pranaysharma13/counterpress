"""Backtest, part 2: pool the leagues, keep score, and return totals ready to save as JSON.

SAME MATCHES FOR EVERYONE. A forecast that skips the hard matches would look good for the wrong
reason. So each comparison first decides which matches count (`usable`), then scores every
forecast on exactly those, and reports how many were left out and why.

  - Comparisons with a market need complete closing odds from every source in the table.
  - Comparisons between settings need no odds, so they use every match.

Only totals leave this module: no match, no price and no team rating.

Pure logic: no database, no web, no files.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, TypeVar

import numpy as np

from app.core.backtest import (
    AWAY,
    DRAW,
    GRID_DECAYS,
    GRID_PRIOR_SDS,
    HOME,
    BASELINE,
    BacktestMatch,
    HistoryRun,
    Market,
    MarketGoals,
    ModelRun,
    Settings,
    Source,
    half_time_forecast,
    sources_for,
)
from app.core.goals_model import MIN_WEIGHTED_MATCHES
from app.core.scoring import Interval, WeekBootstrap, brier_scores, calibration, gap_closed, log_losses, wilson

NAIVE = "naive"
# How the model rows are named in the results: with the original settings, and with tuned ones.
# In the results file the original settings are called "today", from when the app still used them.
# Files that were already saved use that name, so it stays.
MODEL_BASELINE, MODEL_TUNED = "model_today", "model_tuned"

# `check` flags a league and season that would lose more than this share of its matches.
MAX_LOST = 0.05

Arrays = TypeVar("Arrays", HistoryRun, ModelRun, MarketGoals)


def _each(run: Arrays, change: Any) -> Arrays:
    return type(run)(**{f.name: change(getattr(run, f.name)) for f in fields(run)})


def join_runs(runs: Sequence[Arrays]) -> Arrays:
    """The leagues' arrays one after the other."""
    first = runs[0]
    return type(first)(**{f.name: np.concatenate([getattr(r, f.name) for r in runs]) for f in fields(first)})


@dataclass(frozen=True)
class Pool:
    """Matches and every forecast of them, row by row in the same order."""

    matches: list[BacktestMatch]
    history: HistoryRun
    models: dict[str, ModelRun]             # MODEL_BASELINE and, if different, MODEL_TUNED
    goals: dict[Source, MarketGoals]        # the pre-match goals behind each source's odds

    @staticmethod
    def join(leagues: Sequence[Pool]) -> Pool:
        return Pool(
            [m for p in leagues for m in p.matches],
            join_runs([p.history for p in leagues]),
            {name: join_runs([p.models[name] for p in leagues]) for name in leagues[0].models},
            {source: join_runs([p.goals[source] for p in leagues]) for source in leagues[0].goals},
        )

    def select(self, keep: np.ndarray) -> Pool:
        def cut(run: Arrays) -> Arrays:
            return _each(run, lambda values: values[keep])
        return Pool(
            [m for m, k in zip(self.matches, keep) if k],
            cut(self.history),
            {name: cut(run) for name, run in self.models.items()},
            {source: cut(run) for source, run in self.goals.items()},
        )

    @property
    def outcomes(self) -> np.ndarray:
        return np.array([m.outcome for m in self.matches], dtype=int)

    @property
    def over(self) -> np.ndarray:
        return np.array([m.is_over for m in self.matches], dtype=bool)

    def bootstrap(self) -> WeekBootstrap:
        return WeekBootstrap([m.result.day for m in self.matches])


# ---------------------------------------------------------------------------
# Which matches count
# ---------------------------------------------------------------------------

def usable(
    matches: Sequence[BacktestMatch], sources: Sequence[Source], market: Market, half_time: bool = False
) -> tuple[np.ndarray, dict[str, int]]:
    """(keep or not per match, how many were dropped for each reason).

    A match counts under the first reason found, so the reasons add up to the number dropped.
    """
    def problem(m: BacktestMatch) -> str | None:
        if half_time and m.half_time is None:
            return "half_time_missing"
        return next((f"{s}_{p}" for s in sources if (p := m.price(s, market).problem)), None)

    problems = [problem(m) for m in matches]
    return np.array([p is None for p in problems], dtype=bool), dict(Counter(p for p in problems if p))


def check_season(matches: Sequence[BacktestMatch], season: str) -> dict[str, Any]:
    """Counts of gaps in one league's season. No predictions, no results, no scores."""
    sources = sources_for(season)
    prices = {
        f"{source}_{market}": dict(Counter(p for m in matches if (p := m.price(source, market).problem)))
        for source in sources for market in ("result", "over_under")
    }
    # What each comparison would lose. A learning season isn't scored, but a missing half-time
    # score there still means a little less to learn from.
    lost = {
        "1X2": usable(matches, sources, "result")[1],
        "over/under": usable(matches, sources, "over_under")[1],
        "half-time": usable(matches, sources, "result", half_time=True)[1],
    }
    shares = {name: sum(reasons.values()) / max(1, len(matches)) for name, reasons in lost.items()}
    return {
        "matches": len(matches),
        "half_time_missing": sum(m.half_time is None for m in matches),
        "prices": prices,
        "lost": shares,
        "flagged": not matches or max(shares.values()) > MAX_LOST,
    }


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

def _two_way(over: np.ndarray) -> np.ndarray:
    return np.column_stack([over, 1 - over])


def scoreboard(
    forecasts: Mapping[str, np.ndarray], outcomes: np.ndarray, sources: Sequence[Source],
    bootstrap: WeekBootstrap, dropped: dict[str, int],
) -> dict[str, Any]:
    """Every forecast scored on the same matches, and how far each model is from the others."""
    board: dict[str, Any] = {"count": len(outcomes), "dropped": dropped, "rows": [], "differences": []}
    if len(outcomes) == 0:
        return board
    losses = {name: log_losses(probs, outcomes) for name, probs in forecasts.items()}
    briers = {name: brier_scores(probs, outcomes) for name, probs in forecasts.items()}
    models = [name for name in forecasts if name in (MODEL_BASELINE, MODEL_TUNED)]
    # Pinnacle is the sharpest price we have, so it sets the gap wherever it can be used.
    reference = sources[0]
    for name in forecasts:
        gap = gap_closed(losses[NAIVE], losses[name], losses[reference], bootstrap) if name in models else None
        board["rows"].append({
            "forecast": name, "log_loss": float(losses[name].mean()), "brier": float(briers[name].mean()),
            "gap_closed": None if gap is None or losses[NAIVE].sum() <= losses[reference].sum() else asdict(gap),
        })
    board["gap_reference"] = reference
    for name in models:
        for other in (NAIVE, *sources):
            board["differences"].append({
                "forecast": name, "versus": other,
                "log_loss": asdict(bootstrap.mean(losses[name] - losses[other])),
                "brier": asdict(bootstrap.mean(briers[name] - briers[other])),
            })
    return board


def _calibration(forecasts: Mapping[str, np.ndarray], columns: Mapping[str, int], outcomes: np.ndarray) -> list[dict]:
    return [
        {"forecast": name, "outcome": label, "bins": [asdict(b) for b in calibration(probs[:, k], outcomes == k)]}
        for label, k in columns.items() for name, probs in forecasts.items() if name != NAIVE and len(outcomes)
    ]


def half_time_forecasts(
    lam: np.ndarray, mu: np.ndarray, matches: Sequence[BacktestMatch], first_half_share: np.ndarray, *, adjust: bool
) -> np.ndarray:
    return np.array([
        half_time_forecast(a, b, m.half_time, s, adjust=adjust)
        for a, b, m, s in zip(lam, mu, matches, first_half_share) if m.half_time is not None
    ]).reshape(-1, 3)


def leader_rows(matches: Sequence[BacktestMatch], forecasts: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Teams leading at half-time: were they given the right chance of winning? Every match must
    have a half-time score. Empty if nobody led."""
    lead = np.array([m.half_time[0] - m.half_time[1] for m in matches if m.half_time is not None])
    ahead = lead != 0
    if not ahead.any():
        return []
    leader = np.where(lead > 0, HOME, AWAY)
    won = (np.array([m.outcome for m in matches]) == leader)[ahead]
    bootstrap = WeekBootstrap([m.result.day for m, a in zip(matches, ahead) if a])
    low, high = wilson(int(won.sum()), len(won))
    rows = []
    for name, probs in forecasts.items():
        given = probs[np.arange(len(probs)), leader][ahead]
        rows.append({
            "forecast": name, "count": len(won), "predicted": float(given.mean()),
            "won": {"value": float(won.mean()), "low": low, "high": high},
            "difference": asdict(bootstrap.mean(given - won)),
        })
    return rows


def _half_time(pool: Pool, sources: Sequence[Source]) -> dict[str, Any]:
    keep, dropped = usable(pool.matches, sources, "result", half_time=True)
    p = pool.select(keep)
    h = p.history

    def from_goals(lam: np.ndarray, mu: np.ndarray) -> np.ndarray:
        # Never adjusted for who is ahead, so turning that on in the app can't change these numbers.
        return half_time_forecasts(lam, mu, p.matches, h.first_half_share, adjust=False)

    forecasts = {
        NAIVE: h.half_time_naive,
        **{name: from_goals(run.lam, run.mu) for name, run in p.models.items()},
        **{source: from_goals(p.goals[source].lam, p.goals[source].mu) for source in sources},
    }
    outcomes, bootstrap = p.outcomes, p.bootstrap() if p.matches else None
    if bootstrap is None:
        return {"count": 0, "dropped": dropped, "rows": [], "differences": [], "leaders": [], "without_total": {}}
    return {
        **scoreboard(forecasts, outcomes, sources, bootstrap, dropped),
        "leaders": leader_rows(p.matches, forecasts),
        "without_total": {s: int((~p.goals[s].used_total).sum()) for s in sources},
    }


def _confidence(pool: Pool, name: str) -> dict[str, Any]:
    """Teams with few matches behind them: worse forecasts? Too many goals expected?"""
    run, h, outcomes = pool.models[name], pool.history, pool.outcomes
    low_home, low_away = h.home_weight < MIN_WEIGHTED_MATCHES, h.away_weight < MIN_WEIGHTED_MATCHES
    model = log_losses(run.table[:, :3], outcomes)
    naive = log_losses(h.naive[:, :3], outcomes)
    days = np.array([m.result.day for m in pool.matches])
    home_goals = np.array([m.result.home_goals for m in pool.matches], dtype=float)
    away_goals = np.array([m.result.away_goals for m in pool.matches], dtype=float)

    # A match has two teams, so per team there are two rows for every match.
    team_low = np.concatenate([low_home, low_away])
    team_days = np.concatenate([days, days])
    scored = np.concatenate([run.lam, run.mu]), np.concatenate([home_goals, away_goals])
    conceded = np.concatenate([run.mu, run.lam]), np.concatenate([away_goals, home_goals])

    groups = []
    for label, matches, teams in (
        ("low", low_home | low_away, team_low), ("enough", ~(low_home | low_away), ~team_low)
    ):
        if not matches.any():
            continue
        by_match, by_team = WeekBootstrap(list(days[matches])), WeekBootstrap(list(team_days[teams]))
        goals = {
            what: {"predicted": float(expected[teams].mean()), "actual": float(actual[teams].mean()),
                   "difference": asdict(by_team.mean((expected - actual)[teams]))}
            for what, (expected, actual) in (("scored", scored), ("conceded", conceded))
        }
        groups.append({
            "group": label, "matches": int(matches.sum()), "team_matches": int(teams.sum()),
            "log_loss": float(model[matches].mean()), "naive_log_loss": float(naive[matches].mean()),
            "versus_naive": asdict(by_match.mean((model - naive)[matches])), "goals": goals,
        })
    return {"forecast": name, "groups": groups}


def report(pool: Pool, seasons: Sequence[str]) -> dict[str, Any]:
    """Everything the page shows about one group of seasons."""
    sources = sources_for(seasons[0])
    result_keep, result_dropped = usable(pool.matches, sources, "result")
    over_keep, over_dropped = usable(pool.matches, sources, "over_under")
    r, o = pool.select(result_keep), pool.select(over_keep)

    def fair(p: Pool, source: Source, market: Market, width: int) -> np.ndarray:
        return np.array([m.price(source, market).fair for m in p.matches], dtype=float).reshape(-1, width)

    result = {
        NAIVE: r.history.naive[:, :3],
        **{name: run.table[:, :3] for name, run in r.models.items()},
        **{s: fair(r, s, "result", 3) for s in sources},
    }
    over = {
        NAIVE: _two_way(o.history.naive[:, 3]),
        **{name: _two_way(run.table[:, 3]) for name, run in o.models.items()},
        **{s: fair(o, s, "over_under", 2) for s in sources},
    }
    over_outcomes = np.where(o.over, 0, 1)
    return {
        "seasons": list(seasons),
        "matches": len(pool.matches),
        "last_match": max(m.result.day for m in pool.matches).isoformat(),
        "new_team_matches": int((pool.history.new_teams > 0).sum()),
        "result": scoreboard(result, r.outcomes, sources, r.bootstrap(), result_dropped) if r.matches
        else scoreboard({}, r.outcomes, sources, pool.bootstrap(), result_dropped),
        "over_under": scoreboard(over, over_outcomes, sources, o.bootstrap(), over_dropped) if o.matches
        else scoreboard({}, over_outcomes, sources, pool.bootstrap(), over_dropped),
        "calibration": [
            *_calibration(result, {"home": HOME, "draw": DRAW, "away": AWAY}, r.outcomes),
            *_calibration(over, {"over": 0}, over_outcomes),
        ],
        "half_time": _half_time(pool, sources),
        "confidence": [_confidence(pool, name) for name in pool.models],
    }


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def settings_json(s: Settings) -> dict[str, float]:
    # xi is what the model uses (and what the exam's lock compares); the half-life is for people.
    return {"xi": s.xi, "half_life_days": s.half_life_days, "prior_sd": s.prior_sd}


def settings_from_json(data: Mapping[str, float]) -> Settings:
    return Settings(data["xi"], data["prior_sd"])


def pick_settings(matches: Sequence[BacktestMatch], runs: Mapping[Settings, ModelRun]) -> tuple[Settings, dict[str, Any]]:
    """The settings with the lowest 1X2 log loss over every match, and the whole grid."""
    outcomes = np.array([m.outcome for m in matches], dtype=int)
    bootstrap = WeekBootstrap([m.result.day for m in matches])
    losses = {s: log_losses(run.table[:, :3], outcomes) for s, run in runs.items()}
    best = min(losses, key=lambda s: losses[s].mean())
    edges = []
    if best.xi in (GRID_DECAYS[0], GRID_DECAYS[-1]):
        edges.append("half_life")
    if best.prior_sd in (GRID_PRIOR_SDS[0], GRID_PRIOR_SDS[-1]):
        edges.append("prior_sd")
    return best, {
        "today": settings_json(BASELINE),
        "best": settings_json(best),
        "picked_today": best == BASELINE,
        "on_edge": edges,
        "count": len(matches),
        "grid": [
            {**settings_json(s), "log_loss": float(loss.mean()), "versus_today": asdict(bootstrap.mean(loss - losses[BASELINE]))}
            for s, loss in losses.items()
        ],
    }


# WHEN TO SWITCH TO THE TUNED SETTINGS, decided before any exam was run. `decide` reads this, and
# the exam's lock saves it, so a changed rule is refused after an exam run like any other change.
# Over/under is only a safety check: the settings are chosen on match results, and they shouldn't
# be allowed to win there by getting the number of goals wrong.
SWITCH_RULE: dict[str, Any] = {
    "score": "log_loss",
    "must_be_better": ["result"],
    "must_not_be_worse": ["over_under"],
}


def verdict(difference: Interval) -> str:
    """Only an interval entirely on one side of 0 counts. Lower is better, so "better" means
    entirely below 0. No interval (too few weeks) means no clear difference."""
    if difference.high is not None and difference.high < 0:
        return "better"
    if difference.low is not None and difference.low > 0:
        return "worse"
    return "no_clear_difference"


def tuned_versus_today(pool: Pool) -> dict[str, Any] | None:
    """Match results and over/under 2.5, both on every match: this needs no odds. None if tuning
    picked the original settings."""
    if MODEL_TUNED not in pool.models:
        return None
    bootstrap = pool.bootstrap()

    def compare(today: np.ndarray, tuned: np.ndarray, outcomes: np.ndarray) -> dict[str, Any]:
        today_loss, tuned_loss = log_losses(today, outcomes), log_losses(tuned, outcomes)
        difference = bootstrap.mean(tuned_loss - today_loss)
        return {
            "today_log_loss": float(today_loss.mean()),
            "tuned_log_loss": float(tuned_loss.mean()),
            "log_loss": asdict(difference),
            "brier": asdict(bootstrap.mean(brier_scores(tuned, outcomes) - brier_scores(today, outcomes))),
            "verdict": verdict(difference),
        }

    today, tuned = (pool.models[name].table for name in (MODEL_BASELINE, MODEL_TUNED))
    return {
        "count": len(pool.matches),
        "result": compare(today[:, :3], tuned[:, :3], pool.outcomes),
        "over_under": compare(_two_way(today[:, 3]), _two_way(tuned[:, 3]), np.where(pool.over, 0, 1)),
    }


def decide(comparison: Mapping[str, Any], rule: Mapping[str, Any] = SWITCH_RULE) -> str:
    """"switch" or "keep". Only ever asked about the exam seasons."""
    def says(market: str) -> str:
        return verdict(Interval(**comparison[market][rule["score"]]))

    better = all(says(market) == "better" for market in rule["must_be_better"])
    worse = any(says(market) == "worse" for market in rule["must_not_be_worse"])
    return "switch" if better and not worse else "keep"


# ---------------------------------------------------------------------------
# The in-play adjustment for who is ahead
# ---------------------------------------------------------------------------

# WHEN TO TURN IT ON, decided before any exam was run and locked like SWITCH_RULE. The settings are
# decided first. Then the goals model that votes is the one the app will use from then on. Pinnacle
# votes too: its pre-match goals are the app's other source. Every voter has to pass everything.
IN_PLAY_RULE: dict[str, Any] = {
    "must_get_closer": ["leaders"],        # the leaders' average chance, to the share that won
    "must_not_be_worse": ["log_loss"],
    "voters": {"switch": [MODEL_TUNED, "pinnacle"], "keep": [MODEL_BASELINE, "pinnacle"]},
}


def in_play_comparison(pool: Pool, seasons: Sequence[str]) -> dict[str, Any]:
    """Half-time forecasts without and with the adjustment, on the matches of the half-time table.

    It asks for both explicitly, so it doesn't matter whether the app has it switched on."""
    sources = sources_for(seasons[0])
    keep, dropped = usable(pool.matches, sources, "result", half_time=True)
    p = pool.select(keep)
    if not p.matches:
        return {"count": 0, "dropped": dropped, "rows": []}
    outcomes, bootstrap = p.outcomes, p.bootstrap()
    goals: dict[str, ModelRun | MarketGoals] = {**p.models, **{s: p.goals[s] for s in sources}}
    rows = []
    for name, run in goals.items():
        forecasts = {
            key: half_time_forecasts(run.lam, run.mu, p.matches, p.history.first_half_share, adjust=adjust)
            for key, adjust in (("without", False), ("with", True))
        }
        losses = {key: log_losses(probs, outcomes) for key, probs in forecasts.items()}
        difference = bootstrap.mean(losses["with"] - losses["without"])
        rows.append({
            "forecast": name,
            "log_loss_without": float(losses["without"].mean()),
            "log_loss_with": float(losses["with"].mean()),
            "log_loss": asdict(difference),
            "verdict": verdict(difference),
            "leaders": _leaders_without_and_with(p.matches, forecasts),
        })
    return {"count": len(p.matches), "dropped": dropped, "rows": rows}


def _leaders_without_and_with(
    matches: Sequence[BacktestMatch], forecasts: Mapping[str, np.ndarray]
) -> dict[str, Any] | None:
    rows = {row["forecast"]: row for row in leader_rows(matches, forecasts)}
    if not rows:
        return None
    off = {key: abs(row["difference"]["value"]) for key, row in rows.items()}
    return {
        "count": rows["with"]["count"], "won": rows["with"]["won"],
        **{key: {"predicted": row["predicted"], "difference": row["difference"]} for key, row in rows.items()},
        "closer": off["with"] < off["without"],    # equally far off isn't closer
    }


def decide_in_play(
    comparison: Mapping[str, Any], settings_decision: str | None, rule: Mapping[str, Any] = IN_PLAY_RULE
) -> dict[str, Any]:
    """"turn_on" or "keep_off", who voted, and which forecasts would pass. Only ever asked about the
    exam seasons. `settings_decision` is None if tuning picked the original settings: they stay."""
    def passes(row: Mapping[str, Any]) -> bool:
        closer = {"leaders": row["leaders"] is not None and row["leaders"]["closer"]}
        return (all(closer[what] for what in rule["must_get_closer"])
                and all(verdict(Interval(**row[score])) != "worse" for score in rule["must_not_be_worse"]))

    passed = {row["forecast"]: passes(row) for row in comparison["rows"]}
    voters = rule["voters"][settings_decision or "keep"]
    # A voter without numbers can't approve anything.
    approved = all(passed.get(voter, False) for voter in voters)
    return {"decision": "turn_on" if approved else "keep_off", "voters": list(voters), "passed": passed}
