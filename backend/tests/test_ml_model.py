"""The machine-learning models and how one gets chosen. Made-up leagues only."""

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from sklearn.linear_model import PoissonRegressor

from app.core import ml_model, ml_report
from app.core.backtest import BASELINE, BacktestMatch, read_prices, run_history, run_model
from app.core.goals_model import MatchResult
from app.core.ml_model import INPUTS, Candidate, Rows, candidates, more_goals, run_candidate
from app.core.ml_report import GOALS_MODEL, TEST_RULE, compare, conclusion, difference, edges, market_losses, pick, precision
from app.core.scoring import Interval, WeekBootstrap, log_losses
from app.core.shot_ratings import run_shot_ratings
from tests.fake_seasons import fake_league

SEASONS = ["1718", "1819", "1920", "2021"]
ROWS, SCORED = SEASONS[1:], SEASONS[2:]
WITH, WITHOUT = Candidate("regression", 90, 0.01), Candidate("no_shots", alpha=0.01)
SMALL_BOOSTING = Candidate("boosting", 90, trees=30, leaves=4)


def leagues(count=2, **changes):
    return [fake_league(SEASONS, seed=s, prefix=f"League {s}", **{"teams": 6, "meetings": 2, **changes}) for s in range(count)]


def shots_of(fakes, half_life=90):
    return np.concatenate([run_shot_ratings(f.matches, f.stats, ROWS, half_life) for f in fakes])


def rows_of(fakes):
    rows = Rows.join([Rows.of_league(f.matches, ROWS, run_model(f.matches, ROWS, BASELINE), run_history(f.matches, ROWS), {})
                      for f in fakes])
    return replace(rows, shots={90: shots_of(fakes)})


@pytest.fixture(scope="module")
def small():
    return rows_of(leagues())


# ---------------------------------------------------------------------------
# Do shots help?
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def changing():
    """Every summer all teams change completely. Goals need months to show it, shots only weeks,
    unless they are just a habit that says nothing about goals."""
    kinds = {shots: leagues(1, teams=10, new_strengths=True, shots=shots) for shots in ("strength", "habit")}
    assert kinds["strength"][0].matches == kinds["habit"][0].matches     # so the goals model is fitted once
    rows = rows_of(kinds["strength"])
    return {"strength": rows, "habit": replace(rows, shots={90: shots_of(kinds["habit"])})}


@pytest.mark.parametrize("shots, helps", [("strength", True), ("habit", False)])
def test_shots_help_only_if_they_reveal_strength(changing, shots, helps):
    rows = changing[shots]
    matches = [m for m in rows.matches if m.season in SCORED]
    tables = {c.kind: run_candidate(rows, SCORED, c).forecast.table for c in (WITH, WITHOUT)}
    found = compare(matches, tables, [("regression", "no_shots")])["result"]
    assert found["count"] == 2 * 180
    gain = Interval(**found["differences"][0]["log_loss"])
    if helps:
        assert gain.high < 0 and gain.value < -0.01
    else:
        assert not gain.high < 0 and abs(gain.value) < 0.01


# ---------------------------------------------------------------------------
# Nothing from the future
# ---------------------------------------------------------------------------

DAY = date(2019, 10, 7)


@pytest.fixture(scope="module")
def changed_later():
    """The rows of `small` with every goal and statistic from DAY on made up again."""
    changed = []
    for f in leagues():
        assert any(m.result.day == DAY for m in f.matches)
        stats = {k: v if k[0] < DAY else {"Shots": (40, 1), "On target": (1, 9), "Corners": (0, 20)} for k, v in f.stats.items()}
        matches = [m if m.result.day < DAY else replace(m, result=replace(m.result, home_goals=6, away_goals=0)) for m in f.matches]
        changed.append(replace(f, matches=matches, stats=stats))
    return rows_of(changed)


@pytest.mark.parametrize("candidate", [WITH, WITHOUT, SMALL_BOOSTING], ids=lambda c: c.kind)
def test_later_matches_never_change_an_earlier_forecast(small, changed_later, candidate, monkeypatch):
    monkeypatch.setitem(ml_model.BOOSTING_FIXED, "min_samples_leaf", 20)    # so few rows wouldn't split at 200
    before, after = (run_candidate(rows, SCORED, candidate).forecast for rows in (small, changed_later))
    until = np.array([m.result.day <= DAY for m in small.matches if m.season in SCORED])
    assert 0 < until.sum() < len(until)
    np.testing.assert_array_equal(after.table[until], before.table[until])
    np.testing.assert_array_equal(after.lam[until], before.lam[until])
    assert not np.array_equal(after.table[~until], before.table[~until])


def test_multiplying_a_seasons_shots_changes_no_forecast(small, monkeypatch):
    monkeypatch.setitem(ml_model.BOOSTING_FIXED, "min_samples_leaf", 20)
    first, second = leagues()
    season = {(m.result.day, m.result.home, m.result.away) for m in first.matches if m.season == "1920"}
    tripled = {k: {n: (3 * v[0], 3 * v[1]) for n, v in s.items()} if k in season else s for k, s in first.stats.items()}
    rows = replace(small, shots={90: shots_of([replace(first, stats=tripled), second])})
    for candidate in (WITH, SMALL_BOOSTING):
        np.testing.assert_array_equal(*(run_candidate(r, SCORED, candidate).forecast.table for r in (rows, small)))


def test_each_month_is_trained_on_earlier_months_only(small, monkeypatch):
    """Against a plain loop with its own standardising, one month at a time."""
    found = run_candidate(small, SCORED, WITH)
    everything = [(m, side, small.table(WITH)[i + side * len(small.matches)]) for i, m in enumerate(small.matches) for side in (0, 1)]
    goals = [(m.result.home_goals, m.result.away_goals)[side] for m, side, _ in everything]
    expected = {}
    for month in sorted({(m.result.day.year, m.result.day.month) for m in small.matches if m.season in SCORED}):
        train = [i for i, (m, _, _) in enumerate(everything) if (m.result.day.year, m.result.day.month) < month]
        x = np.array([everything[i][2] for i in train])
        mean, sd = x.mean(axis=0), x.std(axis=0)
        model = PoissonRegressor(alpha=0.01, tol=1e-10, max_iter=1000).fit((x - mean) / sd, [goals[i] for i in train])
        for m, side, row in everything:
            if (m.result.day.year, m.result.day.month) == month:
                expected[id(m), side] = math.exp(model.intercept_ + model.coef_ @ ((row - mean) / sd))
    scored = [m for m in small.matches if m.season in SCORED]
    assert found.forecast.lam == pytest.approx([expected[id(m), 0] for m in scored], rel=1e-4)
    assert found.forecast.mu == pytest.approx([expected[id(m), 1] for m in scored], rel=1e-4)
    # The weights are per unit of the raw inputs, from the last month.
    assert list(found.weights) == list(INPUTS)
    assert list(found.weights.values()) == pytest.approx(model.coef_ / sd, abs=1e-4)


def test_the_inputs_are_in_the_named_order(small):
    table, n, i = small.table(WITH), len(small.matches), 5
    assert table.shape == (2 * n, len(INPUTS))
    home, away = (dict(zip(INPUTS, table[row])) for row in (i, i + n))
    assert (home["at home"], away["at home"]) == (1, 0)
    assert math.exp(away["log goals model"]) == pytest.approx(small.model_goals[i, 1])
    assert away["log corners"] == small.shots[90][i, 1, 2]
    assert home["log history"] == away["log opponent history"] == pytest.approx(math.log(1 + small.history[i, 0]))
    without = small.table(WITHOUT)
    np.testing.assert_array_equal(without, np.delete(table, [1, 2, 3], axis=1))


def test_no_early_stopping_and_nothing_to_learn_from(small):
    assert ml_model.BOOSTING_FIXED["early_stopping"] is False
    with pytest.raises(ValueError, match="no matches before"):
        run_candidate(small, ROWS, WITH)


def test_weights_in_plain_numbers():
    weights = {"log shots": 0.5, "log corners": 0.2}
    assert more_goals(weights, ["log shots"]) == pytest.approx(1.1**0.5 - 1)
    assert more_goals(weights, weights) == pytest.approx(1.1**0.7 - 1)


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------

def fake_matches(count=240):
    odds = {("pinnacle", "result"): read_prices(["2.4", "3.3", "3.1"]), ("pinnacle", "over_under"): read_prices(["1.95", "1.95"])}
    rng = np.random.default_rng(5)
    return [BacktestMatch("1920", MatchResult(date.fromordinal(737_000 + 7 * (i // 6)), f"H{i}", f"A{i}", *map(int, rng.poisson(1.3, 2))), None, odds)
            for i in range(count)]


def table_giving(matches, bonus):
    """[home, draw, away, over]: the better the higher `bonus`, the same for every match."""
    rows = []
    for m in matches:
        p = np.full(3, (1 - 0.35 - bonus) / 2)
        p[m.outcome] = 0.35 + bonus
        rows.append([*p, 0.5 + bonus if m.is_over else 0.5 - bonus])
    return np.array(rows)


def test_boosting_needs_a_clear_win():
    matches = fake_matches()
    regression, worse, without = Candidate("regression", 90, 0.1), Candidate("regression", 180, 0.1), Candidate("no_shots", alpha=1.0)
    boosting = Candidate("boosting", 180, trees=200, leaves=4)
    tables = {worse: table_giving(matches, 0.01), regression: table_giving(matches, 0.02), without: table_giving(matches, 0.2)}

    best, chosen, _ = pick(matches, {**tables, boosting: table_giving(matches, 0.03)})
    assert chosen == boosting and best == {"regression": regression, "no_shots": without, "boosting": boosting}

    # Better on average, but only thanks to a few weeks: not clear, so the regression stays.
    lucky = table_giving(matches, 0.018)
    lucky[:12] = table_giving(matches, 0.12)[:12]
    _, chosen, numbers = pick(matches, {**tables, boosting: lucky})
    against = Interval(**numbers["boosting_versus_regression"])
    assert against.value < 0 < against.high and chosen == regression
    assert [c["best_of_kind"] for c in numbers["candidates"]] == [False, True, True, True]


def test_picks_on_both_markets_together():
    matches = fake_matches()
    results_only, both = Candidate("regression", 90, 0.1), Candidate("regression", 180, 0.1)
    a, b = table_giving(matches, 0.04), table_giving(matches, 0.03)
    a[:, 3] = table_giving(matches, -0.1)[:, 3]
    best, _, numbers = pick(matches, {results_only: a, both: b, WITHOUT: b, SMALL_BOOSTING: a})
    assert best["regression"] == both
    row = numbers["candidates"][1]
    assert row["total"] == pytest.approx(row["result"] + row["over_under"]) and row["result"] == pytest.approx(-math.log(0.38))


def test_edges_of_the_range():
    assert edges(Candidate("regression", 30, 0.1)) == ["half_life", "alpha"]
    assert edges(Candidate("regression", 90, 0.001)) == []         # practically no pull: nothing below it
    assert edges(Candidate("boosting", 180, trees=400, leaves=4)) == ["half_life", "trees"]
    assert edges(Candidate("boosting", 45, trees=200, leaves=8)) == edges(Candidate("no_shots", alpha=0.01)) == []


def test_what_is_tried():
    tried = candidates()
    assert len(tried) == len(set(tried)) == 15 + 3 + 20
    assert {c.half_life for c in tried if c.kind != "no_shots"} == {30, 45, 60, 90, 180}
    assert {c.alpha for c in tried if c.kind != "boosting"} == {0.001, 0.01, 0.1}
    assert all(Candidate.from_json(c.to_json()) == c for c in tried)


def test_everyone_is_scored_on_the_matches_with_odds():
    matches = fake_matches()
    matches[0] = replace(matches[0], prices={})
    tables = {"regression": table_giving(matches, 0.02), GOALS_MODEL: table_giving(matches, 0.01)}
    found = compare(matches, tables, [("regression", GOALS_MODEL), ("regression", "pinnacle")], "pinnacle")
    assert found["result"]["count"] == 239 and found["result"]["dropped"] == {"pinnacle_missing": 1}
    fair = np.array([m.price("pinnacle", "result").fair for m in matches[1:]])
    outcomes = [m.outcome for m in matches[1:]]
    assert found["result"]["log_loss"]["pinnacle"] == pytest.approx(log_losses(fair, outcomes).mean())
    versus = market_losses(tables["regression"][1:], matches[1:], "result") - log_losses(fair, outcomes)
    assert difference(found, "result", "regression", "pinnacle") == WeekBootstrap([m.result.day for m in matches[1:]]).mean(versus)
    assert compare(matches, tables, [])["result"]["count"] == 240


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

BETTER, UNCLEAR, WORSE = (-0.02, -0.03, -0.01), (0.0, -0.01, 0.01), (0.02, 0.01, 0.03)


@pytest.mark.parametrize("result", [BETTER, UNCLEAR, WORSE])
@pytest.mark.parametrize("over_under", [BETTER, UNCLEAR, WORSE])
def test_the_rule_in_every_combination(result, over_under):
    comparison = {market: {"differences": [{"forecast": "boosting", "versus": GOALS_MODEL,
                                            "log_loss": dict(zip(("value", "low", "high"), numbers))}]}
                  for market, numbers in (("result", result), ("over_under", over_under))}
    expected = "switch" if result == BETTER and over_under != WORSE else "keep"
    assert conclusion(comparison, "boosting") == expected


def test_an_interval_that_touches_zero_isnt_clear():
    def says(low, high):
        same = {"differences": [{"forecast": "regression", "versus": GOALS_MODEL, "log_loss": {"value": -0.01, "low": low, "high": high}}]}
        return conclusion({"result": same, "over_under": same}, "regression")

    assert (says(-0.02, -1e-9), says(-0.02, 0.0), says(None, None)) == ("switch", "keep", "keep")
    assert TEST_RULE == {"score": "log_loss", "must_be_better": ["result"], "must_not_be_worse": ["over_under"]}


# ---------------------------------------------------------------------------
# What the test could show
# ---------------------------------------------------------------------------

def test_the_chance_of_a_clear_result_matches_repeating_the_test():
    gain, count = Interval(-0.006, -0.009, -0.003), 10_000
    half, same = precision(gain, count, [2_500, 10_000])
    assert same["margin"] == pytest.approx(0.003) and half["margin"] == pytest.approx(0.006)    # a quarter of the matches: twice the margin
    # Imagine the test many times: how often is the whole interval below 0?
    rng = np.random.default_rng(0)
    for found in (half, same):
        measured = rng.normal(-0.006, found["margin"] / 1.96, 200_000)
        assert found["chance"] == pytest.approx(np.mean(measured + found["margin"] < 0), abs=0.005)
    assert half["chance"] == pytest.approx(0.5, abs=0.001)
    # A model that isn't better than the goals model would rarely look clearly better by luck.
    assert precision(Interval(0.0, -0.003, 0.003), count, [2_500])[0]["chance"] == pytest.approx(0.025, abs=0.001)
    assert precision(Interval(-0.01), count) == []
    assert ml_report.TEST_SIZES == (2_500, 3_500)
