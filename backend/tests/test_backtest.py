"""Walk-forward predictions and the comparisons built on them. Made-up leagues only."""

import json
import math
from dataclasses import fields, replace
from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core import backtest
from app.core.backtest import (
    APP_SETTINGS,
    BASELINE,
    EXAM,
    GRID,
    LEARNING,
    TUNING,
    BacktestMatch,
    Settings,
    half_time_forecast,
    half_time_lead,
    read_prices,
    run_history,
    run_market_goals,
    run_model,
    scored_matches,
    sources_for,
)
from app.core.backtest_report import (
    MODEL_BASELINE,
    MODEL_TUNED,
    Pool,
    check_season,
    decide,
    decide_in_play,
    in_play_comparison,
    pick_settings,
    report,
    tuned_versus_today,
    usable,
    verdict,
)
from app.core.goals_model import XI_PER_DAY, MatchResult, fit_goals_model, score_matrix
from app.core.implied_goals import table_probabilities
from app.core.in_play import measure_first_half_share
from app.core.scoring import Interval, log_losses
from tests.fake_seasons import fake_league

SMALL = fake_league(["1819", "1920"], teams=6, meetings=2, seed=4).matches
SMALL_DAYS = sorted({m.result.day for m in SMALL if m.season == "1920"})


def make_pool(matches, seasons, tuned=None):
    models = {MODEL_BASELINE: run_model(matches, seasons, BASELINE)}
    if tuned:
        models[MODEL_TUNED] = run_model(matches, seasons, tuned)
    scored = scored_matches(matches, seasons)
    goals = {s: run_market_goals(scored, s, models[MODEL_BASELINE].rho) for s in ("pinnacle", "average")}
    return Pool(scored, run_history(matches, seasons), models, goals)


@pytest.fixture(scope="module")
def league():
    return fake_league([*LEARNING, *TUNING], teams=14, seed=11)


@pytest.fixture(scope="module")
def pool(league):
    return make_pool(league.matches, TUNING, Settings.from_half_life(900, 0.3))


# ---------------------------------------------------------------------------
# No leakage
# ---------------------------------------------------------------------------

def rewrite_from(matches, day):
    """The same fixtures with completely different results from `day` on, `day` included."""
    def other(m):
        if m.result.day < day:
            return m
        goals = 9 - m.result.home_goals % 5, 0
        return replace(m, result=replace(m.result, home_goals=goals[0], away_goals=0, first_half_goals=4), half_time=(4, 0))
    return [other(m) for m in matches]


@given(st.sampled_from(SMALL_DAYS))
@settings(max_examples=12, deadline=None)
def test_later_results_never_change_an_earlier_prediction(day):
    changed = rewrite_from(SMALL, day)
    # `day` itself is included: its matches must not see each other's results.
    until = np.array([m.result.day <= day for m in scored_matches(SMALL, ["1920"])])
    for run in (lambda ms: run_model(ms, ["1920"], BASELINE), lambda ms: run_history(ms, ["1920"])):
        before, after = run(SMALL), run(changed)
        for f in fields(before):
            if f.name == "half_time_naive":
                continue    # looks up the group of the match's OWN half-time score, which changed
            np.testing.assert_array_equal(getattr(before, f.name)[until], getattr(after, f.name)[until])


def test_later_results_never_change_the_half_time_baseline():
    day = SMALL_DAYS[len(SMALL_DAYS) // 2]
    # Change only the full-time results, so every match keeps its half-time group.
    changed = [m if m.result.day < day else
               replace(m, result=replace(m.result, home_goals=m.result.home_goals + 5)) for m in SMALL]
    until = np.array([m.result.day <= day for m in scored_matches(SMALL, ["1920"])])
    before, after = run_history(SMALL, ["1920"]).half_time_naive, run_history(changed, ["1920"]).half_time_naive
    np.testing.assert_array_equal(before[until], after[until])
    assert not np.array_equal(before[~until], after[~until])    # so the test can tell the difference


def test_the_leakage_test_would_notice():
    day = SMALL_DAYS[3]
    later = np.array([m.result.day > day for m in scored_matches(SMALL, ["1920"])])
    changed = rewrite_from(SMALL, day)
    assert not np.allclose(run_model(SMALL, ["1920"], BASELINE).lam[later], run_model(changed, ["1920"], BASELINE).lam[later])
    assert not np.allclose(run_history(SMALL, ["1920"]).naive[later], run_history(changed, ["1920"]).naive[later])


def test_predictions_match_doing_it_by_hand_for_each_match():
    scored = scored_matches(SMALL, ["1920"])
    model, history = run_model(SMALL, ["1920"], BASELINE), run_history(SMALL, ["1920"])
    for i in range(0, len(scored), 7):
        m = scored[i]
        earlier = sorted((x for x in SMALL if x.result.day < m.result.day),
                         key=lambda x: (x.result.day, x.result.home))
        # Decay counts back from the day being predicted, not from the newest result.
        fit = fit_goals_model([x.result for x in earlier], as_of=m.result.day)
        lam, mu = fit.expected_goals(m.result.home, m.result.away) if m.result.home in fit.attack \
            and m.result.away in fit.attack else (None, None)
        if lam is not None:
            assert (model.lam[i], model.mu[i]) == pytest.approx((lam, mu), rel=1e-4)
            table = table_probabilities(score_matrix(model.lam[i], model.mu[i], model.rho[i]).probs, 2.5)
            np.testing.assert_allclose(model.table[i], table)

        assert history.naive[i][0] == pytest.approx(np.mean([x.result.home_goals > x.result.away_goals for x in earlier]))
        assert history.naive[i][3] == pytest.approx(np.mean([x.result.home_goals + x.result.away_goals > 2.5 for x in earlier]))
        same = [x for x in earlier if half_time_lead(x.half_time) == half_time_lead(m.half_time)]
        assert history.half_time_naive[i][1] == pytest.approx((sum(x.outcome == 1 for x in same) + 1) / (len(same) + 3))
        weight = sum(math.exp(-XI_PER_DAY * (m.result.day - x.result.day).days)
                     for x in earlier if m.result.home in (x.result.home, x.result.away))
        assert history.home_weight[i] == pytest.approx(weight)
        share = measure_first_half_share(x.result for x in earlier)
        assert history.first_half_share[i] == (0.45 if share is None else share)


def test_a_new_team_is_predicted_as_average_and_counted():
    newcomer = next(m for m in scored_matches(SMALL, ["1920"]) if "Team 06" in (m.result.home, m.result.away))
    i = scored_matches(SMALL, ["1920"]).index(newcomer)
    run, history = run_model(SMALL, ["1920"], BASELINE), run_history(SMALL, ["1920"])
    earlier = [m.result for m in SMALL if m.result.day < newcomer.result.day]
    fit = fit_goals_model(earlier, as_of=newcomer.result.day)
    assert "Team 06" not in fit.attack
    strengths = lambda t: (fit.attack.get(t, 0.0), fit.defence.get(t, 0.0))  # noqa: E731
    (attack, _), (_, defence) = strengths(newcomer.result.home), strengths(newcomer.result.away)
    assert run.lam[i] == pytest.approx(math.exp(fit.base + fit.home_adv + attack - defence), rel=1e-4)
    assert history.new_teams[i] == 1 and history.new_teams.sum() == 1    # only its first match
    weight = history.home_weight if newcomer.result.home == "Team 06" else history.away_weight
    assert weight[i] == 0
    assert len(run.lam) == sum(m.season == "1920" for m in SMALL)       # nothing skipped


# ---------------------------------------------------------------------------
# Does the scoring rank forecasts the way it should?
# ---------------------------------------------------------------------------

def test_the_truth_beats_the_model_and_the_model_beats_the_naive_guess(league, pool):
    truth = np.array([league.truth[(m.result.day, m.result.home, m.result.away)] for m in pool.matches])
    forecasts = truth, pool.models[MODEL_BASELINE].table, pool.history.naive

    def in_order(scores):
        return scores[0] < scores[1] < scores[2]

    assert in_order([log_losses(t[:, :3], pool.outcomes).mean() for t in forecasts])
    over = np.where(pool.over, 0, 1)
    assert in_order([log_losses(np.column_stack([t[:, 3], 1 - t[:, 3]]), over).mean() for t in forecasts])


def test_the_report_agrees_with_scoring_by_hand(pool):
    r = report(pool, TUNING)
    assert r["matches"] == len(pool.matches) == r["result"]["count"]
    rows = {row["forecast"]: row for row in r["result"]["rows"]}
    assert list(rows) == ["naive", "model_today", "model_tuned", "pinnacle", "average"]
    expected = {
        "naive": pool.history.naive[:, :3], "model_today": pool.models[MODEL_BASELINE].table[:, :3],
        "pinnacle": np.array([m.price("pinnacle", "result").fair for m in pool.matches]),
    }
    loss = {k: log_losses(p, pool.outcomes).mean() for k, p in expected.items()}
    for name, value in loss.items():
        assert rows[name]["log_loss"] == pytest.approx(value)
    assert rows["model_today"]["gap_closed"]["value"] == pytest.approx(
        (loss["naive"] - loss["model_today"]) / (loss["naive"] - loss["pinnacle"]))
    versus = next(d for d in r["result"]["differences"] if (d["forecast"], d["versus"]) == ("model_today", "pinnacle"))
    assert versus["log_loss"]["value"] == pytest.approx(loss["model_today"] - loss["pinnacle"])

    # Leaders at half-time, by hand for the baseline.
    leading = [(m, p) for m, p in zip(pool.matches, pool.history.half_time_naive) if m.half_time[0] != m.half_time[1]]
    side = [0 if m.half_time[0] > m.half_time[1] else 2 for m, _ in leading]
    first = r["half_time"]["leaders"][0]
    assert (first["forecast"], first["count"]) == ("naive", len(leading))
    assert first["predicted"] == pytest.approx(np.mean([p[s] for (_, p), s in zip(leading, side)]))
    assert first["won"]["value"] == pytest.approx(np.mean([m.outcome == s for (m, _), s in zip(leading, side)]))

    # Low confidence: every match is in exactly one group, every team-match too.
    groups = r["confidence"][0]["groups"]
    assert sum(g["matches"] for g in groups) == len(pool.matches)
    assert sum(g["team_matches"] for g in groups) == 2 * len(pool.matches)
    assert r["new_team_matches"] == int(pool.history.new_teams.sum()) > 0


def test_only_totals_are_saved(pool):
    text = json.dumps(report(pool, TUNING))
    assert "Team" not in text                                     # no team, so no rating or match
    assert len(text) < 40_000


# ---------------------------------------------------------------------------
# The same matches for everyone
# ---------------------------------------------------------------------------

def test_every_forecast_is_scored_on_the_same_matches_and_drops_are_counted(pool):
    broken = list(pool.matches)
    gaps = [("pinnacle", "result", "missing"), ("average", "result", "margin"), ("average", "over_under", "unreadable")]
    for i, (source, market, problem) in enumerate(gaps):
        prices = {**broken[i].prices, (source, market): backtest.Prices(None, problem)}
        broken[i] = replace(broken[i], prices=prices)
    broken[3] = replace(broken[3], half_time=None)
    history = replace(pool.history, half_time_naive=pool.history.half_time_naive.copy())
    history.half_time_naive[3] = np.nan
    p = replace(pool, matches=broken, history=history)
    r, n = report(p, TUNING), len(broken)

    assert (r["result"]["count"], r["result"]["dropped"]) == (n - 2, {"pinnacle_missing": 1, "average_margin": 1})
    assert (r["over_under"]["count"], r["over_under"]["dropped"]) == (n - 1, {"average_unreadable": 1})
    assert r["half_time"]["count"] == n - 3 and r["half_time"]["dropped"]["half_time_missing"] == 1

    # Every row really is scored on the reduced set, not only the market's.
    keep = np.ones(n, dtype=bool)
    keep[:2] = False
    naive = log_losses(p.history.naive[keep][:, :3], p.outcomes[keep]).mean()
    assert r["result"]["rows"][0]["log_loss"] == pytest.approx(naive)

    # Settings are compared on every match: they need no odds.
    assert tuned_versus_today(p)["count"] == n
    assert sum(g["matches"] for g in r["confidence"][0]["groups"]) == n


def test_a_missing_over_under_still_gives_half_time_goals(pool):
    match = replace(pool.matches[0], prices={("average", "result"): pool.matches[0].prices[("average", "result")]})
    goals = run_market_goals([match], "average", np.array([-0.05]))
    assert not goals.used_total[0] and goals.lam[0] > 0
    assert np.isnan(run_market_goals([match], "pinnacle", np.array([-0.05])).lam[0])


@pytest.mark.parametrize("cells, problem", [
    (["2.10", "3.40", "3.60"], None),
    (["2.10", "", "3.60"], "missing"),
    (["2.10", " ", "x"], "missing"),
    (["2.10", "3.40", "n/a"], "unreadable"),
    (["2.10", "3.40", "0"], "unreadable"),
    (["2.10", "nan", "3.60"], "unreadable"),
    (["2.10", "34.0", "3.60"], "margin"),     # a slipped decimal point
    (["1.10", "3.40", "3.60"], "margin"),
])
def test_read_prices(cells, problem):
    prices = read_prices(cells)
    assert prices.problem == problem and (prices.fair is None) == (problem is not None)
    if prices.fair:
        assert sum(prices.fair) == pytest.approx(1)


def test_no_pinnacle_after_2024_25():
    assert [sources_for(s) for s in ("1718", "2122", "2425", "2526", "2627")] == [
        (), ("pinnacle", "average"), ("pinnacle", "average"), ("average",), ("average",)]
    matches = fake_league(["2425", "2526"], teams=6, meetings=3).matches
    assert all(("pinnacle", "result") not in m.prices for m in matches if m.season == "2526")
    r = report(make_pool(matches, ["2526"]), ["2526"])
    for board in (r["result"], r["over_under"], r["half_time"]):
        assert [row["forecast"] for row in board["rows"]] == ["naive", "model_today", "average"]
        assert board["count"] == r["matches"] and board["gap_reference"] == "average"


def test_a_group_without_any_usable_odds_is_empty_not_a_crash(pool):
    first = pool.select(np.arange(len(pool.matches)) < 20)
    bare = replace(first, matches=[replace(m, prices={}) for m in first.matches])
    r = report(bare, TUNING)
    assert r["result"]["count"] == r["over_under"]["count"] == r["half_time"]["count"] == 0
    assert r["result"]["dropped"] == {"pinnacle_missing": 20}
    json.dumps(r, allow_nan=False)


# ---------------------------------------------------------------------------
# Half-time, settings, verdicts, check
# ---------------------------------------------------------------------------

def test_half_time_uses_the_second_half_only():
    # 1-0 up with 55% of the goals to come: the home team's chance, summed by hand.
    lam, mu, left = 1.6, 1.2, 0.55
    pmf = lambda k, r: math.exp(-r) * r**k / math.factorial(k)  # noqa: E731
    home = sum(pmf(h, lam * left) * pmf(a, mu * left) for h in range(25) for a in range(25) if 1 + h > a)
    assert half_time_forecast(lam, mu, (1, 0), 0.45, adjust=False)[0] == pytest.approx(home, abs=1e-6)


def test_the_grid_holds_the_original_settings_exactly_once():
    # Written out in the backtest, so this also says that the app hasn't changed its own yet.
    assert BASELINE == APP_SETTINGS == Settings(0.0065 / 3.5, 0.3)
    assert len(GRID) == len(set(GRID)) == 25 and GRID.count(BASELINE) == 1
    assert sorted(round(s.half_life_days) for s in GRID[::5]) == [180, 270, 373, 550, 900]


def test_pick_settings(pool):
    today = pool.models[MODEL_BASELINE]
    outcomes = pool.outcomes
    sharper = today.table.copy()
    sharper[np.arange(len(outcomes)), outcomes] += 0.05
    sharper[:, :3] /= sharper[:, :3].sum(axis=1, keepdims=True)
    edge = GRID[0]
    best, picked = pick_settings(pool.matches, {BASELINE: today, edge: replace(today, table=sharper)})
    assert best == edge and picked["on_edge"] == ["half_life", "prior_sd"] and not picked["picked_today"]
    assert picked["count"] == len(pool.matches) and len(picked["grid"]) == 2
    best, picked = pick_settings(pool.matches, {BASELINE: today})
    assert best == BASELINE and picked["picked_today"] and picked["on_edge"] == []


def test_no_comparison_when_tuning_picked_the_original_settings(pool):
    only_today = replace(pool, models={MODEL_BASELINE: pool.models[MODEL_BASELINE]})
    assert tuned_versus_today(only_today) is None
    assert len(report(only_today, TUNING)["confidence"]) == 1


@pytest.mark.parametrize("low, high, expected", [
    (-0.02, -0.001, "better"), (0.001, 0.02, "worse"), (-0.02, 0.001, "no_clear_difference"),
    (-0.02, 0.0, "no_clear_difference"), (None, None, "no_clear_difference"),
])
def test_verdict(low, high, expected):
    assert verdict(Interval(-0.01, low, high)) == expected


BETTER, UNCLEAR, WORSE = (-0.02, -0.001), (-0.02, 0.001), (0.001, 0.02)


@pytest.mark.parametrize("result, over_under, expected", [
    (BETTER, UNCLEAR, "switch"), (BETTER, BETTER, "switch"), (BETTER, WORSE, "keep"),
    (UNCLEAR, UNCLEAR, "keep"), (UNCLEAR, BETTER, "keep"), (WORSE, BETTER, "keep"),
    ((None, None), BETTER, "keep"),       # too few weeks for an interval: not proven better
    (BETTER, (None, None), "switch"),     # ... and not proven worse
])
def test_when_to_switch(result, over_under, expected):
    def compared(ends):
        return {"log_loss": {"value": 0.0, "low": ends[0], "high": ends[1]}}

    assert decide({"result": compared(result), "over_under": compared(over_under)}) == expected


PASS = (True, UNCLEAR)
ANSWERS = [PASS, (True, WORSE), (False, UNCLEAR), (False, WORSE)]


def half_time_row(name, closer, ends):
    return {"forecast": name, "leaders": {"closer": closer}, "log_loss": {"value": 0.0, "low": ends[0], "high": ends[1]}}


@pytest.mark.parametrize("settings_decision, voter, other", [
    ("switch", "model_tuned", "model_today"), ("keep", "model_today", "model_tuned"), (None, "model_today", None),
])
@pytest.mark.parametrize("goals_model", ANSWERS)
@pytest.mark.parametrize("pinnacle", ANSWERS)
def test_when_to_turn_the_adjustment_on(settings_decision, voter, other, goals_model, pinnacle):
    rows = [half_time_row(voter, *goals_model), half_time_row("pinnacle", *pinnacle),
            half_time_row("average", False, WORSE)]                    # shown, but never asked
    if other:    # the other goals model always disagrees with the one that votes
        rows.append(half_time_row(other, *(ANSWERS[-1] if goals_model == PASS else PASS)))
    found = decide_in_play({"rows": rows}, settings_decision)
    assert found["decision"] == ("turn_on" if goals_model == pinnacle == PASS else "keep_off")
    assert found["voters"] == [voter, "pinnacle"]
    assert found["passed"][voter] == (goals_model == PASS) and found["passed"]["pinnacle"] == (pinnacle == PASS)
    if other:
        assert found["passed"][other] != found["passed"][voter]


def test_no_vote_without_numbers():
    ok = [half_time_row(name, True, BETTER) for name in ("model_today", "pinnacle")]
    assert decide_in_play({"rows": ok}, "keep")["decision"] == "turn_on"
    assert decide_in_play({"rows": ok[:1]}, "keep")["decision"] == "keep_off"                      # no Pinnacle
    assert decide_in_play({"rows": [ok[0], {**ok[1], "leaders": None}]}, "keep")["decision"] == "keep_off"
    # Too few weeks for an interval: not proven worse, as with the settings.
    assert decide_in_play({"rows": [ok[0], half_time_row("pinnacle", True, (None, None))]}, "keep")["decision"] == "turn_on"


def test_in_play_comparison_agrees_with_a_plain_loop(pool):
    broken = [replace(pool.matches[0], half_time=None), replace(pool.matches[1], prices={}), *pool.matches[2:]]
    found = in_play_comparison(replace(pool, matches=broken), TUNING)
    assert found["count"] == len(broken) - 2 and found["dropped"] == {"half_time_missing": 1, "pinnacle_missing": 1}
    assert [r["forecast"] for r in found["rows"]] == ["model_today", "model_tuned", "pinnacle", "average"]
    runs = {**pool.models, **pool.goals}
    for row in found["rows"]:
        run = runs[row["forecast"]]
        losses, given, won = {False: [], True: []}, {False: [], True: []}, []
        for i, m in list(enumerate(broken))[2:]:
            h, a = m.half_time
            if h != a:
                won.append(m.outcome == (0 if h > a else 2))
            for adjust in (False, True):
                p = half_time_forecast(run.lam[i], run.mu[i], (h, a), pool.history.first_half_share[i], adjust=adjust)
                losses[adjust].append(-math.log(p[m.outcome]))
                if h != a:
                    given[adjust].append(p[0 if h > a else 2])
        assert row["log_loss_without"] == pytest.approx(np.mean(losses[False]))
        assert row["log_loss_with"] == pytest.approx(np.mean(losses[True]))
        assert row["log_loss"]["value"] == pytest.approx(np.mean(losses[True]) - np.mean(losses[False]))
        leaders = row["leaders"]
        assert (leaders["count"], leaders["won"]["value"]) == (len(won), pytest.approx(np.mean(won)))
        off = {}
        for key, adjust in (("without", False), ("with", True)):
            assert leaders[key]["predicted"] == pytest.approx(np.mean(given[adjust]))
            off[key] = abs(np.mean(given[adjust]) - np.mean(won))
        assert leaders["closer"] == (off["with"] < off["without"])
        assert leaders["with"]["predicted"] < leaders["without"]["predicted"]


def test_in_play_comparison_without_matches_or_leaders(pool):
    nothing = replace(pool, matches=[replace(m, half_time=None) for m in pool.matches])
    assert in_play_comparison(nothing, TUNING)["rows"] == []
    level = pool.select(np.array([m.half_time[0] == m.half_time[1] for m in pool.matches]))
    assert all(r["leaders"] is None for r in in_play_comparison(level, TUNING)["rows"])


def test_both_comparisons_agree_with_scoring_by_hand(pool):
    c = tuned_versus_today(pool)
    today, tuned = (pool.models[name].table for name in (MODEL_BASELINE, MODEL_TUNED))
    for market, loss in {
        "result": lambda t: np.mean([-math.log(row[m.outcome]) for row, m in zip(t, pool.matches)]),
        "over_under": lambda t: np.mean([-math.log(row[3] if m.is_over else 1 - row[3]) for row, m in zip(t, pool.matches)]),
    }.items():
        assert c[market]["today_log_loss"] == pytest.approx(loss(today))
        assert c[market]["log_loss"]["value"] == pytest.approx(loss(tuned) - loss(today))


def test_check_counts_gaps_without_looking_at_results():
    def match(i, season="2223", **changes):
        fair = {(s, m): read_prices(["2.0", "3.5", "3.9"] if m == "result" else ["1.9", "1.9"])
                for s in ("pinnacle", "average") for m in ("result", "over_under")}
        base = BacktestMatch(season, MatchResult(date(2022, 8, 6), f"H{i}", f"A{i}", 1, 0), (0, 0), fair)
        return replace(base, **changes)

    ok = [match(i) for i in range(94)]
    gap = {**ok[0].prices, ("pinnacle", "over_under"): read_prices(["", "1.9"])}
    c = check_season([*ok, *(match(i, prices=gap) for i in range(5)), match(9, half_time=None)], "2223")
    assert c["matches"] == 100 and c["half_time_missing"] == 1
    assert c["prices"]["pinnacle_over_under"] == {"missing": 5} and c["prices"]["average_result"] == {}
    assert c["lost"] == {"1X2": 0, "over/under": 0.05, "half-time": 0.01}
    assert not c["flagged"]                                   # exactly 5% is still allowed
    assert check_season([*ok, *(match(i, prices=gap) for i in range(6))], "2223")["flagged"]
    assert set(c) == {"matches", "half_time_missing", "prices", "lost", "flagged"}


def test_usable_counts_one_reason_per_match():
    m = replace(SMALL[0], season=EXAM[0], prices={}, half_time=None)
    keep, dropped = usable([m], ("pinnacle", "average"), "result", half_time=True)
    assert not keep[0] and dropped == {"half_time_missing": 1}
