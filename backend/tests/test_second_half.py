"""Second-half goals by half-time state. Made-up leagues only."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.backtest import BASELINE, LEARNING, TUNING, run_history, run_market_goals, run_model, scored_matches
from app.core.backtest_report import MODEL_BASELINE, Pool, half_time_forecasts, report
from app.core.in_play import DEFAULT_ADDED_TIME, LiveScore, goals_still_to_come
from app.core.scoring import WeekBootstrap, week_of
from app.core.second_half import (
    ALL,
    ALL_LEADERS,
    ALL_LEVEL,
    GROUPS,
    group_factors,
    group_rows,
    lead_rows,
    level_rows,
    measure_second_half,
    second_half_goals,
    team_groups,
)
from tests.fake_seasons import fake_league
from tests.test_backtest import SMALL, SMALL_DAYS, make_pool, rewrite_from

SOURCES = [MODEL_BASELINE, "pinnacle"]


def pool_of(matches, seasons):
    """Like make_pool, without the market average, which isn't used here."""
    scored = scored_matches(matches, seasons)
    model = run_model(matches, seasons, BASELINE)
    return Pool(scored, run_history(matches, seasons), {MODEL_BASELINE: model},
                {"pinnacle": run_market_goals(scored, "pinnacle", model.rho)})


@pytest.fixture(scope="module")
def pool():
    return pool_of(fake_league([LEARNING[1], *TUNING], teams=10, seed=3).matches, TUNING)


# ---------------------------------------------------------------------------
# Does it find what is there?
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("leaders_score", [0.8, 1.0])
def test_finds_how_much_leaders_slow_down(leaders_score):
    # 3,540 scored matches, enough to tell 0.8 from 1 beyond doubt. One season of 60 teams, because
    # the slow part is one fit per match date and a big league has many matches on each. (Its seasons
    # last over a year, so they overlap. That's fine: only the dates matter.)
    league = fake_league([LEARNING[1], TUNING[0]], 60, seed=1, leaders_score=leaders_score)
    found = measure_second_half(pool_of(league.matches, TUNING[:1]), TUNING[:1])
    for source in SOURCES:
        rows = {r.group: r for r in found.sources[source].rows}
        for group in ("ahead by 1", "ahead by 2+"):
            assert rows[group].versus_level.value == pytest.approx(leaders_score, abs=0.08)
        ahead = rows["ahead by 1"].versus_level
        assert ahead.low < leaders_score < ahead.high
        assert (ahead.high < 1) == (leaders_score < 1)
        for group in ("behind by 1", "behind by 2+"):    # they never change their rate here
            assert rows[group].versus_level.value == pytest.approx(1, abs=0.1)
        if leaders_score == 1:
            assert all(r.ratio.value == pytest.approx(1, abs=0.08) for r in rows.values())
        # The adjustment moves the chance towards what happened.
        result = found.sources[source]
        if leaders_score < 1:
            assert result.leaders_adjusted["predicted"] < result.leaders["predicted"]


@pytest.mark.parametrize("push_lasts", [False, True])
def test_finds_whether_missing_wins_became_draws_or_defeats(push_lasts):
    # 3,540 scored matches: one season of 60 teams, for the same reason. The push is
    # far stronger than a real one, so that the split doesn't depend on luck. Following the
    # exact chances through the half gives 57-78% draws if it stops and 0-50% if it lasts.
    league = fake_league([LEARNING[1], TUNING[0]], 60, seed=2, push=2.5, push_lasts=push_lasts)
    found = measure_second_half(pool_of(league.matches, TUNING[:1]), TUNING[:1])
    for source in SOURCES:
        rows = {(r.lead, r.result): r.given.difference for r in found.sources[source].leads}
        win, draw, defeat = (rows[(ALL_LEADERS, result)] for result in ("win", "draw", "defeat"))
        assert win.low > 0 and draw.high < 0    # fewer wins and more draws than the app says
        assert defeat.high < 0                  # and more defeats: an early equaliser leaves time to lose
        became_draws = -draw.value / win.value
        assert became_draws < 0.4 if push_lasts else became_draws > 0.6


# ---------------------------------------------------------------------------
# The numbers, checked the slow way
# ---------------------------------------------------------------------------

def test_predicted_goals_are_the_ones_the_app_expects_at_half_time(pool):
    predicted = second_half_goals(pool.models[MODEL_BASELINE], pool.history)
    for i in range(0, len(pool.matches), 9):
        m = pool.matches[i]
        live = LiveScore(*m.half_time, "half_time", None, DEFAULT_ADDED_TIME, None)
        left = goals_still_to_come(live, pool.history.first_half_share[i])
        run = pool.models[MODEL_BASELINE]
        assert predicted[i] == pytest.approx([run.lam[i] * left, run.mu[i] * left])


def test_groups_agree_with_a_plain_loop(pool):
    predicted = second_half_goals(pool.goals["pinnacle"], pool.history)
    names = {-2: "behind by 2+", -1: "behind by 1", 0: "level", 1: "ahead by 1", 2: "ahead by 2+"}
    count, goals, expected = defaultdict(int), defaultdict(int), defaultdict(float)
    for m, (home, away) in zip(pool.matches, predicted):
        h, a = m.half_time
        for lead, scored, prediction in ((h - a, m.result.home_goals - h, home), (a - h, m.result.away_goals - a, away)):
            for group in (names[max(-2, min(2, lead))], ALL):
                count[group] += 1
                goals[group] += scored
                expected[group] += prediction
    rows = group_rows(pool.matches, predicted)
    assert [r.group for r in rows] == [*names.values(), ALL]
    ratio = {g: goals[g] / expected[g] for g in goals}
    for r in rows:
        assert (r.team_matches, r.actual) == (count[r.group], goals[r.group])
        assert r.predicted == pytest.approx(expected[r.group])
        assert r.ratio.value == pytest.approx(ratio[r.group])
        if r.group in ("level", ALL):
            assert r.versus_level is None
        else:
            assert r.versus_level.value == pytest.approx(ratio[r.group] / ratio["level"])
    assert count[ALL] == 2 * len(pool.matches) and count["ahead by 1"] == count["behind by 1"]


def test_ratio_of_ratios_agrees_with_redrawing_week_by_week():
    rng = np.random.default_rng(5)
    days = [m.result.day for m in SMALL[:60]]
    top, base_top = rng.poisson(1.5, 60), rng.poisson(1.5, 60)
    bottom, base_bottom = rng.uniform(1, 2, 60), rng.uniform(1, 2, 60)
    bootstrap = WeekBootstrap(days, resamples=400)
    found = bootstrap.ratio_of_ratios(top, bottom, base_top, base_bottom)

    weeks = sorted({week_of(d) for d in days})
    draws = np.random.default_rng(20_261_225).multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), size=400)
    results = []
    for draw in draws:
        rows = [i for week, times in zip(weeks, draw) for i, d in enumerate(days) if week_of(d) == week for _ in range(times)]
        results.append(top[rows].sum() / bottom[rows].sum() / (base_top[rows].sum() / base_bottom[rows].sum()))
    assert found.value == pytest.approx(top.sum() / bottom.sum() / (base_top.sum() / base_bottom.sum()))
    assert (found.low, found.high) == pytest.approx(tuple(np.percentile(results, [2.5, 97.5])))


def test_ratio_of_ratios_without_enough_to_go_on():
    one, none = np.ones(3), np.zeros(3)
    few = WeekBootstrap([m.result.day for m in SMALL[:3]])
    assert few.ratio_of_ratios(one, one, one, 2 * one).value == 2 and few.ratio_of_ratios(one, one, one, one).low is None
    for empty in ((one, none, one, one), (one, one, one, none), (one, one, none, one)):
        assert few.ratio_of_ratios(*empty).value is None


def test_leaders_before_and_after_the_adjustment(pool):
    found = measure_second_half(pool, TUNING)
    for source, run in ((MODEL_BASELINE, pool.models[MODEL_BASELINE]), ("pinnacle", pool.goals["pinnacle"])):
        result = found.sources[source]
        ratio = {r.group: r.ratio.value for r in result.rows}
        given, adjusted, won = [], [], []
        for i, m in enumerate(pool.matches):
            h, a = m.half_time
            if h == a:
                continue
            leader = 0 if h > a else 2
            home, away = (ratio[GROUPS[max(-2, min(2, lead))]] for lead in (h - a, a - h))
            one, share = pool.matches[i:i + 1], pool.history.first_half_share[i:i + 1]
            given.append(half_time_forecasts(run.lam[i:i + 1], run.mu[i:i + 1], one, share, adjust=False)[0, leader])
            adjusted.append(half_time_forecasts(run.lam[i:i + 1] * home, run.mu[i:i + 1] * away, one, share, adjust=False)[0, leader])
            won.append(m.outcome == leader)
        for row, chances in ((result.leaders, given), (result.leaders_adjusted, adjusted)):
            assert row["count"] == len(won) and row["won"]["value"] == pytest.approx(np.mean(won))
            assert row["predicted"] == pytest.approx(np.mean(chances))
            assert row["difference"]["value"] == pytest.approx(np.mean(chances) - np.mean(won))
            assert row["difference"]["low"] < row["difference"]["value"] < row["difference"]["high"]


def test_leads_agree_with_a_plain_loop(pool):
    found = measure_second_half(pool, TUNING)
    for source, run in ((MODEL_BASELINE, pool.models[MODEL_BASELINE]), ("pinnacle", pool.goals["pinnacle"])):
        ratio = {r.group: r.ratio.value for r in found.sources[source].rows}
        seen = defaultdict(list)    # (lead, result) -> (given, adjusted, happened) per match
        for i, m in enumerate(pool.matches):
            h, a = m.half_time
            if h == a:
                continue
            home, away = (ratio[GROUPS[max(-2, min(2, lead))]] for lead in (h - a, a - h))
            one, share = pool.matches[i:i + 1], pool.history.first_half_share[i:i + 1]
            given = half_time_forecasts(run.lam[i:i + 1], run.mu[i:i + 1], one, share, adjust=False)[0]
            adjusted = half_time_forecasts(run.lam[i:i + 1] * home, run.mu[i:i + 1] * away, one, share, adjust=False)[0]
            margin = m.result.home_goals - m.result.away_goals
            if a > h:    # turn it round, so the team that led always comes first
                given, adjusted, margin = given[::-1], adjusted[::-1], -margin
            for lead in (ALL_LEADERS, "ahead by 1" if abs(h - a) == 1 else "ahead by 2+"):
                for k, (result, happened) in enumerate((("win", margin > 0), ("draw", margin == 0), ("defeat", margin < 0))):
                    seen[(lead, result)].append((given[k], adjusted[k], happened))
        rows = found.sources[source].leads
        assert [(r.lead, r.result) for r in rows] == [
            (lead, result) for lead in (ALL_LEADERS, "ahead by 1", "ahead by 2+") for result in ("win", "draw", "defeat")]
        for r in rows:
            given, adjusted, happened = np.mean(seen[(r.lead, r.result)], axis=0)
            assert r.matches == len(seen[(r.lead, r.result)])
            for chance, expected in ((r.given, given), (r.adjusted, adjusted)):
                assert (chance.given, chance.happened) == pytest.approx((expected, happened))
                assert chance.difference.value == pytest.approx(expected - happened)
                assert chance.difference.low < chance.difference.value < chance.difference.high
        # The wins are the table of leaders seen from another side, down to the interval.
        for chance, leaders in ((rows[0].given, found.sources[source].leaders),
                                (rows[0].adjusted, found.sources[source].leaders_adjusted)):
            assert (chance.given, chance.happened) == (leaders["predicted"], leaders["won"]["value"])
            assert vars(chance.difference) == leaders["difference"]


def test_level_matches_agree_with_a_plain_loop(pool):
    found = measure_second_half(pool, TUNING)
    for source, run in ((MODEL_BASELINE, pool.models[MODEL_BASELINE]), ("pinnacle", pool.goals["pinnacle"])):
        predicted = second_half_goals(run, pool.history)
        seen = defaultdict(list)    # score -> (goals predicted, goals scored, draw given, drawn) per match
        for i, m in enumerate(pool.matches):
            h, a = m.half_time
            if h != a:
                continue
            chance = half_time_forecasts(run.lam[i:i + 1], run.mu[i:i + 1], pool.matches[i:i + 1],
                                         pool.history.first_half_share[i:i + 1], adjust=False)[0, 1]
            for score in ("0-0" if h == 0 else "1-1 or higher", ALL_LEVEL):
                seen[score].append((sum(predicted[i]), m.result.home_goals + m.result.away_goals - h - a,
                                    chance, m.result.home_goals == m.result.away_goals))
        rows = found.sources[source].level
        assert [r.score for r in rows] == ["0-0", "1-1 or higher", ALL_LEVEL]
        for r in rows:
            expected, scored, given, drawn = np.sum(seen[r.score], axis=0)
            assert (r.matches, r.actual) == (len(seen[r.score]), scored)
            assert (r.predicted, r.ratio.value) == pytest.approx((expected, scored / expected))
            assert (r.draw.given, r.draw.happened) == pytest.approx((given / r.matches, drawn / r.matches))
            assert r.draw.difference.value == pytest.approx((given - drawn) / r.matches)
            assert r.draw.difference.low < r.draw.difference.value < r.draw.difference.high
        level = next(r for r in found.sources[source].rows if r.group == "level")
        assert (rows[-1].ratio, 2 * rows[-1].matches) == (level.ratio, level.team_matches)


def test_leads_and_level_scores_nobody_had(pool):
    one_up = [m for m in pool.matches if m.half_time == (1, 0)][:15]
    chances, goals = np.full((15, 3), 1 / 3), np.ones((15, 2))
    assert {r.lead for r in lead_rows(one_up, chances, chances)} == {ALL_LEADERS, "ahead by 1"}
    assert all(r.matches == 0 and r.ratio.value is None and r.draw is None for r in level_rows(one_up, goals, chances))
    goalless = [m for m in pool.matches if m.half_time == (0, 0)][:15]
    assert lead_rows(goalless, chances, chances) == []
    assert [r.matches for r in level_rows(goalless, goals, chances)] == [15, 0, 15]


def test_the_unadjusted_chance_is_the_one_on_the_model_lab_page():
    pool = make_pool(fake_league([LEARNING[1], *TUNING], teams=8, seed=6).matches, TUNING)
    page = {row["forecast"]: row for row in report(pool, TUNING)["half_time"]["leaders"]}
    found = measure_second_half(pool, TUNING)
    for source in SOURCES:
        for key in ("count", "predicted", "won", "difference"):
            assert found.sources[source].leaders[key] == page[source][key]


# ---------------------------------------------------------------------------
# The same matches, and no leakage
# ---------------------------------------------------------------------------

def test_both_sources_use_the_same_matches_and_gaps_are_counted(pool):
    broken = list(pool.matches)
    broken[0] = replace(broken[0], half_time=None)
    broken[1] = replace(broken[1], prices={})
    found = measure_second_half(replace(pool, matches=broken), TUNING)
    assert found.matches == len(broken) - 2 and found.dropped == {"half_time_missing": 1, "pinnacle_missing": 1}
    for source in SOURCES:
        result = found.sources[source]
        assert result.rows[-1].team_matches == 2 * found.matches
        assert sum(rows[-1].actual for rows in result.by_season.values()) == result.rows[-1].actual
        assert list(result.by_season) == list(TUNING)
    nothing = measure_second_half(replace(pool, matches=[replace(m, half_time=None) for m in broken]), TUNING)
    assert nothing.matches == 0 and nothing.sources == {}


def test_a_group_nobody_was_in_is_left_unadjusted(pool):
    level = [m for m in pool.matches if m.half_time[0] == m.half_time[1]][:20]
    rows = group_rows(level, np.ones((20, 2)))
    assert rows[-2].team_matches == 0 and rows[-2].ratio.value is None and rows[-2].versus_level.value is None
    np.testing.assert_array_equal(group_factors(np.array([[2, -2]]), rows), [[1, 1]])
    assert group_factors(team_groups(level), rows)[0, 0] == rows[2].ratio.value


@given(st.sampled_from(SMALL_DAYS))
@settings(max_examples=8, deadline=None)
def test_later_results_never_change_the_predicted_second_half_goals(day):
    until = np.array([m.result.day <= day for m in scored_matches(SMALL, ["1920"])])
    before, after = (pool_of(ms, ["1920"]) for ms in (SMALL, rewrite_from(SMALL, day)))
    for goals in (lambda p: p.models[MODEL_BASELINE], lambda p: p.goals["pinnacle"]):
        np.testing.assert_array_equal(second_half_goals(goals(before), before.history)[until],
                                      second_half_goals(goals(after), after.history)[until])
