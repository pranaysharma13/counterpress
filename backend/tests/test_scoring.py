"""Scores, intervals and calibration, checked by hand and against slow, obvious versions."""

import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.scoring import (
    ScoringError,
    WeekBootstrap,
    brier_scores,
    calibration,
    gap_closed,
    log_losses,
    week_of,
    wilson,
)

DAYS = [date(2020, 8, 11) + timedelta(days=3 * i) for i in range(200)]


def test_hand_worked_scores():
    p = np.array([[0.5, 0.3, 0.2]])
    assert log_losses(p, np.array([0]))[0] == pytest.approx(0.6931, abs=5e-5)
    assert brier_scores(p, np.array([0]))[0] == pytest.approx(0.38)
    # An away win instead: 0.5^2 + 0.3^2 + 0.8^2.
    assert brier_scores(p, np.array([2]))[0] == pytest.approx(0.98)


def test_perfect_and_worst_forecasts():
    p = np.array([[1.0, 0.0, 0.0]])
    assert log_losses(p, np.array([0]))[0] == 0 and brier_scores(p, np.array([0]))[0] == 0
    assert brier_scores(p, np.array([1]))[0] == 2


@pytest.mark.parametrize("probs, outcome, message", [
    ([1.0, 0.0, 0.0], 1, "0% chance"),              # never capped quietly
    ([0.5, 0.3, 0.1], 0, "sum to 1"),
    ([1.2, -0.1, -0.1], 0, "sum to 1"),
    ([math.nan, 0.5, 0.5], 1, "sum to 1"),
])
def test_impossible_forecasts_are_refused(probs, outcome, message):
    with pytest.raises(ScoringError, match=message):
        log_losses(np.array([probs]), np.array([outcome]))


@given(st.lists(st.tuples(*[st.floats(0.01, 1)] * 3, st.integers(0, 2)), min_size=1, max_size=20))
def test_scores_match_a_plain_loop(rows):
    probs = np.array([[a, b, c] for a, b, c, _ in rows])
    probs /= probs.sum(axis=1, keepdims=True)
    outcomes = np.array([o for *_, o in rows])
    for i, (loss, brier) in enumerate(zip(log_losses(probs, outcomes), brier_scores(probs, outcomes))):
        assert loss == pytest.approx(-math.log(probs[i][outcomes[i]]))
        assert brier == pytest.approx(sum((probs[i][k] - (k == outcomes[i])) ** 2 for k in range(3)))


def test_weeks_run_tuesday_to_monday():
    tuesday = date(2026, 12, 15)
    assert tuesday.weekday() == 1
    assert len({week_of(tuesday + timedelta(days=i)) for i in range(7)}) == 1
    assert week_of(tuesday + timedelta(days=7)) == week_of(tuesday) + 1 == week_of(tuesday - timedelta(days=1)) + 2


def test_the_interval_is_the_same_on_every_run_and_in_any_order():
    values = np.random.default_rng(3).normal(0.1, 1, len(DAYS))
    first = WeekBootstrap(DAYS).mean(values)
    assert WeekBootstrap(DAYS).mean(values) == first
    backwards = WeekBootstrap(DAYS[::-1]).mean(values[::-1])
    assert (backwards.low, backwards.high) == pytest.approx((first.low, first.high))
    assert first.value == pytest.approx(values.mean())
    assert first.low < first.value < first.high


def test_whole_weeks_are_redrawn_not_single_matches():
    # Every match of a week has the same value, 100 matches a week for 20 weeks. The real
    # evidence is 20 numbers, so the interval must be about 10 times wider than for 2,000.
    week_values = np.random.default_rng(1).normal(0, 1, 20)
    days = [date(2020, 8, 11) + timedelta(weeks=w) for w in range(20) for _ in range(100)]
    i = WeekBootstrap(days).mean(np.repeat(week_values, 100))
    assert (i.high - i.low) == pytest.approx(2 * 1.96 * week_values.std() / math.sqrt(20), rel=0.1)


def test_the_bootstrap_matches_redrawing_the_weeks_one_by_one():
    rng = np.random.default_rng(5)
    values = rng.normal(0, 1, 200)
    by_week = {}
    for d, v in zip(DAYS, values):
        by_week.setdefault(week_of(d), []).append(v)
    weeks = list(by_week.values())
    means = [np.mean([v for w in rng.integers(0, len(weeks), len(weeks)) for v in weeks[w]]) for _ in range(4000)]
    slow, fast = np.percentile(means, [2.5, 97.5]), WeekBootstrap(DAYS).mean(values)
    assert (fast.low, fast.high) == pytest.approx(tuple(slow), abs=0.015)


def test_too_few_weeks_give_no_interval():
    i = WeekBootstrap(DAYS[:5]).mean(np.arange(5))
    assert (i.value, i.low, i.high) == (2.0, None, None)


def test_gap_closed():
    n = len(DAYS)
    boot = WeekBootstrap(DAYS)
    naive, market = np.full(n, 1.10), np.full(n, 1.00)
    assert gap_closed(naive, np.full(n, 1.02), market, boot).value == pytest.approx(0.8)
    assert gap_closed(naive, naive, market, boot).value == pytest.approx(0)
    # No gap to close: the market is no better than the naive guess.
    assert gap_closed(naive, market, naive, boot).value is None


@given(st.data())
@settings(max_examples=50)
def test_calibration_bins(data):
    n = data.draw(st.integers(1, 120))
    chances = np.array(data.draw(st.lists(st.floats(0, 1), min_size=n, max_size=n)))
    happened = np.array(data.draw(st.lists(st.booleans(), min_size=n, max_size=n)))
    bins = calibration(chances, happened)
    assert sum(b.count for b in bins) == n
    assert len(bins) == min(10, n) and max(b.count for b in bins) - min(b.count for b in bins) <= 1
    assert [b.predicted for b in bins] == pytest.approx(sorted(b.predicted for b in bins))
    assert sum(b.observed * b.count for b in bins) == pytest.approx(happened.sum())
    for b in bins:
        assert 0 <= b.low <= b.observed + 1e-12 and b.observed <= b.high + 1e-12 <= 1 + 1e-11


def test_wilson():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)   # the usual textbook example
    assert wilson(0, 20)[0] == 0 and wilson(0, 20)[1] > 0.1
