"""Scenario probabilities against a brute force over every raw score, and the P/L chart."""

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.goals_model import score_matrix
from app.core.portfolio import ExposureError, compute_exposure
from app.core.probabilities import (
    chance_above,
    chance_below,
    distribution,
    expected_cents,
    kickoff_status,
    scenario_probabilities,
)
from tests.test_portfolio import SMALL_GOALS, Conflict, bet, brute_force_outcomes, pleg, portfolios

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


@settings(max_examples=200, deadline=None)
@given(portfolios(), st.data())
def test_probabilities_match_brute_force(bets, data):
    try:
        outcomes = brute_force_outcomes(bets, SMALL_GOALS)
    except Conflict:
        return
    try:
        e = compute_exposure(bets, max_goals=SMALL_GOALS)
    except ExposureError:
        raise AssertionError("the brute force saw no conflict") from None
    if not e.bets:
        return

    rate = st.floats(0.2, 3.5)
    tables = {m.match_id: score_matrix(data.draw(rate), data.draw(rate), data.draw(st.floats(-0.2, 0.2)), SMALL_GOALS).probs
              for m in e.matches}
    events = {ev.key: data.draw(st.floats(0, 1)) for ev in e.events}
    probs = scenario_probabilities(e, tables, events)

    assert (probs >= 0).all()
    assert probs.sum() == pytest.approx(1, abs=1e-9)

    # Every raw score and every yes/no, one at a time, with no grouping.
    raw = [
        (math.prod(tables[m][s] for m, s in scores.items())
         * math.prod(events[k] if r == "yes" else 1 - events[k] for k, r in yes_no.items()), total)
        for scores, yes_no, total in outcomes
    ]
    totals = [s.total_cents for s in e.scenarios]
    limit = data.draw(st.integers(0, 5000))
    assert expected_cents(totals, probs) == pytest.approx(sum(p * t for p, t in raw), abs=1e-6)
    assert chance_above(totals, probs, 0) == pytest.approx(sum(p for p, t in raw if t > 0), abs=1e-9)
    assert chance_below(totals, probs, -limit) == pytest.approx(sum(p for p, t in raw if t < -limit), abs=1e-9)


def test_worked_example():
    """$10 on the home team at 3.0, when it wins 40% of the time: 0.4 x 20 - 0.6 x 10 = +$2."""
    e = compute_exposure([bet(pleg(odds=3.0), stake=10)])
    table = np.zeros((11, 11))
    table[1, 0], table[0, 0], table[0, 1] = 0.4, 0.35, 0.25
    probs = scenario_probabilities(e, {1: table}, {})
    totals = [s.total_cents for s in e.scenarios]
    assert totals == [-1000, 2000] and probs.tolist() == pytest.approx([0.6, 0.4])
    assert expected_cents(totals, probs) == pytest.approx(200)
    assert chance_above(totals, probs, 0) == pytest.approx(0.4)
    # "More than $10" is strict: losing exactly $10 doesn't count.
    assert chance_below(totals, probs, -1000) == 0
    assert chance_below(totals, probs, -999) == pytest.approx(0.6)


def test_a_table_of_the_wrong_size_is_refused():
    e = compute_exposure([bet(pleg())])
    with pytest.raises(ValueError):
        scenario_probabilities(e, {1: score_matrix(1, 1, 0, max_goals=5).probs}, {})


# --- chart ---------------------------------------------------------------------------------------

@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(-300_000, 300_000), min_size=1, max_size=60), st.integers(2, 25))
def test_bars_never_mix_winning_and_losing(totals, max_bars):
    probs = np.full(len(totals), 1 / len(totals))
    bars = distribution(totals, probs, max_bars)
    assert sum(b.probability for b in bars) == pytest.approx(1)
    assert len([b for b in bars if b.low_cents != b.high_cents]) <= max_bars
    for b in bars:
        assert b.high_cents <= 0 or b.low_cents >= 0          # an edge at $0
        if b.min_total is None:
            assert b.probability == 0
        else:
            assert b.low_cents <= b.min_total <= b.max_total <= b.high_cents
            assert (b.min_total > 0) == (b.max_total > 0) and (b.min_total < 0) == (b.max_total < 0)
    for left, right in zip(bars, bars[1:]):
        assert left.high_cents == right.low_cents             # no gaps, so the axis is to scale


def test_small_and_empty_charts():
    assert distribution([], np.array([])) == ()
    [only] = distribution([0, 0], np.array([0.5, 0.5]))
    assert (only.low_cents, only.high_cents, only.probability) == (0, 0, 1)


# --- has it kicked off? --------------------------------------------------------------------------

@pytest.mark.parametrize("kickoff, day, expected", [
    (NOW + timedelta(seconds=1), date(2026, 12, 13), "upcoming"),
    (NOW, date(2026, 12, 13), "started"),                       # at kick-off, it has started
    (NOW - timedelta(minutes=10), date(2026, 12, 14), "started"),   # the time beats the typed date
    (NOW + timedelta(days=2), date(2026, 12, 1), "upcoming"),
    (None, date(2026, 12, 12), "started"),
    (None, date(2026, 12, 13), "unknown_today"),
    (None, date(2026, 12, 14), "upcoming"),
])
def test_kickoff_status(kickoff, day, expected):
    assert kickoff_status(kickoff, day, NOW, today=date(2026, 12, 13)) == expected


@pytest.mark.parametrize("kickoff, day, expected", [
    # Only a date: compared with the local date, although UTC is already on the 14th.
    (None, date(2026, 12, 12), "started"),
    (None, date(2026, 12, 13), "unknown_today"),
    (None, date(2026, 12, 14), "upcoming"),
    # An exact time: the local date plays no part.
    (datetime(2026, 12, 14, 0, 59, tzinfo=timezone.utc), date(2026, 12, 13), "started"),
    (datetime(2026, 12, 14, 1, 1, tzinfo=timezone.utc), date(2026, 12, 13), "upcoming"),
])
def test_kickoff_status_at_6pm_in_arizona(kickoff, day, expected):
    six_pm = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)      # 01:00 UTC the next day
    assert kickoff_status(kickoff, day, six_pm, today=date(2026, 12, 13)) == expected
