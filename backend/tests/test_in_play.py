"""In-play model: the reference case, the share of goals left, freshness limits. Made-up numbers."""

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.core.goals_model import MatchResult, score_matrix
from app.core.in_play import (
    ADJUST_FOR_LEAD,
    LiveScore,
    LiveScoreError,
    age,
    check_minute,
    freshness,
    goals_still_to_come,
    in_play_score_matrix,
    lead_multipliers,
    limits,
    measure_first_half_share,
    until_next_limit,
)

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def live(home=0, away=0, phase="second_half", minute=60, added=5, entered=NOW) -> LiveScore:
    return LiveScore(home, away, phase, minute, added, entered)


def outcome(probs) -> tuple[float, float, float]:
    """Home win, draw, away win, in percent."""
    return tuple(100 * float(x) for x in (np.tril(probs, -1).sum(), np.trace(probs), np.triu(probs, 1).sum()))


# --- the table -------------------------------------------------------------------------------------

@pytest.mark.parametrize("minute, share_left, expected", [
    (60, 0.385, (77.3, 18.1, 4.7)),     # worked out separately, by hand
    (80, 0.165, (85.9, None, None)),    # why a late entry expires sooner:
    (90, 0.055, (94.1, None, None)),    # ten minutes later it's a different match
])
def test_reference_case(minute, share_left, expected):
    now = live(1, 0, minute=minute)
    s = goals_still_to_come(now, 0.45)
    assert s == pytest.approx(share_left)
    got = outcome(in_play_score_matrix(1.6, 1.2, now, s, adjust=False).probs)
    for value, wanted in zip(got, expected):
        assert wanted is None or value == pytest.approx(wanted, abs=0.05)


rates = st.floats(0.05, 5)
goals = st.integers(0, 10)


@given(rates, rates, goals, goals, st.floats(0.005, 1))
def test_table_is_a_brute_force_over_the_goals_still_to_come(lam, mu, h, a, s):
    got = in_play_score_matrix(lam, mu, live(h, a), s, adjust=False)
    assert got.probs.sum() == pytest.approx(1) and (got.probs >= 0).all()
    assert (got.probs[:h] == 0).all() and (got.probs[:, :a] == 0).all()   # goals never go down
    assert 0 <= got.tail_mass < 1

    more = score_matrix(lam * s, mu * s, 0.0, max_goals=30).probs        # rho = 0
    brute = np.zeros((11, 11))
    for x in range(11 - h):
        for y in range(11 - a):
            brute[h + x, a + y] = more[x, y]
    assert got.tail_mass == pytest.approx(1 - brute.sum(), abs=1e-9)
    assert got.probs == pytest.approx(brute / brute.sum(), abs=1e-9)


# --- the share still to come --------------------------------------------------------------------------

@given(st.floats(0.3, 0.6), st.integers(0, 15))
def test_share_falls_steadily_to_the_last_minute(share, added):
    clock = [live(phase="first_half", minute=m) for m in range(0, 49)]
    clock += [live(phase="second_half", minute=m, added=added) for m in range(46, 90 + added)]
    values = [goals_still_to_come(x, share) for x in clock]
    assert values[0] == pytest.approx(1)
    assert all(a > b for a, b in zip(values, values[1:]))

    # The first half can run past 45+3: then only the second half's goals are left, as at half-time.
    half_time = goals_still_to_come(live(phase="half_time", minute=None), share)
    assert half_time == pytest.approx(1 - share)
    assert goals_still_to_come(live(phase="first_half", minute=55), share) == pytest.approx(half_time)
    # Until full time there's always a minute left.
    last = goals_still_to_come(live(minute=89 + added, added=added), share)
    assert goals_still_to_come(live(minute=90 + added + 4, added=added), share) == pytest.approx(last) and last > 0


def test_45_plus_2_is_not_the_47th_minute():
    assert goals_still_to_come(live(phase="first_half", minute=47), 0.45) == pytest.approx(0.45 / 48 + 0.55)
    assert goals_still_to_come(live(phase="second_half", minute=47), 0.45) == pytest.approx(0.55 * 48 / 50)


@pytest.mark.parametrize("phase, minute, ok", [
    ("first_half", 0, True), ("first_half", 60, True), ("first_half", 61, False), ("first_half", -1, False),
    ("second_half", 44, False), ("second_half", 45, True), ("second_half", 120, True), ("second_half", 121, False),
    ("first_half", None, False), ("second_half", None, False),
])
def test_minutes_that_make_sense(phase, minute, ok):
    if ok:
        assert check_minute(phase, minute) == minute
    else:
        with pytest.raises(LiveScoreError):
            check_minute(phase, minute)


def test_half_time_has_no_minute():
    assert check_minute("half_time", 45) is None


def test_measured_share_needs_enough_goals_and_skips_unknown_half_times():
    def results(n, first_half):
        return [MatchResult(date(2026, 1, 1), "Reds", "Blues", 3, 1, first_half)] * n

    assert measure_first_half_share(results(125, 1)) == pytest.approx(0.25)            # 500 goals
    assert measure_first_half_share(results(124, 1)) is None                           # 496
    assert measure_first_half_share(results(125, 1) + results(50, None)) == pytest.approx(0.25)
    assert measure_first_half_share(results(500, None)) is None


# --- who is ahead ----------------------------------------------------------------------------------------

@st.composite
def moments(draw):
    """Any live score that can be entered."""
    phase = draw(st.sampled_from(["first_half", "half_time", "second_half"]))
    minute = {"first_half": st.integers(0, 60), "half_time": st.none(), "second_half": st.integers(45, 120)}[phase]
    return live(draw(goals), draw(goals), phase, draw(minute), draw(st.integers(0, 30)))


def test_the_adjustment_is_on():
    """The exam's conclusion was "turn on". Switching it off should be a decision, not an accident."""
    assert ADJUST_FOR_LEAD is True


@given(rates, rates, moments(), st.floats(0.3, 0.6))
def test_off_gives_exactly_the_numbers_from_before_the_adjustment(lam, mu, now, share):
    left = goals_still_to_come(now, share)
    # The whole calculation as it was before the adjustment was added, kept here on purpose.
    h, a = now.score
    more = score_matrix(lam * left, mu * left, rho=0.0, max_goals=max(1, 10 - min(h, a)))
    before = np.zeros((11, 11))
    before[h:, a:] = (more.probs * (1 - more.tail_mass))[: 11 - h, : 11 - a]
    before = before / float(before.sum())

    np.testing.assert_array_equal(in_play_score_matrix(lam, mu, now, left, adjust=False).probs, before)
    assert lead_multipliers(now, adjust=False) == (1, 1)


@pytest.mark.parametrize("score, home, away", [
    ((0, 0), 0.94, 0.94), ((2, 2), 0.94, 0.94), ((1, 0), 0.91, 1.08), ((1, 2), 1.08, 0.91),
    ((2, 0), 0.96, 1.13), ((0, 5), 1.13, 0.96),
])
def test_full_effect_from_half_time_on(score, home, away):
    for now in (live(*score, "half_time", None), live(*score, "second_half", 45), live(*score, "second_half", 93),
                live(*score, "first_half", 48), live(*score, "first_half", 55)):
        assert lead_multipliers(now, adjust=True) == pytest.approx((home, away))
    assert lead_multipliers(live(*score, "first_half", 0), adjust=True) == (1, 1)
    # Half-way through the first half, half the effect.
    halfway = lead_multipliers(live(*score, "first_half", 24), adjust=True)
    assert halfway == pytest.approx(((1 + home) / 2, (1 + away) / 2))


@given(rates, rates, goals, goals, st.floats(0.3, 0.6))
def test_the_adjustment_fades_in_without_a_jump(lam, mu, h, a, share):
    def table(now, adjust=True):
        return in_play_score_matrix(lam, mu, now, goals_still_to_come(now, share), adjust=adjust).probs

    kickoff = live(h, a, "first_half", 0)
    np.testing.assert_array_equal(table(kickoff), table(kickoff, adjust=False))
    half_time = table(live(h, a, "half_time", None))
    assert table(live(h, a, "first_half", 48)) == pytest.approx(half_time, abs=1e-12)
    assert table(live(h, a, "second_half", 45)) == pytest.approx(half_time, abs=1e-12)

    # Never more than a 48th of the way per minute.
    steps = [lead_multipliers(live(h, a, "first_half", m), adjust=True) for m in range(61)]
    for before, after in zip(steps, steps[1:]):
        assert max(abs(x - y) for x, y in zip(before, after)) <= 0.13 / 48 + 1e-12


@given(rates, rates, moments(), st.floats(0.3, 0.6))
def test_an_adjusted_table_is_still_a_table_and_has_no_favourite_side(lam, mu, now, share):
    left = goals_still_to_come(now, share)
    got = in_play_score_matrix(lam, mu, now, left, adjust=True)
    h, a = now.score
    assert got.probs.sum() == pytest.approx(1) and (got.probs >= 0).all() and 0 <= got.tail_mass < 1
    assert (got.probs[:h] == 0).all() and (got.probs[:, :a] == 0).all()
    swapped = in_play_score_matrix(mu, lam, live(a, h, now.phase, now.minute, now.added_time), left, adjust=True)
    assert swapped.probs.T == pytest.approx(got.probs, abs=1e-12)


def test_adjusted_half_time_chances_by_hand():
    # 1-0 at half-time with 55% of the goals to come. The leaders get 0.91 of their usual goals and
    # the team behind 1.08, each a plain Poisson sum.
    home_rate, away_rate = 1.6 * 0.55 * 0.91, 1.2 * 0.55 * 1.08
    chance = {"home": 0.0, "draw": 0.0, "away": 0.0}
    for x in range(10):
        for y in range(11):
            p = math.exp(-home_rate - away_rate) * home_rate**x * away_rate**y / (math.factorial(x) * math.factorial(y))
            chance["home" if 1 + x > y else "draw" if 1 + x == y else "away"] += p
    now = live(1, 0, "half_time", None)
    got = outcome(in_play_score_matrix(1.6, 1.2, now, goals_still_to_come(now, 0.45), adjust=True).probs)
    assert got == pytest.approx([100 * chance[k] for k in ("home", "draw", "away")], abs=1e-5)    # goals stop at 10
    plain = outcome(in_play_score_matrix(1.6, 1.2, now, goals_still_to_come(now, 0.45), adjust=False).probs)
    assert got[0] < plain[0] and got[1] > plain[1] and got[2] > plain[2]


# --- freshness -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("phase, minute, warn, hide", [
    ("first_half", 30, 3, 10),
    ("first_half", 60, 3, 10),          # 45+15 isn't late
    ("half_time", None, 15, 20),
    ("second_half", 74, 3, 10),
    ("second_half", 75, 3, 5),          # from here on the clock itself changes too much
    ("second_half", 93, 3, 5),
])
def test_limits(phase, minute, warn, hide):
    entry = live(phase=phase, minute=minute)
    assert limits(entry) == (timedelta(minutes=warn), timedelta(minutes=hide))

    def after(minutes, seconds=0):
        return NOW + timedelta(minutes=minutes, seconds=seconds)

    assert freshness(entry, NOW) == "fresh" == freshness(entry, after(warn, -1))
    assert freshness(entry, after(warn)) == "aging" == freshness(entry, after(hide, -1))
    assert freshness(entry, after(hide)) == "expired"

    # Following "until the next limit" lands exactly on each change.
    assert until_next_limit(entry, NOW) == timedelta(minutes=warn)
    assert until_next_limit(entry, after(warn)) == timedelta(minutes=hide - warn)
    assert until_next_limit(entry, after(hide, -1)) == timedelta(seconds=1)
    assert until_next_limit(entry, after(hide)) is None


def test_a_clock_set_back_doesnt_make_an_entry_negative_years_old():
    assert age(live(entered=NOW + timedelta(minutes=5)), NOW) == timedelta(0)
