"""Exposure across every scenario: worked examples plus a brute-force property test."""

import itertools
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.hedge import round_money
from app.core.portfolio import (
    ExposureError,
    PortfolioBet,
    PortfolioLeg,
    compute_exposure,
    find_custom_events,
)
from app.core.settlement import LegSpec, MatchOutcome, bet_payout, settle_leg, validate_leg

# --- builders ------------------------------------------------------------------------

_next_id = itertools.count(1)


def pleg(match_id=1, market="match_result", selection="home", odds=2.0, line=None, description=None,
         score=None, custom_result=None) -> PortfolioLeg:
    home, away = score if score else (None, None)
    return PortfolioLeg(
        id=next(_next_id),
        match_id=match_id,
        match_label=f"Match {match_id}",
        spec=validate_leg(LegSpec(market, selection, odds, line, description)),
        known=MatchOutcome(home_goals=home, away_goals=away, custom_result=custom_result),
    )


def bet(*legs: PortfolioLeg, stake=10.0) -> PortfolioBet:
    return PortfolioBet(id=next(_next_id), stake_cents=round(stake * 100), legs=tuple(legs))


def totals(exposure) -> list[float]:
    return [s.total_cents / 100 for s in exposure.scenarios]


# --- worked examples ------------------------------------------------------------------

def test_no_bets_means_no_scenarios():
    e = compute_exposure([])
    assert e.scenario_count == 0
    assert e.worst_case_cents is None and e.best_case_cents is None


def test_single_home_win():
    e = compute_exposure([bet(pleg(odds=2.5), stake=10)])
    assert e.scenario_count == 2
    assert totals(e) == [-10.0, 15.0]
    assert e.worst_case_cents == -1000 and e.best_case_cents == 1500
    assert e.open_stake_cents == 1000
    # Every score 0-0 .. 10-10 lands in exactly one scenario.
    assert sum(s.score_count for s in e.matches[0].scenarios) == 121


def test_examples_are_typical_scores():
    e = compute_exposure([bet(pleg())])
    home_win = next(s for s in e.matches[0].scenarios if next(iter(s.leg_results.values())) == "win")
    assert home_win.example_scores == ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1))


def test_over_under_whole_line_has_a_push():
    e = compute_exposure([bet(pleg(market="over_under", selection="over", line=2.0, odds=2.0))])
    assert totals(e) == [-10.0, 0.0, 10.0]
    results = sorted(next(iter(s.leg_results.values())) for s in e.matches[0].scenarios)
    assert results == ["lose", "push", "win"]


def test_asian_quarter_handicap():
    e = compute_exposure([bet(pleg(market="handicap", selection="home", line=-0.25, odds=2.0))])
    results = {next(iter(s.leg_results.values())) for s in e.matches[0].scenarios}
    assert results == {"win", "half_lose", "lose"}
    assert totals(e) == [-10.0, -5.0, 10.0]


def test_parlay_with_one_match_finished():
    finished = pleg(match_id=1, odds=2.0, score=(2, 0))   # already won
    pending = pleg(match_id=2, odds=3.0)
    e = compute_exposure([bet(finished, pending, stake=10)])
    assert [m.match_id for m in e.matches] == [2]          # match 1 is fixed, not a column
    assert totals(e) == [-10.0, 50.0]                      # 10 x 2 x 3 - 10


def test_parlay_with_a_lost_leg_is_not_open():
    lost = pleg(match_id=1, score=(0, 1))
    e = compute_exposure([bet(lost, pleg(match_id=2))])
    assert e.bets == () and e.scenario_count == 0


def test_same_custom_event_on_two_bets_is_one_event():
    a = bet(pleg(market="custom", selection="yes", odds=3.0, description="Next corner: Arsenal"))
    b = bet(pleg(market="custom", selection="no", odds=1.5, description="  next corner: ARSENAL "))
    e = compute_exposure([a, b])
    assert len(e.events) == 1
    assert e.scenario_count == 2
    assert totals(e) == [-5.0, 10.0]  # "no": -10 + 5;  "yes": +20 - 10
    yes = next(s for s in e.scenarios if s.events == ("yes",))
    assert yes.bet_profit_cents == (2000, -1000)


def test_same_description_on_different_matches_is_two_events():
    a = bet(pleg(match_id=1, market="custom", selection="yes", description="Red card"))
    b = bet(pleg(match_id=2, market="custom", selection="yes", description="Red card"))
    assert compute_exposure([a, b]).scenario_count == 4


def test_one_settled_leg_settles_the_whole_event():
    settled = bet(pleg(market="custom", selection="yes", odds=3.0, description="Pen", custom_result="yes"))
    other = bet(pleg(market="custom", selection="yes", odds=2.0, description="pen"))
    e = compute_exposure([settled, other])
    # Both legs are settled through the event, so nothing is open.
    assert e.bets == () and e.events == ()


def test_conflict_on_an_open_bet_raises():
    settled = bet(pleg(match_id=7, market="custom", selection="yes", description="Pen", custom_result="yes"))
    # This parlay's custom leg says "no" happened (so it won) and it still has an open leg.
    still_open = bet(pleg(match_id=7, market="custom", selection="no", description="PEN", custom_result="no"),
                     pleg(match_id=8))
    with pytest.raises(ExposureError, match=r'"Pen" \(Match 7\)'):
        compute_exposure([settled, still_open])


def test_conflict_between_settled_bets_is_ignored():
    won = bet(pleg(match_id=7, market="custom", selection="yes", description="Pen", custom_result="yes"))
    lost = bet(pleg(match_id=7, market="custom", selection="yes", description="PEN", custom_result="no"))
    unrelated = bet(pleg(match_id=8, odds=2.5))
    e = compute_exposure([won, lost, unrelated])
    assert [b.id for b in e.bets] == [unrelated.id]
    assert e.events == ()
    assert totals(e) == [-10.0, 15.0]


def test_find_custom_events_marks_conflicts():
    a = bet(pleg(market="custom", selection="yes", description="Pen", custom_result="yes"))
    b = bet(pleg(market="custom", selection="yes", description="pen", custom_result="no"))
    [event] = find_custom_events([a, b])
    assert event.conflicting and event.result is None


def test_find_custom_events_takes_any_settled_result():
    legs = [pleg(market="custom", selection="yes", description="Pen"),
            pleg(market="custom", selection="no", description="pen", custom_result="no")]
    [event] = find_custom_events([bet(legs[0]), bet(legs[1])])
    assert event.result == "no"
    assert event.leg_ids == tuple(sorted(leg.id for leg in legs))


def test_scenario_cap_raises_before_computing():
    legs = [pleg(market="custom", selection="yes", description=f"Event {i}") for i in range(14)]
    with pytest.raises(ExposureError, match="16,384"):
        compute_exposure([bet(*legs)])


def test_row_total_is_sum_of_rounded_bet_profits():
    # Each bet profits 3.333 when it wins. Shown rounded that's 3.33 + 3.33, so the total
    # must be 6.66, not 6.67 (the rounded unrounded sum).
    a = bet(pleg(odds=1.3333), stake=10)
    b = bet(pleg(odds=1.3333), stake=10)
    e = compute_exposure([a, b])
    for s in e.scenarios:
        assert s.total_cents == sum(s.bet_profit_cents)
    assert totals(e)[-1] == 6.66


def test_ties_are_sorted_deterministically():
    # Two independent matches, the same bet on each: two scenarios tie at 0.
    e = compute_exposure([bet(pleg(match_id=1)), bet(pleg(match_id=2))])
    keys = [(s.total_cents, s.match_scenarios, s.events) for s in e.scenarios]
    assert keys == sorted(keys)


# --- property test: grouped result == brute force ------------------------------------------

SMALL_GOALS = 4  # keep the brute force fast: 5 x 5 scores per match

ODDS = [1.5, 1.91, 2.0, 2.5, 3.4]
OU_LINES = [0.5, 1.0, 1.25, 1.5, 2.0, 2.25, 2.5, 2.75, 3.5]
HANDICAPS = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
DESCRIPTIONS = ["Pen", " pen ", "PEN", "Red card"]


@st.composite
def leg_specs(draw) -> tuple[LegSpec, str | None]:
    """A valid leg plus, for custom legs, its own (maybe missing) custom_result."""
    market = draw(st.sampled_from(["match_result", "over_under", "btts", "correct_score", "handicap", "custom"]))
    odds = draw(st.sampled_from(ODDS))
    line = None
    description = None
    custom_result = None
    if market == "match_result":
        selection = draw(st.sampled_from(["home", "draw", "away"]))
    elif market == "over_under":
        selection = draw(st.sampled_from(["over", "under"]))
        line = draw(st.sampled_from(OU_LINES))
    elif market == "btts":
        selection = draw(st.sampled_from(["yes", "no"]))
    elif market == "correct_score":
        selection = f"{draw(st.integers(0, 3))}-{draw(st.integers(0, 3))}"
    elif market == "handicap":
        selection = draw(st.sampled_from(["home", "away"]))
        line = draw(st.sampled_from(HANDICAPS))
    else:
        selection = draw(st.sampled_from(["yes", "no"]))
        description = draw(st.sampled_from(DESCRIPTIONS))
        custom_result = draw(st.sampled_from([None, None, None, "yes", "no"]))
    return validate_leg(LegSpec(market, selection, odds, line, description)), custom_result


@st.composite
def portfolios(draw) -> list[PortfolioBet]:
    match_count = draw(st.integers(1, 2))
    scores = [draw(st.none() | st.tuples(st.integers(0, 4), st.integers(0, 4))) for _ in range(match_count)]
    bets = []
    leg_id = itertools.count(1)
    for bet_id in range(1, draw(st.integers(1, 3)) + 1):
        legs = []
        for _ in range(draw(st.integers(1, 3))):
            match_id = draw(st.integers(1, match_count))
            spec, custom_result = draw(leg_specs())
            home, away = scores[match_id - 1] or (None, None)
            legs.append(PortfolioLeg(next(leg_id), match_id, f"Match {match_id}", spec,
                                     MatchOutcome(home, away, custom_result)))
        bets.append(PortfolioBet(bet_id, draw(st.integers(100, 5000)), tuple(legs)))
    return bets


class Conflict(Exception):
    pass


def brute_force_outcomes(bets: list[PortfolioBet], max_goals: int) -> list[tuple[dict, dict, int]]:
    """Every raw score of every open match x every yes/no of every open event, no grouping:
    ({match id: score}, {event key: yes/no}, total profit in cents).

    Written independently of portfolio.py: its own event grouping, its own open-bet check.
    """
    def key(leg):
        return (leg.match_id, (leg.spec.description or "").strip().casefold())

    # Event results: any settled leg settles its whole event, unless settled legs disagree.
    seen: dict = {}
    for b in bets:
        for leg in b.legs:
            if leg.spec.market == "custom" and leg.known.custom_result is not None:
                seen.setdefault(key(leg), set()).add(leg.known.custom_result)
    settled = {k: next(iter(r)) for k, r in seen.items() if len(r) == 1}
    conflicted = {k for k, r in seen.items() if len(r) > 1}

    def result(leg, score, events):
        if leg.spec.market == "custom":
            if key(leg) in conflicted:  # no single answer: the leg keeps its own result
                return settle_leg(leg.spec, leg.known)
            return settle_leg(leg.spec, MatchOutcome(custom_result=settled.get(key(leg), events.get(key(leg)))))
        home, away = score.get(leg.match_id, (leg.known.home_goals, leg.known.away_goals))
        return settle_leg(leg.spec, MatchOutcome(home_goals=home, away_goals=away))

    def payout(b, score, events):
        return bet_payout(b.stake_cents / 100, [(leg.spec.odds, result(leg, score, events)) for leg in b.legs])

    open_bets = [b for b in bets if payout(b, {}, {}) is None]
    if any(key(leg) in conflicted for b in open_bets for leg in b.legs if leg.spec.market == "custom"):
        raise Conflict  # only a conflict an open bet depends on is an error
    open_matches = sorted({leg.match_id for b in open_bets for leg in b.legs
                           if leg.spec.market != "custom" and not leg.known.has_score})
    open_events = sorted({key(leg) for b in open_bets for leg in b.legs
                          if leg.spec.market == "custom" and key(leg) not in settled})
    if not open_bets:
        return []

    raw_scores = [(h, a) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    out = []
    for combo in itertools.product(raw_scores, repeat=len(open_matches)):
        score = dict(zip(open_matches, combo))
        for yes_no in itertools.product(["yes", "no"], repeat=len(open_events)):
            events = dict(zip(open_events, yes_no))
            total = 0
            for b in open_bets:
                p = payout(b, score, events)
                assert p is not None
                total += round(round_money(p - b.stake_cents / 100) * 100)
            out.append((score, events, total))
    return out


def brute_force_totals(bets: list[PortfolioBet], max_goals: int) -> list[int]:
    return [total for _, _, total in brute_force_outcomes(bets, max_goals)]


@settings(max_examples=200, deadline=None)
@given(portfolios())
def test_grouped_scenarios_match_brute_force(bets):
    try:
        expected = brute_force_totals(bets, SMALL_GOALS)
    except Conflict:
        with pytest.raises(ExposureError):
            compute_exposure(bets, max_goals=SMALL_GOALS)
        return

    e = compute_exposure(bets, max_goals=SMALL_GOALS)
    got = [s.total_cents for s in e.scenarios]

    if not expected:
        assert got == [] and e.worst_case_cents is None
        return
    assert e.worst_case_cents == min(expected)
    assert e.best_case_cents == max(expected)
    assert set(got) == set(expected)

    # Weighting each scenario by how many raw scores it stands for gives back every raw combination.
    weight = sum(math.prod(m.scenarios[i].score_count for m, i in zip(e.matches, s.match_scenarios))
                 for s in e.scenarios)
    assert weight == len(expected)
