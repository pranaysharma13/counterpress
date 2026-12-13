"""Hedge optimizer: cross-checks with the closed-form hedge, hand-worked cases, properties."""

import itertools

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app.core import hedge, optimizer
from app.core.hedge import round_money
from app.core.optimizer import OptimizerError, optimize_hedge
from app.core.portfolio import ExposureError, PortfolioBet, PortfolioLeg, compute_exposure, to_cents
from app.core.settlement import LegSpec, MatchOutcome, bet_payout, multiplier, settle_leg, validate_leg
from tests.test_portfolio import ODDS, leg_specs, portfolios

_ids = itertools.count(1)


def pleg(market="match_result", selection="home", odds=2.0, line=None, description=None, match_id=1,
         score=None, custom_result=None, leg_id=None) -> PortfolioLeg:
    home, away = score if score else (None, None)
    return PortfolioLeg(
        id=leg_id if leg_id is not None else next(_ids),
        match_id=match_id,
        match_label=f"Match {match_id}",
        spec=validate_leg(LegSpec(market, selection, odds, line, description)),
        known=MatchOutcome(home, away, custom_result),
    )


def cand(n, market="match_result", selection="draw", odds=2.0, line=None, description=None, match_id=1, score=None):
    """Hedge candidate number n (ids -1, -2, ...)."""
    return pleg(market, selection, odds, line, description, match_id, score, leg_id=-n)


def single(leg: PortfolioLeg, stake=10.0) -> PortfolioBet:
    return PortfolioBet(next(_ids), round(stake * 100), (leg,))


# --- cross-check against the closed-form two-outcome hedge ---------------------------------

PAIRS = [(10, 10.0, 2.0), (10, 3.0, 1.6), (25, 2.2, 1.9), (10, 10.0, 1 + 100 / 110), (40, 1.5, 3.2)]


@pytest.mark.parametrize("stake, o1, o2", PAIRS)
def test_protect_matches_full_hedge(stake, o1, o2):
    # Over/under 2.5 are exact opposites: exactly one of them wins.
    bets = [single(pleg("over_under", "over", o1, 2.5), stake)]
    plan = optimize_hedge(bets, [cand(1, "over_under", "under", o2, 2.5)], "protect", budget=100_000)
    expected = hedge.full_hedge(stake, o1, o2)
    assert abs(plan.stakes_cents[0] - round(expected.hedge_stake * 100)) <= 1
    assert abs(plan.worst_after_cents - round(expected.worst_case * 100)) <= 1


@pytest.mark.parametrize("stake, o1, o2", PAIRS)
@pytest.mark.parametrize("t", [0.0, 0.3, 0.7, 1.0])
def test_floor_matches_hedge_for_floor(stake, o1, o2, t):
    locked = hedge.full_hedge(stake, o1, o2).worst_case
    floor = round(-stake + t * (locked + stake), 2)   # somewhere between "lose it all" and the lock
    bets = [single(pleg("over_under", "over", o1, 2.5), stake)]
    plan = optimize_hedge(bets, [cand(1, "over_under", "under", o2, 2.5)], "floor", floor=floor)
    expected = hedge.hedge_for_floor(stake, o1, o2, floor)
    assert abs(plan.stakes_cents[0] - round(expected.hedge_stake * 100)) <= 1
    assert abs(plan.worst_after_cents - round(expected.worst_case * 100)) <= 1
    assert plan.floor_met
    assert plan.worst_after_cents >= round(floor * 100)


# --- three-way market, worked by hand --------------------------------------------------------

def test_three_way_hedge_equalizes():
    """$10 on Home @ 2.5; candidates Draw @ 3.4 and Away @ 3.0.

    Equalizing every outcome means each one returns the same $25:
        draw stake d = 25 / 3.4 = 7.3529...  -> $7.35
        away stake a = 25 / 3.0 = 8.3333...  -> $8.33
    Total staked 10 + 7.35 + 8.33 = 25.68, so (after rounding to cents):
        home wins: 25.00        - 25.68 = -0.68
        draw:      7.35 x 3.4 = 24.99 - 25.68 = -0.69
        away:      8.33 x 3.0 = 24.99 - 25.68 = -0.69
    Before hedging: home +15, otherwise -10. Hedging costs money on average; it buys certainty.
    """
    bets = [single(pleg(odds=2.5), 10)]
    plan = optimize_hedge(bets, [cand(1, selection="draw", odds=3.4), cand(2, selection="away", odds=3.0)],
                          "protect", budget=1000)
    assert plan.stakes_cents == (735, 833)
    assert plan.total_stake_cents == 1568
    assert (plan.worst_before_cents, plan.best_before_cents) == (-1000, 1500)
    assert sorted({r.after_cents for r in plan.scenarios}) == [-69, -68]
    assert (plan.worst_after_cents, plan.best_after_cents) == (-69, -68)
    assert all(r.binding for r in plan.scenarios)  # all within a cent of the worst case


def test_candidate_splits_scenarios():
    # "Home to win" alone has 2 scenarios; a Draw candidate splits "not home" into draw / away.
    bets = [single(pleg(odds=2.5), 10)]
    assert compute_exposure(bets).scenario_count == 2
    e = compute_exposure(bets, candidates=[cand(1, selection="draw", odds=3.4)])
    assert e.scenario_count == 3
    assert sorted(s.candidate_results[0] for s in e.scenarios) == ["lose", "lose", "win"]


def test_candidate_on_a_new_match_adds_a_dimension():
    bets = [single(pleg(odds=2.5, match_id=1), 10)]
    e = compute_exposure(bets, candidates=[cand(1, selection="home", odds=2.0, match_id=2)])
    assert [m.match_id for m in e.matches] == [1, 2]
    assert e.scenario_count == 4


def test_candidate_on_a_custom_event_joins_it():
    bets = [single(pleg("custom", "yes", 3.0, description="Pen"), 10)]
    e = compute_exposure(bets, candidates=[cand(1, "custom", "no", 1.5, description=" PEN ")])
    assert len(e.events) == 1 and e.scenario_count == 2


def test_cannot_hedge_on_a_finished_match_or_settled_event():
    bets = [single(pleg(odds=2.5, match_id=1), 10)]
    with pytest.raises(ExposureError, match="final score"):
        compute_exposure(bets, candidates=[cand(1, match_id=2, score=(1, 0))])
    settled = [*bets, single(pleg("custom", "yes", 2.0, description="Pen", custom_result="yes"))]
    with pytest.raises(ExposureError, match="already settled"):
        compute_exposure(settled, candidates=[cand(1, "custom", "no", 2.0, description="pen")])


# --- budget -----------------------------------------------------------------------------------

def test_budget_is_respected_and_more_budget_never_hurts():
    bets = [single(pleg(odds=2.5), 10)]
    cands = [cand(1, selection="draw", odds=3.4), cand(2, selection="away", odds=3.0)]
    worst = []
    for budget in [0.01, 1, 3.33, 5, 10, 15.67, 20, 50, 1000]:
        plan = optimize_hedge(bets, cands, "protect", budget=budget)
        assert plan.total_stake_cents <= to_cents(budget)
        worst.append(plan.worst_after_cents)
    assert worst == sorted(worst)


def test_protect_needs_a_budget():
    bets = [single(pleg(), 10)]
    with pytest.raises(OptimizerError, match="budget"):
        optimize_hedge(bets, [cand(1)], "protect")
    with pytest.raises(OptimizerError, match="budget"):
        optimize_hedge(bets, [cand(1)], "protect", budget=0)


def test_unneeded_candidate_gets_zero():
    # A candidate that only makes things worse (same side as the bet) isn't used.
    bets = [single(pleg(odds=2.5), 10)]
    plan = optimize_hedge(bets, [cand(1, selection="away", odds=3.0), cand(2, selection="home", odds=2.4)],
                          "protect", budget=100)
    assert plan.stakes_cents[1] == 0


# --- floor ------------------------------------------------------------------------------------

def test_floor_already_met_needs_no_hedge():
    bets = [single(pleg(odds=2.5), 10)]
    plan = optimize_hedge(bets, [cand(1, selection="draw", odds=3.4)], "floor", floor=-10)
    assert plan.stakes_cents == (0,)
    assert plan.floor_met


def test_floor_out_of_reach_reports_best_value_beyond_100x_stake():
    """A $10 longshot at 150.0 hedged at 1.01: the full hedge needs $1,485.15 (more than
    100 x the open stake), and locks 1500 - 10 - 1485.15 = $4.85."""
    bets = [single(pleg("over_under", "over", 150.0, 6.5), 10)]
    with pytest.raises(OptimizerError) as info:
        optimize_hedge(bets, [cand(1, "over_under", "under", 1.01, 6.5)], "floor", floor=10)
    message = str(info.value)
    assert "Can't guarantee $10.00" in message
    assert "$4.85" in message
    assert "$1,485.15" in message


def test_floor_missed_after_rounding_is_reported_not_raised(monkeypatch):
    # Pretend rounding always comes out 50 cents short, so no nudge can reach the floor.
    monkeypatch.setattr(optimizer, "_round_stakes", lambda stakes: [max(0, to_cents(s) - 50) for s in stakes])
    bets = [single(pleg("over_under", "over", 10.0, 2.5), 10)]
    plan = optimize_hedge(bets, [cand(1, "over_under", "under", 2.0, 2.5)], "floor", floor=-5)
    assert plan.floor_met is False
    assert plan.worst_after_cents < -500
    assert plan.worst_after_cents == min(r.after_cents for r in plan.scenarios)  # the real number


# --- errors -----------------------------------------------------------------------------------

def test_no_candidates_or_no_open_bets():
    with pytest.raises(OptimizerError, match="candidate"):
        optimize_hedge([single(pleg())], [], "protect", budget=10)
    with pytest.raises(OptimizerError, match="no open bets"):
        optimize_hedge([], [cand(1)], "protect", budget=10)


def test_scenario_cap_applies():
    legs = [pleg("custom", "yes", 2.0, description=f"Event {i}") for i in range(13)]
    with pytest.raises(ExposureError, match="16,384"):
        optimize_hedge([PortfolioBet(next(_ids), 1000, tuple(legs))], [cand(1, "custom", "no", 2.0, description="New")],
                       "protect", budget=10)


# --- rounding: what we report is what the rounded stakes pay ---------------------------------------

def test_reported_numbers_recompute_from_rounded_stakes():
    bets = [single(pleg(odds=2.37), 13.33), single(pleg("over_under", "over", 1.91, 2.25), 7.77)]
    cands = [cand(1, selection="draw", odds=3.55), cand(2, selection="away", odds=3.1),
             cand(3, "over_under", "under", 1.97, 2.25)]
    for plan in [optimize_hedge(bets, cands, "protect", budget=37.5),
                 optimize_hedge(bets, cands, "floor", floor=-6)]:
        for r in plan.scenarios:
            expected_hedges = []
            for stake_cents, result, c in zip(plan.stakes_cents, r.scenario.candidate_results, cands):
                stake = stake_cents / 100
                expected_hedges.append(round(round_money(stake * multiplier(result, c.spec.odds) - stake) * 100))
            assert r.hedge_profit_cents == tuple(expected_hedges)
            assert r.after_cents == r.before_cents + sum(expected_hedges)
            assert r.before_cents == sum(r.scenario.bet_profit_cents)
        assert plan.worst_after_cents == min(r.after_cents for r in plan.scenarios)
        assert plan.total_stake_cents == sum(plan.stakes_cents)
        assert [r.after_cents for r in plan.scenarios] == sorted(r.after_cents for r in plan.scenarios)


# --- no-candidate refactor: candidates never change what the bets pay --------------------------

@settings(max_examples=150, deadline=None)
@given(portfolios(), st.lists(leg_specs(), min_size=1, max_size=2), st.data())
def test_candidates_only_split_scenarios(bets, cand_specs, data):
    try:
        plain = compute_exposure(bets, max_goals=4)
    except ExposureError:
        assume(False)

    # Skip candidates on finished matches or settled events (those are refused, tested above).
    scores = {leg.match_id: leg.known for b in bets for leg in b.legs}
    settled_keys = {(leg.match_id, (leg.spec.description or "").strip().casefold())
                    for b in bets for leg in b.legs if leg.known.custom_result is not None}
    cands = []
    for n, (spec, _) in enumerate(cand_specs, start=1):
        match_id = data.draw(st.integers(1, 3))  # 3 = a match no bet is on
        known = scores.get(match_id, MatchOutcome())
        assume(spec.market == "custom" or not known.has_score)
        assume((match_id, (spec.description or "").strip().casefold()) not in settled_keys)
        cands.append(PortfolioLeg(-n, match_id, f"Match {match_id}", spec,
                                  MatchOutcome(known.home_goals, known.away_goals)))

    split = compute_exposure(bets, max_goals=4, candidates=cands)
    assert {s.total_cents for s in split.scenarios} == {s.total_cents for s in plain.scenarios}
    assert (split.worst_case_cents, split.best_case_cents) == (plain.worst_case_cents, plain.best_case_cents)
    assert [b.id for b in split.bets] == [b.id for b in plain.bets]
    if split.bets:
        assert split.scenario_count >= plain.scenario_count
        assert all(len(s.candidate_results) == len(cands) for s in split.scenarios)


# --- property test: the LP beats any grid of stakes --------------------------------------------

SCORE_MARKETS = st.sampled_from([
    ("match_result", "home", None), ("match_result", "draw", None), ("match_result", "away", None),
    ("over_under", "over", 1.5), ("over_under", "under", 2.5), ("over_under", "over", 2.25),
    ("btts", "yes", None), ("btts", "no", None),
    ("handicap", "home", -0.75), ("handicap", "away", 0.25), ("handicap", "home", 0.0),
    ("correct_score", "1-1", None), ("correct_score", "1-0", None),
])


@st.composite
def score_leg(draw, leg_id):
    market, selection, line = draw(SCORE_MARKETS)
    return pleg(market, selection, draw(st.sampled_from(ODDS)), line, leg_id=leg_id)


@st.composite
def hedge_problems(draw):
    bets = []
    for _ in range(draw(st.integers(1, 3))):
        legs = tuple(draw(score_leg(next(_ids))) for _ in range(draw(st.integers(1, 2))))
        bets.append(PortfolioBet(next(_ids), draw(st.integers(100, 3000)), legs))
    cands = [draw(score_leg(-n)) for n in range(1, draw(st.integers(1, 2)) + 1)]
    budget = draw(st.sampled_from([2.0, 5.0, 10.0, 20.0]))
    return bets, cands, budget


def brute_force_best_worst(bets, cands, budget, max_goals=4, step=0.5) -> float:
    """Try every stake on a $0.50 grid (total <= budget) against every raw score."""
    raw = [(h, a) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    base, returns = [], []
    for h, a in raw:
        outcome = MatchOutcome(h, a)
        total = 0
        for b in bets:
            stake = b.stake_cents / 100
            payout = bet_payout(stake, [(leg.spec.odds, settle_leg(leg.spec, outcome)) for leg in b.legs])
            total += round(round_money(payout - stake) * 100)
        base.append(total / 100)
        returns.append([multiplier(settle_leg(c.spec, outcome), c.spec.odds) - 1 for c in cands])
    base, returns = np.array(base), np.array(returns)

    steps = np.arange(0, budget + 1e-9, step)
    best = -np.inf
    for stakes in itertools.product(steps, repeat=len(cands)):
        if sum(stakes) <= budget + 1e-9:
            best = max(best, float(np.min(base + returns @ np.array(stakes))))
    return best


@settings(max_examples=150, deadline=None)
@given(hedge_problems())
def test_lp_is_at_least_as_good_as_a_grid_search(problem):
    bets, cands, budget = problem
    plan = optimize_hedge(bets, cands, "protect", budget=budget, max_goals=4)
    grid_best = brute_force_best_worst(bets, cands, budget)
    # 5 cents of slack for rounding the stakes (and each hedge's profit) to cents.
    assert plan.worst_after_cents / 100 >= grid_best - 0.05
    assert plan.total_stake_cents <= to_cents(budget)
    assert plan.worst_after_cents >= plan.worst_before_cents - 1  # never worse than no hedge (bar a cent)


# A deliberately simple sanity check that the property test's grid really searches stakes.
def test_grid_search_finds_the_full_hedge():
    bets = [single(pleg("over_under", "over", 3.0, 2.5), 10)]
    cands = [cand(1, "over_under", "under", 2.0, 2.5)]
    assert brute_force_best_worst(bets, cands, budget=20) == pytest.approx(5.0)  # stake 15: +5 either way

