import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from app.core import hedge

# Reasonable ranges for property-based tests.
stakes = st.floats(min_value=1, max_value=10_000)
odds_values = st.floats(min_value=1.05, max_value=50)


# --- the worked example from our planning chat ---------------------------------

def test_parlay_example_locks_37_62():
    """$10 parlay at +900 (decimal 10.0), last leg's opposite side at -110."""
    result = hedge.full_hedge(stake=10, original_odds=10.0, hedge_odds=1 + 100 / 110)
    assert result.hedge_stake == 52.38
    assert result.profit_if_original_wins == 37.62
    assert result.profit_if_hedge_wins == 37.62


def test_full_hedge_can_lock_a_loss():
    """If the hedge side is priced badly, a full hedge locks a loss. That's still useful to know."""
    result = hedge.full_hedge(stake=10, original_odds=1.8, hedge_odds=1.8)
    assert result.worst_case < 0


# --- full hedge properties ------------------------------------------------------

@given(stakes, odds_values, odds_values)
def test_full_hedge_equalizes_outcomes(stake, o1, o2):
    r = hedge.full_hedge(stake, o1, o2)
    # Rounding the hedge stake to cents can move the payout by up to half a cent times the odds.
    assert abs(r.profit_if_original_wins - r.profit_if_hedge_wins) <= 0.005 * o2 + 0.011


@given(stakes, odds_values, odds_values)
def test_full_hedge_profit_matches_formula(stake, o1, o2):
    """Locked profit is positive exactly when the implied probabilities sum to less than 1 (an arbitrage)."""
    exact = stake * o1 - stake - stake * o1 / o2
    r = hedge.full_hedge(stake, o1, o2)
    assert r.worst_case == pytest.approx(exact, abs=0.005 * o2 + 0.011)
    if 1 / o1 + 1 / o2 < 0.99:
        assert exact > 0


# --- partial hedge ---------------------------------------------------------------

def test_partial_hedge_ends():
    none = hedge.partial_hedge(10, 10.0, 2.0, 0)
    assert none.hedge_stake == 0
    assert none.profit_if_hedge_wins == -10
    assert none.profit_if_original_wins == 90

    full = hedge.partial_hedge(10, 10.0, 2.0, 1)
    assert full == hedge.full_hedge(10, 10.0, 2.0)


@given(stakes, odds_values, odds_values, st.floats(0, 1), st.floats(0, 1))
def test_more_hedge_means_better_worst_case_and_lower_upside(stake, o1, o2, f1, f2):
    assume(f1 < f2)
    a = hedge.partial_hedge(stake, o1, o2, f1)
    b = hedge.partial_hedge(stake, o1, o2, f2)
    assert b.profit_if_hedge_wins >= a.profit_if_hedge_wins
    assert b.profit_if_original_wins <= a.profit_if_original_wins


def test_fraction_out_of_range():
    with pytest.raises(hedge.HedgeError):
        hedge.partial_hedge(10, 10.0, 2.0, 1.5)


# --- hedge for a profit floor -----------------------------------------------------

def test_cap_loss_at_5():
    r = hedge.hedge_for_floor(10, 10.0, 2.0, floor=-5)
    assert r.hedge_stake == 5.0
    assert r.profit_if_hedge_wins == -5.0
    assert r.profit_if_original_wins == 85.0


def test_floor_below_stake_needs_no_hedge():
    r = hedge.hedge_for_floor(10, 10.0, 2.0, floor=-50)
    assert r.hedge_stake == 0


def test_floor_above_full_hedge_is_impossible():
    with pytest.raises(hedge.HedgeError):
        hedge.hedge_for_floor(10, 10.0, 2.0, floor=1_000)


@given(stakes, odds_values, odds_values, st.floats(0, 1))
def test_floor_is_always_met(stake, o1, o2, t):
    """Pick any reachable floor between 'lose the stake' and the full-hedge lock: it must be guaranteed."""
    locked = hedge.full_hedge(stake, o1, o2).worst_case
    assume(locked > -stake)
    floor = round(-stake + t * (locked + stake), 2)
    assume(floor <= locked)
    r = hedge.hedge_for_floor(stake, o1, o2, floor)
    assert r.worst_case >= floor - 1e-9


# --- validation ---------------------------------------------------------------

@pytest.mark.parametrize("stake, o1, o2", [(0, 2, 2), (-5, 2, 2), (10, 1.0, 2), (10, 2, 0.9)])
def test_rejects_bad_inputs(stake, o1, o2):
    with pytest.raises(ValueError):
        hedge.full_hedge(stake, o1, o2)


def test_round_money_rounds_half_up():
    assert hedge.round_money(0.005) == 0.01
    assert hedge.round_money(2.675) == 2.68  # float 2.675 is really 2.67499..., str() keeps it 2.675
