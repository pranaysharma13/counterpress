import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.core.settlement import (
    LegError,
    LegSpec,
    MatchOutcome,
    bet_payout,
    combined_odds,
    multiplier,
    settle_leg,
    validate_leg,
)


def score(h: int, a: int) -> MatchOutcome:
    return MatchOutcome(home_goals=h, away_goals=a)


def leg(market, selection, line=None, odds=2.0, description=None) -> LegSpec:
    return validate_leg(LegSpec(market, selection, odds, line, description))


# --- simple markets ---------------------------------------------------------------

@pytest.mark.parametrize("h, a, sel, expected", [
    (2, 1, "home", "win"), (2, 1, "draw", "lose"), (2, 1, "away", "lose"),
    (1, 1, "draw", "win"), (0, 3, "away", "win"),
])
def test_match_result(h, a, sel, expected):
    assert settle_leg(leg("match_result", sel), score(h, a)) == expected


@pytest.mark.parametrize("h, a, sel, expected", [
    (1, 1, "yes", "win"), (1, 0, "yes", "lose"), (0, 0, "no", "win"), (2, 3, "no", "lose"),
])
def test_btts(h, a, sel, expected):
    assert settle_leg(leg("btts", sel), score(h, a)) == expected


def test_correct_score():
    assert settle_leg(leg("correct_score", " 2 - 1 "), score(2, 1)) == "win"
    assert settle_leg(leg("correct_score", "2-1"), score(1, 2)) == "lose"


# --- over/under, including whole and quarter lines -----------------------------------

@pytest.mark.parametrize("line, goals, over, under", [
    (2.5, 3, "win", "lose"),
    (2.5, 2, "lose", "win"),
    (2.0, 2, "push", "push"),            # whole line: exactly on it -> stake back
    (2.0, 3, "win", "lose"),
    (2.25, 2, "half_lose", "half_win"),  # = half on 2.0 (push) + half on 2.5
    (2.25, 3, "win", "lose"),
    (2.75, 3, "half_win", "half_lose"),  # = half on 2.5 (win) + half on 3.0 (push)
    (2.75, 2, "lose", "win"),
])
def test_over_under(line, goals, over, under):
    outcome = score(goals, 0)
    assert settle_leg(leg("over_under", "over", line), outcome) == over
    assert settle_leg(leg("over_under", "under", line), outcome) == under


# --- Asian handicap ------------------------------------------------------------------

@pytest.mark.parametrize("line, h, a, expected", [
    (-0.5, 1, 0, "win"), (-0.5, 1, 1, "lose"),
    (0.0, 1, 1, "push"),                 # draw no bet
    (-0.25, 1, 1, "half_lose"),          # half on 0 (push) + half on -0.5 (lose)
    (-0.25, 2, 1, "win"),
    (+0.25, 1, 1, "half_win"),           # half on 0 (push) + half on +0.5 (win)
    (-1.0, 2, 1, "push"),
    (-1.0, 3, 1, "win"),
    (-0.75, 2, 1, "half_win"),           # half on -0.5 (win) + half on -1.0 (push)
    (+1.5, 0, 1, "win"),
    (+1.5, 0, 2, "lose"),
])
def test_home_handicap(line, h, a, expected):
    assert settle_leg(leg("handicap", "home", line), score(h, a)) == expected


def test_away_handicap_uses_away_minus_home():
    assert settle_leg(leg("handicap", "away", -0.5), score(0, 1)) == "win"
    assert settle_leg(leg("handicap", "away", +0.5), score(1, 1)) == "win"


# --- custom yes/no and unknown outcomes ---------------------------------------------

def test_custom_leg():
    corner = leg("custom", "yes", description="Next corner: Arsenal")
    assert settle_leg(corner, MatchOutcome()) is None
    assert settle_leg(corner, MatchOutcome(custom_result="yes")) == "win"
    assert settle_leg(corner, MatchOutcome(custom_result="no")) == "lose"


def test_unknown_score_is_unsettled():
    assert settle_leg(leg("match_result", "home"), MatchOutcome()) is None


# --- multipliers and payouts ---------------------------------------------------------

def test_multipliers():
    assert multiplier("win", 3.0) == 3.0
    assert multiplier("lose", 3.0) == 0
    assert multiplier("push", 3.0) == 1
    assert multiplier("half_win", 3.0) == 2.0
    assert multiplier("half_lose", 3.0) == 0.5


def test_single_bet_payouts():
    assert bet_payout(10, [(2.5, "win")]) == 25
    assert bet_payout(10, [(2.5, "push")]) == 10
    assert bet_payout(10, [(2.0, "half_lose")]) == 5


def test_parlay_payouts():
    # 3-leg parlay: win (2.0) x push (1.9 -> 1) x half-win (1.8 -> 1.4)
    assert bet_payout(10, [(2.0, "win"), (1.9, "push"), (1.8, "half_win")]) == pytest.approx(28.0)
    # One lost leg kills the parlay, even while other legs are still open.
    assert bet_payout(10, [(2.0, None), (1.9, "lose")]) == 0
    # Otherwise an open leg means "not settled yet".
    assert bet_payout(10, [(2.0, "win"), (1.9, None)]) is None


def test_combined_odds():
    assert combined_odds([2.0, 1.5, 3.0]) == pytest.approx(9.0)


@given(
    st.integers(0, 8), st.integers(0, 8),
    st.sampled_from([x / 4 for x in range(-12, 13)]),
    st.sampled_from(["home", "away"]),
)
def test_handicap_sides_are_mirror_images(h, a, line, side):
    """'home -0.75' settles exactly like 'away +0.75' seen from the other side, with win/lose flipped."""
    flip = {"win": "lose", "lose": "win", "push": "push", "half_win": "half_lose", "half_lose": "half_win"}
    other = "away" if side == "home" else "home"
    r1 = settle_leg(leg("handicap", side, line), score(h, a))
    r2 = settle_leg(leg("handicap", other, -line), score(h, a))
    assert r2 == flip[r1]


@given(st.integers(0, 10), st.sampled_from([x / 4 for x in range(1, 41)]))
def test_over_and_under_are_opposites(goals, line):
    flip = {"win": "lose", "lose": "win", "push": "push", "half_win": "half_lose", "half_lose": "half_win"}
    over = settle_leg(leg("over_under", "over", line), score(goals, 0))
    under = settle_leg(leg("over_under", "under", line), score(goals, 0))
    assert under == flip[over]


# --- validation -------------------------------------------------------------------

@pytest.mark.parametrize("market, selection, line, description", [
    ("match_result", "win", None, None),      # bad selection
    ("over_under", "over", None, None),       # missing line
    ("over_under", "over", 2.3, None),        # not a 0.25 step
    ("over_under", "over", -1.0, None),       # negative goals line
    ("handicap", "home", 11.0, None),         # out of range
    ("btts", "yes", 2.5, None),               # line on a market without lines
    ("correct_score", "2:1", None, None),     # bad score format
    ("custom", "yes", None, None),            # custom without description
    ("match_result", "home", None, "hello"),  # description on non-custom
    ("moneyline", "home", None, None),        # unknown market
])
def test_validation_rejects(market, selection, line, description):
    with pytest.raises(LegError):
        validate_leg(LegSpec(market, selection, 2.0, line, description))


def test_validation_normalizes():
    assert validate_leg(LegSpec("match_result", " HOME ", 2.0)).selection == "home"
    assert validate_leg(LegSpec("correct_score", "2 - 1", 2.0)).selection == "2-1"
