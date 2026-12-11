import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.core import odds


# --- conversions to decimal ---------------------------------------------------

@pytest.mark.parametrize(
    "american, expected",
    [(150, 2.5), (100, 2.0), (-100, 2.0), (-200, 1.5), (900, 10.0)],
)
def test_american_to_decimal(american, expected):
    assert odds.american_to_decimal(american) == pytest.approx(expected)


def test_minus_110_is_about_1_909():
    assert odds.american_to_decimal(-110) == pytest.approx(1.90909, abs=1e-5)


@pytest.mark.parametrize("bad", [0, 50, -50, 99.9])
def test_american_between_minus_100_and_100_is_invalid(bad):
    with pytest.raises(odds.OddsError):
        odds.american_to_decimal(bad)


@pytest.mark.parametrize("value, fmt, expected", [
    ("+900", "american", 10.0),
    ("-110", "american", 1.909090909),
    ("1.91", "decimal", 1.91),
    ("9/1", "fractional", 10.0),
    (" 10/11 ", "fractional", 1.909090909),
])
def test_parse_odds(value, fmt, expected):
    assert odds.parse_odds(value, fmt) == pytest.approx(expected)


@pytest.mark.parametrize("value, fmt", [
    ("", "decimal"),
    ("abc", "decimal"),
    ("1.0", "decimal"),      # pays back only the stake
    ("0.5", "decimal"),
    ("nan", "decimal"),
    ("inf", "decimal"),
    ("9-1", "fractional"),
    ("0/1", "fractional"),
    ("1/0", "fractional"),
    ("+50", "american"),
])
def test_parse_odds_rejects_bad_input(value, fmt):
    with pytest.raises(odds.OddsError):
        odds.parse_odds(value, fmt)


# --- conversions from decimal ---------------------------------------------------

def test_display_formats():
    assert odds.format_american(odds.decimal_to_american(2.5)) == "+150"
    assert odds.format_american(odds.decimal_to_american(1.909090909)) == "-110"
    assert odds.decimal_to_fractional(1.909090909) == "10/11"
    assert odds.decimal_to_fractional(10.0) == "9/1"


@given(st.floats(min_value=1.01, max_value=1000))
def test_american_round_trip(decimal):
    """decimal -> american -> decimal gives back the same number."""
    american = odds.decimal_to_american(decimal)
    assert odds.american_to_decimal(american) == pytest.approx(decimal, rel=1e-9)


# --- probabilities and margin ---------------------------------------------------

def test_overround_of_minus_110_market():
    d = odds.american_to_decimal(-110)
    assert odds.overround([d, d]) == pytest.approx(0.047619, abs=1e-6)


def test_fair_odds_market_has_no_overround():
    assert odds.overround([2.0, 2.0]) == pytest.approx(0.0)
    assert odds.overround([3.0, 3.0, 3.0]) == pytest.approx(0.0)


def test_fair_probabilities_remove_margin_proportionally():
    d = odds.american_to_decimal(-110)
    assert odds.fair_probabilities([d, d]) == pytest.approx([0.5, 0.5])


@given(st.lists(st.floats(min_value=1.01, max_value=100), min_size=2, max_size=10))
def test_fair_probabilities_always_sum_to_one(decimals):
    probs = odds.fair_probabilities(decimals)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-9)
    assert all(0 < p < 1 for p in probs)


def test_market_needs_two_outcomes():
    with pytest.raises(odds.OddsError):
        odds.overround([2.0])
