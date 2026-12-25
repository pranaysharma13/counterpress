"""Expected goals implied by prices: recovering known values, and which total is used."""

from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.goals_model import score_matrix
from app.core.implied_goals import MarketInputs, market_inputs, solve_implied_goals, table_probabilities
from app.core.markets import MarketView, OutcomeView, Quote

MOVED = datetime(2026, 12, 13, 10, tzinfo=timezone.utc)


def inputs_from(lam, mu, rho, line=None) -> MarketInputs:
    p = table_probabilities(score_matrix(lam, mu, rho).probs, line)
    return MarketInputs(p[0], p[1], p[2], line, p[3] if line is not None else None)


@settings(max_examples=60, deadline=None)
@given(st.floats(0.3, 3.5), st.floats(0.3, 3.5), st.floats(-0.15, 0.1), st.sampled_from([None, 1.5, 2.5, 3.5]))
def test_recovers_known_expected_goals(lam, mu, rho, line):
    got = solve_implied_goals(inputs_from(lam, mu, rho, line), rho)
    assert got.lam == pytest.approx(lam, rel=0.01)
    assert got.mu == pytest.approx(mu, rel=0.01)
    assert got.fit_error < 1e-4
    assert got.total_line == line


def test_1x2_alone_leans_on_rho_but_a_total_pins_the_goals_down():
    """Why 1X2 only is the last resort: with the wrong rho the total is off, at zero fit error."""
    lam, mu = 1.6, 1.2
    only_result = solve_implied_goals(inputs_from(lam, mu, -0.1), rho=0.0)
    assert only_result.fit_error < 1e-4
    assert only_result.lam + only_result.mu < 2.5            # really 2.8
    with_total = solve_implied_goals(inputs_from(lam, mu, -0.1, 2.5), rho=0.0)
    assert with_total.lam + with_total.mu == pytest.approx(2.8, abs=0.05)
    assert with_total.fit_error > 0.01                       # and it admits the prices don't fit


def test_impossible_prices_report_a_fit_error():
    # A near-certain draw AND lots of goals: no score table looks like that.
    got = solve_implied_goals(MarketInputs(0.05, 0.9, 0.05, 2.5, 0.9))
    assert got.fit_error > 0.1


# --- which Pinnacle markets are used ---------------------------------------------------------

def view(kind, line, probs: dict[str, float | None]) -> MarketView:
    return MarketView(1, kind, line, tuple(
        OutcomeView(s, line, None, Quote("pinnacle", 2.0, MOVED) if p is not None else None, p,
                    1 / p if p else None, None)
        for s, p in probs.items()
    ))


RESULT = view("match_result", None, {"home": 0.5, "draw": 0.27, "away": 0.23})


def total(line, over: float | None = 0.5) -> MarketView:
    return view("over_under", line, {"over": over, "under": None if over is None else 1 - over})


@pytest.mark.parametrize("totals, expected", [
    ([total(1.5, 0.75), total(2.5, 0.52), total(3.5, 0.3)], 2.5),   # 2.5 whenever it's complete
    ([total(2.5, None), total(3.5, 0.3), total(0.5, 0.93)], 3.5),   # incomplete 2.5: nearest instead
    ([total(2.0), total(2.25), total(2.75), total(3.0), total(4.5, 0.12)], 4.5),  # never whole or quarter
    ([total(1.5, 0.8), total(3.5, 0.35)], 3.5),                     # a tie: the one nearer 50/50
    ([total(1.5, 0.65), total(3.5, 0.2)], 1.5),
    ([total(1.5, 0.75), total(3.5, 0.25)], 1.5),                    # still a tie: the lower line
    ([total(2.0), total(2.75)], None),                              # nothing usable: 1X2 only
    ([], None),
])
def test_which_total_is_used(totals, expected):
    got = market_inputs([RESULT, *totals])
    assert got is not None
    assert got.total_line == expected
    assert (got.over is None) == (expected is None)
    assert got.last_moved == MOVED


def test_no_complete_match_result_means_no_market_source():
    assert market_inputs([total(2.5)]) is None
    assert market_inputs([view("match_result", None, {"home": None, "draw": None, "away": None}), total(2.5)]) is None
