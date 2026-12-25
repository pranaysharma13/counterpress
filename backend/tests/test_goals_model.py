"""Goals model: score tables, fitting, shrinkage. Every match here is simulated."""

import json
import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import poisson

from app.core.goals_model import (
    MIN_WEIGHTED_MATCHES,
    PRIOR_SD,
    RHO_BOUND,
    GoalsModel,
    GoalsModelError,
    MatchResult,
    fit_goals_model,
    loss_and_gradient,
    prepare,
    score_matrix,
)

START = date(2020, 8, 1)

# --- score tables --------------------------------------------------------------------------

rates = st.floats(0.02, 9.0)
any_rho = st.floats(-3.0, 3.0)  # far beyond anything sensible, on purpose


@settings(max_examples=500, deadline=None)
@given(rates, rates, any_rho)
def test_every_table_sums_to_1_and_no_cell_is_negative(lam, mu, rho):
    m = score_matrix(lam, mu, rho)
    assert m.probs.shape == (11, 11)
    assert (m.probs >= 0).all()
    assert m.probs.sum() == pytest.approx(1, abs=1e-12)
    assert 0 <= m.tail_mass < 1


@pytest.mark.parametrize("lam, mu", [(5.0, 0.3), (0.3, 5.0), (4.0, 4.0), (0.1, 0.1)])
def test_rho_is_pulled_back_only_when_a_cell_would_go_negative(lam, mu):
    for rho in (-1.5, -0.2, 0.2, 1.5):
        assert (score_matrix(lam, mu, rho).probs >= 0).all()
    # An ordinary rho in an ordinary match is used exactly as given.
    corrected, plain = score_matrix(1.4, 1.1, -0.1), score_matrix(1.4, 1.1, 0.0)
    ratio = corrected.probs[1, 1] / plain.probs[1, 1] * (1 - corrected.tail_mass) / (1 - plain.tail_mass)
    assert ratio == pytest.approx(1.1)


def test_rho_0_is_two_independent_poissons():
    lam, mu = 1.7, 0.9
    goals = np.arange(11)
    expected = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
    m = score_matrix(lam, mu, 0.0)
    assert m.tail_mass == pytest.approx(1 - expected.sum(), abs=1e-12)
    np.testing.assert_allclose(m.probs, expected / expected.sum(), rtol=1e-12)


def test_rho_moves_probability_between_the_four_low_scores_only():
    lam, mu, rho = 1.5, 1.2, -0.1
    a, b = score_matrix(lam, mu, rho), score_matrix(lam, mu, 0.0)
    changed = a.probs * (1 - a.tail_mass) - b.probs * (1 - b.tail_mass)
    assert changed[0, 0] > 0 and changed[1, 1] > 0 and changed[0, 1] < 0 and changed[1, 0] < 0
    assert changed[:2, :2].sum() == pytest.approx(0, abs=1e-12)
    changed[:2, :2] = 0
    assert np.abs(changed).max() < 1e-15


def test_tail_mass_grows_with_the_scoring_rate():
    assert score_matrix(1.4, 1.1).tail_mass < 1e-6
    assert score_matrix(6.0, 1.0).tail_mass > 0.01


@pytest.mark.parametrize("lam, mu", [(0, 1), (1, -1), (math.nan, 1), (1, math.inf)])
def test_impossible_rates_are_rejected(lam, mu):
    with pytest.raises(GoalsModelError):
        score_matrix(lam, mu)


# --- fitting ---------------------------------------------------------------------------------

def simulate(attack, defence, base, home_adv, rho, rounds, seed, days_between=7) -> list[MatchResult]:
    """Everyone plays everyone home and away, `rounds` times, drawn from the model itself."""
    rng = np.random.default_rng(seed)
    teams = sorted(attack)
    out, day = [], START
    for _ in range(rounds):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam = math.exp(base + home_adv + attack[h] - defence[a])
                mu = math.exp(base + attack[a] - defence[h])
                cell = rng.choice(121, p=score_matrix(lam, mu, rho).probs.ravel())
                out.append(MatchResult(day, h, a, int(cell // 11), int(cell % 11)))
        day += timedelta(days=days_between)
    return out


def made_up_league(n=10):
    """Strengths that average 0."""
    teams = [f"Team {i:02d}" for i in range(n)]
    spread = np.linspace(-0.4, 0.4, n)
    return dict(zip(teams, spread)), dict(zip(teams, np.roll(spread, 3)))


def test_recovers_the_strengths_it_was_simulated_from():
    attack, defence = made_up_league()
    matches = simulate(attack, defence, base=0.1, home_adv=0.25, rho=-0.08, rounds=60, seed=1)
    # No decay and almost no shrinkage: this checks the likelihood itself.
    m = fit_goals_model(matches, xi=0.0, prior_sd=100.0)

    assert m.base == pytest.approx(0.1, abs=0.04)
    assert m.home_adv == pytest.approx(0.25, abs=0.05)
    assert m.rho == pytest.approx(-0.08, abs=0.04)
    for team in attack:
        assert m.attack[team] == pytest.approx(attack[team], abs=0.09)
        assert m.defence[team] == pytest.approx(defence[team], abs=0.09)
    assert sum(m.attack.values()) == pytest.approx(0, abs=1e-9)
    assert sum(m.defence.values()) == pytest.approx(0, abs=1e-9)
    assert m.match_count == len(matches) and m.data_through == max(x.day for x in matches)


def test_gradient_matches_finite_differences():
    attack, defence = made_up_league(5)
    d = prepare(simulate(attack, defence, 0.1, 0.2, -0.1, rounds=6, seed=2), xi=0.002)
    params = np.random.default_rng(3).normal(0, 0.15, 3 + 2 * 5)
    _, gradient = loss_and_gradient(params, d, PRIOR_SD)
    step = 1e-6
    for i in range(len(params)):
        up, down = params.copy(), params.copy()
        up[i] += step
        down[i] -= step
        slope = (loss_and_gradient(up, d, PRIOR_SD)[0] - loss_and_gradient(down, d, PRIOR_SD)[0]) / (2 * step)
        assert gradient[i] == pytest.approx(slope, abs=1e-4)


def test_a_team_with_few_matches_is_shrunk_and_flagged():
    attack, defence = made_up_league()
    matches = simulate(attack, defence, 0.1, 0.25, 0.0, rounds=4, seed=4)
    last = max(m.day for m in matches)
    # A newcomer that won its only two matches 5-0.
    matches += [MatchResult(last, "Newcomer", "Team 00", 5, 0), MatchResult(last, "Newcomer", "Team 01", 5, 0)]

    shrunk = fit_goals_model(matches)
    trusting = fit_goals_model(matches, prior_sd=5.0)
    assert 0 < shrunk.attack["Newcomer"] < 0.5 * trusting.attack["Newcomer"]
    assert shrunk.weighted_matches["Newcomer"] == pytest.approx(2)
    assert shrunk.low_confidence("Newcomer") and not shrunk.low_confidence("Team 05")
    assert shrunk.low_confidence("never heard of them")
    assert shrunk.weighted_matches["Team 05"] > MIN_WEIGHTED_MATCHES


def test_recent_results_count_more():
    # "Riser" lost every match two years ago and wins every match now, home and away. The
    # others draw with each other, so there's something to compare Riser with.
    old, new, others = START, START + timedelta(days=730), ("A", "B", "C", "D")
    matches = []
    for other in others:
        for day, riser_goals, other_goals in ((old, 0, 3), (new, 3, 0)):
            matches.append(MatchResult(day, "Riser", other, riser_goals, other_goals))
            matches.append(MatchResult(day, other, "Riser", other_goals, riser_goals))
        for day in (old, new):
            matches += [MatchResult(day, other, x, 1, 1) for x in others if x != other]
    assert fit_goals_model(matches, xi=0.0).attack["Riser"] < fit_goals_model(matches).attack["Riser"] - 0.05
    # The weights themselves: a match one half-life old counts half.
    d = prepare([MatchResult(START, "A", "B", 1, 0), MatchResult(START + timedelta(days=100), "A", "B", 1, 0)],
                xi=math.log(2) / 100)
    assert d.weights.tolist() == pytest.approx([0.5, 1.0])


def test_rho_stays_inside_its_bound():
    # Only 0-0 and 1-1 draws: the data begs for an extreme rho.
    matches = [MatchResult(START + timedelta(days=i), h, a, i % 2, i % 2)
               for i, (h, a) in enumerate([("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("B", "C"), ("C", "B")] * 10)]
    m = fit_goals_model(matches)
    assert m.rho == pytest.approx(-RHO_BOUND)
    assert (score_matrix(*m.expected_goals("A", "B"), m.rho).probs >= 0).all()


def test_json_round_trip_unknown_team_and_no_matches():
    attack, defence = made_up_league(4)
    m = fit_goals_model(simulate(attack, defence, 0.1, 0.2, 0.0, rounds=2, seed=5))
    again = GoalsModel.from_json(json.loads(json.dumps(m.to_json())))
    assert again == m
    with pytest.raises(GoalsModelError, match="Nobody FC"):
        m.expected_goals("Team 00", "Nobody FC")
    with pytest.raises(GoalsModelError):
        fit_goals_model([])
