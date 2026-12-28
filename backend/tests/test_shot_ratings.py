"""Shot ratings and reading the statistics behind them. Made-up leagues only."""

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.optimize import minimize

from app.core.backtest import scored_matches
from app.core.shot_ratings import MIN_NOISE, PRIOR_SD, STATISTICS, fit_ratings, normalise, run_shot_ratings
from app.data.match_stats_data import load_match_stats
from tests.fake_seasons import SHOTS, fake_league, write_files

SEASONS = ["1718", "1819", "1920"]
SCORED = SEASONS[1:]


@pytest.fixture(scope="module")
def league():
    return fake_league(SEASONS, teams=6, meetings=2)


@pytest.fixture(scope="module")
def ratings(league):
    return run_shot_ratings(league.matches, league.stats, SCORED, 180)


@given(st.lists(st.tuples(st.integers(0, 9), st.integers(0, 9), st.sampled_from(["1718", "1819"])), min_size=1, max_size=12))
def test_normalising_matches_a_plain_loop(rows):
    numbers, season = np.array([r[:2] for r in rows], dtype=float), np.array([r[2] for r in rows])
    relative = normalise(numbers, season)
    for i, (*pair, s) in enumerate(rows):
        for side in (0, 1):
            same = [r[side] for r in rows if r[2] == s]
            if sum(same) == 0:
                assert math.isnan(relative[i, side])
            else:
                assert relative[i, side] == pytest.approx(pair[side] / (sum(same) / len(same)))
    # Exactly, not roughly: boosting could turn the last decimal into another tree.
    np.testing.assert_array_equal(normalise(numbers * 7, season), relative)


def test_the_fit_agrees_with_a_plain_calculation():
    """The same formula written as a loop over matches, handed to a solver that gets no slopes."""
    rng = np.random.default_rng(3)
    home, away = np.array([(h, a) for h in range(4) for a in range(4) if h != a] * 3).T
    relative, weights = rng.poisson(5, (len(home), 2)) / 5, rng.uniform(0.2, 1, len(home))
    fitted = fit_ratings(relative, home, away, weights)

    def rates(p, h, a):
        attack, defence = p[2:6] - np.mean(p[2:6]), p[6:] - np.mean(p[6:])
        return math.exp(p[0] + p[1] + attack[h] - defence[a]), math.exp(p[0] + attack[a] - defence[h])

    def loss(p, noise):
        total = sum(x * x for x in p[2:]) / (2 * PRIOR_SD**2)
        for (x, y), h, a, w in zip(relative, home, away, weights):
            lam, mu = rates(p, h, a)
            total -= w / noise * (x * math.log(lam) - lam + y * math.log(mu) - mu)
        return total

    first = minimize(loss, np.zeros(10), args=(0.15,), method="BFGS").x
    scatter = 0.0
    for (x, y), h, a, w in zip(relative, home, away, weights):
        lam, mu = rates(first, h, a)
        scatter += w * ((x - lam) ** 2 / lam + (y - mu) ** 2 / mu)
    noise = scatter / (2 * weights.sum())
    assert fitted.noise == pytest.approx(noise, rel=1e-3) and noise > MIN_NOISE
    p = minimize(loss, first, args=(noise,), method="BFGS").x
    for h, a in ((0, 1), (3, 2)):
        lam, mu = rates(p, h, a)
        assert fitted.log_expected(h, a) == pytest.approx((math.log(lam) - p[0] - p[1], math.log(mu) - p[0]), abs=1e-4)


def test_ratings_find_the_true_strengths():
    # Long seasons and hardly any decay, so luck averages out.
    league = fake_league(SEASONS, teams=8, meetings=5, promoted=0)
    found = run_shot_ratings(league.matches, league.stats, ["1920"], 10_000)
    truth = np.array([league.strength[(m.result.day, m.result.home, m.result.away)]
                      for m in scored_matches(league.matches, ["1920"])]).ravel()
    for k, name in enumerate(STATISTICS):
        flat = found[:, :, k].ravel()
        assert np.corrcoef(flat, truth)[0, 1] > 0.95
        slope = np.polyfit(truth, flat, 1)[0]
        assert slope == pytest.approx(SHOTS[name][2], abs=0.12)    # how strongly it follows strength


def test_noisier_statistics_are_pulled_harder_towards_average():
    rng = np.random.default_rng(1)
    home, away = np.array([(h, a) for h in range(6) for a in range(6) if h != a] * 4).T
    strength = np.linspace(-0.4, 0.4, 6)
    expected = np.exp(np.column_stack([strength[home], strength[away]]))
    calm, wild = (fit_ratings(rng.poisson(expected * mean) / mean, home, away, np.full(len(home), 0.2)) for mean in (50, 2))
    assert calm.noise < 0.1 and 0.3 < wild.noise < 0.7       # 1 / mean, with some luck
    assert np.std(list(wild.attack.values())) < np.std(list(calm.attack.values()))


def test_a_match_without_statistics_is_left_out_but_still_predicted(league, ratings):
    ordered = scored_matches(league.matches, SEASONS)
    blank = {(m.result.day, m.result.home, m.result.away) for m in ordered if m.season == "1819"}
    # No statistics is the same as no match, except that the match itself still gets a forecast.
    without = {k: ({} if k in blank else v) for k, v in league.stats.items()}
    found = run_shot_ratings(league.matches, without, SCORED, 180)
    assert found.shape == ratings.shape and np.isfinite(found).all()
    dropped = run_shot_ratings([m for m in league.matches if m.season != "1819"], league.stats, ["1920"], 180)
    np.testing.assert_array_equal(found[-len(dropped):], dropped)
    # One statistic missing doesn't touch the others.
    corners = {k: {n: v for n, v in s.items() if n != "Corners"} for k, s in league.stats.items()}
    found = run_shot_ratings(league.matches, corners, SCORED, 180)
    np.testing.assert_array_equal(found[:, :, :2], ratings[:, :, :2])
    assert (found[:, :, 2] == 0).all()                       # nothing known: average


def test_later_numbers_never_change_an_earlier_rating(league, ratings):
    scored = scored_matches(league.matches, SCORED)
    # In the middle of a season, so its average could give the rest of it away.
    day = scored[len(scored) * 3 // 4].result.day
    assert min(m.result.day for m in scored if m.season == "1920") < day
    changed = {k: ({"Shots": (40, 1), "On target": (0, 9), "Corners": (0, 0)} if k[0] >= day else v)
               for k, v in league.stats.items()}
    later = [m if m.result.day < day else replace(m, result=replace(m.result, home_goals=9, away_goals=0)) for m in league.matches]
    found = run_shot_ratings(later, changed, SCORED, 180)
    until = sum(m.result.day <= day for m in scored)
    np.testing.assert_array_equal(found[:until], ratings[:until])
    assert not np.array_equal(found[until:], ratings[until:])


def test_a_seasons_way_of_counting_cancels_out(league, ratings):
    tripled = {k: ({n: (3 * v[0], 3 * v[1]) for n, v in s.items()} if k[0].year == 2018 and k[0].month > 7 else s)
               for k, s in league.stats.items()}
    assert tripled != league.stats
    # 2018/19 is the season that starts in August 2018, and it's long over by the next August.
    assert {m.season for m in league.matches if m.result.day.year == 2018 and m.result.day.month > 7} == {"1819"}
    np.testing.assert_array_equal(run_shot_ratings(league.matches, tripled, SCORED, 180), ratings)


def test_reading_the_files(tmp_path):
    league = fake_league(["1718"], teams=6, prefix="E0", meetings=2)
    write_files(tmp_path, ["1718"])
    assert load_match_stats("E0", ["1718"], tmp_path) == league.stats

    header = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC\n"
    (tmp_path / "1718" / "E0.csv").write_text(
        header + "E0,12/08/17,Reds,Blues,1,0,12,9,4,3,6,2\nE0,13/08/2017,Greens,Golds,1,0,12,,4,x,6,-1\n"
                 "E0,14/08/2017,Reds,Golds,0,0,0,0,0,0,0,0\n,,,,,,,,,,,\n")
    first, second, third = load_match_stats("E0", ["1718"], tmp_path).values()
    assert first == {"Shots": (12, 9), "On target": (4, 3), "Corners": (6, 2)}
    assert second == {}         # blank, text and a negative number
    assert third == {}          # nobody counted
    # An old file without the columns.
    (tmp_path / "1718" / "E0.csv").write_text("Div,Date,HomeTeam,AwayTeam\nE0,12/08/17,Reds,Blues\n")
    assert list(load_match_stats("E0", ["1718"], tmp_path).values()) == [{}]
