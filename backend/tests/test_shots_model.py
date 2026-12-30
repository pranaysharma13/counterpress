"""The model the app uses: one day's ratings and the stored weights, against the test's own code.
Made-up leagues only."""

import subprocess
import sys
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from app.core import shots_model
from app.core.backtest import BASELINE, matches_before, run_history, run_model, scored_matches, walk_forward
from app.core.goals_model import score_matrix
from app.core.ml_model import Candidate, Rows, run_candidate, train_weights
from app.core.shot_ratings import run_shot_ratings
from app.core.shots_model import MODEL_ALPHA, MODEL_HALF_LIFE, LeagueRatings, Weights, model_settings, rate_league
from tests.fake_seasons import fake_league

SEASONS = ["1718", "1819", "1920"]
RATED = SEASONS[1:]
MODEL = Candidate("regression", MODEL_HALF_LIFE, MODEL_ALPHA)


def rows_of(fake):
    return Rows.of_league(fake.matches, RATED, run_model(fake.matches, RATED, BASELINE), run_history(fake.matches, RATED),
                          {MODEL_HALF_LIFE: run_shot_ratings(fake.matches, fake.stats, RATED, MODEL_HALF_LIFE)})


@pytest.fixture(scope="module")
def fake():
    league = fake_league(SEASONS, teams=6, meetings=2, seed=3)
    # One match nobody counted the shots of, in the middle of the history.
    without = scored_matches(league.matches, ["1819"])[30].result
    return replace(league, stats={k: ({} if k == (without.day, without.home, without.away) else v) for k, v in league.stats.items()})


@pytest.fixture(scope="module")
def rows(fake):
    return rows_of(fake)


def test_the_model_is_the_tested_one():
    assert (MODEL_HALF_LIFE, MODEL_ALPHA) == (45, 0.001)
    assert model_settings()["goals_model"] == {"xi": BASELINE.xi, "prior_sd": BASELINE.prior_sd}


def test_matches_before_is_what_walk_forward_uses(fake):
    for d in walk_forward(fake.matches, RATED):
        # Whatever the order in the files.
        assert matches_before(fake.matches[::-1], d.day) == list(d.earlier)


def test_one_days_ratings_are_exactly_the_tests(fake, rows):
    """Every day of the last season, from the matches before it only: its first day has a team that
    never played before."""
    table, n = rows.table(MODEL), len(rows.matches)
    days = {m.result.day for m in rows.matches if m.season == "1920"}
    unseen = 0
    for day in sorted(days)[:12]:
        known = [m for m in fake.matches if m.result.day < day]
        rated = rate_league(known, {k: v for k, v in fake.stats.items() if k[0] < day}, day)
        assert (rated.day, rated.data_through) == (day, max(m.result.day for m in known))
        for i, m in enumerate(rows.matches):
            if m.result.day == day:
                unseen += (m.result.home not in rated.goals.attack) + (m.result.away not in rated.goals.attack)
                np.testing.assert_array_equal(rated.inputs(m.result.home, m.result.away), table[[i, i + n]])
    assert unseen > 0


def test_ratings_come_back_from_json_unchanged(fake):
    rated = rate_league(fake.matches, fake.stats, date(2020, 8, 1))
    assert LeagueRatings.from_json(rated.to_json()) == rated


def test_a_league_without_a_statistic_has_no_ratings(fake):
    no_corners = {k: {n: x for n, x in v.items() if n != "Corners"} for k, v in fake.stats.items()}
    rated = rate_league(fake.matches, no_corners, date(2020, 8, 1))
    assert rated.missing_statistics == ("Corners",)
    assert rate_league(fake.matches, fake.stats, date(2020, 8, 1)).missing_statistics == ()


def test_weights_predict_what_the_library_predicts():
    rng = np.random.default_rng(0)
    x, y = rng.normal(2, 3, (300, 7)), rng.poisson(1.4, 300)
    x[:, 4] = 1.0    # an input that never changes has no spread to divide by
    scaler = StandardScaler().fit(x)
    model = PoissonRegressor(alpha=0.001, **shots_model.REGRESSION_FIXED).fit(scaler.transform(x), y)
    weights = Weights.of(scaler.mean_, scaler.scale_, model.coef_, model.intercept_)
    np.testing.assert_allclose(weights.goals(x), model.predict(scaler.transform(x)), rtol=1e-14)
    assert Weights.from_json(weights.to_json()) == weights


def test_a_months_weights_give_the_tests_forecasts(fake, rows):
    run = run_candidate(rows, ["1920"], MODEL).forecast
    scored = scored_matches(fake.matches, ["1920"])
    first, day = date(2019, 10, 1), min(m.result.day for m in scored if m.result.day >= date(2019, 10, 1))
    # Trained without the later rows even existing.
    known = rows_of(replace(fake, matches=[m for m in fake.matches if m.result.day < first]))
    weights = train_weights(known, MODEL, first)
    assert weights == train_weights(rows, MODEL, first)
    rated = rate_league(fake.matches, fake.stats, day)
    todays = [i for i, m in enumerate(scored) if m.result.day == day]
    assert todays
    for i in todays:
        lam, mu = rated.expected_goals(weights, scored[i].result.home, scored[i].result.away)
        assert (lam, mu) == pytest.approx((run.lam[i], run.mu[i]), rel=1e-13)
        assert rated.rho == run.rho[i]
        np.testing.assert_allclose(score_matrix(lam, mu, rated.rho).probs, score_matrix(run.lam[i], run.mu[i], run.rho[i]).probs, rtol=1e-12)


def test_nothing_to_learn_from(rows):
    with pytest.raises(ValueError, match="no matches before"):
        train_weights(rows, MODEL, date(2018, 1, 1))


def test_the_server_doesnt_load_the_training_library():
    """Predicting needs a few multiplications only, and importing it nearly doubles the start time."""
    code = "import sys, app.main; sys.exit('sklearn' in sys.modules)"
    env = {"COUNTERPRESS_DB_URL": "sqlite://", "PATH": ""}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0
