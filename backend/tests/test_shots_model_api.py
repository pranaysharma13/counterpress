"""The shots model on the Exposure and Hedge pages: when it's used, what the pages are told about it,
and that nothing else moves. Made-up files, weights and odds only, an injected clock, no network."""

import itertools
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy import inspect, text

from app.core.goals_model import score_matrix
from app.core.in_play import LiveScore, goals_still_to_come, in_play_score_matrix
from app.core.shots_model import Weights
from app.data.goal_fits import stored_models
from app.data.shots_fits import stored_shots_model, weights_row
from app.db import create_tables, get_db
from app.main import app
from tests.test_betslip_api import add_bet, add_match, leg
from tests.test_football_data import write_season
from tests.test_optimizer_api import candidate, optimize
from tests.test_probabilities_api import (  # noqa: F401  (clock and fake are fixtures)
    BLUES,
    NOW,
    REDS,
    clock,
    exposure,
    fake,
    fetch_odds,
    home_bet,
    ok,
    settings,
    the_match,
)

TEAMS = [REDS, BLUES, "Greens", "Golds"]
STATS = "HS,AS,HST,AST,HC,AC"
# Made up: goals follow the goals model, and shots count on top. Far enough from "goals model only"
# that mixing the two up can't go unnoticed.
WEIGHTS = Weights.of([0.0] * 7, [1.0] * 7, [0.9, 0.8, 0.3, 0.1, 0.1, 0.01, -0.01], 0.05)


def add_stats(path, seed=1):
    """Shots for a file that `write_season` made. The Reds shoot far more than they score."""
    rng = np.random.default_rng(seed)
    header, *rows = path.read_text().splitlines()
    out = [f"{header},{STATS}"]
    for row in rows:
        home, away = row.split(",")[2:4]
        shots = [rng.poisson(22 if team == REDS else 11) for team in (home, away)]
        out.append(",".join([row, *map(str, (*shots, shots[0] // 3, shots[1] // 3, *rng.poisson(5, 2)))]))
    path.write_text("\n".join(out) + "\n")


@pytest.fixture
def db(client):
    """A session on the same database as the pages."""
    yield from app.dependency_overrides[get_db]()


@pytest.fixture
def models(client, clock, tmp_path):
    """Two refitted leagues; only the first has shots in its files. Nothing is trained yet."""
    add_stats(write_season(tmp_path / "data", "2627", "E0", TEAMS, date(2026, 7, 1), rounds=6))
    write_season(tmp_path / "data", "2627", "SP1", ["Oros", "Platas", "Cobres"], date(2026, 8, 1))
    return ok(client.post("/api/goal-models/refit"))


def train(db, count=200):
    db.merge(weights_row(WEIGHTS, date(2026, 12, 1), count, date(2026, 11, 28), "1.2.3", NOW))
    db.commit()


def live_score(client, match_id, home, away, minute):
    ok(client.put(f"/api/matches/{match_id}/live-score",
                  json={"home_goals": home, "away_goals": away, "phase": "second_half", "minute": minute}), 204)


def expected(db, home=REDS, away=BLUES):
    """(lam, mu, rho) worked out here, step by step."""
    r = stored_shots_model(db).ratings["E0"].ratings
    goals = {side: r.goals.base + adv + r.goals.attack[a] - r.goals.defence[d]
             for side, adv, a, d in ((1, r.goals.home_adv, home, away), (0, 0.0, away, home))}
    out = []
    for side, team, other in ((1, home, away), (0, away, home)):
        shots = [r.shots[name].attack[team] - r.shots[name].defence[other] for name in ("Shots", "On target", "Corners")]
        x = [goals[side], *shots, side, np.log(1 + r.history[team]), np.log(1 + r.history[other])]
        out.append(float(np.exp(0.05 + sum(w * v for w, v in zip(WEIGHTS.weight, x)))))
    return (*out, r.goals.rho)


# ---------------------------------------------------------------------------
# Without weights: today's numbers, plus the notice
# ---------------------------------------------------------------------------

def test_untrained_gives_the_goals_models_numbers_and_says_so(client, clock, db, models):
    settings(client, home_bet(client)["id"])
    m = the_match(client)
    goals = stored_models(db)["E0"].model
    lam, mu = goals.expected_goals(REDS, BLUES)
    assert (m["expected_home_goals"], m["expected_away_goals"]) == (round(lam, 3), round(mu, 3))
    table = score_matrix(lam, mu, goals.rho).probs
    p = exposure(client)["probability"]
    assert p["scenario_probabilities"] == pytest.approx([np.tril(table, -1).sum(), np.triu(table).sum()], abs=1e-12) or (
        p["scenario_probabilities"] == pytest.approx([np.triu(table).sum(), np.tril(table, -1).sum()], abs=1e-12))
    assert m["model"]["kind"] == "goals" and "hasn't been trained yet" in m["model"]["fallback"]
    assert m["model"]["ratings_for"] is m["model"]["trained_at"] is m["model"]["trained_before"] is None
    assert models["training"] is None and "hasn't been trained" in models["models"][0]["fallback"]


def test_a_database_from_before_the_shots_model_still_works(client, clock, db, models):
    settings(client, home_bet(client)["id"])
    before = exposure(client)
    for table in ("shots_model_weights", "shots_model_ratings"):
        db.execute(text(f"DROP TABLE {table}"))
    db.commit()
    create_tables(db.get_bind())       # what the server does when it starts
    assert "shots_model_ratings" in inspect(db.get_bind()).get_table_names()
    assert exposure(client) == before
    assert ok(client.get("/api/goal-models"))["models"][0]["ratings_for"] is None
    train(db)                          # weights from elsewhere, but this league was never refitted
    m = the_match(client)
    assert m["model"]["kind"] == "goals" and "Refit" in m["model"]["fallback"]
    assert m["expected_home_goals"] == before["probability"]["matches"][0]["expected_home_goals"]


def test_a_league_without_shots_falls_back_alone(client, clock, db, models):
    train(db)
    m = add_match(client, "Oros", "Platas", "2026-12-14")
    add_bet(client, [leg(m["id"], odds="2.0", fmt="decimal")])
    ok(client.put(f"/api/matches/{m['id']}/probability-settings",
                  json={"league": "SP1", "home_team": "Oros", "away_team": "Platas"}))
    shown = the_match(client)
    assert shown["model"]["kind"] == "goals" and "files have no shots, shots on target or corners" in shown["model"]["fallback"]
    assert [x["fallback"] is None for x in ok(client.get("/api/goal-models"))["models"]] == [True, False]


# ---------------------------------------------------------------------------
# With weights
# ---------------------------------------------------------------------------

def test_exposure_uses_the_shots_model(client, clock, db, models):
    m = home_bet(client, odds="2.50", stake=10)
    settings(client, m["id"])
    old = the_match(client)
    train(db)
    lam, mu, rho = expected(db)
    shown = the_match(client)
    assert (shown["expected_home_goals"], shown["expected_away_goals"]) == (round(lam, 3), round(mu, 3))
    assert abs(shown["expected_home_goals"] - old["expected_home_goals"]) > 0.05
    assert shown["model"] == {"league": "E0", "kind": "shots", "fitted_at": "2026-12-13T12:00:00Z", "data_through": "2026-11-28",
                              "low_confidence": [], "ratings_for": "2026-12-13", "trained_at": "2026-12-13T12:00:00Z",
                              "trained_before": "2026-12-01", "fallback": None}
    # Expected profit against a plain loop over final scores.
    table = score_matrix(lam, mu, rho).probs
    profit = sum(table[h, a] * (15 if h > a else -10) for h, a in itertools.product(range(11), repeat=2))
    assert exposure(client)["probability"]["expected"] == pytest.approx(profit, abs=0.005)


def test_hedge_uses_the_shots_model(client, clock, db, models):
    m = home_bet(client)
    settings(client, m["id"])
    train(db)
    lam, mu, rho = expected(db)
    data = optimize(client, mode="protect", budget=5, candidates=[
        candidate(m["id"], selection="draw", odds="5.0"), candidate(m["id"], selection="away", odds="4.0")])
    [shown] = data["probability"]["matches"]
    assert shown["model"]["kind"] == "shots" and shown["expected_home_goals"] == round(lam, 3)
    # Expected profit before and after, against a plain loop over final scores.
    draw, away = (c["stake"] for c in data["candidates"])
    assert draw > 0 and away > 0
    table = score_matrix(lam, mu, rho).probs
    before = {(h, a): 15 if h > a else -10 for h, a in itertools.product(range(11), repeat=2)}
    after = {(h, a): profit + 5 * draw * (h == a) + 4 * away * (h < a) - draw - away for (h, a), profit in before.items()}
    for profits, name in ((before, "expected_before"), (after, "expected_after")):
        assert data["probability"][name] == pytest.approx(sum(table[s] * x for s, x in profits.items()), abs=0.006)


def test_in_play_starts_from_the_shots_model(client, clock, db, models):
    m = home_bet(client, day="2026-12-13", odds="2.50", stake=10)
    settings(client, m["id"])
    train(db)
    live_score(client, m["id"], 0, 1, 60)
    lam, mu, _ = expected(db)
    share = stored_models(db)["E0"].first_half_share or 0.45
    live = LiveScore(0, 1, "second_half", 60, 5, NOW)
    table = in_play_score_matrix(lam, mu, live, goals_still_to_come(live, share), adjust=True).probs
    p = exposure(client)["probability"]
    [shown] = p["matches"]
    assert p["in_play"] and p["adjusted_for_lead"] and shown["model"]["kind"] == "shots"
    assert (shown["live"]["home_multiplier"], shown["live"]["away_multiplier"]) == (1.08, 0.91)
    profit = sum(table[h, a] * (15 if h > a else -10) for h, a in itertools.product(range(11), repeat=2))
    assert p["expected"] == pytest.approx(profit, abs=0.005)


def test_matches_using_pinnacle_dont_change(client, db, fake, models):
    m = home_bet(client)
    settings(client, m["id"])
    fetch_odds(client, m["id"])
    before = exposure(client)
    assert before["probability"]["matches"][0]["source"] == "market"
    train(db)
    assert exposure(client) == before
    settings(client, m["id"], "model")
    assert the_match(client)["model"]["kind"] == "shots"


# ---------------------------------------------------------------------------
# The dates and the reminders
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("days, warned", [(14, False), (15, True)])
def test_ratings_from_long_before_the_match_are_flagged(client, clock, db, models, days, warned):
    m = home_bet(client, day=str(date(2026, 12, 13) + timedelta(days=days)))
    settings(client, m["id"])
    assert not any("ratings are for" in w for w in the_match(client)["warnings"])      # the goals model has none
    train(db)
    assert any("over 14 days before this match" in w for w in the_match(client)["warnings"]) == warned


def test_refitting_with_todays_results(client, clock, db, models, tmp_path):
    """Today's results count at once, and the page says which day the ratings are for."""
    settings(client, home_bet(client)["id"])
    train(db)
    path = tmp_path / "data" / "2627" / "E0.csv"
    path.write_text(path.read_text() + "E0,13/12/2026,Reds,Greens,4,0,30,2,12,1,9,1\n")
    e0 = ok(client.post("/api/goal-models/refit"))["models"][0]
    assert (e0["ratings_for"], e0["data_through"]) == ("2026-12-14", "2026-12-13")
    shown = the_match(client)["model"]
    assert (shown["ratings_for"], shown["data_through"]) == ("2026-12-14", "2026-12-13")
    lam, mu, _ = expected(db)
    assert the_match(client)["expected_home_goals"] == round(lam, 3)


def test_the_page_is_told_when_training_is_due(client, clock, db, models):
    count = sum(m["match_count"] for m in models["models"])
    train(db, count - 5)
    training = ok(client.get("/api/goal-models"))["training"]
    assert training == {"trained_at": "2026-12-13T12:00:00Z", "trained_before": "2026-12-01", "match_count": count - 5,
                        "last_match": "2026-11-28", "new_matches": 5}
    train(db, count)
    clock.now = datetime(2027, 2, 3, 12, tzinfo=timezone.utc)      # two months later, but nothing new was imported
    assert ok(client.get("/api/goal-models"))["training"]["new_matches"] == 0


def test_old_results_and_few_matches_are_still_flagged(client, clock, db, tmp_path):
    add_stats(write_season(tmp_path / "data", "2627", "E0", TEAMS, date(2026, 8, 1), rounds=1))
    ok(client.post("/api/goal-models/refit"))
    train(db)
    settings(client, home_bet(client)["id"])
    shown = the_match(client)
    assert shown["model"]["kind"] == "shots" and set(shown["model"]["low_confidence"]) == {REDS, BLUES}
    warnings = " ".join(shown["warnings"])
    assert "Low confidence" in warnings and "over 30 days old" in warnings
