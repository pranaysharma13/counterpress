"""Probabilities through the API: sources and overrides, started matches, exposure and hedge.

Synthetic league files, made-up odds, an injected clock, no network.
"""

import itertools
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from app.api.common import get_now
from app.api.markets import oddspapi_or_none
from app.api.probabilities import get_data_dir
from app.core.goals_model import score_matrix
from app.main import app
from tests import oddspapi_shapes as S
from tests.fake_oddspapi import FakeOddsPapi
from tests.test_betslip_api import add_bet, add_match, leg, set_score
from tests.test_football_data import write_season
from tests.test_optimizer_api import candidate, optimize

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
KICKOFF = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)   # S.fixture's and S.odds' startTime
REDS, BLUES = "Reds", "Blues"


class Clock:
    now = NOW


@pytest.fixture
def clock(client, tmp_path):
    c = Clock()
    app.dependency_overrides[get_now] = lambda: c.now
    app.dependency_overrides[get_data_dir] = lambda: tmp_path / "data"
    return c


@pytest.fixture
def models(client, clock, tmp_path):
    """Two fitted leagues of made-up teams."""
    # Enough rounds that the regulars are above the low-confidence limit.
    write_season(tmp_path / "data", "2627", "E0", [REDS, BLUES, "Greens", "Golds"], date(2026, 7, 1), rounds=6)
    write_season(tmp_path / "data", "2627", "SP1", ["Oros", "Platas", "Cobres"], date(2026, 8, 1))
    r = client.post("/api/goal-models/refit")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def fake(client, clock):
    f = FakeOddsPapi()
    papi = f.client()
    app.dependency_overrides[oddspapi_or_none] = lambda: papi
    r = client.put("/api/markets/bookmakers", json={"bookmakers": ["bookA"]})
    assert r.status_code == 200
    return f


def ok(r, status=200):
    assert r.status_code == status, r.text
    return r.json() if r.content else None


def settings(client, match_id, source="auto", mapped=True):
    body = {"source": source}
    if mapped:
        body |= {"league": "E0", "home_team": REDS, "away_team": BLUES}
    return ok(client.put(f"/api/matches/{match_id}/probability-settings", json=body))


def link(client, match_id, fixture="idTEST1"):
    ok(client.put(f"/api/matches/{match_id}/oddspapi-fixture", json={"fixture_id": fixture}))


def fetch_odds(client, match_id):
    link(client, match_id)
    return ok(client.post(f"/api/markets/matches/{match_id}/odds"))


def exposure(client, **params):
    return ok(client.get("/api/exposure", params=params))


def the_match(client):
    [m] = exposure(client)["probability"]["matches"]
    return m


def home_bet(client, day="2026-12-14", odds="2.50", stake=10):
    m = add_match(client, REDS, BLUES, day)
    add_bet(client, [leg(m["id"], odds=odds, fmt="decimal")], stake=stake)
    return m


# --- models --------------------------------------------------------------------------------------

def test_models_list_and_refit(client, clock, models):
    assert [m["name"] for m in models["models"]] == ["Premier League", "La Liga"]
    assert models["not_fitted"] == ["Serie A", "Bundesliga", "Ligue 1"]
    e0 = models["models"][0]
    assert e0["season"] == "2627" and e0["fitted_at"] == "2026-12-13T12:00:00Z"
    assert [t["name"] for t in e0["teams"]] == [BLUES, "Golds", "Greens", REDS]
    assert all(t["low_confidence"] for t in models["models"][1]["teams"])
    clock.now += timedelta(days=1)
    assert ok(client.post("/api/goal-models/refit"))["models"][0]["fitted_at"] == "2026-12-14T12:00:00Z"
    assert ok(client.get("/api/goal-models"))["models"][0]["fitted_at"] == "2026-12-14T12:00:00Z"


def test_refit_without_files_explains(client, clock):
    r = client.post("/api/goal-models/refit")
    assert r.status_code == 422 and "import_football_data" in r.json()["detail"]


def test_a_failed_refit_names_the_league_and_keeps_every_fit(client, clock, models, tmp_path):
    path = tmp_path / "data" / "2627" / "SP1.csv"
    path.write_text(path.read_text() + "SP1,14/12/2026,Oros,Platas,1,0\n")     # tomorrow
    clock.now += timedelta(hours=1)
    r = client.post("/api/goal-models/refit")
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail.startswith("La Liga couldn't be refitted: 2627/SP1.csv has a result dated 14 Dec 2026 (Oros vs Platas)")
    assert detail.endswith("All leagues keep what they had.")
    assert ok(client.get("/api/goal-models")) == models


def test_suggestion_and_settings_only_accept_current_teams(client, clock, tmp_path):
    write_season(tmp_path / "data", "2526", "E0", [REDS, "Relegated Rovers"], date(2025, 8, 16))
    write_season(tmp_path / "data", "2627", "E0", [REDS, BLUES, "Greens"], date(2026, 8, 15))
    ok(client.post("/api/goal-models/refit"))
    m = add_match(client, "Reds United", "Blues FC", "2026-12-14")
    assert ok(client.get(f"/api/matches/{m['id']}/model-suggestion")) == {
        "league": "E0", "home_team": REDS, "away_team": BLUES}
    gone = add_match(client, "Reds", "Relegated Rovers", "2026-12-14")
    assert ok(client.get(f"/api/matches/{gone['id']}/model-suggestion")) is None

    url = f"/api/matches/{m['id']}/probability-settings"
    for bad, why in [
        ({"league": "E0", "home_team": REDS, "away_team": "Relegated Rovers"}, "current season"),
        ({"league": "F1", "home_team": REDS, "away_team": BLUES}, "no fitted model"),
        ({"league": "E0", "home_team": REDS}, "both teams"),
        ({"league": "E0", "home_team": REDS, "away_team": REDS}, "different"),
        ({"source": "guess"}, ""),
    ]:
        r = client.put(url, json=bad)
        assert r.status_code == 422 and why in r.text
    assert client.put("/api/matches/999/probability-settings", json={}).status_code == 404


def test_a_suggestion_is_not_used_until_saved(client, models):
    m = home_bet(client)
    assert ok(client.get(f"/api/matches/{m['id']}/model-suggestion")) is not None
    assert the_match(client)["source"] is None


# --- choosing the source ----------------------------------------------------------------------------

def test_no_source_hides_every_probability_number(client, models):
    m = home_bet(client)
    data = exposure(client)
    p = data["probability"]
    assert p["available"] is False
    [missing] = p["missing"]
    assert missing["match_id"] == m["id"] and missing["label"] == "Reds vs Blues"
    assert "Markets tab" in missing["reason"] and "no league" in missing["reason"]
    assert p["scenario_probabilities"] is p["expected"] is p["chance_up"] is p["chance_lose_more"] is None
    assert p["distribution"] == []
    assert (data["worst_case"], data["best_case"], len(data["scenarios"])) == (-10, 15, 2)   # still there


def test_one_missing_match_hides_everything(client, models):
    settings(client, home_bet(client)["id"])
    other = add_match(client, "Some Team", "Other Team", "2026-12-14")
    add_bet(client, [leg(other["id"], odds="2.0", fmt="decimal")])
    p = exposure(client)["probability"]
    assert p["available"] is False and p["expected"] is None
    assert [x["label"] for x in p["missing"]] == ["Some Team vs Other Team"]


def test_model_source_and_numbers(client, models):
    m = home_bet(client)
    settings(client, m["id"])
    data = exposure(client)
    p = data["probability"]
    [got] = p["matches"]
    assert got["source"] == "model" and got["warnings"] == [] and got["market"] is None
    assert got["model"]["league"] == "E0" and got["model"]["low_confidence"] == []
    assert 0 <= got["tail_mass"] < 0.001

    assert sum(p["scenario_probabilities"]) == pytest.approx(1)
    by_total = dict(zip([s["total"] for s in data["scenarios"]], p["scenario_probabilities"]))
    assert p["expected"] == pytest.approx(15 * by_total[15] - 10 * by_total[-10], abs=0.005)
    assert p["chance_up"] == pytest.approx(by_total[15])
    # X defaults to half the open stake; losing the whole $10 is more than $5 but not more than $10.
    assert p["loss_threshold"] == 5 and p["chance_lose_more"] == pytest.approx(by_total[-10])
    at_10 = exposure(client, loss_over=10)["probability"]
    assert at_10["loss_threshold"] == 10 and at_10["chance_lose_more"] == 0
    assert client.get("/api/exposure", params={"loss_over": -1}).status_code == 422
    assert sum(b["probability"] for b in p["distribution"]) == pytest.approx(1)


def test_low_confidence_and_old_data_are_flagged(client, clock, models):
    m = add_match(client, "Oros", "Platas", "2027-03-01")
    add_bet(client, [leg(m["id"], odds="2.0", fmt="decimal")])
    ok(client.put(f"/api/matches/{m['id']}/probability-settings",
                  json={"source": "model", "league": "SP1", "home_team": "Oros", "away_team": "Platas"}))
    warnings = " ".join(the_match(client)["warnings"])
    assert "Low confidence" in warnings and "Oros and Platas" in warnings and "over 30 days old" in warnings


def test_market_wins_over_model_and_shows_its_age(client, clock, models, fake):
    m = home_bet(client)
    settings(client, m["id"])
    fetch_odds(client, m["id"])
    spent = list(fake.paid_calls())
    clock.now += timedelta(hours=2)
    got = the_match(client)
    assert got["source"] == "market" and got["model"] is None
    assert got["market"]["hours_old"] == 2.0 and got["market"]["last_moved_hours"] == 3.0
    assert got["market"]["total_line"] == 2.5
    assert fake.paid_calls() == spent                         # probabilities never spend a request


def test_an_old_snapshot_is_still_used_but_flagged(client, clock, fake):
    fake.odds_response = S.standard_odds() | {"startTime": "2026-12-20T15:00:00.000Z"}
    m = home_bet(client, day="2026-12-20")
    fetch_odds(client, m["id"])
    assert the_match(client)["warnings"] == []
    # The chance of the home bet winning really is Pinnacle's fair one: 0.5 of 1.02778.
    assert exposure(client)["probability"]["chance_up"] == pytest.approx(0.48649, abs=0.01)
    clock.now += timedelta(hours=25)
    got = the_match(client)
    assert got["source"] == "market" and "over 24 hours ago" in got["warnings"][0]


def test_overrides_never_fall_back_silently(client, clock, models, fake):
    m = home_bet(client)
    settings(client, m["id"], source="market")
    got = the_match(client)
    assert got["source"] is None and got["reason"].startswith("Market was picked, but not linked")
    fetch_odds(client, m["id"])
    assert the_match(client)["source"] == "market"
    settings(client, m["id"], source="model")
    assert the_match(client)["source"] == "model"
    settings(client, m["id"], source="model", mapped=False)
    assert "Model was picked, but no league" in the_match(client)["reason"]
    settings(client, m["id"], source="off")
    assert the_match(client)["reason"] == "turned off"
    assert exposure(client)["probability"]["available"] is False


def test_1x2_only_is_the_last_resort_and_says_so(client, clock, fake):
    raw = S.standard_odds()
    del raw["bookmakerOdds"]["pinnacle"]["markets"]["9010"]
    fake.odds_response = raw
    m = home_bet(client)
    fetch_odds(client, m["id"])
    got = the_match(client)
    assert got["source"] == "market" and got["market"]["total_line"] is None
    assert "total number of goals is less certain" in " ".join(got["warnings"])


def test_no_pinnacle_match_result_falls_through_to_the_model(client, clock, models, fake):
    raw = S.standard_odds()
    del raw["bookmakerOdds"]["pinnacle"]["markets"]["101"]
    fake.odds_response = raw
    m = home_bet(client)
    settings(client, m["id"])
    fetch_odds(client, m["id"])
    assert the_match(client)["source"] == "model"


# --- matches that have started -------------------------------------------------------------------

@pytest.mark.parametrize("source", ["auto", "market", "model"])
def test_after_kickoff_there_is_no_source_even_with_an_override(client, clock, models, fake, source):
    m = home_bet(client)
    fetch_odds(client, m["id"])
    settings(client, m["id"], source=source)
    clock.now = KICKOFF - timedelta(seconds=1)
    before = the_match(client)
    assert before["source"] is not None and before["kickoff"] == "2026-12-14T15:00:00Z"

    clock.now = KICKOFF
    data = exposure(client)
    p = data["probability"]
    assert p["matches"][0]["kickoff_status"] == "started" and p["matches"][0]["source"] is None
    assert p["available"] is False and p["expected"] is None and p["distribution"] == []
    assert p["missing"] == [{"match_id": m["id"], "label": "Reds vs Blues",
                             "reason": "has kicked off: enter the current score and minute"}]
    assert (data["worst_case"], data["best_case"], len(data["scenarios"])) == (-10, 15, 2)

    hedge = optimize(client, mode="protect", budget=20, candidates=[candidate(m["id"], odds="3.0")])
    assert hedge["probability"]["available"] is False and hedge["probability"]["expected_before"] is None
    assert hedge["worst_before"] == -10


def test_unknown_kickoff_goes_by_the_date(client, clock, models):
    yesterday, today, tomorrow = (home_bet(client, day=d) for d in ("2026-12-12", "2026-12-13", "2026-12-14"))
    for m in (yesterday, today, tomorrow):
        settings(client, m["id"], source="model")
    by_id = {m["match_id"]: m for m in exposure(client)["probability"]["matches"]}

    assert by_id[yesterday["id"]]["source"] is None
    assert "has kicked off" in by_id[yesterday["id"]]["reason"]
    assert by_id[today["id"]]["source"] == "model" and by_id[today["id"]]["kickoff_status"] == "unknown_today"
    assert "enter the live score" in by_id[today["id"]]["warnings"][0]
    assert by_id[tomorrow["id"]]["source"] == "model" and by_id[tomorrow["id"]]["warnings"] == []


@pytest.fixture
def arizona(monkeypatch):
    """Pretend this computer is in Arizona (UTC-7 all year)."""
    if not hasattr(time, "tzset"):
        pytest.skip("Windows can't change the time zone of a running program")
    monkeypatch.setenv("TZ", "America/Phoenix")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_unknown_kickoff_uses_the_local_date(client, arizona, clock, models):
    clock.now = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)      # 6 pm on the 13th in Arizona
    yesterday, today = (home_bet(client, day=d) for d in ("2026-12-12", "2026-12-13"))
    for m in (yesterday, today):
        settings(client, m["id"], source="model")
    by_id = {m["match_id"]: m for m in exposure(client)["probability"]["matches"]}

    assert by_id[today["id"]]["kickoff_status"] == "unknown_today" and by_id[today["id"]]["source"] == "model"
    assert "enter the live score" in by_id[today["id"]]["warnings"][0]
    assert by_id[yesterday["id"]]["kickoff_status"] == "started" and by_id[yesterday["id"]]["source"] is None
    assert "has kicked off" in by_id[yesterday["id"]]["reason"]


@pytest.mark.parametrize("start, expected", [
    ("2026-12-14T00:59:00.000Z", "started"),
    ("2026-12-14T01:01:00.000Z", "upcoming"),
])
def test_known_kickoff_ignores_the_local_date(client, arizona, clock, models, fake, start, expected):
    clock.now = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)
    fake.fixtures_response = [S.fixture("idTEST1", REDS, BLUES, start)]
    m = home_bet(client, day="2026-12-13")
    ok(client.get("/api/markets/fixtures", params={"match_id": m["id"]}))
    link(client, m["id"])
    assert the_match(client)["kickoff_status"] == expected


def test_kickoff_comes_from_the_fixture_list_without_extra_requests(client, clock, models, fake):
    fake.fixtures_response = [S.fixture("idTEST1", REDS, BLUES, "2026-12-13T11:30:00.000Z")]
    m = home_bet(client, day="2026-12-13")
    settings(client, m["id"])
    ok(client.get("/api/markets/fixtures", params={"match_id": m["id"]}))
    spent = list(fake.paid_calls())
    assert the_match(client)["kickoff_status"] == "unknown_today"      # not linked yet
    link(client, m["id"])
    assert the_match(client)["kickoff_status"] == "started"            # 11:30, and it's 12:00
    assert fake.paid_calls() == spent


def test_a_moved_kickoff_is_updated_by_the_next_odds_fetch(client, clock, models, fake):
    fake.fixtures_response = [S.fixture("idTEST1", REDS, BLUES, "2026-12-13T12:30:00.000Z")]
    m = home_bet(client)
    ok(client.get("/api/markets/fixtures", params={"match_id": m["id"]}))
    fetch_odds(client, m["id"])                                       # says 14 Dec 15:00
    assert the_match(client)["kickoff"] == "2026-12-14T15:00:00Z"
    assert the_match(client)["source"] == "market"


def test_kickoff_is_found_in_lists_cached_before_this_feature(client, clock, models, fake):
    from sqlalchemy import delete

    from app.db import get_db
    from app.models import OddsPapiKickoff

    m = home_bet(client)
    ok(client.get("/api/markets/fixtures", params={"match_id": m["id"]}))
    link(client, m["id"])
    db = next(app.dependency_overrides[get_db]())
    db.execute(delete(OddsPapiKickoff))
    db.commit()
    db.close()
    assert the_match(client)["kickoff"] == "2026-12-14T15:00:00Z"


# --- custom events ---------------------------------------------------------------------------------

def custom_bet(client, day="2026-12-14", description="Pen"):
    m = add_match(client, REDS, BLUES, day)
    add_bet(client, [leg(m["id"], market="custom", selection="yes", odds="3.0", fmt="decimal", description=description)])
    return m


def test_event_estimates(client, clock):
    m = custom_bet(client)
    p = exposure(client)["probability"]
    [e] = p["events"]
    assert (e["probability"], e["is_default"], p["available"]) == (0.5, True, True)
    assert p["expected"] == 5.0                                  # 0.5 x 20 - 0.5 x 10

    # Matched like events themselves: case and outer spaces don't matter.
    r = client.put("/api/event-probability", json={"match_id": m["id"], "description": " PEN ", "probability": 0.25})
    assert r.status_code == 204
    p = exposure(client)["probability"]
    assert (p["events"][0]["probability"], p["events"][0]["is_default"], p["expected"]) == (0.25, False, -2.5)

    ok(client.put("/api/event-probability", json={"match_id": m["id"], "description": "pen", "probability": None}), 204)
    assert exposure(client)["probability"]["events"][0]["is_default"] is True
    for bad in (-0.1, 1.1, "x"):
        r = client.put("/api/event-probability", json={"match_id": m["id"], "description": "pen", "probability": bad})
        assert r.status_code == 422
    assert client.put("/api/event-probability", json={"match_id": 99, "description": "x", "probability": 1}).status_code == 404


def test_event_on_a_started_match_asks_for_a_check(client, clock):
    custom_bet(client, day="2026-12-12")
    p = exposure(client)["probability"]
    assert p["available"] is True and "has kicked off" in p["events"][0]["warning"]


def test_deleting_a_match_deletes_its_settings(client, models):
    m = add_match(client, REDS, BLUES, "2026-12-14")
    settings(client, m["id"])
    ok(client.put("/api/event-probability", json={"match_id": m["id"], "description": "pen", "probability": 0.2}), 204)
    ok(client.delete(f"/api/matches/{m['id']}"), 204)


# --- whole answers against a brute force -------------------------------------------------------------

def test_exposure_equals_a_brute_force_over_raw_scores(client, models):
    """Two matches and an event, every raw score, using only the rates the API reports."""
    a = add_match(client, REDS, BLUES, "2026-12-14")
    b = add_match(client, "Greens", "Golds", "2026-12-15")
    settings(client, a["id"])
    ok(client.put(f"/api/matches/{b['id']}/probability-settings",
                  json={"league": "E0", "home_team": "Greens", "away_team": "Golds"}))
    add_bet(client, [leg(a["id"], odds="2.0", fmt="decimal"), leg(b["id"], market="btts", selection="yes", odds="1.9", fmt="decimal")], stake=10)
    add_bet(client, [leg(b["id"], market="over_under", selection="over", line=2.5, odds="2.1", fmt="decimal")], stake=5)
    add_bet(client, [leg(a["id"], market="custom", selection="no", odds="1.5", fmt="decimal", description="Red card")], stake=8)
    ok(client.put("/api/event-probability", json={"match_id": a["id"], "description": "red card", "probability": 0.3}), 204)

    from app.db import get_db
    from app.data.goal_fits import stored_models

    db = next(app.dependency_overrides[get_db]())
    model = stored_models(db)["E0"].model
    db.close()
    ta = score_matrix(*model.expected_goals(REDS, BLUES), model.rho).probs
    tb = score_matrix(*model.expected_goals("Greens", "Golds"), model.rho).probs
    expected = up = 0.0
    scores = list(itertools.product(range(11), repeat=2))
    for (h1, a1), (h2, a2) in itertools.product(scores, scores):
        for red, p_red in ((True, 0.3), (False, 0.7)):
            profit = (10 * 2.0 * 1.9 if h1 > a1 and h2 and a2 else 0) - 10
            profit += (5 * 2.1 if h2 + a2 > 2.5 else 0) - 5
            profit += (0 if red else 8 * 1.5) - 8
            p = ta[h1, a1] * tb[h2, a2] * p_red
            expected += p * profit
            up += p * (profit > 1e-9)
    got = exposure(client)["probability"]
    assert got["expected"] == pytest.approx(expected, abs=0.006)
    assert got["chance_up"] == pytest.approx(up, abs=1e-9)


# --- hedge --------------------------------------------------------------------------------------------

def test_hedge_shows_expected_before_after_and_cost(client, models):
    m = home_bet(client)
    settings(client, m["id"])
    before = exposure(client)["probability"]["expected"]
    data = optimize(client, mode="protect", budget=50, candidates=[
        candidate(m["id"], odds="3.0"), candidate(m["id"], selection="away", odds="3.0")])
    p = data["probability"]
    assert p["expected_before"] == before                       # splitting scenarios changes nothing
    assert p["average_cost"] == round(p["expected_before"] - p["expected_after"], 2)

    # The probabilities line up with THIS table's rows, which are sorted by "after".
    probs = p["scenario_probabilities"]
    assert sum(probs) == pytest.approx(1)
    assert sum(q * s["before"] for q, s in zip(probs, data["scenarios"])) == pytest.approx(p["expected_before"], abs=0.006)
    assert sum(q * s["after"] for q, s in zip(probs, data["scenarios"])) == pytest.approx(p["expected_after"], abs=0.006)
    stakes = [c["stake"] for c in data["candidates"]]
    draw = sum(q for q, s in zip(probs, data["scenarios"]) if s["hedge_profits"][0] > 0)
    assert p["expected_after"] - p["expected_before"] == pytest.approx(
        stakes[0] * (3 * draw - 1) + stakes[1] * (3 * (1 - draw - exposure(client)["probability"]["chance_up"]) - 1), abs=0.02)


def test_a_candidate_on_another_match_needs_a_source_too(client, models):
    settings(client, home_bet(client)["id"])
    other = add_match(client, "Greens", "Golds", "2026-12-15")
    data = optimize(client, mode="protect", budget=5, candidates=[candidate(other["id"], odds="3.0")])
    assert [x["label"] for x in data["probability"]["missing"]] == ["Greens vs Golds"]


def test_no_open_bets_and_finished_matches(client, models):
    assert exposure(client)["probability"] is None
    m = home_bet(client)
    set_score(client, m["id"], 1, 0)
    assert exposure(client)["probability"] is None
