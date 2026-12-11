"""Exposure API: open bets across every scenario."""

from app.db import get_db
from app.main import app
from app.models import Leg
from tests.test_betslip_api import add_bet, add_match, leg, set_score


def exposure(client, status=200):
    r = client.get("/api/exposure")
    assert r.status_code == status, r.text
    return r.json()


def custom(match_id, description, selection="yes", odds="2.0"):
    return leg(match_id, market="custom", selection=selection, odds=odds, fmt="decimal", description=description)


def test_empty(client):
    data = exposure(client)
    assert data["open_bet_count"] == 0
    assert data["open_stake"] == 0
    assert data["worst_case"] is None and data["best_case"] is None
    assert data["scenario_count"] == 0
    assert data["scenarios"] == [] and data["matches"] == [] and data["events"] == []
    assert data["max_goals_per_team"] == 10


def test_single_bet(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"], odds="+150")], stake=10)
    data = exposure(client)

    assert data["open_bet_count"] == 1
    assert data["open_stake"] == 10.0
    assert (data["worst_case"], data["best_case"]) == (-10.0, 15.0)
    assert data["scenario_count"] == 2
    assert [s["total"] for s in data["scenarios"]] == [-10.0, 15.0]
    assert data["bets"][0]["id"] == bet["id"]
    assert data["bets"][0]["legs"][0]["home_team"] == "Arsenal"

    [match] = data["matches"]
    assert match["label"] == "Arsenal vs Chelsea"
    leg_id = str(bet["legs"][0]["id"])
    # The best scenario is the one where the leg wins.
    best = data["scenarios"][-1]
    scenario = match["scenarios"][best["match_scenarios"][0]]
    assert scenario["leg_results"] == {leg_id: "win"}
    assert scenario["example_scores"][0] == [1, 0]
    assert best["bet_profits"] == [15.0]


def test_settled_bets_are_left_out(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    add_bet(client, [leg(a["id"])], stake=10)
    add_bet(client, [leg(b["id"])], stake=25)
    set_score(client, a["id"], 1, 0)
    data = exposure(client)
    assert data["open_bet_count"] == 1
    assert data["open_stake"] == 25.0
    assert [m["match_id"] for m in data["matches"]] == [b["id"]]


def test_parlay_with_finished_match(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    add_bet(client, [leg(a["id"], odds="2.0", fmt="decimal"), leg(b["id"], odds="3.0", fmt="decimal")], stake=10)
    set_score(client, a["id"], 2, 0)
    data = exposure(client)
    assert [m["match_id"] for m in data["matches"]] == [b["id"]]
    assert [s["total"] for s in data["scenarios"]] == [-10.0, 50.0]


def test_shared_custom_event_is_one_column(client):
    m = add_match(client)
    add_bet(client, [custom(m["id"], "Next corner: Arsenal", "yes", "3.0")], stake=10)
    add_bet(client, [custom(m["id"], "next corner: arsenal ", "no", "1.5")], stake=10)
    data = exposure(client)
    [event] = data["events"]
    assert event["description"] == "Next corner: Arsenal"
    assert len(event["leg_ids"]) == 2
    assert data["matches"] == []  # only custom legs on this match, so no score column
    assert [(s["events"], s["total"]) for s in data["scenarios"]] == [(["no"], -5.0), (["yes"], 10.0)]


def set_custom_result_in_db(leg_id, result):
    """Write one leg's result directly, skipping the API (which keeps whole events in step).
    That's the only way to create the conflicting data that older rows could contain."""
    sessions = app.dependency_overrides[get_db]()  # the test database's session generator
    db = next(sessions)
    db.get(Leg, leg_id).custom_result = result
    db.commit()
    sessions.close()  # runs the generator's `finally`, which closes the session


def test_conflict_on_an_open_bet_is_422(client):
    m = add_match(client)
    other = add_match(client, "Liverpool", "Everton")
    a = add_bet(client, [custom(m["id"], "Pen")])
    b = add_bet(client, [custom(m["id"], "Pen"), leg(other["id"])])  # parlay, other leg still open
    set_custom_result_in_db(a["legs"][0]["id"], "no")   # a: lost, settled
    set_custom_result_in_db(b["legs"][0]["id"], "yes")  # b: custom leg won, bet still open

    r = client.get("/api/exposure")
    assert r.status_code == 422
    assert '"Pen"' in r.json()["detail"]
    assert "Arsenal vs Chelsea" in r.json()["detail"]


def test_conflict_between_settled_bets_is_ignored(client):
    m = add_match(client)
    other = add_match(client, "Liverpool", "Everton")
    a = add_bet(client, [custom(m["id"], "Pen")])
    b = add_bet(client, [custom(m["id"], "Pen")])
    add_bet(client, [leg(other["id"])], stake=20)
    set_custom_result_in_db(a["legs"][0]["id"], "yes")  # a: won
    set_custom_result_in_db(b["legs"][0]["id"], "no")   # b: lost

    data = exposure(client)
    assert data["open_bet_count"] == 1
    assert data["open_stake"] == 20.0
    assert data["events"] == []


def test_scenario_cap_is_422(client):
    m = add_match(client)
    # 14 independent yes/no events: 2^14 = 16,384 scenarios > 10,000.
    add_bet(client, [custom(m["id"], f"Event {i}") for i in range(14)])
    r = client.get("/api/exposure")
    assert r.status_code == 422
    assert "16,384" in r.json()["detail"]
