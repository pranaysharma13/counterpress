"""Hedge optimizer API: both modes, validation, impossible floors."""

from tests.test_betslip_api import add_bet, add_match, leg, set_score


def candidate(match_id, market="match_result", selection="draw", odds="3.4", line=None, description=None):
    return leg(match_id, market=market, selection=selection, odds=odds, fmt="decimal", line=line, description=description)


def optimize(client, status=200, **body):
    r = client.post("/api/hedge-optimizer", json=body)
    assert r.status_code == status, r.text
    return r.json()


def three_way(client):
    m = add_match(client)
    add_bet(client, [leg(m["id"], odds="2.5", fmt="decimal")], stake=10)
    return m, [candidate(m["id"], selection="draw", odds="3.4"), candidate(m["id"], selection="away", odds="3.0")]


def test_protect_mode(client):
    m, cands = three_way(client)
    data = optimize(client, mode="protect", budget=100, candidates=cands)

    assert [c["stake"] for c in data["candidates"]] == [7.35, 8.33]
    assert [c["leg_id"] for c in data["candidates"]] == [-1, -2]
    assert data["candidates"][0]["home_team"] == "Arsenal"
    assert data["total_hedge_stake"] == 15.68
    assert (data["worst_before"], data["best_before"]) == (-10.0, 15.0)
    assert (data["worst_after"], data["best_after"]) == (-0.69, -0.68)
    assert data["floor_met"] is True
    assert data["scenario_count"] == 3

    # Candidates take part in the match grouping, by their (negative) leg ids.
    [match] = data["matches"]
    assert set(match["leg_ids"]) >= {-1, -2}
    worst = data["scenarios"][0]
    assert worst["binding"] is True
    assert worst["after"] == round(worst["before"] + worst["hedges"], 2)
    assert worst["hedges"] == round(sum(worst["hedge_profits"]), 2)


def test_floor_mode(client):
    m = add_match(client)
    add_bet(client, [leg(m["id"], market="over_under", selection="over", line=2.5, odds="10.0", fmt="decimal")], stake=10)
    data = optimize(client, mode="floor", floor=-5, candidates=[
        candidate(m["id"], market="over_under", selection="under", line=2.5, odds="2.0"),
    ])
    assert data["candidates"][0]["stake"] == 5.0  # same as the calculator's hedge_for_floor
    assert data["worst_after"] == -5.0
    assert data["best_after"] == 85.0
    assert data["floor_met"] is True


def test_floor_out_of_reach_is_422(client):
    m, cands = three_way(client)
    r = client.post("/api/hedge-optimizer", json={"mode": "floor", "floor": 5, "candidates": cands})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "Can't guarantee $5.00" in detail
    assert "-$0.69" in detail


def test_bad_candidate_names_its_number(client):
    m, cands = three_way(client)
    cands.append(candidate(m["id"], odds="0.5"))
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": cands})
    assert r.status_code == 422
    assert r.json()["detail"].startswith("Candidate 3:")


def test_unknown_match_and_missing_line(client):
    m, _ = three_way(client)
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": [candidate(999)]})
    assert r.status_code == 422 and "doesn't exist" in r.json()["detail"]
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": [
        candidate(m["id"], market="over_under", selection="under"),
    ]})
    assert r.status_code == 422 and "needs a line" in r.json()["detail"]


def test_missing_budget_or_floor(client):
    m, cands = three_way(client)
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "candidates": cands})
    assert r.status_code == 422 and "budget" in r.json()["detail"]
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 0, "candidates": cands})
    assert r.status_code == 422  # pydantic: budget must be > 0
    r = client.post("/api/hedge-optimizer", json={"mode": "floor", "candidates": cands})
    assert r.status_code == 422 and "amount" in r.json()["detail"]


def test_no_candidates_and_no_open_bets(client):
    m, _ = three_way(client)
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": []})
    assert r.status_code == 422 and "candidate" in r.json()["detail"]

    other = add_match(client, "Liverpool", "Everton")
    set_score(client, m["id"], 1, 0)  # the only bet is now settled
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": [candidate(other["id"])]})
    assert r.status_code == 422 and "no open bets" in r.json()["detail"]


def test_candidate_on_finished_match_is_422(client):
    m, _ = three_way(client)
    done = add_match(client, "Liverpool", "Everton")
    set_score(client, done["id"], 2, 2)
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10, "candidates": [candidate(done["id"])]})
    assert r.status_code == 422 and "final score" in r.json()["detail"]


def test_too_many_candidates(client):
    m, _ = three_way(client)
    r = client.post("/api/hedge-optimizer", json={"mode": "protect", "budget": 10,
                                                  "candidates": [candidate(m["id"])] * 11})
    assert r.status_code == 422


def test_recommended_hedge_can_be_recorded_as_a_bet(client):
    """What the "Add to Bet Slip" button does: POST the candidate as a single at its stake."""
    m, cands = three_way(client)
    data = optimize(client, mode="protect", budget=100, candidates=cands)
    c = data["candidates"][0]
    add_bet(client, [candidate(m["id"], selection=c["selection"], odds=c["odds_input"])], stake=c["stake"])
    exposure = client.get("/api/exposure").json()
    assert exposure["open_bet_count"] == 2
