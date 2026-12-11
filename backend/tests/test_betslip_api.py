"""Bet Slip API: matches, singles, parlays, settlement, validation."""


def add_match(client, home="Arsenal", away="Chelsea", day="2026-12-12"):
    r = client.post("/api/matches", json={"home_team": home, "away_team": away, "match_date": day})
    assert r.status_code == 201, r.text
    return r.json()


def leg(match_id, market="match_result", selection="home", odds="+150", fmt="american", line=None, description=None):
    body = {"match_id": match_id, "market": market, "selection": selection, "odds": {"value": odds, "format": fmt}}
    if line is not None:
        body["line"] = line
    if description is not None:
        body["description"] = description
    return body


def add_bet(client, legs, stake=10, **extra):
    r = client.post("/api/bets", json={"stake": stake, "legs": legs, **extra})
    assert r.status_code == 201, r.text
    return r.json()


def set_score(client, match_id, home, away):
    r = client.put(f"/api/matches/{match_id}/score", json={"home_goals": home, "away_goals": away})
    assert r.status_code == 200, r.text
    return r.json()


# --- matches -------------------------------------------------------------------

def test_create_and_list_matches(client):
    m = add_match(client, home="  Arsenal ", away="Chelsea")
    assert m["label"] == "Arsenal vs Chelsea"
    assert m["home_goals"] is None
    assert [x["id"] for x in client.get("/api/matches").json()] == [m["id"]]


def test_same_team_twice_is_rejected(client):
    r = client.post("/api/matches", json={"home_team": "Arsenal", "away_team": "arsenal", "match_date": "2026-12-12"})
    assert r.status_code == 422


def test_score_needs_both_goals(client):
    m = add_match(client)
    r = client.put(f"/api/matches/{m['id']}/score", json={"home_goals": 2, "away_goals": None})
    assert r.status_code == 422


def test_cannot_delete_match_with_bets(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"])])
    assert client.delete(f"/api/matches/{m['id']}").status_code == 409
    assert client.delete(f"/api/bets/{bet['id']}").status_code == 204
    assert client.delete(f"/api/matches/{m['id']}").status_code == 204


# --- singles -------------------------------------------------------------------

def test_single_bet_open_then_settled_by_score(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"], odds="+150")], stake=10, bookmaker=" FanDuel ", note="")
    assert bet["status"] == "open"
    assert bet["combined_odds"] == 2.5
    assert bet["potential_return"] == 25.0
    assert bet["bookmaker"] == "FanDuel"
    assert bet["note"] is None

    set_score(client, m["id"], 2, 1)
    [settled] = client.get("/api/bets").json()
    assert settled["status"] == "settled"
    assert settled["legs"][0]["result"] == "win"
    assert settled["payout"] == 25.0
    assert settled["profit"] == 15.0


def test_clearing_the_score_reopens_the_bet(client):
    m = add_match(client)
    add_bet(client, [leg(m["id"])])
    set_score(client, m["id"], 0, 0)
    assert client.get("/api/bets").json()[0]["status"] == "settled"
    set_score(client, m["id"], None, None)
    assert client.get("/api/bets").json()[0]["status"] == "open"


def test_asian_quarter_line_half_win(client):
    m = add_match(client)
    add_bet(client, [leg(m["id"], market="handicap", selection="home", line=0.25, odds="2.0", fmt="decimal")])
    set_score(client, m["id"], 1, 1)
    [bet] = client.get("/api/bets").json()
    assert bet["legs"][0]["result"] == "half_win"
    assert bet["payout"] == 15.0  # 10 x (2.0 + 1) / 2


# --- parlays --------------------------------------------------------------------

def test_parlay_across_matches(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    bet = add_bet(client, [
        leg(a["id"], odds="2.0", fmt="decimal"),
        leg(b["id"], market="over_under", selection="over", line=2.5, odds="1.8", fmt="decimal"),
    ])
    assert bet["combined_odds"] == 3.6
    assert bet["potential_return"] == 36.0

    set_score(client, a["id"], 1, 0)
    assert client.get("/api/bets").json()[0]["status"] == "open"  # one leg still open

    set_score(client, b["id"], 2, 2)
    [settled] = client.get("/api/bets").json()
    assert settled["payout"] == 36.0


def test_parlay_lost_as_soon_as_one_leg_loses(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    add_bet(client, [leg(a["id"]), leg(b["id"])])
    set_score(client, a["id"], 0, 1)
    [bet] = client.get("/api/bets").json()
    assert bet["status"] == "settled"
    assert bet["payout"] == 0
    assert bet["profit"] == -10


# --- custom yes/no legs ------------------------------------------------------------

def test_custom_leg_settled_by_hand(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"], market="custom", selection="yes", odds="3.0", fmt="decimal",
                               description="Next corner: Arsenal")])
    leg_id = bet["legs"][0]["id"]

    r = client.put(f"/api/legs/{leg_id}/custom-result", json={"result": "yes"})
    assert r.status_code == 200
    assert r.json()["payout"] == 30.0

    r = client.put(f"/api/legs/{leg_id}/custom-result", json={"result": None})
    assert r.json()["status"] == "open"


def test_only_custom_legs_are_settled_by_hand(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"])])
    r = client.put(f"/api/legs/{bet['legs'][0]['id']}/custom-result", json={"result": "yes"})
    assert r.status_code == 422


# --- edit / delete -----------------------------------------------------------------

def test_update_bet_replaces_legs(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    bet = add_bet(client, [leg(a["id"])])
    r = client.put(f"/api/bets/{bet['id']}", json={"stake": 20, "legs": [
        leg(b["id"], market="btts", selection="yes", odds="1.9", fmt="decimal"),
    ]})
    assert r.status_code == 200, r.text
    updated = r.json()
    assert updated["stake"] == 20
    assert [x["match_label"] for x in updated["legs"]] == ["Liverpool vs Everton"]
    assert len(client.get("/api/bets").json()) == 1


def test_delete_unknown_bet_is_404(client):
    assert client.delete("/api/bets/999").status_code == 404


# --- validation -----------------------------------------------------------------

def test_bad_leg_names_the_leg_number(client):
    m = add_match(client)
    r = client.post("/api/bets", json={"stake": 10, "legs": [
        leg(m["id"]),
        leg(m["id"], market="over_under", selection="over"),  # missing line
    ]})
    assert r.status_code == 422
    assert r.json()["detail"].startswith("Leg 2:")


def test_unknown_match_is_rejected(client):
    r = client.post("/api/bets", json={"stake": 10, "legs": [leg(12345)]})
    assert r.status_code == 422
    assert "doesn't exist" in r.json()["detail"]


def test_bad_odds_are_rejected(client):
    m = add_match(client)
    r = client.post("/api/bets", json={"stake": 10, "legs": [leg(m["id"], odds="+50")]})
    assert r.status_code == 422


def test_stake_is_stored_in_cents(client):
    m = add_match(client)
    bet = add_bet(client, [leg(m["id"], odds="2.0", fmt="decimal")], stake=10.005)
    assert bet["stake"] == 10.01  # rounded half-up to the cent


# --- custom events: one result for every leg of the same event -------------------------

def test_custom_result_applies_to_the_whole_event(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    first = add_bet(client, [leg(a["id"], market="custom", selection="yes", odds="3.0", fmt="decimal",
                                 description="Next corner: Arsenal")])
    same = add_bet(client, [leg(a["id"], market="custom", selection="no", odds="1.5", fmt="decimal",
                                description="  next corner: ARSENAL")])
    other_match = add_bet(client, [leg(b["id"], market="custom", selection="yes", odds="2.0", fmt="decimal",
                                       description="Next corner: Arsenal")])

    r = client.put(f"/api/legs/{first['legs'][0]['id']}/custom-result", json={"result": "yes"})
    assert r.status_code == 200
    assert r.json()["id"] == first["id"]  # still returns the bet of the leg you clicked
    assert r.json()["payout"] == 30.0

    bets = {x["id"]: x for x in client.get("/api/bets").json()}
    assert bets[same["id"]]["legs"][0]["custom_result"] == "yes"
    assert bets[same["id"]]["payout"] == 0      # it was a "no" bet
    assert bets[other_match["id"]]["status"] == "open"  # same words, different match

    # Clearing it clears every leg of the event too.
    client.put(f"/api/legs/{same['legs'][0]['id']}/custom-result", json={"result": None})
    bets = {x["id"]: x for x in client.get("/api/bets").json()}
    assert bets[first["id"]]["status"] == "open"
    assert bets[same["id"]]["status"] == "open"
