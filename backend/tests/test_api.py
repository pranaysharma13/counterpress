from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/api/health").json() == {"status": "ok"}


def test_convert():
    r = client.post("/api/odds/convert", json={"value": "-110", "format": "american"})
    assert r.status_code == 200
    body = r.json()
    assert body["decimal"] == 1.9091
    assert body["american"] == "-110"
    assert body["fractional"] == "10/11"


def test_convert_bad_odds_is_422_with_message():
    r = client.post("/api/odds/convert", json={"value": "+50", "format": "american"})
    assert r.status_code == 422
    assert "American odds" in r.json()["detail"]


def test_market():
    r = client.post("/api/odds/market", json={"outcomes": [
        {"value": "-110", "format": "american"},
        {"value": "-110", "format": "american"},
    ]})
    body = r.json()
    assert body["overround"] == 0.047619
    assert body["fair_decimal_odds"] == [2.0, 2.0]


def test_hedge_full_partial_and_floor():
    r = client.post("/api/hedge", json={
        "stake": 10,
        "original_odds": {"value": "+900", "format": "american"},
        "hedge_odds": {"value": "-110", "format": "american"},
        "fraction": 0.5,
        "floor": 0,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["full"]["hedge_stake"] == 52.38
    assert body["full"]["worst_case"] == 37.62
    assert body["partial"]["hedge_stake"] == 26.19
    assert body["for_floor"]["worst_case"] >= 0


def test_hedge_impossible_floor_is_422():
    r = client.post("/api/hedge", json={
        "stake": 10,
        "original_odds": {"value": "2.0", "format": "decimal"},
        "hedge_odds": {"value": "2.0", "format": "decimal"},
        "floor": 5,
    })
    assert r.status_code == 422
