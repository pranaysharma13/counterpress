"""Markets API: setup, my bookmakers, fixtures cache, linking, odds fetch rules, your legs' edge,
and that the API key never shows up in a response or a log. Plus the two database fixes
(AUTOINCREMENT ids, absolute default DB path). No network, no real key."""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import db as app_db
from app.api.markets import get_now, oddspapi_or_none
from app.main import app
from tests import oddspapi_shapes as S
from tests.fake_oddspapi import FAKE_KEY, FakeOddsPapi
from tests.test_betslip_api import add_bet, add_match, leg, set_score

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock():
    c = Clock()
    app.dependency_overrides[get_now] = lambda: c.now
    return c


@pytest.fixture
def fake(client, clock):
    """OddsPapi configured, answered by the fake. `client` first, so its cleanup clears this too."""
    f = FakeOddsPapi()
    papi = f.client()
    app.dependency_overrides[oddspapi_or_none] = lambda: papi
    return f


@pytest.fixture
def no_key(client, clock):
    app.dependency_overrides[oddspapi_or_none] = lambda: None


def linked_match(client, fixture_id="idTEST1"):
    m = add_match(client, "Home Town", "Away United", "2026-12-14")
    r = client.put(f"/api/matches/{m['id']}/oddspapi-fixture", json={"fixture_id": fixture_id})
    assert r.status_code == 200, r.text
    return m


def pick_books(client, books=("bookA", "bookB")):
    r = client.put("/api/markets/bookmakers", json={"bookmakers": list(books)})
    assert r.status_code == 200, r.text
    return r.json()


def fetch(client, match_id):
    return client.post(f"/api/markets/matches/{match_id}/odds")


# --- not configured ------------------------------------------------------------------------

def test_without_a_key_the_app_explains_how_to_set_it_up(client, no_key):
    status = client.get("/api/markets/status").json()
    assert status["configured"] is False
    assert "ODDSPAPI_API_KEY" in status["setup_hint"] and "--env-file .env" in status["setup_hint"]

    m = linked_match(client)                                  # linking needs no key
    r = client.get("/api/markets/fixtures", params={"match_id": m["id"]})
    assert r.status_code == 503 and "ODDSPAPI_API_KEY" in r.json()["detail"]
    assert client.put("/api/markets/bookmakers", json={"bookmakers": ["bookA"]}).status_code == 503

    books = client.get("/api/markets/bookmakers").json()
    assert books["available"] is None and books["selected"] == []


def test_status_shows_the_quota(client, fake):
    quota = client.get("/api/markets/status").json()["quota"]
    assert quota == {"limit": 250, "used": 5, "remaining": 245, "reserve": 10, "resets_at": "2027-01-01T00:00:00Z"}
    assert fake.paid_calls() == []


# --- my bookmakers ---------------------------------------------------------------------------

def test_pick_my_bookmakers(client, fake):
    books = client.get("/api/markets/bookmakers").json()
    assert books["available"] == ["bookA", "bookB", "bookC", "pinnacle"]
    assert books["selected"] == []
    assert "example.invalid" not in str(books)                  # the account email never leaves

    assert pick_books(client, ["bookB", "bookA", "bookA"])["selected"] == ["bookA", "bookB"]
    assert client.get("/api/markets/bookmakers").json()["selected"] == ["bookA", "bookB"]

    r = client.put("/api/markets/bookmakers", json={"bookmakers": ["notOnMyPlan"]})
    assert r.status_code == 422 and "notOnMyPlan" in r.json()["detail"]
    assert fake.paid_calls() == []


# --- fixtures -----------------------------------------------------------------------------------

def test_fixtures_are_cached_for_12_hours(client, fake, clock):
    m = linked_match(client)
    first = client.get("/api/markets/fixtures", params={"match_id": m["id"]}).json()
    assert first["from_cache"] is False
    assert (first["date_from"], first["date_to"]) == ("2026-12-13", "2026-12-15")
    assert first["fixtures"][0] == {
        "fixture_id": "idTEST1", "home": "Home Town", "away": "Away United", "tournament": "Test League",
        "category": "Testland", "start_time": "2026-12-14T15:00:00.000Z", "status": "Upcoming",
        "has_odds": True, "has_pinnacle": True,
    }
    assert fake.paid_calls() == ["/fixtures"]

    clock.advance(hours=11, minutes=59)
    assert client.get("/api/markets/fixtures", params={"match_id": m["id"]}).json()["from_cache"] is True
    assert fake.paid_calls() == ["/fixtures"]                  # cache hit: nothing spent

    clock.advance(minutes=2)
    assert client.get("/api/markets/fixtures", params={"match_id": m["id"]}).json()["from_cache"] is False
    assert fake.paid_calls() == ["/fixtures", "/fixtures"]


# --- linking ------------------------------------------------------------------------------------

def test_link_and_unlink(client, no_key):
    m = linked_match(client, "idABC-1")
    assert client.get("/api/matches").json()[0]["oddspapi_fixture_id"] == "idABC-1"
    assert client.delete(f"/api/matches/{m['id']}/oddspapi-fixture").json()["oddspapi_fixture_id"] is None
    assert client.put(f"/api/matches/{m['id']}/oddspapi-fixture", json={"fixture_id": "bad id!"}).status_code == 422
    assert client.put("/api/matches/999/oddspapi-fixture", json={"fixture_id": "x"}).status_code == 404


# --- fetching odds ----------------------------------------------------------------------------

def test_no_books_chosen_yet_spends_nothing(client, fake):
    m = linked_match(client)
    r = fetch(client, m["id"])
    assert r.status_code == 422 and "bookmakers" in r.json()["detail"]
    assert fake.paid_calls() == []


def test_unlinked_or_finished_match_is_refused(client, fake):
    pick_books(client)
    m = add_match(client, "Home Town", "Away United", "2026-12-14")
    assert fetch(client, m["id"]).status_code == 422          # not linked
    linked = linked_match(client)
    set_score(client, linked["id"], 1, 0)
    r = fetch(client, linked["id"])
    assert r.status_code == 422 and "finished" in r.json()["detail"]
    assert fake.paid_calls() == []


def test_fetch_odds_and_the_5_minute_rule(client, fake, clock):
    pick_books(client)
    m = linked_match(client)

    first = fetch(client, m["id"]).json()
    assert first["from_cache"] is False
    assert fake.paid_calls() == ["/markets", "/odds"]          # definitions once, then the odds
    assert fake.calls[-1][1]["bookmakers"] == "bookA,bookB,pinnacle"
    assert first["requested_bookmakers"] == ["bookA", "bookB", "pinnacle"]

    home = next(o for mkt in first["markets"] if mkt["kind"] == "match_result" for o in mkt["outcomes"] if o["selection"] == "home")
    assert home["best"]["bookmaker"] == "bookA" and home["best"]["price"] == 2.10   # bookC (2.50) wasn't picked
    assert home["pinnacle"]["price"] == 2.00
    assert home["fair_price"] == pytest.approx(2.0556, abs=1e-4)
    assert home["edge"] == pytest.approx(2.10 * 0.5 / (0.5 + 1 / 3.6 + 0.25) - 1, abs=1e-4)
    assert home["best"]["hours_since_change"] == 1.0 and home["best"]["stale"] is False

    clock.advance(minutes=4, seconds=59)
    again = fetch(client, m["id"]).json()
    assert again["from_cache"] is True and again["minutes_old"] == 5.0
    assert fake.paid_calls() == ["/markets", "/odds"]          # reused: nothing spent

    clock.advance(seconds=2)                                   # 5:01 later
    assert fetch(client, m["id"]).json()["from_cache"] is False
    assert fake.paid_calls() == ["/markets", "/odds", "/odds"]  # definitions still cached

    pick_books(client, ["bookA", "bookC"])                     # different books: fetch again
    changed = fetch(client, m["id"]).json()
    assert changed["from_cache"] is False
    assert fake.paid_calls() == ["/markets", "/odds", "/odds", "/odds"]


def test_quota_guard_through_the_api(client, fake):
    pick_books(client)
    m = linked_match(client)
    fake.request_count = 240                                    # 10 left
    r = fetch(client, m["id"])
    assert r.status_code == 429 and "Only 10" in r.json()["detail"]
    assert fake.paid_calls() == []


def test_stored_odds_can_be_read_without_a_key(client, fake, clock):
    pick_books(client)
    m = linked_match(client)
    fetch(client, m["id"])
    app.dependency_overrides[oddspapi_or_none] = lambda: None   # the key is gone
    clock.advance(hours=2)
    r = client.get(f"/api/markets/matches/{m['id']}/odds")
    assert r.status_code == 200
    assert r.json()["from_cache"] is True and r.json()["minutes_old"] == 120.0
    assert client.get(f"/api/markets/matches/{add_match(client, 'A', 'B')['id']}/odds").status_code == 422


def test_your_open_legs_get_an_edge(client, fake):
    pick_books(client)
    m = linked_match(client)
    other = add_match(client, "Other City", "Rovers", "2026-12-14")
    single = add_bet(client, [leg(m["id"], selection="home", odds="2.20", fmt="decimal")])
    parlay = add_bet(client, [
        leg(m["id"], market="over_under", selection="over", line=2.5, odds="1.80", fmt="decimal"),
        leg(other["id"], selection="away", odds="3.00", fmt="decimal"),       # another match: not listed
    ])
    add_bet(client, [leg(m["id"], market="over_under", selection="over", line=3.5, odds="2.50", fmt="decimal")])

    legs = fetch(client, m["id"]).json()["your_legs"]
    by_bet = {x["bet_id"]: x for x in legs}
    assert len(legs) == 3

    home = by_bet[single["id"]]
    fair_home = 0.5 / (0.5 + 1 / 3.6 + 0.25)
    assert home["found"] is True and home["in_parlay"] is False
    assert home["edge"] == pytest.approx(2.20 * fair_home - 1, abs=1e-4)
    assert home["best"]["bookmaker"] == "bookA"

    over = by_bet[parlay["id"]]
    fair_over = (1 / 1.90) / (1 / 1.90 + 1 / 1.95)
    assert over["in_parlay"] is True and over["edge"] == pytest.approx(1.80 * fair_over - 1, abs=1e-4)

    missing = next(x for x in legs if x["line"] == 3.5)        # no 3.5 line in the snapshot
    assert missing["found"] is False and missing["edge"] is None


# --- the API key never leaks ----------------------------------------------------------------------

def leaky_exception(url):
    raise OSError(f"connection reset by peer while fetching {url}")


def leaky_500(url):
    return 500, f'{{"message": "internal error for {url}"}}'.encode()


@pytest.mark.parametrize("failure", [leaky_exception, leaky_500], ids=["exception", "http-500"])
def test_key_is_in_no_response_and_no_log(client, fake, clock, caplog, failure):
    pick_books(client)
    m = linked_match(client)
    assert fetch(client, m["id"]).status_code == 200            # definitions are cached from here on
    clock.advance(minutes=6)                                    # past the 5-minute reuse window
    fake.now += 120                                             # expire the client's account cache
    for path in ("/account", "/markets", "/fixtures", "/odds"):
        fake.fail_on[path] = failure

    caplog.set_level(logging.DEBUG)
    responses = [
        client.get("/api/markets/status"),
        client.get("/api/markets/bookmakers"),
        client.put("/api/markets/bookmakers", json={"bookmakers": ["bookA"]}),
        client.get("/api/markets/fixtures", params={"match_id": m["id"]}),
        fetch(client, m["id"]),
    ]
    # Let /account work again so the paid calls themselves fail.
    del fake.fail_on["/account"]
    fake.now += 120
    responses += [client.get("/api/markets/fixtures", params={"match_id": m["id"]}), fetch(client, m["id"])]

    # Every route really hit the failure (an error shown, or 502)...
    assert responses[0].json()["error"] and responses[1].json()["error"]
    assert [r.status_code for r in responses[2:]] == [502, 502, 502, 502, 502]
    assert fake.paid_calls()[-1] == "/odds"
    # ...and the key is in none of them.
    for r in responses:
        assert FAKE_KEY not in r.text
    for record in caplog.records:
        text = record.getMessage() + (logging.Formatter().formatException(record.exc_info) if record.exc_info else "")
        assert FAKE_KEY not in text


# --- the two database fixes -----------------------------------------------------------------

def test_ids_are_never_reused(client, no_key):
    first = add_match(client, "A", "B")
    bet = add_bet(client, [leg(first["id"])])
    assert client.delete(f"/api/bets/{bet['id']}").status_code == 204
    assert client.delete(f"/api/matches/{first['id']}").status_code == 204

    second = add_match(client, "C", "D")
    new_bet = add_bet(client, [leg(second["id"])])
    assert second["id"] > first["id"]
    assert new_bet["id"] > bet["id"]
    assert new_bet["legs"][0]["id"] > bet["legs"][0]["id"]


def test_default_database_path_is_absolute_and_independent_of_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("COUNTERPRESS_DB_URL", raising=False)
    url = app_db.default_database_url()
    path = Path(url.removeprefix("sqlite:///"))
    assert path.is_absolute()
    assert path == Path(app_db.__file__).resolve().parent.parent / "counterpress.db"

    monkeypatch.chdir(tmp_path)
    assert app_db.default_database_url() == url

    monkeypatch.setenv("COUNTERPRESS_DB_URL", "sqlite:///elsewhere.db")
    assert app_db.default_database_url() == "sqlite:///elsewhere.db"
