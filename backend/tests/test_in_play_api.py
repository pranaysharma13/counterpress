"""Live scores through the API: scenarios, sources, freshness, refusals. Synthetic data, no network."""

import itertools
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from app.api.common import get_now
from app.api.probabilities import get_data_dir
from app.core.goals_model import score_matrix
from app.data import match_probabilities
from app.db import get_db
from app.main import app
from app.models import GoalModelFit, LiveScoreEntry, OddsPapiKickoff, OddsPapiOddsSnapshot
from tests import oddspapi_shapes as S
from tests.test_betslip_api import add_bet, add_match, leg, set_score
from tests.test_football_data import write_season
from tests.test_optimizer_api import candidate, optimize
from tests.test_probabilities_api import (  # noqa: F401  (clock, models and fake are fixtures)
    BLUES,
    KICKOFF,
    NOW,
    REDS,
    clock,
    exposure,
    fake,
    fetch_odds,
    home_bet,
    link,
    models,
    ok,
    settings,
    the_match,
)

TODAY = "2026-12-13"


@pytest.fixture
def db(client):
    session = next(app.dependency_overrides[get_db]())
    yield session
    session.close()


def enter(client, match_id, home=1, away=0, minute=60, phase="second_half", status=204, **extra):
    body = {"home_goals": home, "away_goals": away, "phase": phase, "minute": minute, **extra}
    return ok(client.put(f"/api/matches/{match_id}/live-score", json=body), status)


def live_match(client, day=TODAY, source="model", **bet):
    """A match with a home bet and the model picked; its kick-off isn't known."""
    m = home_bet(client, day=day, **bet)
    settings(client, m["id"], source=source)
    return m


def scores_left(data):
    return sum(s["score_count"] for m in data["matches"] for s in m["scenarios"])


# --- scenarios -----------------------------------------------------------------------------------------

def test_scores_below_the_current_one_are_left_out(client, models):
    m = live_match(client)
    add_bet(client, [leg(m["id"], market="over_under", selection="over", line=1.5, odds="2.0", fmt="decimal")], stake=20)
    before = exposure(client)
    assert (before["worst_case"], scores_left(before)) == (-30, 121)
    enter(client, m["id"], 1, 1)
    after = exposure(client)
    # Over 1.5 has already won (+20), but both bets stay open until the final score.
    assert (after["worst_case"], after["best_case"], after["open_bet_count"]) == (10, 35, 2)
    assert scores_left(after) == 100
    assert after["probability"]["in_play"] is True and before["probability"]["in_play"] is False
    ok(client.delete(f"/api/matches/{m['id']}/live-score"), 204)
    assert exposure(client) == before


def test_a_goal_taken_back_by_var_brings_the_final_scores_back(client, models):
    m = home_bet(client, day=TODAY)
    settings(client, m["id"], source="model")
    add_bet(client, [leg(m["id"], market="correct_score", selection="0-0", odds="9.0", fmt="decimal")], stake=10)
    under = add_bet(client, [leg(m["id"], market="over_under", selection="over", line=0.5, odds="1.5", fmt="decimal")], stake=10)
    assert under["status"] == "open"

    enter(client, m["id"], 1, 0)
    one_nil = exposure(client)
    assert scores_left(one_nil) == 110
    assert one_nil["worst_case"] == -15             # home loses, 0-0 loses, over 0.5 won: -10 -10 +5

    enter(client, m["id"], 0, 0, minute=62)
    nil_nil = exposure(client)
    assert scores_left(nil_nil) == 121
    assert (nil_nil["worst_case"], nil_nil["best_case"]) == (-15, 60)   # 0-0 is back: -10 +80 -10
    assert [s for m_ in nil_nil["matches"] for g in m_["scenarios"] for s in g["example_scores"]].count([0, 0]) == 1
    got = the_match(client)["live"]
    assert (got["home_goals"], got["away_goals"], got["minute"]) == (0, 0, 62)


def test_worst_case_comes_back_after_a_correction(client, models):
    m = live_match(client)
    add_bet(client, [leg(m["id"], market="over_under", selection="over", line=0.5, odds="1.5", fmt="decimal")], stake=10)
    enter(client, m["id"], 1, 0)
    assert exposure(client)["worst_case"] == -5     # the over has won
    enter(client, m["id"], 0, 0)
    assert exposure(client)["worst_case"] == -20    # both can lose again


@pytest.mark.parametrize("score, multipliers", [((1, 1), (0.94, 0.94)), ((1, 0), (0.91, 1.08)), ((0, 2), (1.13, 0.96))])
def test_everything_equals_a_brute_force_over_the_final_scores_left(client, models, score, multipliers):
    """One match in play, one not, and an event, using only the rates the API reports. The
    adjustment for who is ahead is written out by hand, not read from the app."""
    a = live_match(client)
    b = add_match(client, "Greens", "Golds", "2026-12-15")
    ok(client.put(f"/api/matches/{b['id']}/probability-settings",
                  json={"league": "E0", "home_team": "Greens", "away_team": "Golds"}))
    add_bet(client, [leg(a["id"], market="handicap", selection="away", line=0.75, odds="1.9", fmt="decimal"),
                     leg(b["id"], market="btts", selection="yes", odds="1.9", fmt="decimal")], stake=10)
    add_bet(client, [leg(a["id"], market="custom", selection="no", odds="1.5", fmt="decimal", description="Red card")], stake=8)
    home, away = score
    enter(client, a["id"], home, away, minute=60)
    data = exposure(client)
    p = data["probability"]
    [pa, pb] = p["matches"]

    from app.data.goal_fits import stored_models
    rho = stored_models(next(app.dependency_overrides[get_db]()))["E0"].model.rho
    s = pa["live"]["share_left"]
    more = score_matrix(pa["expected_home_goals"] * s * multipliers[0], pa["expected_away_goals"] * s * multipliers[1], 0.0).probs
    other = score_matrix(pb["expected_home_goals"], pb["expected_away_goals"], rho).probs

    totals: dict[float, float] = {}
    for x, y, h2, a2, card in itertools.product(range(11 - home), range(11 - away), range(11), range(11), (True, False)):
        margin = (away + y) - (home + x)              # away minus home; +0.75 is half +0.5, half +1
        returned = sum(1.9 if margin + line > 0 else 1.0 if margin + line == 0 else 0.0 for line in (0.5, 1.0)) / 2
        profit = (15 if margin < 0 else -10) + (10 * returned * (1.9 if h2 and a2 else 0) - 10) + (-8 if card else 4)
        chance = more[x, y] * other[h2, a2] * 0.5
        totals[round(profit, 2)] = totals.get(round(profit, 2), 0) + chance

    assert sum(p["scenario_probabilities"]) == pytest.approx(1)
    assert (data["worst_case"], data["best_case"]) == (min(totals), max(totals))
    got: dict[float, float] = {}
    for row, chance in zip(data["scenarios"], p["scenario_probabilities"]):
        got[row["total"]] = got.get(row["total"], 0) + chance
    assert set(got) == set(totals)
    # The API rounds the rates it shows to 3 decimals, so allow for that.
    assert all(got[t] == pytest.approx(totals[t], abs=1e-3) for t in totals)
    assert p["expected"] == pytest.approx(sum(t * c for t, c in totals.items()), abs=0.03)


# --- the hedge optimizer ---------------------------------------------------------------------------------

@pytest.mark.parametrize("score, cand, why", [
    ((1, 0), dict(market="over_under", selection="over", line=0.5), "can no longer lose"),
    ((1, 0), dict(market="over_under", selection="over", line=1.0), "can no longer lose"),     # stake back at worst
    ((1, 0), dict(market="over_under", selection="under", line=0.5), "can no longer win"),
    ((1, 0), dict(market="over_under", selection="under", line=1.0), "can no longer win"),     # stake back at best
    ((1, 0), dict(market="correct_score", selection="0-2"), "can no longer win"),
    ((1, 1), dict(market="btts", selection="yes"), "can no longer lose"),
    ((1, 0), dict(market="over_under", selection="over", line=1.25), None),                    # 1-0 half loses
    ((1, 0), dict(market="match_result", selection="away"), None),
])
def test_decided_candidates_are_refused(client, models, score, cand, why):
    m = live_match(client)
    enter(client, m["id"], *score)
    body = dict(mode="protect", budget=20, candidates=[candidate(m["id"], selection="draw"), candidate(m["id"], **cand)])
    if why is None:
        result = optimize(client, **body)
        assert result["worst_before"] == exposure(client)["worst_case"]
    else:
        detail = optimize(client, status=422, **body)["detail"]
        assert detail.startswith("Candidate 2 (Reds vs Blues) is already decided at") and why in detail


def test_hedge_uses_only_the_scores_left(client, models):
    m = home_bet(client, day=TODAY, odds="3.0")
    settings(client, m["id"], source="model")
    enter(client, m["id"], 2, 0)
    draw_or_away = [candidate(m["id"], selection="draw", odds="6.0"), candidate(m["id"], selection="away", odds="15.0")]
    result = optimize(client, mode="floor", floor=5, candidates=draw_or_away)
    assert 5 <= result["worst_after"] < 5.2         # stakes are rounded to whole cents
    p = result["probability"]
    assert p["in_play"] is True and sum(p["scenario_probabilities"]) == pytest.approx(1)
    assert p["expected_before"] == exposure(client)["probability"]["expected"]
    assert sum(s["score_count"] for s in result["matches"][0]["scenarios"]) == 9 * 11


# --- entering, clearing, refusing ---------------------------------------------------------------------------

def test_bad_entries_are_refused(client, clock):
    m = home_bet(client, day=TODAY)
    for bad in [dict(home=11), dict(home=-1), dict(minute=30), dict(minute=None), dict(phase="first_half", minute=61),
                dict(phase="extra_time"), dict(added_time=31)]:
        enter(client, m["id"], status=422, **bad)
    enter(client, 999, status=404)
    assert client.delete("/api/matches/999/live-score").status_code == 404
    enter(client, m["id"], phase="half_time", minute=None)
    live = the_match(client)["live"]
    assert (live["phase"], live["minute"], live["added_time"], live["share_left"]) == ("half_time", None, 5, 0.55)


def test_final_score_removes_the_live_score_and_blocks_a_new_one(client, clock, db):
    m = home_bet(client, day=TODAY)
    enter(client, m["id"])
    assert client.get("/api/matches").json()[0]["has_live_score"] is True
    set_score(client, m["id"], 2, 0)
    assert db.get(LiveScoreEntry, m["id"]) is None
    assert "final score" in enter(client, m["id"], status=422)["detail"]
    ok(client.put(f"/api/matches/{m['id']}/score", json={"home_goals": None, "away_goals": None}))
    assert the_match(client)["live"] is None        # clearing the final score doesn't bring it back


def test_deleting_a_match_deletes_its_live_score(client, clock, db):
    m = add_match(client, REDS, BLUES, TODAY)
    enter(client, m["id"])
    ok(client.delete(f"/api/matches/{m['id']}"), 204)
    assert db.query(LiveScoreEntry).count() == 0


def test_unknown_kickoff_entering_a_score_means_it_started(client, models):
    m = live_match(client)
    assert the_match(client)["kickoff_status"] == "unknown_today"
    enter(client, m["id"])
    got = the_match(client)
    assert (got["kickoff_status"], got["source"]) == ("started", "model")


# --- a known kick-off always wins ------------------------------------------------------------------------------

def test_known_future_kickoff_refuses_an_entry(client, clock, models, fake):
    m = home_bet(client)
    fetch_odds(client, m["id"])
    assert "hasn't kicked off" in enter(client, m["id"], status=422)["detail"]
    clock.now = KICKOFF
    enter(client, m["id"], minute=1, phase="first_half")


def test_kickoff_moved_to_the_future_ignores_the_live_score_completely(client, clock, models, fake, db):
    m = home_bet(client)
    settings(client, m["id"])
    add_bet(client, [leg(m["id"], market="custom", selection="yes", odds="3.0", fmt="decimal", description="Pen")])
    fetch_odds(client, m["id"])
    clock.now = KICKOFF - timedelta(hours=1)
    untouched = exposure(client)

    clock.now = KICKOFF + timedelta(minutes=20)
    enter(client, m["id"], 2, 0, minute=20, phase="first_half")
    assert scores_left(exposure(client)) == 99

    # Postponed by a day.
    db.merge(OddsPapiKickoff(fixture_id="idTEST1", kickoff_at=KICKOFF + timedelta(days=1)))
    db.commit()
    data = exposure(client)
    got = data["probability"]["matches"][0]
    assert scores_left(data) == 121 and data["worst_case"] == untouched["worst_case"]
    assert got["live"] is None and got["kickoff_status"] == "upcoming" and got["source"] == "market"
    assert data["probability"]["in_play"] is False
    assert data["probability"]["chance_up"] == untouched["probability"]["chance_up"]
    assert "(2-0) is ignored" in got["warnings"][0]
    assert data["probability"]["events"][0]["warning"] is None
    # A candidate that 2-0 would have decided is fine again, and odds can be fetched again.
    optimize(client, mode="protect", budget=20, candidates=[candidate(m["id"], market="over_under", selection="over", line=1.5)])
    paid = len(fake.paid_calls())
    ok(client.post(f"/api/markets/matches/{m['id']}/odds"))
    assert len(fake.paid_calls()) == paid + 1


def test_an_entry_from_before_a_postponement_doesnt_come_back_at_the_new_kickoff(client, clock, models, fake, db):
    m = home_bet(client)
    settings(client, m["id"], source="model")
    fetch_odds(client, m["id"])
    clock.now = KICKOFF + timedelta(minutes=20)
    enter(client, m["id"], 2, 0, minute=20, phase="first_half")
    db.merge(OddsPapiKickoff(fixture_id="idTEST1", kickoff_at=KICKOFF + timedelta(days=1)))
    db.commit()

    clock.now = KICKOFF + timedelta(days=1, minutes=1)
    got = the_match(client)
    assert got["live"] is None and scores_left(exposure(client)) == 121
    assert got["reason"] == "has kicked off: enter the current score and minute"
    enter(client, m["id"], 0, 0, minute=1, phase="first_half")
    assert the_match(client)["source"] == "model"


def test_linking_to_a_later_fixture_also_wins(client, clock, models, fake):
    m = live_match(client)
    enter(client, m["id"], 3, 0)
    ok(client.get("/api/markets/fixtures", params={"match_id": m["id"]}))       # idTEST1 kicks off tomorrow
    link(client, m["id"])
    assert the_match(client)["live"] is None and scores_left(exposure(client)) == 121


# --- freshness ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("phase, minute, warn, hide", [
    ("second_half", 74, 3, 10), ("second_half", 75, 3, 5), ("half_time", None, 15, 20)])
def test_an_old_entry_warns_then_hides_the_probabilities_only(client, clock, models, phase, minute, warn, hide):
    m = live_match(client)
    enter(client, m["id"], 1, 0, minute=minute, phase=phase)

    def at(minutes, seconds=0):
        clock.now = NOW + timedelta(minutes=minutes, seconds=seconds)
        data = exposure(client)
        assert scores_left(data) == 110             # impossible scores stay out, however old it is
        return data["probability"]

    p = at(0)
    assert p["available"] and p["refresh_in_seconds"] == warn * 60
    assert not any("a while ago" in w for w in p["matches"][0]["warnings"])
    p = at(warn)
    assert p["available"] and "a while ago" in p["matches"][0]["warnings"][0]
    assert p["refresh_in_seconds"] == (hide - warn) * 60
    p = at(hide, -1)
    assert p["available"] and p["refresh_in_seconds"] == 1
    p = at(hide)
    assert not p["available"] and p["expected"] is None and p["refresh_in_seconds"] is None
    assert p["missing"][0]["reason"] == f"the score was entered over {hide} minutes ago: enter it again"
    assert p["matches"][0]["live"]["freshness"] == "expired"

    enter(client, m["id"], 1, 0, minute=minute, phase=phase)       # entering it again starts over
    assert at(hide)["available"]


def test_page_is_told_to_refresh_at_kickoff(client, clock, models, fake):
    m = home_bet(client)
    fetch_odds(client, m["id"])
    clock.now = KICKOFF - timedelta(seconds=90)
    assert exposure(client)["probability"]["refresh_in_seconds"] == 90
    clock.now = KICKOFF
    p = exposure(client)["probability"]
    assert p["refresh_in_seconds"] is None and not p["available"]


# --- sources --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("choice, source", [("auto", "market"), ("market", "market"), ("model", "model"), ("off", None)])
def test_the_choice_works_in_play(client, clock, models, fake, choice, source):
    m = home_bet(client)
    settings(client, m["id"], source=choice)
    fetch_odds(client, m["id"])
    clock.now = KICKOFF + timedelta(minutes=70)
    enter(client, m["id"], 1, 0, minute=55)
    data = exposure(client)
    [got] = data["probability"]["matches"]
    assert got["source"] == source and scores_left(data) == 110
    if source is None:
        assert got["reason"] == "turned off"


@pytest.mark.parametrize("source", ["market", "model"])
def test_one_switch_adjusts_every_in_play_number(client, clock, models, fake, monkeypatch, source):
    m = home_bet(client)
    settings(client, m["id"], source=source)
    fetch_odds(client, m["id"])

    def numbers():
        hedge = optimize(client, mode="protect", budget=5, candidates=[candidate(m["id"], selection="away", odds="4.0")])
        return exposure(client), hedge["probability"]

    pre_match = numbers()                          # as the app is: switched on
    with monkeypatch.context() as m_off:
        m_off.setattr(match_probabilities, "ADJUST_FOR_LEAD", False)
        assert numbers() == pre_match              # nothing pre-match depends on it
    assert pre_match[0]["probability"]["adjusted_for_lead"] is False

    clock.now = KICKOFF + timedelta(minutes=70)
    enter(client, m["id"], 1, 0, minute=60)
    on, on_hedge = numbers()
    monkeypatch.setattr(match_probabilities, "ADJUST_FOR_LEAD", False)
    off, off_hedge = numbers()
    for block, multipliers in ((on["probability"], (0.91, 1.08)), (on_hedge, (0.91, 1.08)),
                               (off["probability"], (1, 1)), (off_hedge, (1, 1))):
        live = block["matches"][0]["live"]
        assert (live["home_multiplier"], live["away_multiplier"]) == pytest.approx(multipliers)
        assert block["adjusted_for_lead"] is (multipliers != (1, 1))
    # The home bet wins less often once the leaders are marked down, on both pages.
    assert on["probability"]["chance_up"] < off["probability"]["chance_up"]
    assert on_hedge["expected_before"] < off_hedge["expected_before"]
    # The scores left, and so the worst and best case, don't depend on it.
    assert (on["worst_case"], on["best_case"], scores_left(on)) == (off["worst_case"], off["best_case"], scores_left(off))


def test_odds_from_after_kickoff_are_ignored(client, clock, models, fake, db):
    m = home_bet(client)
    settings(client, m["id"])
    fetch_odds(client, m["id"])
    clock.now = KICKOFF + timedelta(minutes=30)
    enter(client, m["id"], minute=30, phase="first_half")
    row = db.query(OddsPapiOddsSnapshot).one()
    for fetched, source in [(KICKOFF - timedelta(seconds=1), "market"), (KICKOFF, "model")]:
        row.fetched_at = fetched
        db.commit()
        assert the_match(client)["source"] == source
    settings(client, m["id"], source="market")
    got = the_match(client)
    assert got["source"] is None and "fetched after kick-off" in got["reason"]


def test_age_of_the_odds_is_measured_at_kickoff(client, clock, models, fake):
    m = home_bet(client)
    clock.now = KICKOFF - timedelta(hours=23)
    fetch_odds(client, m["id"])
    clock.now = KICKOFF + timedelta(hours=2)        # 25 hours old, but 23 at kick-off
    enter(client, m["id"], minute=90)
    assert not any("24 hours" in w for w in the_match(client)["warnings"])


def test_no_odds_are_fetched_after_kickoff(client, clock, models, fake, db):
    m = home_bet(client)
    fetch_odds(client, m["id"])
    before = (len(fake.calls), db.query(OddsPapiOddsSnapshot).one().fetched_at)
    # Two minutes later would normally reuse the snapshot; after kick-off even that is refused.
    for later in (timedelta(0), timedelta(minutes=2), timedelta(hours=1)):
        clock.now = KICKOFF + later
        r = client.post(f"/api/markets/matches/{m['id']}/odds")
        assert r.status_code == 422 and "has kicked off" in r.json()["detail"]
    db.expire_all()
    assert (len(fake.calls), db.query(OddsPapiOddsSnapshot).one().fetched_at) == before
    ok(client.get(f"/api/markets/matches/{m['id']}/odds"))      # the last pre-match odds can still be read


def test_a_live_score_also_stops_fetching_when_the_kickoff_is_unknown(client, clock, models, fake):
    m = home_bet(client, day=TODAY)
    link(client, m["id"], "idUNKNOWN")
    enter(client, m["id"])
    r = client.post(f"/api/markets/matches/{m['id']}/odds")
    assert r.status_code == 422 and fake.paid_calls() == []


def test_sources_route_lists_open_bets_and_asked_matches(client, models):
    a = live_match(client)
    b = add_match(client, "Greens", "Golds", TODAY)
    done = add_match(client, "Greens", "Golds", TODAY)
    set_score(client, done["id"], 1, 1)
    enter(client, a["id"], 3, 0)

    def ids(*asked):
        got = ok(client.get("/api/probability-sources", params={"match_id": list(asked)}))
        assert got["scenario_probabilities"] is None
        return [m["match_id"] for m in got["matches"]]

    assert ids() == [a["id"]]
    assert ids(b["id"], done["id"], 999) == [a["id"], b["id"]]


# --- fits ------------------------------------------------------------------------------------------------------------

def test_a_fit_from_before_this_feature_still_loads(client, clock, models, db):
    m = live_match(client)
    enter(client, m["id"])
    row = db.get(GoalModelFit, "E0")
    params = json.loads(row.params_json)
    assert params.pop("first_half_share", "missing") is None        # measured, but too few goals to tell
    assert not any("Refit" in w for w in the_match(client)["warnings"])
    row.params_json = json.dumps(params)
    db.commit()
    got = the_match(client)
    assert got["source"] == "model" and got["live"]["first_half_share"] == 0.45
    assert "Refit the goals model" in got["warnings"][-1]


def test_the_leagues_own_share_is_used(client, clock, tmp_path):
    write_season(tmp_path / "data", "2627", "E0", [REDS, BLUES, "Greens", "Golds"], date(2024, 7, 1), rounds=25, half_time=True)
    ok(client.post("/api/goal-models/refit"))
    m = live_match(client)
    enter(client, m["id"], phase="half_time", minute=None)
    live = the_match(client)["live"]
    assert live["first_half_share"] == pytest.approx(0.4, abs=0.05) and live["first_half_share"] != 0.45
    assert live["share_left"] == pytest.approx(1 - live["first_half_share"])
