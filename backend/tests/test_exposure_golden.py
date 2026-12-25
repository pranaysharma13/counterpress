"""Golden test: /api/exposure must return exactly what it returned before Milestone 5.

`fixtures/exposure_golden.json` was generated from the Milestone 4 code (before the hedge
optimizer refactored portfolio.py) and committed on its own, so any change to the exposure
output, even in the last decimal or the row order, fails this test.

The `probability` block came later (Phase 3a), so it's left out of the comparison: everything
else must still match the original file exactly. tests/test_probabilities_api.py covers it.

To regenerate deliberately (only when the output is *meant* to change):
    COUNTERPRESS_UPDATE_GOLDEN=1 pytest tests/test_exposure_golden.py
"""

import json
import os
from pathlib import Path

import pytest

from tests.test_betslip_api import add_bet, add_match, leg, set_score

GOLDEN = Path(__file__).parent / "fixtures" / "exposure_golden.json"


def dec(match_id, odds, market="match_result", selection="home", line=None, description=None):
    return leg(match_id, market=market, selection=selection, odds=odds, fmt="decimal",
               line=line, description=description)


def build_single(client):
    m = add_match(client)
    add_bet(client, [leg(m["id"], odds="+150")], stake=10)


def build_mixed(client):
    a = add_match(client, "Arsenal", "Chelsea")
    b = add_match(client, "Liverpool", "Everton")
    c = add_match(client, "Spurs", "Fulham")
    add_bet(client, [dec(a["id"], "2.5")], stake=10)
    add_bet(client, [dec(a["id"], "1.9", "over_under", "over", 2.25)], stake=12.5)
    add_bet(client, [dec(a["id"], "2.05", "handicap", "away", -0.75)], stake=7)
    add_bet(client, [dec(a["id"], "9.0", "correct_score", "2-1")], stake=3)
    add_bet(client, [dec(b["id"], "1.8", "btts", "yes")], stake=20)
    add_bet(client, [dec(a["id"], "3.4", selection="draw"), dec(b["id"], "1.95", "over_under", "under", 2.5)], stake=5)
    add_bet(client, [dec(a["id"], "3.0", "custom", "yes", description="Pen")], stake=4)
    add_bet(client, [dec(a["id"], "1.4", "custom", "no", description=" pen ")], stake=6)
    add_bet(client, [dec(b["id"], "5.5", "custom", "yes", description="Red card")], stake=2)
    # A parlay whose first match is already finished (and won).
    add_bet(client, [dec(c["id"], "1.5"), dec(b["id"], "2.2", selection="away")], stake=8)
    set_score(client, c["id"], 3, 1)


def build_settled_event(client):
    m = add_match(client)
    other = add_match(client, "Liverpool", "Everton")
    first = add_bet(client, [dec(m["id"], "2.0", "custom", "yes", description="Next corner: Arsenal")], stake=10)
    add_bet(client, [dec(m["id"], "2.0", "custom", "yes", description="next corner: arsenal"),
                     dec(other["id"], "1.7", "handicap", "home", 0.25)], stake=10)
    r = client.put(f"/api/legs/{first['legs'][0]['id']}/custom-result", json={"result": "yes"})
    assert r.status_code == 200


def build_empty(client):
    pass


CASES = {
    "empty": build_empty,
    "single": build_single,
    "mixed": build_mixed,
    "settled_event": build_settled_event,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_exposure_matches_golden(client, name):
    CASES[name](client)
    r = client.get("/api/exposure")
    assert r.status_code == 200, r.text
    actual = r.json()
    actual.pop("probability")

    if os.environ.get("COUNTERPRESS_UPDATE_GOLDEN") == "1":
        golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        golden[name] = actual
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")

    assert actual == json.loads(GOLDEN.read_text())[name]
