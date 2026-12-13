"""Hand-written OddsPapi-shaped test data.

These copy the SHAPE of real /v4/markets, /v4/odds, /v4/fixtures and /v4/account responses,
but every price, bookmaker name, market id (except the documented 101/102/103 for the
full-time result) and team is MADE UP. OddsPapi's terms forbid redistributing their data,
so no real response is ever copied into a committed file.
"""

from __future__ import annotations

import copy
from typing import Any

FRESH = "2026-12-13T11:00:00.000Z"   # tests use "now" = 2026-12-13 12:00 UTC
OLD = "2026-12-10T08:00:00.000Z"     # 76 hours before "now": flagged, not hidden

# --- /v4/markets ---------------------------------------------------------------

def market_def(market_id, market_type, name, period, handicap, outcomes, sport_id=10) -> dict[str, Any]:
    return {
        "marketId": market_id, "marketLength": len(outcomes), "marketName": name, "playerProp": False,
        "sportId": sport_id, "handicap": handicap, "period": period, "marketType": market_type, "statType": "score",
        "outcomes": [{"outcomeId": oid, "outcomeName": oname} for oid, oname in outcomes],
    }


MARKETS = [
    market_def(101, "1x2", "Full Time Result", "fulltime", 0.0, [(101, "1"), (102, "X"), (103, "2")]),
    market_def(9010, "totals", "Over Under Full Time", "fulltime", 2.5, [(9010, "Over"), (9011, "Under")]),
    market_def(9020, "spreads", "Asian Handicap", "fulltime", -0.25, [(9020, "1"), (9021, "2")]),
    market_def(9030, "bothteamsscore", "Both Teams To Score", "fulltime", 0.0, [(9030, "Yes"), (9031, "No")]),
    # Look-alikes that must be ignored:
    market_def(9040, "totals", "Over Under First Half", "p1", 0.5, [(9040, "Over"), (9041, "Under")]),
    market_def(9050, "totals", "Over Under (incl. overtime and penalties)", "result", 2.5, [(9050, "Over"), (9051, "Under")]),
    market_def(9060, "1x2", "Full Time Result", "fulltime", 0.0, [(9060, "1"), (9061, "X"), (9062, "2")], sport_id=11),
]


# --- /v4/odds --------------------------------------------------------------------

def price(value: float, active: bool = True, changed: str = FRESH, exchange: bool = False) -> dict[str, Any]:
    """One outcome entry, shaped like OddsPapi's (players -> "0" -> ...)."""
    return {"players": {"0": {
        "active": active, "betslip": None, "bookmakerOutcomeId": "x", "bookmakerChangedAt": changed,
        "changedAt": changed, "limit": 500.0, "playerName": None, "price": value,
        "priceAmerican": "", "priceFractional": "", "mainLine": False,
        "exchangeMeta": {"back": [], "lay": [], "bookmakerHandicap": None, "exactPriceBack": None} if exchange else None,
    }}}


def market(outcomes: dict[int, dict[str, Any]], active: bool = True) -> dict[str, Any]:
    return {"bookmakerMarketId": "m", "marketActive": active, "outcomes": {str(k): v for k, v in outcomes.items()}}


def book(markets: dict[int, dict[str, Any]], active: bool | None = True, suspended: bool | None = False) -> dict[str, Any]:
    out: dict[str, Any] = {"bookmakerFixtureId": "b", "fixturePath": "https://example.invalid/e/1", "markets": {str(k): v for k, v in markets.items()}}
    if active is not None:
        out["bookmakerIsActive"] = active
    if suspended is not None:
        out["suspended"] = suspended
    return out


def odds(bookmakers: dict[str, dict[str, Any]], fixture_id: str = "idTEST1") -> dict[str, Any]:
    return {"fixtureId": fixture_id, "participant1Id": 1, "participant2Id": 2, "sportId": 10, "tournamentId": 1,
            "seasonId": 1, "statusId": 0, "hasOdds": True, "startTime": "2026-12-14T15:00:00.000Z",
            "trueStartTime": None, "trueEndTime": None, "updatedAt": FRESH, "bookmakerOdds": bookmakers}


# Pinnacle 1X2 at 2.00 / 3.60 / 4.00: implied 0.5 + 0.27778 + 0.25 = 1.02778 (2.78% margin).
# Fair probabilities: 0.48649 / 0.27027 / 0.24324.
PINNACLE_1X2 = market({101: price(2.00), 102: price(3.60), 103: price(4.00)})


def standard_odds() -> dict[str, Any]:
    """Pinnacle + three ordinary books with made-up prices across all four markets.

    Built fresh on every call (deep copy of PINNACLE_1X2), so a test that edits it can't
    change what the next test sees.
    """
    return odds({
        "pinnacle": book({
            101: copy.deepcopy(PINNACLE_1X2),
            9010: market({9010: price(1.90), 9011: price(1.95)}),
            9020: market({9020: price(1.85), 9021: price(2.02)}),
            9030: market({9030: price(1.70), 9031: price(2.10)}),
            9040: market({9040: price(1.50), 9041: price(2.40)}),  # a first-half line: trimmed away
        }),
        "bookA": book({
            101: market({101: price(2.10), 102: price(3.40), 103: price(3.70)}),
            9010: market({9010: price(1.95), 9011: price(1.85)}),
            9020: market({9020: price(1.88), 9021: price(1.95)}),
        }),
        "bookB": book({
            101: market({101: price(2.05), 102: price(3.75), 103: price(3.60)}),
            9030: market({9030: price(1.75), 9031: price(2.00)}),
        }),
        "bookC": book({  # the best home price of all, at a book the user may not have picked
            101: market({101: price(2.50), 102: price(3.00), 103: price(3.00)}),
        }),
    })


# --- /v4/fixtures and /v4/account ----------------------------------------------------

def fixture(fixture_id: str, home: str, away: str, start: str = "2026-12-14T15:00:00.000Z") -> dict[str, Any]:
    return {
        "fixtureId": fixture_id, "participant1Id": 1, "participant2Id": 2, "sportId": 10, "tournamentId": 1,
        "seasonId": 1, "statusId": 0, "hasOdds": True, "startTime": start, "trueStartTime": None, "trueEndTime": None,
        "updatedAt": FRESH, "externalProviders": {"pinnacleId": 123, "betradarId": 456}, "statusName": "Upcoming",
        "participant1Name": home, "participant1ShortName": home, "participant1Abbr": "HOM",
        "participant2Name": away, "participant2ShortName": away, "participant2Abbr": "AWA",
        "sportName": "Soccer", "tournamentSlug": "test-league", "categorySlug": "testland",
        "categoryName": "Testland", "tournamentName": "Test League",
    }


def account(limit: int = 250, count: int = 5, bookmakers=("bookA", "bookB", "bookC", "pinnacle")) -> dict[str, Any]:
    return {
        "email": "someone@example.invalid",  # must never be stored or returned
        "subscriptions": [{"plan": "free", "request_limit": limit, "request_count": count,
                           "bookmakers": {b: {"name": b.title()} for b in bookmakers}}],
    }
