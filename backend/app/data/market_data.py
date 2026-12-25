"""Caching and settings around the OddsPapi client, so routes stay thin.

Every paid request is deliberate:
  - market definitions:  fetched once, cached for 30 days
  - fixture lists:       cached for 12 hours per date range
  - odds:                only when the user clicks "Fetch odds"; if the same fixture (for the
                         same bookmakers) was fetched less than 5 minutes ago, the cached
                         snapshot is returned and no request is spent.
The client's quota guard runs before each paid request.

What's stored is trimmed: only the fixture fields we display, and only our four market families
from the odds. It stays in the local (git-ignored) database: OddsPapi's terms forbid
redistributing their data.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import markets as mk
from app.data.oddspapi_client import OddsPapiClient, OddsPapiError
from app.models import (
    AppSetting,
    OddsPapiFixtureList,
    OddsPapiKickoff,
    OddsPapiMarketDefinitions,
    OddsPapiOddsSnapshot,
)

DEFINITIONS_TTL = timedelta(days=30)
FIXTURES_TTL = timedelta(hours=12)
ODDS_REUSE_WINDOW = timedelta(minutes=5)

MY_BOOKMAKERS_KEY = "my_bookmakers"
MAX_BOOKMAKERS = 25
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+\-_]{0,39}$")


class MarketDataError(ValueError):
    """Bad input (e.g. no bookmakers chosen yet). The API answers 422."""


def utc(dt: datetime) -> datetime:
    """SQLite gives datetimes back without a timezone; ours are always UTC."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# My bookmakers
# ---------------------------------------------------------------------------

def get_my_bookmakers(db: Session) -> list[str]:
    row = db.get(AppSetting, MY_BOOKMAKERS_KEY)
    return list(json.loads(row.value_json)) if row else []


def set_my_bookmakers(db: Session, bookmakers: Sequence[str], available: Sequence[str] | None) -> list[str]:
    """Save the books the user can bet at. `available` (from /v4/account) is checked when known."""
    # Keep each name exactly as OddsPapi spells it: it must match the keys in their odds response.
    cleaned = sorted({b.strip() for b in bookmakers if b.strip()})
    if len(cleaned) > MAX_BOOKMAKERS:
        raise MarketDataError(f"Pick at most {MAX_BOOKMAKERS} bookmakers.")
    bad = [b for b in cleaned if not _SLUG.match(b)]
    if bad:
        raise MarketDataError(f"Not a bookmaker name: {', '.join(bad)}.")
    if available is not None:
        unknown = [b for b in cleaned if b not in set(available)]
        if unknown:
            raise MarketDataError(f"Not on your OddsPapi plan: {', '.join(unknown)}.")
    row = db.get(AppSetting, MY_BOOKMAKERS_KEY)
    if row is None:
        db.add(AppSetting(key=MY_BOOKMAKERS_KEY, value_json=json.dumps(cleaned)))
    else:
        row.value_json = json.dumps(cleaned)
    db.commit()
    return cleaned


def bookmakers_to_request(my_bookmakers: Sequence[str]) -> list[str]:
    """Pinnacle is always fetched (it gives the fair price), plus your books."""
    return sorted({mk.PINNACLE, *my_bookmakers})


# ---------------------------------------------------------------------------
# Market definitions (30 days)
# ---------------------------------------------------------------------------

def get_definitions(db: Session, client: OddsPapiClient, now: datetime) -> dict[int, mk.MarketDef]:
    row = db.scalars(select(OddsPapiMarketDefinitions)).first()
    if row is not None and now - utc(row.fetched_at) < DEFINITIONS_TTL:
        return mk.definitions_from_json(json.loads(row.definitions_json))

    defs = mk.select_definitions(client.markets())
    if not defs:
        raise OddsPapiError("OddsPapi's market list didn't include the soccer markets Counterpress uses.")
    data = json.dumps(mk.definitions_to_json(defs))
    if row is None:
        db.add(OddsPapiMarketDefinitions(fetched_at=now, definitions_json=data))
    else:
        row.fetched_at, row.definitions_json = now, data
    db.commit()
    return defs


def cached_definitions(db: Session) -> dict[int, mk.MarketDef] | None:
    """Definitions without fetching (for reading a stored snapshot)."""
    row = db.scalars(select(OddsPapiMarketDefinitions)).first()
    return mk.definitions_from_json(json.loads(row.definitions_json)) if row else None


# ---------------------------------------------------------------------------
# Kick-off times (saved from responses we fetch anyway: never a request of their own)
# ---------------------------------------------------------------------------

def _parse_utc(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        return utc(datetime.fromisoformat(text.replace("Z", "+00:00"))).astimezone(timezone.utc)
    except ValueError:
        return None


def _save_kickoff(db: Session, response: dict[str, Any], fixture_id: str) -> None:
    """Remember the kick-off time, replacing an older one (matches get moved). No commit."""
    # trueStartTime is when it really started, once that's known.
    kickoff = _parse_utc(response.get("trueStartTime")) or _parse_utc(response.get("startTime"))
    if kickoff is not None:
        db.merge(OddsPapiKickoff(fixture_id=fixture_id, kickoff_at=kickoff))


def kickoff_for(db: Session, fixture_id: str | None) -> datetime | None:
    """The linked fixture's kick-off in UTC, or None if there's no link or it isn't known."""
    if fixture_id is None:
        return None
    row = db.get(OddsPapiKickoff, fixture_id)
    if row is not None:
        return utc(row.kickoff_at)
    # Lists cached before kick-off times had their own table.
    for cached in db.scalars(select(OddsPapiFixtureList).order_by(OddsPapiFixtureList.fetched_at.desc())):
        for f in json.loads(cached.fixtures_json):
            if str(f.get("fixtureId")) == fixture_id:
                return _parse_utc(f.get("startTime"))
    return None


# ---------------------------------------------------------------------------
# Fixtures (12 hours per date range)
# ---------------------------------------------------------------------------

FIXTURE_FIELDS = ("fixtureId", "participant1Name", "participant2Name", "tournamentName", "categoryName",
                  "startTime", "statusName", "hasOdds")


def trim_fixture(f: dict[str, Any]) -> dict[str, Any]:
    out = {k: f.get(k) for k in FIXTURE_FIELDS}
    out["hasPinnacle"] = bool((f.get("externalProviders") or {}).get("pinnacleId"))
    return out


@dataclass(frozen=True)
class FixtureList:
    fixtures: list[dict[str, Any]]
    fetched_at: datetime
    from_cache: bool


def get_fixtures(db: Session, client: OddsPapiClient, date_from: date, date_to: date, now: datetime) -> FixtureList:
    row = db.scalars(
        select(OddsPapiFixtureList).where(OddsPapiFixtureList.date_from == date_from, OddsPapiFixtureList.date_to == date_to)
    ).first()
    if row is not None and now - utc(row.fetched_at) < FIXTURES_TTL:
        return FixtureList(json.loads(row.fixtures_json), utc(row.fetched_at), True)

    raw = client.fixtures(mk.SOCCER_SPORT_ID, date_from, date_to)
    raw = [f for f in raw if isinstance(f, dict) and f.get("fixtureId")]
    fixtures = [trim_fixture(f) for f in raw]
    for f in raw:
        _save_kickoff(db, f, str(f["fixtureId"]))
    data = json.dumps(fixtures)
    if row is None:
        db.add(OddsPapiFixtureList(date_from=date_from, date_to=date_to, fetched_at=now, fixtures_json=data))
    else:
        row.fetched_at, row.fixtures_json = now, data
    db.commit()
    return FixtureList(fixtures, now, False)


# ---------------------------------------------------------------------------
# Odds (on click; reused for 5 minutes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OddsSnapshot:
    fixture_id: str
    fetched_at: datetime
    bookmakers: list[str]          # what was requested (Pinnacle + your books at the time)
    odds: dict[str, Any]           # trimmed /v4/odds response
    from_cache: bool


def _snapshot(row: OddsPapiOddsSnapshot, from_cache: bool) -> OddsSnapshot:
    return OddsSnapshot(row.fixture_id, utc(row.fetched_at), row.bookmakers.split(","), json.loads(row.odds_json), from_cache)


def latest_snapshot(db: Session, fixture_id: str) -> OddsSnapshot | None:
    row = db.scalars(select(OddsPapiOddsSnapshot).where(OddsPapiOddsSnapshot.fixture_id == fixture_id)).first()
    return _snapshot(row, True) if row else None


def fetch_odds(db: Session, client: OddsPapiClient, fixture_id: str, my_bookmakers: Sequence[str], now: datetime) -> OddsSnapshot:
    if not my_bookmakers:
        raise MarketDataError("Pick the bookmakers you can bet at first. Best prices only come from those.")
    requested = bookmakers_to_request(my_bookmakers)
    row = db.scalars(select(OddsPapiOddsSnapshot).where(OddsPapiOddsSnapshot.fixture_id == fixture_id)).first()

    # Same fixture, same bookmakers, fetched under 5 minutes ago: reuse it, spend nothing.
    if row is not None and row.bookmakers == ",".join(requested) and now - utc(row.fetched_at) < ODDS_REUSE_WINDOW:
        return _snapshot(row, True)

    defs = get_definitions(db, client, now)
    raw = client.odds(fixture_id, requested)
    _save_kickoff(db, raw, fixture_id)
    trimmed = mk.trim_odds(raw, defs)
    data = json.dumps(trimmed, separators=(",", ":"))
    if row is None:
        row = OddsPapiOddsSnapshot(fixture_id=fixture_id, fetched_at=now, bookmakers=",".join(requested), odds_json=data)
        db.add(row)
    else:  # keep only the latest snapshot per fixture (they're a few MB each)
        row.fetched_at, row.bookmakers, row.odds_json = now, ",".join(requested), data
    db.commit()
    return _snapshot(row, False)
