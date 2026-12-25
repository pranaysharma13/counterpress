"""Routes for the Markets tab: OddsPapi pre-match prices, fair prices and your legs' edge.

Thin on purpose: caching and quota live in app.data.market_data, parsing in app.core.markets,
and every OddsPapi call (and the API key) stays inside app.data.oddspapi_client.

Without ODDSPAPI_API_KEY the app works as before: routes that need OddsPapi answer 503 with a
setup hint, and reading an already-stored snapshot still works.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.common import get_now, leg_spec, load_all_bets, portfolio_bet
from app.core import markets as mk
from app.core import portfolio
from app.data import live_scores, market_data
from app.data.oddspapi_client import (
    MIN_REMAINING,
    NotConfigured,
    OddsPapiClient,
    OddsPapiError,
    get_oddspapi,
    next_reset,
    not_configured_message,
)
from app.db import get_db
from app.models import Match

router = APIRouter(prefix="/api", tags=["markets"])


# ---------------------------------------------------------------------------
# Dependencies (tests override these)
# ---------------------------------------------------------------------------

def oddspapi_or_none() -> OddsPapiClient | None:
    """The OddsPapi client, or None when no key is configured."""
    try:
        return get_oddspapi()
    except NotConfigured:
        return None


def _require(client: OddsPapiClient | None) -> OddsPapiClient:
    if client is None:
        raise NotConfigured(not_configured_message())
    return client


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

class QuotaOut(BaseModel):
    limit: int
    used: int
    remaining: int
    reserve: int              # Counterpress won't spend the last `reserve` requests
    resets_at: datetime


class StatusOut(BaseModel):
    configured: bool
    setup_hint: str | None
    quota: QuotaOut | None
    error: str | None


class BookmakersOut(BaseModel):
    available: list[str] | None   # from /v4/account; None if OddsPapi isn't reachable
    selected: list[str]
    error: str | None


class BookmakersIn(BaseModel):
    bookmakers: list[str] = Field(max_length=market_data.MAX_BOOKMAKERS)


class FixtureOut(BaseModel):
    fixture_id: str
    home: str | None
    away: str | None
    tournament: str | None
    category: str | None
    start_time: str | None
    status: str | None
    has_odds: bool
    has_pinnacle: bool


class FixturesOut(BaseModel):
    match_id: int
    date_from: date
    date_to: date
    fetched_at: datetime
    from_cache: bool
    fixtures: list[FixtureOut]


class LinkIn(BaseModel):
    fixture_id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")


class LinkOut(BaseModel):
    match_id: int
    oddspapi_fixture_id: str | None


class QuoteOut(BaseModel):
    bookmaker: str
    price: float
    changed_at: datetime | None
    hours_since_change: float | None   # "last moved X h ago"
    stale: bool                        # hasn't moved in over 24 h (flagged, not hidden)


class OutcomeOut(BaseModel):
    selection: str
    line: float | None
    best: QuoteOut | None              # best among YOUR bookmakers
    pinnacle: QuoteOut | None
    fair_prob: float | None
    fair_price: float | None
    edge: float | None                 # best price x fair probability - 1


class MarketOut(BaseModel):
    market_id: int
    kind: mk.Kind
    line: float | None                 # goals line, or the HOME handicap
    outcomes: list[OutcomeOut]


class LegEdgeOut(BaseModel):
    leg_id: int
    bet_id: int
    in_parlay: bool
    market: str
    selection: str
    line: float | None
    odds_decimal: float                # your odds
    found: bool                        # is this line in the snapshot?
    fair_price: float | None
    edge: float | None                 # your odds x fair probability - 1
    best: QuoteOut | None              # today's best price among your books


class OddsOut(BaseModel):
    match_id: int
    fixture_id: str
    fetched_at: datetime
    minutes_old: float
    from_cache: bool
    requested_bookmakers: list[str]    # Pinnacle + your books at the time of the fetch
    my_bookmakers: list[str]           # used for "best price" now
    markets: list[MarketOut]
    your_legs: list[LegEdgeOut]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _match(db: Session, match_id: int) -> Match:
    match = db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found.")
    return match


def _linked_fixture(match: Match) -> str:
    if not match.oddspapi_fixture_id:
        raise HTTPException(status_code=422, detail="Link this match to an OddsPapi fixture first.")
    return match.oddspapi_fixture_id


def _quote(q: mk.Quote | None, now: datetime) -> QuoteOut | None:
    if q is None:
        return None
    hours = q.hours_since_change(now)
    return QuoteOut(
        bookmaker=q.bookmaker,
        price=q.price,
        changed_at=q.changed_at,
        hours_since_change=None if hours is None else round(hours, 2),
        stale=q.is_stale(now),
    )


def _round(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


def _odds_out(db: Session, match: Match, snap: market_data.OddsSnapshot, now: datetime) -> OddsOut:
    defs = market_data.cached_definitions(db) or {}
    mine = market_data.get_my_bookmakers(db)
    views = mk.parse_odds(snap.odds, defs, mine)

    markets = [
        MarketOut(
            market_id=v.market_id,
            kind=v.kind,
            line=v.line,
            outcomes=[
                OutcomeOut(
                    selection=o.selection,
                    line=o.line,
                    best=_quote(o.best, now),
                    pinnacle=_quote(o.pinnacle, now),
                    fair_prob=_round(o.fair_prob),
                    fair_price=_round(o.fair_price),
                    edge=_round(o.best_edge),
                )
                for o in v.outcomes
            ],
        )
        for v in views
    ]

    # Your open legs on this match that are still undecided, in the markets we cover.
    rows = load_all_bets(db)
    open_bets, fixed = portfolio.open_bets_with_results([portfolio_bet(b) for b in rows])
    open_ids = {b.id for b in open_bets}
    your_legs: list[LegEdgeOut] = []
    for bet in rows:
        if bet.id not in open_ids:
            continue
        for leg in bet.legs:
            if leg.match_id != match.id or leg.market not in mk.KIND_ORDER or fixed.get(leg.id) is not None:
                continue
            found = mk.leg_edge(leg_spec(leg), views)
            your_legs.append(
                LegEdgeOut(
                    leg_id=leg.id,
                    bet_id=bet.id,
                    in_parlay=len(bet.legs) > 1,
                    market=leg.market,
                    selection=leg.selection,
                    line=leg.line,
                    odds_decimal=round(leg.odds_decimal, 4),
                    found=found is not None,
                    fair_price=_round(found.outcome.fair_price) if found else None,
                    edge=_round(found.edge) if found else None,
                    best=_quote(found.outcome.best, now) if found else None,
                )
            )

    return OddsOut(
        match_id=match.id,
        fixture_id=snap.fixture_id,
        fetched_at=snap.fetched_at,
        minutes_old=round(max(0.0, (now - snap.fetched_at).total_seconds() / 60), 1),
        from_cache=snap.from_cache,
        requested_bookmakers=snap.bookmakers,
        my_bookmakers=mine,
        markets=markets,
        your_legs=your_legs,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/markets/status", response_model=StatusOut)
def status(client: OddsPapiClient | None = Depends(oddspapi_or_none), now: datetime = Depends(get_now)) -> StatusOut:
    """Is a key configured, and how much quota is left? (Free: /v4/account.)"""
    if client is None:
        return StatusOut(configured=False, setup_hint=not_configured_message(), quota=None, error=None)
    try:
        account = client.cached_account()
    except OddsPapiError as exc:
        return StatusOut(configured=True, setup_hint=None, quota=None, error=exc.message)
    return StatusOut(
        configured=True,
        setup_hint=None,
        quota=QuotaOut(
            limit=account.request_limit,
            used=account.request_count,
            remaining=account.remaining,
            reserve=MIN_REMAINING,
            resets_at=next_reset(now),
        ),
        error=None,
    )


@router.get("/markets/bookmakers", response_model=BookmakersOut)
def get_bookmakers(db: Session = Depends(get_db), client: OddsPapiClient | None = Depends(oddspapi_or_none)) -> BookmakersOut:
    selected = market_data.get_my_bookmakers(db)
    if client is None:
        return BookmakersOut(available=None, selected=selected, error=not_configured_message())
    try:
        available = list(client.cached_account().bookmakers)
    except OddsPapiError as exc:
        return BookmakersOut(available=None, selected=selected, error=exc.message)
    return BookmakersOut(available=available, selected=selected, error=None)


@router.put("/markets/bookmakers", response_model=BookmakersOut)
def put_bookmakers(
    body: BookmakersIn, db: Session = Depends(get_db), client: OddsPapiClient | None = Depends(oddspapi_or_none)
) -> BookmakersOut:
    available = list(_require(client).cached_account().bookmakers)
    selected = market_data.set_my_bookmakers(db, body.bookmakers, available or None)
    return BookmakersOut(available=available, selected=selected, error=None)


@router.get("/markets/fixtures", response_model=FixturesOut)
def fixtures(
    match_id: int,
    db: Session = Depends(get_db),
    client: OddsPapiClient | None = Depends(oddspapi_or_none),
    now: datetime = Depends(get_now),
) -> FixturesOut:
    """OddsPapi fixtures from the day before to the day after the match (cached 12 h)."""
    match = _match(db, match_id)
    date_from, date_to = match.match_date - timedelta(days=1), match.match_date + timedelta(days=1)
    result = market_data.get_fixtures(db, _require(client), date_from, date_to, now)
    return FixturesOut(
        match_id=match.id,
        date_from=date_from,
        date_to=date_to,
        fetched_at=result.fetched_at,
        from_cache=result.from_cache,
        fixtures=[
            FixtureOut(
                fixture_id=str(f["fixtureId"]),
                home=f.get("participant1Name"),
                away=f.get("participant2Name"),
                tournament=f.get("tournamentName"),
                category=f.get("categoryName"),
                start_time=f.get("startTime"),
                status=f.get("statusName"),
                has_odds=bool(f.get("hasOdds")),
                has_pinnacle=bool(f.get("hasPinnacle")),
            )
            for f in result.fixtures
        ],
    )


@router.put("/matches/{match_id}/oddspapi-fixture", response_model=LinkOut)
def link_fixture(match_id: int, body: LinkIn, db: Session = Depends(get_db)) -> LinkOut:
    match = _match(db, match_id)
    match.oddspapi_fixture_id = body.fixture_id
    db.commit()
    return LinkOut(match_id=match.id, oddspapi_fixture_id=match.oddspapi_fixture_id)


@router.delete("/matches/{match_id}/oddspapi-fixture", response_model=LinkOut)
def unlink_fixture(match_id: int, db: Session = Depends(get_db)) -> LinkOut:
    match = _match(db, match_id)
    match.oddspapi_fixture_id = None
    db.commit()
    return LinkOut(match_id=match.id, oddspapi_fixture_id=None)


@router.post("/markets/matches/{match_id}/odds", response_model=OddsOut)
def fetch_odds(
    match_id: int,
    db: Session = Depends(get_db),
    client: OddsPapiClient | None = Depends(oddspapi_or_none),
    now: datetime = Depends(get_now),
) -> OddsOut:
    """Fetch odds now (1 request), unless the same fetch happened under 5 minutes ago."""
    match = _match(db, match_id)
    fixture_id = _linked_fixture(match)
    if match.home_goals is not None:
        raise HTTPException(status_code=422, detail="This match has finished. Market Check is pre-match only.")
    # Before anything that could spend a request or replace the last pre-match odds.
    if live_scores.odds_closed(db, match, now):
        raise HTTPException(
            status_code=422,
            detail="This match has kicked off, so nothing was fetched: new odds would replace the last pre-match ones. "
            "If it was moved, unlink it and find the fixture again (the fixture list refreshes every 12 hours).",
        )
    snap = market_data.fetch_odds(db, _require(client), fixture_id, market_data.get_my_bookmakers(db), now)
    return _odds_out(db, match, snap, now)


@router.get("/markets/matches/{match_id}/odds", response_model=OddsOut)
def cached_odds(match_id: int, db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> OddsOut:
    """The last fetched odds for this match (free; works without a key)."""
    match = _match(db, match_id)
    snap = market_data.latest_snapshot(db, _linked_fixture(match))
    if snap is None:
        raise HTTPException(status_code=404, detail="No odds fetched for this match yet.")
    return _odds_out(db, match, snap, now)

