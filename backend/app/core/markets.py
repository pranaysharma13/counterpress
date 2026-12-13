"""Turn an OddsPapi /v4/odds response into our four markets, with fair prices and edges.

How OddsPapi lays out one fixture's odds (checked against a real response):

    bookmakerOdds[<bookmaker>] = { bookmakerIsActive, suspended, markets }
      markets["<marketId>"]    = { marketActive, outcomes }
        outcomes["<outcomeId>"].players["0"] = { price, active, changedAt, exchangeMeta, ... }

The LINE isn't in the odds: each line is its own market id, and /v4/markets says which id is
which (its `handicap` field). Asian handicap lines are stated from the HOME side: market
"Asian Handicap" with handicap -0.25 is home -0.25 and away +0.25.

What counts as a usable price (everything else is ignored, not guessed at):
  - the bookmaker isn't suspended or inactive, the market and the outcome are active,
  - the price is above 1.0,
  - it isn't an exchange or prediction market (`exchangeMeta` is set): those prices are
    before commission, so they aren't comparable with a sportsbook's.
Old prices are NOT hidden: each price carries `changedAt`, and prices that haven't moved for
over 24 hours are flagged so the page can say so.

"Best price" only looks at the bookmakers you can actually bet at. Pinnacle is always used for
the FAIR price: its prices with the margin removed (`odds.fair_probabilities`). If Pinnacle
doesn't have a usable price for every outcome of a market, there's no fair price for it.

    edge = price x fair probability - 1     (+0.03 = 3% better than fair)

Pure logic: no web, no database.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from app.core.odds import fair_probabilities
from app.core.settlement import LegSpec

Kind = Literal["match_result", "over_under", "handicap", "btts"]

SOCCER_SPORT_ID = 10
PINNACLE = "pinnacle"
STALE_AFTER = timedelta(hours=24)

# Which /v4/markets definitions we use: (marketType, marketName, period) -> our market.
# First half, second half, overtime and "incl. overtime and penalties" markets are left out:
# our bets settle on the full-time (90 minute) score.
FAMILIES: dict[tuple[str, str, str], Kind] = {
    ("1x2", "Full Time Result", "fulltime"): "match_result",
    ("totals", "Over Under Full Time", "fulltime"): "over_under",
    ("spreads", "Asian Handicap", "fulltime"): "handicap",
    ("bothteamsscore", "Both Teams To Score", "fulltime"): "btts",
}

# OddsPapi outcome names -> our selections.
SELECTIONS: dict[Kind, dict[str, str]] = {
    "match_result": {"1": "home", "X": "draw", "2": "away"},
    "over_under": {"Over": "over", "Under": "under"},
    "handicap": {"1": "home", "2": "away"},
    "btts": {"Yes": "yes", "No": "no"},
}

KIND_ORDER: dict[Kind, int] = {"match_result": 0, "over_under": 1, "handicap": 2, "btts": 3}


# ---------------------------------------------------------------------------
# Market definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketDef:
    market_id: int
    kind: Kind
    line: float | None                  # goals line, or the HOME handicap; None for 1X2 / BTTS
    outcomes: Mapping[int, str]         # outcome id -> our selection ("home", "over", ...)

    def selection_line(self, selection: str) -> float | None:
        """The line as the selected side sees it: an away handicap is the home line flipped."""
        if self.kind == "handicap" and self.line is not None:
            return self.line if selection == "home" else -self.line
        return self.line


def select_definitions(raw: Iterable[Mapping[str, Any]]) -> dict[int, MarketDef]:
    """Pick our four soccer market families out of a /v4/markets response."""
    defs: dict[int, MarketDef] = {}
    for m in raw:
        if m.get("sportId") != SOCCER_SPORT_ID:
            continue
        kind = FAMILIES.get((m.get("marketType"), m.get("marketName"), m.get("period")))
        if kind is None:
            continue
        names = SELECTIONS[kind]
        outcomes = {int(o["outcomeId"]): names[o["outcomeName"]] for o in m.get("outcomes", []) if o.get("outcomeName") in names}
        if set(outcomes.values()) != set(names.values()):
            continue  # not the shape we expect: skip rather than guess
        line = float(m["handicap"]) if kind in ("over_under", "handicap") else None
        defs[int(m["marketId"])] = MarketDef(int(m["marketId"]), kind, line, outcomes)
    return defs


def definitions_to_json(defs: Mapping[int, MarketDef]) -> list[dict[str, Any]]:
    return [
        {"market_id": d.market_id, "kind": d.kind, "line": d.line, "outcomes": {str(k): v for k, v in d.outcomes.items()}}
        for d in defs.values()
    ]


def definitions_from_json(data: Iterable[Mapping[str, Any]]) -> dict[int, MarketDef]:
    return {
        int(d["market_id"]): MarketDef(int(d["market_id"]), d["kind"], d["line"], {int(k): v for k, v in d["outcomes"].items()})
        for d in data
    }


def trim_odds(raw: Mapping[str, Any], defs: Mapping[int, MarketDef]) -> dict[str, Any]:
    """Keep only our markets (and the flags we read), so a stored snapshot stays small."""
    books: dict[str, Any] = {}
    for name, book in (raw.get("bookmakerOdds") or {}).items():
        markets = {k: v for k, v in (book.get("markets") or {}).items() if _int(k) in defs}
        if markets:
            flags = {k: book[k] for k in ("bookmakerIsActive", "suspended") if k in book}
            books[name] = {**flags, "markets": markets}
    return {"fixtureId": raw.get("fixtureId"), "bookmakerOdds": books}


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Quote:
    bookmaker: str
    price: float
    changed_at: datetime | None   # when this price last moved

    def hours_since_change(self, now: datetime) -> float | None:
        if self.changed_at is None:
            return None
        return max(0.0, (now - self.changed_at).total_seconds() / 3600)

    def is_stale(self, now: datetime) -> bool:
        """Hasn't moved in over 24 hours. Shown with a warning, never hidden."""
        return self.changed_at is not None and now - self.changed_at > STALE_AFTER


@dataclass(frozen=True)
class OutcomeView:
    selection: str
    line: float | None             # as this side sees it (away handicap already flipped)
    best: Quote | None             # best usable price among YOUR bookmakers
    pinnacle: Quote | None
    fair_prob: float | None
    fair_price: float | None
    best_edge: float | None        # best.price x fair_prob - 1


@dataclass(frozen=True)
class MarketView:
    market_id: int
    kind: Kind
    line: float | None             # the market's line (home line for handicaps)
    outcomes: tuple[OutcomeView, ...]


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_time(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def usable_quote(bookmaker: str, book: Mapping[str, Any], market: Mapping[str, Any],
                 outcome: Mapping[str, Any]) -> Quote | None:
    """The price, if every rule says it's a real, bettable sportsbook price right now."""
    if book.get("suspended") is True or book.get("bookmakerIsActive") is False:
        return None
    if market.get("marketActive") is False:
        return None
    player = (outcome.get("players") or {}).get("0") or {}
    if player.get("active") is not True or player.get("exchangeMeta") is not None:
        return None
    price = player.get("price")
    if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 1.0:
        return None
    return Quote(bookmaker, float(price), _parse_time(player.get("changedAt")))


def parse_odds(trimmed: Mapping[str, Any], defs: Mapping[int, MarketDef], my_bookmakers: Collection[str]) -> list[MarketView]:
    """Every one of our markets in the response, with best (your books), Pinnacle and fair prices."""
    mine = set(my_bookmakers)
    books: Mapping[str, Any] = trimmed.get("bookmakerOdds") or {}

    # market id -> outcome id -> every usable quote, from any bookmaker
    quotes: dict[int, dict[int, list[Quote]]] = {}
    for name, book in books.items():
        for market_key, market in (book.get("markets") or {}).items():
            market_id = _int(market_key)
            if market_id not in defs:
                continue
            for outcome_key, outcome in (market.get("outcomes") or {}).items():
                outcome_id = _int(outcome_key)
                if outcome_id not in defs[market_id].outcomes:
                    continue
                quote = usable_quote(name, book, market, outcome)
                if quote is not None:
                    quotes.setdefault(market_id, {}).setdefault(outcome_id, []).append(quote)

    views: list[MarketView] = []
    for market_id, by_outcome in quotes.items():
        d = defs[market_id]
        outcome_ids = list(d.outcomes)  # every outcome of the market, in definition order
        best = {o: _best(q for q in by_outcome.get(o, []) if q.bookmaker in mine) for o in outcome_ids}
        pinnacle = {o: next((q for q in by_outcome.get(o, []) if q.bookmaker == PINNACLE), None) for o in outcome_ids}

        # Fair prices only when Pinnacle prices the WHOLE market (otherwise the margin is unknown).
        fair: dict[int, float] = {}
        if all(pinnacle[o] is not None for o in outcome_ids):
            probs = fair_probabilities([pinnacle[o].price for o in outcome_ids])  # type: ignore[union-attr]
            fair = dict(zip(outcome_ids, probs))

        outcomes = tuple(
            OutcomeView(
                selection=d.outcomes[o],
                line=d.selection_line(d.outcomes[o]),
                best=best[o],
                pinnacle=pinnacle[o],
                fair_prob=fair.get(o),
                fair_price=1 / fair[o] if o in fair else None,
                best_edge=best[o].price * fair[o] - 1 if o in fair and best[o] is not None else None,  # type: ignore[union-attr]
            )
            for o in outcome_ids
        )
        views.append(MarketView(market_id, d.kind, d.line, outcomes))

    return sorted(views, key=lambda v: (KIND_ORDER[v.kind], v.line if v.line is not None else 0.0))


def _best(quotes: Iterable[Quote]) -> Quote | None:
    """Highest price; ties go to the bookmaker name that sorts first, so it's stable."""
    return min(quotes, key=lambda q: (-q.price, q.bookmaker), default=None)


# ---------------------------------------------------------------------------
# Your legs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LegEdge:
    market: MarketView
    outcome: OutcomeView
    edge: float | None   # your odds x fair probability - 1 (None without a fair price)


def find_outcome(spec: LegSpec, markets: Iterable[MarketView]) -> tuple[MarketView, OutcomeView] | None:
    """The market and outcome a leg was bet on, if the snapshot has it."""
    if spec.market not in KIND_ORDER:
        return None  # correct score and custom legs aren't covered
    for market in markets:
        if market.kind != spec.market:
            continue
        for outcome in market.outcomes:
            if outcome.selection != spec.selection:
                continue
            if spec.line is None or (outcome.line is not None and math.isclose(outcome.line, spec.line, abs_tol=1e-9)):
                return market, outcome
    return None


def leg_edge(spec: LegSpec, markets: Iterable[MarketView]) -> LegEdge | None:
    found = find_outcome(spec, markets)
    if found is None:
        return None
    market, outcome = found
    edge = spec.odds * outcome.fair_prob - 1 if outcome.fair_prob is not None else None
    return LegEdge(market, outcome, edge)
