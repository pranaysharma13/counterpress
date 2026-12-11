"""Routes for the Calculator page: odds conversion, market margin, hedging."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core import hedge as hedge_math
from app.core import odds as odds_math

router = APIRouter(prefix="/api", tags=["calculator"])


# ---------------------------------------------------------------------------
# Request / response shapes
# ---------------------------------------------------------------------------

class OddsInput(BaseModel):
    value: str = Field(max_length=20, examples=["+900", "-110", "1.91", "9/1"])
    format: odds_math.OddsFormat


class OddsView(BaseModel):
    decimal: float
    american: str
    fractional: str
    implied_probability: float


class MarketRequest(BaseModel):
    outcomes: list[OddsInput] = Field(min_length=2, max_length=50)


class MarketResponse(BaseModel):
    overround: float
    outcomes: list[OddsView]
    fair_probabilities: list[float]
    fair_decimal_odds: list[float]


class HedgeRequest(BaseModel):
    stake: float = Field(gt=0, le=1_000_000)
    original_odds: OddsInput
    hedge_odds: OddsInput
    # Optional extras: a partial hedge (0..1 of the full hedge) and/or a profit floor.
    fraction: float | None = Field(default=None, ge=0, le=1)
    floor: float | None = None


class HedgeView(BaseModel):
    hedge_stake: float
    profit_if_original_wins: float
    profit_if_hedge_wins: float
    total_staked: float
    worst_case: float


class HedgeResponse(BaseModel):
    original_decimal: float
    hedge_decimal: float
    full: HedgeView
    partial: HedgeView | None = None
    for_floor: HedgeView | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_decimal(o: OddsInput) -> float:
    try:
        return odds_math.parse_odds(o.value, o.format)
    except odds_math.OddsError as exc:
        # 422 = the request was understood, but the values don't make sense.
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _view(decimal: float) -> OddsView:
    return OddsView(
        decimal=round(decimal, 4),
        american=odds_math.format_american(odds_math.decimal_to_american(decimal)),
        fractional=odds_math.decimal_to_fractional(decimal),
        implied_probability=round(odds_math.implied_probability(decimal), 6),
    )


def _hedge_view(r: hedge_math.HedgeResult) -> HedgeView:
    return HedgeView(
        hedge_stake=r.hedge_stake,
        profit_if_original_wins=r.profit_if_original_wins,
        profit_if_hedge_wins=r.profit_if_hedge_wins,
        total_staked=r.total_staked,
        worst_case=r.worst_case,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/odds/convert", response_model=OddsView)
def convert(body: OddsInput) -> OddsView:
    return _view(_to_decimal(body))


@router.post("/odds/market", response_model=MarketResponse)
def market(body: MarketRequest) -> MarketResponse:
    decimals = [_to_decimal(o) for o in body.outcomes]
    fair = odds_math.fair_probabilities(decimals)
    return MarketResponse(
        overround=round(odds_math.overround(decimals), 6),
        outcomes=[_view(d) for d in decimals],
        fair_probabilities=[round(p, 6) for p in fair],
        fair_decimal_odds=[round(1 / p, 4) for p in fair],
    )


@router.post("/hedge", response_model=HedgeResponse)
def hedge(body: HedgeRequest) -> HedgeResponse:
    o1 = _to_decimal(body.original_odds)
    o2 = _to_decimal(body.hedge_odds)
    try:
        full = hedge_math.full_hedge(body.stake, o1, o2)
        partial = (
            hedge_math.partial_hedge(body.stake, o1, o2, body.fraction)
            if body.fraction is not None
            else None
        )
        for_floor = (
            hedge_math.hedge_for_floor(body.stake, o1, o2, body.floor)
            if body.floor is not None
            else None
        )
    except hedge_math.HedgeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return HedgeResponse(
        original_decimal=round(o1, 4),
        hedge_decimal=round(o2, 4),
        full=_hedge_view(full),
        partial=_hedge_view(partial) if partial else None,
        for_floor=_hedge_view(for_floor) if for_floor else None,
    )
