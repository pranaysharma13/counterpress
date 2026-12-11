"""Routes for the Bet Slip page: matches, bets (singles and parlays) and settlement."""

from __future__ import annotations

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.api.calculator import OddsInput
from app.core import odds as odds_math
from app.core import portfolio, settlement
from app.core.hedge import round_money
from app.db import get_db
from app.models import Bet, Leg, Match

router = APIRouter(prefix="/api", tags=["bet slip"])


# ---------------------------------------------------------------------------
# Request / response shapes
# ---------------------------------------------------------------------------

def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    text = text.strip()
    return text or None


class MatchIn(BaseModel):
    home_team: str = Field(min_length=1, max_length=80)
    away_team: str = Field(min_length=1, max_length=80)
    match_date: date

    @field_validator("home_team", "away_team")
    @classmethod
    def strip_names(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Team name can't be empty.")
        return v


class MatchOut(BaseModel):
    id: int
    home_team: str
    away_team: str
    label: str
    match_date: date
    home_goals: int | None
    away_goals: int | None
    leg_count: int


class ScoreIn(BaseModel):
    """Send both goals to set the final score, or both null to clear it."""

    home_goals: int | None = Field(default=None, ge=0, le=99)
    away_goals: int | None = Field(default=None, ge=0, le=99)

    @model_validator(mode="after")
    def both_or_neither(self) -> ScoreIn:
        if (self.home_goals is None) != (self.away_goals is None):
            raise ValueError("Give both scores, or clear both.")
        return self


class LegIn(BaseModel):
    match_id: int
    market: settlement.Market
    selection: str = Field(min_length=1, max_length=20)
    line: float | None = None
    description: str | None = Field(default=None, max_length=120)
    odds: OddsInput


class BetIn(BaseModel):
    stake: float = Field(gt=0, le=1_000_000)
    bookmaker: str | None = Field(default=None, max_length=60)
    note: str | None = Field(default=None, max_length=300)
    legs: list[LegIn] = Field(min_length=1, max_length=20)


class LegOut(BaseModel):
    id: int
    match_id: int
    match_label: str
    home_team: str
    away_team: str
    market: str
    selection: str
    line: float | None
    description: str | None
    odds_input: str
    odds_format: str
    odds_decimal: float
    custom_result: Literal["yes", "no"] | None
    result: settlement.LegResult | None


class BetOut(BaseModel):
    id: int
    stake: float
    bookmaker: str | None
    note: str | None
    created_at: datetime
    combined_odds: float
    potential_return: float
    status: Literal["open", "settled"]
    payout: float | None
    profit: float | None
    legs: list[LegOut]


class CustomResultIn(BaseModel):
    result: Literal["yes", "no"] | None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_cents(amount: float) -> int:
    return int((Decimal(str(amount)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _match_out(m: Match, leg_count: int) -> MatchOut:
    return MatchOut(
        id=m.id,
        home_team=m.home_team,
        away_team=m.away_team,
        label=m.label,
        match_date=m.match_date,
        home_goals=m.home_goals,
        away_goals=m.away_goals,
        leg_count=leg_count,
    )


def leg_spec(leg: Leg) -> settlement.LegSpec:
    return settlement.LegSpec(
        market=leg.market,  # type: ignore[arg-type]  (validated when saved)
        selection=leg.selection,
        odds=leg.odds_decimal,
        line=leg.line,
        description=leg.description,
    )


def _bet_out(bet: Bet) -> BetOut:
    stake = bet.stake_cents / 100
    legs_out: list[LegOut] = []
    results: list[tuple[float, settlement.LegResult | None]] = []

    for leg in bet.legs:
        outcome = settlement.MatchOutcome(
            home_goals=leg.match.home_goals,
            away_goals=leg.match.away_goals,
            custom_result=leg.custom_result,  # type: ignore[arg-type]
        )
        result = settlement.settle_leg(leg_spec(leg), outcome)
        results.append((leg.odds_decimal, result))
        legs_out.append(
            LegOut(
                id=leg.id,
                match_id=leg.match_id,
                match_label=leg.match.label,
                home_team=leg.match.home_team,
                away_team=leg.match.away_team,
                market=leg.market,
                selection=leg.selection,
                line=leg.line,
                description=leg.description,
                odds_input=leg.odds_input,
                odds_format=leg.odds_format,
                odds_decimal=round(leg.odds_decimal, 4),
                custom_result=leg.custom_result,  # type: ignore[arg-type]
                result=result,
            )
        )

    combined = settlement.combined_odds([leg.odds_decimal for leg in bet.legs])
    payout = settlement.bet_payout(stake, results)
    return BetOut(
        id=bet.id,
        stake=stake,
        bookmaker=bet.bookmaker,
        note=bet.note,
        created_at=bet.created_at,
        combined_odds=round(combined, 4),
        potential_return=round_money(stake * combined),
        status="open" if payout is None else "settled",
        payout=None if payout is None else round_money(payout),
        profit=None if payout is None else round_money(payout - stake),
        legs=legs_out,
    )


def _build_legs(db: Session, legs_in: list[LegIn]) -> list[Leg]:
    """Validate every leg and turn it into a Leg row. Errors name the leg number."""
    legs: list[Leg] = []
    for i, leg_in in enumerate(legs_in, start=1):
        try:
            if db.get(Match, leg_in.match_id) is None:
                raise ValueError(f"match {leg_in.match_id} doesn't exist.")
            decimal = odds_math.parse_odds(leg_in.odds.value, leg_in.odds.format)
            spec = settlement.validate_leg(
                settlement.LegSpec(
                    market=leg_in.market,
                    selection=leg_in.selection,
                    odds=decimal,
                    line=leg_in.line,
                    description=_clean(leg_in.description),
                )
            )
        except ValueError as exc:  # OddsError and LegError are ValueErrors too
            prefix = f"Leg {i}: " if len(legs_in) > 1 else ""
            raise HTTPException(status_code=422, detail=f"{prefix}{exc}") from exc

        legs.append(
            Leg(
                match_id=leg_in.match_id,
                position=i - 1,
                market=spec.market,
                selection=spec.selection,
                line=spec.line,
                description=spec.description,
                odds_input=leg_in.odds.value.strip(),
                odds_format=leg_in.odds.format,
                odds_decimal=decimal,
            )
        )
    return legs


def _load_bet(db: Session, bet_id: int) -> Bet:
    bet = db.scalars(
        select(Bet)
        .where(Bet.id == bet_id)
        .options(selectinload(Bet.legs).selectinload(Leg.match))
    ).first()
    if bet is None:
        raise HTTPException(status_code=404, detail="Bet not found.")
    return bet


def _get_match(db: Session, match_id: int) -> Match:
    match = db.get(Match, match_id)
    if match is None:
        raise HTTPException(status_code=404, detail="Match not found.")
    return match


def _leg_count(db: Session, match_id: int) -> int:
    return db.scalar(select(func.count(Leg.id)).where(Leg.match_id == match_id)) or 0


# ---------------------------------------------------------------------------
# Matches
# ---------------------------------------------------------------------------

@router.get("/matches", response_model=list[MatchOut])
def list_matches(db: Session = Depends(get_db)) -> list[MatchOut]:
    counts = dict(db.execute(select(Leg.match_id, func.count(Leg.id)).group_by(Leg.match_id)).all())
    matches = db.scalars(select(Match).order_by(Match.match_date.desc(), Match.id.desc())).all()
    return [_match_out(m, counts.get(m.id, 0)) for m in matches]


@router.post("/matches", response_model=MatchOut, status_code=201)
def create_match(body: MatchIn, db: Session = Depends(get_db)) -> MatchOut:
    if body.home_team.lower() == body.away_team.lower():
        raise HTTPException(status_code=422, detail="Home and away teams must be different.")
    match = Match(home_team=body.home_team, away_team=body.away_team, match_date=body.match_date)
    db.add(match)
    db.commit()
    return _match_out(match, 0)


@router.put("/matches/{match_id}/score", response_model=MatchOut)
def set_score(match_id: int, body: ScoreIn, db: Session = Depends(get_db)) -> MatchOut:
    """Setting the final score settles every score-based leg on this match automatically."""
    match = _get_match(db, match_id)
    match.home_goals = body.home_goals
    match.away_goals = body.away_goals
    db.commit()
    return _match_out(match, _leg_count(db, match_id))


@router.delete("/matches/{match_id}", status_code=204)
def delete_match(match_id: int, db: Session = Depends(get_db)) -> Response:
    match = _get_match(db, match_id)
    if _leg_count(db, match_id) > 0:
        raise HTTPException(status_code=409, detail="This match still has bets on it. Delete those bets first.")
    db.delete(match)
    db.commit()
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Bets
# ---------------------------------------------------------------------------

@router.get("/bets", response_model=list[BetOut])
def list_bets(db: Session = Depends(get_db)) -> list[BetOut]:
    bets = db.scalars(
        select(Bet)
        .options(selectinload(Bet.legs).selectinload(Leg.match))
        .order_by(Bet.created_at.desc(), Bet.id.desc())
    ).all()
    return [_bet_out(b) for b in bets]


@router.post("/bets", response_model=BetOut, status_code=201)
def create_bet(body: BetIn, db: Session = Depends(get_db)) -> BetOut:
    bet = Bet(
        stake_cents=_to_cents(body.stake),
        bookmaker=_clean(body.bookmaker),
        note=_clean(body.note),
        legs=_build_legs(db, body.legs),
    )
    if bet.stake_cents <= 0:
        raise HTTPException(status_code=422, detail="Stake must be at least $0.01.")
    db.add(bet)
    db.commit()
    return _bet_out(_load_bet(db, bet.id))


@router.put("/bets/{bet_id}", response_model=BetOut)
def update_bet(bet_id: int, body: BetIn, db: Session = Depends(get_db)) -> BetOut:
    """Replace a bet's details and legs. Custom yes/no results are reset."""
    bet = _load_bet(db, bet_id)
    new_legs = _build_legs(db, body.legs)
    stake_cents = _to_cents(body.stake)
    if stake_cents <= 0:
        raise HTTPException(status_code=422, detail="Stake must be at least $0.01.")
    bet.stake_cents = stake_cents
    bet.bookmaker = _clean(body.bookmaker)
    bet.note = _clean(body.note)
    bet.legs = new_legs  # delete-orphan removes the old legs
    db.commit()
    db.expire_all()
    return _bet_out(_load_bet(db, bet_id))


@router.delete("/bets/{bet_id}", status_code=204)
def delete_bet(bet_id: int, db: Session = Depends(get_db)) -> Response:
    db.delete(_load_bet(db, bet_id))
    db.commit()
    return Response(status_code=204)


@router.put("/legs/{leg_id}/custom-result", response_model=BetOut)
def set_custom_result(leg_id: int, body: CustomResultIn, db: Session = Depends(get_db)) -> BetOut:
    """Settle a custom yes/no leg (or clear it with null).

    Custom legs on the same match with the same description are one real-world event, so
    the result is applied to every one of them, in every bet. Returns this leg's bet.
    """
    leg = db.get(Leg, leg_id)
    if leg is None:
        raise HTTPException(status_code=404, detail="Leg not found.")
    if leg.market != "custom":
        raise HTTPException(status_code=422, detail="Only custom legs are settled by hand. Set the match score instead.")
    key = portfolio.event_key(leg.match_id, leg.description)
    custom_legs = db.scalars(select(Leg).where(Leg.match_id == leg.match_id, Leg.market == "custom")).all()
    for other in custom_legs:
        # Compared in Python: SQL's lower() isn't the same as str.casefold() for every letter.
        if portfolio.event_key(other.match_id, other.description) == key:
            other.custom_result = body.result
    db.commit()
    db.expire_all()
    return _bet_out(_load_bet(db, leg.bet_id))
