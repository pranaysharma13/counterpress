"""Database tables: matches, bets and legs.

    Match 1 ─── * Leg * ─── 1 Bet

A bet has one leg (single) or several (parlay). Each leg belongs to one match.
Money is stored as whole cents (integers), so there are no float rounding surprises.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import CheckConstraint, Date, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    home_team: Mapped[str] = mapped_column(String(80))
    away_team: Mapped[str] = mapped_column(String(80))
    match_date: Mapped[date] = mapped_column(Date)
    # Final score. Both empty until the match has been played.
    home_goals: Mapped[int | None] = mapped_column(Integer, default=None)
    away_goals: Mapped[int | None] = mapped_column(Integer, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    legs: Mapped[list[Leg]] = relationship(back_populates="match")

    __table_args__ = (
        CheckConstraint("home_goals IS NULL OR home_goals >= 0", name="home_goals_non_negative"),
        CheckConstraint("away_goals IS NULL OR away_goals >= 0", name="away_goals_non_negative"),
        CheckConstraint("(home_goals IS NULL) = (away_goals IS NULL)", name="score_both_or_neither"),
    )

    @property
    def label(self) -> str:
        return f"{self.home_team} vs {self.away_team}"


class Bet(Base):
    __tablename__ = "bets"

    id: Mapped[int] = mapped_column(primary_key=True)
    stake_cents: Mapped[int] = mapped_column(Integer)
    bookmaker: Mapped[str | None] = mapped_column(String(60), default=None)
    note: Mapped[str | None] = mapped_column(String(300), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    # Deleting a bet deletes its legs too.
    legs: Mapped[list[Leg]] = relationship(
        back_populates="bet", cascade="all, delete-orphan", order_by="Leg.position"
    )

    __table_args__ = (CheckConstraint("stake_cents > 0", name="stake_positive"),)


class Leg(Base):
    __tablename__ = "legs"

    id: Mapped[int] = mapped_column(primary_key=True)
    bet_id: Mapped[int] = mapped_column(ForeignKey("bets.id", ondelete="CASCADE"), index=True)
    # RESTRICT: you can't delete a match that still has bets on it.
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="RESTRICT"), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)  # order of legs within a parlay

    market: Mapped[str] = mapped_column(String(20))
    selection: Mapped[str] = mapped_column(String(20))
    line: Mapped[float | None] = mapped_column(Float, default=None)
    description: Mapped[str | None] = mapped_column(String(120), default=None)

    # Odds as typed (for display) plus the decimal value we calculate with.
    odds_input: Mapped[str] = mapped_column(String(20))
    odds_format: Mapped[str] = mapped_column(String(12))
    odds_decimal: Mapped[float] = mapped_column(Float)

    # Custom yes/no legs only: what actually happened.
    custom_result: Mapped[str | None] = mapped_column(String(3), default=None)

    bet: Mapped[Bet] = relationship(back_populates="legs")
    match: Mapped[Match] = relationship(back_populates="legs")

    __table_args__ = (
        CheckConstraint("odds_decimal > 1", name="odds_above_one"),
        CheckConstraint("custom_result IS NULL OR custom_result IN ('yes', 'no')", name="custom_result_yes_no"),
    )
