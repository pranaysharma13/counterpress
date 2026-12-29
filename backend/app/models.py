"""Database tables: matches, bets and legs.

    Match 1 ─── * Leg * ─── 1 Bet

A bet has one leg (single) or several (parlay). Each leg belongs to one match.
Money is stored as whole cents (integers), so there are no float rounding surprises.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import CheckConstraint, Date, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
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
    # The OddsPapi fixture this match is linked to (Markets tab), e.g. "id1000000000000001" (made-up).
    oddspapi_fixture_id: Mapped[str | None] = mapped_column(String(40), default=None, index=True)

    legs: Mapped[list[Leg]] = relationship(back_populates="match")

    __table_args__ = (
        CheckConstraint("home_goals IS NULL OR home_goals >= 0", name="home_goals_non_negative"),
        CheckConstraint("away_goals IS NULL OR away_goals >= 0", name="away_goals_non_negative"),
        CheckConstraint("(home_goals IS NULL) = (away_goals IS NULL)", name="score_both_or_neither"),
        # AUTOINCREMENT: a deleted id is never handed out again (SQLite would reuse the top one).
        {"sqlite_autoincrement": True},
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

    __table_args__ = (CheckConstraint("stake_cents > 0", name="stake_positive"), {"sqlite_autoincrement": True})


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
        {"sqlite_autoincrement": True},
    )


# ---------------------------------------------------------------------------
# OddsPapi caches and settings (Markets tab)
#
# These hold data from OddsPapi. They live only in the local database file (git-ignored):
# OddsPapi's terms don't allow redistributing their data.
# ---------------------------------------------------------------------------


class OddsPapiFixtureList(Base):
    """A cached /v4/fixtures result for one date range (only the fields we display)."""

    __tablename__ = "oddspapi_fixture_lists"

    id: Mapped[int] = mapped_column(primary_key=True)
    date_from: Mapped[date] = mapped_column(Date)
    date_to: Mapped[date] = mapped_column(Date)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    fixtures_json: Mapped[str] = mapped_column(Text)

    __table_args__ = (UniqueConstraint("date_from", "date_to", name="one_list_per_range"),)


class OddsPapiOddsSnapshot(Base):
    """The latest /v4/odds result for one fixture, trimmed to the markets we use."""

    __tablename__ = "oddspapi_odds_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    fixture_id: Mapped[str] = mapped_column(String(40), unique=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    bookmakers: Mapped[str] = mapped_column(String(2000))  # the comma-separated list requested
    odds_json: Mapped[str] = mapped_column(Text)


class OddsPapiMarketDefinitions(Base):
    """Cached /v4/markets definitions for the soccer markets we use (one row)."""

    __tablename__ = "oddspapi_market_definitions"

    id: Mapped[int] = mapped_column(primary_key=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    definitions_json: Mapped[str] = mapped_column(Text)


class AppSetting(Base):
    """Small app-wide settings stored as JSON, e.g. key "my_bookmakers" -> ["bet365", "pinnacle"]."""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(60), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text)


class OddsPapiKickoff(Base):
    """When a fixture kicks off, from responses we already fetch (fixture lists and odds).

    Its own table because cached fixture lists get replaced, and a linked match still needs
    its kick-off time: probabilities are pre-match only.
    """

    __tablename__ = "oddspapi_kickoffs"

    fixture_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    kickoff_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # UTC


# ---------------------------------------------------------------------------
# Score probabilities
#
# These are separate tables rather than new columns on `matches`: create_all() adds missing
# tables to an existing database but never alters one, so nobody has to recreate theirs.
# ---------------------------------------------------------------------------


class GoalModelFit(Base):
    """The latest fitted goals model of one league (app/core/goals_model.py)."""

    __tablename__ = "goal_models"

    league: Mapped[str] = mapped_column(String(4), primary_key=True)  # E0, SP1, I1, D1 or F1
    season: Mapped[str] = mapped_column(String(4))                    # newest season used, e.g. "2627"
    fitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    data_through: Mapped[date] = mapped_column(Date)                  # newest match used
    params_json: Mapped[str] = mapped_column(Text)


class ShotsModelWeights(Base):
    """What the shots model learned at the last training (app/core/shots_model.py). One row, id 1:
    the weights are the same for all leagues."""

    __tablename__ = "shots_model_weights"

    id: Mapped[int] = mapped_column(primary_key=True)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    month: Mapped[date] = mapped_column(Date)                         # learned from matches before this day
    match_count: Mapped[int] = mapped_column(Integer)
    last_match: Mapped[date] = mapped_column(Date)
    params_json: Mapped[str] = mapped_column(Text)


class ShotsModelRatings(Base):
    """One league's ratings for the shots model, from the last refit. Next to `goal_models`, whose
    fit is still needed: as the fallback, and for the matches that use Pinnacle's odds."""

    __tablename__ = "shots_model_ratings"

    league: Mapped[str] = mapped_column(String(4), primary_key=True)
    fitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ratings_for: Mapped[date] = mapped_column(Date)                   # they use the matches before this day
    params_json: Mapped[str] = mapped_column(Text)


class MatchModel(Base):
    """How to get a match's score probabilities: which source, and its league and model teams."""

    __tablename__ = "match_models"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True)
    source: Mapped[str] = mapped_column(String(6), default="auto")
    league: Mapped[str | None] = mapped_column(String(4), default=None)
    home_team: Mapped[str | None] = mapped_column(String(80), default=None)
    away_team: Mapped[str | None] = mapped_column(String(80), default=None)

    __table_args__ = (
        CheckConstraint("source IN ('auto', 'market', 'model', 'off')", name="known_source"),
        CheckConstraint(
            "(league IS NULL) = (home_team IS NULL) AND (league IS NULL) = (away_team IS NULL)",
            name="mapping_all_or_nothing",
        ),
    )


class LiveScoreEntry(Base):
    """The score and minute the user entered for a match under way (app/core/in_play.py).

    One row per match: a new entry replaces the old one, and the final score deletes it.
    """

    __tablename__ = "live_scores"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True)
    home_goals: Mapped[int] = mapped_column(Integer)
    away_goals: Mapped[int] = mapped_column(Integer)
    phase: Mapped[str] = mapped_column(String(11))
    minute: Mapped[int | None] = mapped_column(Integer, default=None)  # on the clock: 45+2 -> 47
    added_time: Mapped[int] = mapped_column(Integer)                   # expected, second half
    entered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint("home_goals BETWEEN 0 AND 10 AND away_goals BETWEEN 0 AND 10", name="live_goals_range"),
        CheckConstraint("phase IN ('first_half', 'half_time', 'second_half')", name="known_phase"),
        CheckConstraint("(phase = 'half_time') = (minute IS NULL)", name="minute_unless_half_time"),
    )


class EventProbability(Base):
    """The user's own estimate that a custom yes/no event happens. No row = the 50% default."""

    __tablename__ = "event_probabilities"

    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), primary_key=True)
    event_key: Mapped[str] = mapped_column(String(120), primary_key=True)  # portfolio.event_key()[1]
    probability: Mapped[float] = mapped_column(Float)

    __table_args__ = (CheckConstraint("probability >= 0 AND probability <= 1", name="probability_range"),)
