"""Choose where each match's score probabilities come from.

For every uncertain match, in "auto" mode:
    1. market: a Market Check snapshot with a complete Pinnacle 1X2, however old (its age is shown);
    2. model:  the shots model (app/core/shots_model.py), if the match is mapped to a league and two
               teams;
    3. none.
While the shots model hasn't been trained, or a league has no shot ratings, "model" is the goals
model on its own. The answer then says so and why: ModelDetails.fallback.

The market comes first because it is still clearly more accurate than either model.
The user can force market or model, or turn a match off. A forced source that isn't
available counts as "none": silently switching would show numbers the user didn't ask for.

Both sources describe a match BEFORE kick-off. Once it has started, their expected goals are
only useful together with the current score and minute (app/core/in_play.py). Without a live
score, or with one that's too old, a started match has no source, whatever the user picked.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import markets as mk
from app.core.goals_model import GoalsModelError, ScoreMatrix, score_matrix
from app.core.implied_goals import DEFAULT_RHO, ImpliedGoals, market_inputs, solve_implied_goals
from app.core.in_play import (
    ADJUST_FOR_LEAD,
    DEFAULT_FIRST_HALF_SHARE,
    Freshness,
    LiveScore,
    age,
    freshness,
    goals_still_to_come,
    in_play_score_matrix,
    lead_multipliers,
    limits,
    until_next_limit,
)
from app.core.portfolio import CustomEvent, EventKey
from app.core.probabilities import DEFAULT_EVENT_PROBABILITY, KickoffStatus, kickoff_status
from app.data import live_scores, market_data
from app.data.football_data import LEAGUES
from app.data.goal_fits import StoredModel, stored_models
from app.data.shots_fits import stored_shots_model
from app.models import EventProbability, Match, MatchModel

Choice = Literal["auto", "market", "model", "off"]
Source = Literal["market", "model"]
ModelKind = Literal["shots", "goals"]

FIT_ERROR_WARNING = 0.01               # a gap of 1 percentage point between prices and table
OLD_DATA = timedelta(days=30)          # model results older than this get a warning
# Ratings are worked out for the day of the refit. For a match soon after, that hardly matters, but
# over a summer break every team's past gets a lot older.
RATINGS_TOO_EARLY = timedelta(days=14)


@dataclass(frozen=True)
class MarketDetails:
    fetched_at: datetime
    hours_old: float
    last_moved_hours: float | None     # since any of the prices used last changed
    total_line: float | None           # the over/under line used; None = 1X2 only
    fit_error: float


@dataclass(frozen=True)
class ModelDetails:
    league: str
    kind: ModelKind
    fitted_at: datetime                # the refit
    data_through: date
    low_confidence: tuple[str, ...]
    ratings_for: date | None = None    # these three are for the shots model only
    trained_at: datetime | None = None
    trained_before: date | None = None     # it learned from matches before this day
    fallback: str | None = None        # why it's the goals model and not the shots model


@dataclass(frozen=True)
class LiveDetails:
    score: LiveScore
    seconds_old: float
    freshness: Freshness
    hide_after_minutes: int
    first_half_share: float
    share_left: float           # of the match's goals, usually still to come
    adjusted: bool              # for who is ahead
    multipliers: tuple[float, float]    # on the (home, away) goals still to come; 1 if not adjusted


@dataclass
class MatchProbability:
    match: Match
    choice: Choice
    kickoff: datetime | None
    status: KickoffStatus
    source: Source | None = None
    reason: str | None = None          # why there's no source
    lam: float | None = None
    mu: float | None = None
    table: ScoreMatrix | None = None
    market: MarketDetails | None = None
    model: ModelDetails | None = None
    warnings: list[str] = field(default_factory=list)
    mapping: MatchModel | None = None
    live: LiveDetails | None = None         # the live score in use, even when it's too old for numbers
    refresh_in: timedelta | None = None     # when this answer changes just because time passes


def _hours(since: datetime, now: datetime) -> float:
    return max(0.0, (now - since).total_seconds() / 3600)


class _Sources:
    """What the database has, loaded once per request."""

    def __init__(self, db: Session, now: datetime) -> None:
        self.db, self.now = db, now
        self.models = stored_models(db)
        self.shots = stored_shots_model(db)
        self.definitions = market_data.cached_definitions(db) or {}

    def mapped_model(self, mapping: MatchModel | None) -> StoredModel | None:
        if mapping is None or mapping.league is None:
            return None
        stored = self.models.get(mapping.league)
        # After a new season is imported, a mapped team may have been relegated.
        if stored is None or mapping.home_team not in stored.teams or mapping.away_team not in stored.teams:
            return None
        return stored

    def market(self, out: MatchProbability) -> str | None:
        """Fill in the market source, or return why it isn't available."""
        fixture = out.match.oddspapi_fixture_id
        if fixture is None:
            return "not linked to an OddsPapi fixture (Markets tab)"
        snapshot = market_data.latest_snapshot(self.db, fixture)
        if snapshot is None:
            return "no odds fetched yet (Markets tab)"
        if out.live is not None:
            # Prices from after kick-off already include the score, so they'd count it twice.
            if out.kickoff is None:
                return "the kick-off time is unknown, so the fetched odds might not be pre-match"
            if snapshot.fetched_at >= out.kickoff:
                return "the odds were fetched after kick-off"
        inputs = market_inputs(mk.parse_odds(snapshot.odds, self.definitions, ()))
        if inputs is None:
            return "the fetched odds have no complete Pinnacle match-result prices"

        stored = self.mapped_model(out.mapping)
        implied: ImpliedGoals = solve_implied_goals(inputs, stored.model.rho if stored else DEFAULT_RHO)
        out.source, out.lam, out.mu = "market", implied.lam, implied.mu
        out.table = score_matrix(implied.lam, implied.mu, implied.rho)
        hours_old = _hours(snapshot.fetched_at, self.now)
        out.market = MarketDetails(
            fetched_at=snapshot.fetched_at,
            hours_old=hours_old,
            last_moved_hours=None if inputs.last_moved is None else _hours(inputs.last_moved, self.now),
            total_line=implied.total_line,
            fit_error=implied.fit_error,
        )
        if out.live is not None and out.kickoff is not None:
            # They can't be fetched again now, so what matters is how old they were at kick-off.
            if out.kickoff - snapshot.fetched_at > mk.STALE_AFTER:
                out.warnings.append("These odds were fetched over 24 hours before kick-off.")
            elif inputs.last_moved is not None and snapshot.fetched_at - inputs.last_moved > mk.STALE_AFTER:
                out.warnings.append("Pinnacle's prices hadn't moved for 24 hours when they were fetched.")
        elif hours_old > mk.STALE_AFTER.total_seconds() / 3600:
            out.warnings.append("These odds were fetched over 24 hours ago. Fetch them again on the Markets tab.")
        elif inputs.last_moved is not None and self.now - inputs.last_moved > mk.STALE_AFTER:
            out.warnings.append("Pinnacle's prices haven't moved in over 24 hours, so they may be out of date.")
        if implied.total_line is None:
            out.warnings.append("No over/under line to use, so the total number of goals is less certain.")
        if implied.fit_error > FIT_ERROR_WARNING:
            out.warnings.append(
                f"The score table misses Pinnacle's prices by up to {implied.fit_error * 100:.1f} percentage points."
            )
        return None

    def model(self, out: MatchProbability) -> str | None:
        """Fill in the model source, or return why it isn't available."""
        mapping = out.mapping
        if mapping is None or mapping.league is None:
            return "no league and teams picked for the model"
        stored = self.mapped_model(mapping)
        if stored is None:
            if mapping.league not in self.models:
                return f"the {LEAGUES.get(mapping.league, mapping.league)} model hasn't been fitted"
            return "the picked teams aren't in the league's current season"
        assert mapping.home_team is not None and mapping.away_team is not None  # mapped_model checked
        model = stored.model
        low = tuple(t for t in (mapping.home_team, mapping.away_team) if model.low_confidence(t))
        problem = self.shots.problem(mapping.league)
        if problem is None:
            assert self.shots.weights is not None   # problem() checked
            weights, rated = self.shots.weights, self.shots.ratings[mapping.league]
            lam, mu = rated.ratings.expected_goals(weights.weights, mapping.home_team, mapping.away_team)
            rho = rated.ratings.rho
            out.model = ModelDetails(mapping.league, "shots", rated.fitted_at, rated.ratings.data_through, low,
                                     rated.ratings.day, weights.trained_at, weights.month)
            match_day = out.match.match_date if out.kickoff is None else out.kickoff.astimezone().date()
            if match_day - rated.ratings.day > RATINGS_TOO_EARLY:
                out.warnings.append("The ratings are for a day over 14 days before this match. Refit nearer the match.")
        else:
            try:
                lam, mu = model.expected_goals(mapping.home_team, mapping.away_team)
            except GoalsModelError as exc:
                return str(exc)
            rho = model.rho
            out.model = ModelDetails(mapping.league, "goals", stored.fitted_at, model.data_through, low, fallback=problem)
        out.source, out.lam, out.mu = "model", lam, mu
        out.table = score_matrix(lam, mu, rho)
        if low:
            out.warnings.append(
                f"Low confidence: few recent matches in this league for {' and '.join(low)}. "
                "Ratings like that are pulled towards average, which can flatter newly promoted teams."
            )
        if self.now.date() - out.model.data_through > OLD_DATA:
            out.warnings.append("The model's results are over 30 days old. Import newer files and refit.")
        return None


def match_status(kickoff: datetime | None, match: Match, now: datetime) -> KickoffStatus:
    # astimezone() with no argument converts to this computer's time zone. The backend runs on
    # the user's own computer, so that's the calendar they entered the match date from.
    return kickoff_status(kickoff, match.match_date, now, today=now.astimezone().date())


def _use_live_score(sources: _Sources, out: MatchProbability) -> None:
    """Turn the pre-match expected goals into the chances of each final score from here."""
    assert out.live is not None and out.lam is not None and out.mu is not None
    out.table = in_play_score_matrix(out.lam, out.mu, out.live.score, out.live.share_left, adjust=out.live.adjusted)
    if out.live.freshness == "aging":
        out.warnings.insert(0, "The score was entered a while ago. Check the score and minute.")
    stored = sources.mapped_model(out.mapping)
    if stored is not None and stored.share_needs_refit:
        out.warnings.append(
            f"Assuming {DEFAULT_FIRST_HALF_SHARE:.0%} of goals come before half-time. "
            "Refit the goals model to use this league's own share."
        )


def _live_details(sources: _Sources, live: LiveScore, mapping: MatchModel | None) -> LiveDetails:
    stored = sources.mapped_model(mapping)
    share = (stored.first_half_share if stored else None) or DEFAULT_FIRST_HALF_SHARE
    return LiveDetails(
        score=live,
        seconds_old=age(live, sources.now).total_seconds(),
        freshness=freshness(live, sources.now),
        hide_after_minutes=int(limits(live)[1].total_seconds() // 60),
        first_half_share=share,
        share_left=goals_still_to_come(live, share),
        adjusted=ADJUST_FOR_LEAD,
        multipliers=lead_multipliers(live, ADJUST_FOR_LEAD),
    )


def match_probability(sources: _Sources, match: Match, mapping: MatchModel | None) -> MatchProbability:
    kickoff = market_data.kickoff_for(sources.db, match.oddspapi_fixture_id)
    choice: Choice = mapping.source if mapping else "auto"  # type: ignore[assignment]  (checked when saved)
    live = live_scores.live_score(sources.db, match, kickoff, sources.now)
    status = "started" if live is not None else match_status(kickoff, match, sources.now)
    out = MatchProbability(match, choice, kickoff, status, mapping=mapping)
    if live is not None:
        out.live = _live_details(sources, live, mapping)
        out.refresh_in = until_next_limit(live, sources.now)
    elif kickoff is not None and sources.now < kickoff:
        out.refresh_in = kickoff - sources.now
        ignored = live_scores.stored_score(sources.db, match.id)
        if ignored is not None:
            out.warnings.append(
                f"The live score you entered ({ignored.score_text}) is ignored: the linked fixture hasn't kicked off yet."
            )

    if choice == "off":
        out.reason = "turned off"
        return out
    # Before looking for a source: after kick-off none of them is right on its own, forced or not.
    if out.status == "started" and out.live is None:
        out.reason = "has kicked off: enter the current score and minute"
        return out
    if out.live is not None and out.live.freshness == "expired":
        out.reason = f"the score was entered over {out.live.hide_after_minutes} minutes ago: enter it again"
        return out

    if choice in ("auto", "market"):
        no_market = sources.market(out)
    if choice in ("auto", "model") and out.source is None:
        no_model = sources.model(out)
    if out.source is None:
        if choice == "market":
            out.reason = f"Market was picked, but {no_market}"
        elif choice == "model":
            out.reason = f"Model was picked, but {no_model}"
        else:
            out.reason = f"{no_market}, and {no_model}"
        return out
    if out.live is not None:
        _use_live_score(sources, out)
    if out.status == "unknown_today":
        out.warnings.insert(0, "Kick-off time unknown and the match is today. If it has started, enter the live score.")
    return out


def match_probabilities(db: Session, match_ids: Sequence[int], now: datetime) -> list[MatchProbability]:
    sources = _Sources(db, now)
    mappings = {m.match_id: m for m in db.scalars(select(MatchModel).where(MatchModel.match_id.in_(match_ids)))}
    matches = {m.id: m for m in db.scalars(select(Match).where(Match.id.in_(match_ids)))}
    return [match_probability(sources, matches[i], mappings.get(i)) for i in match_ids]


# ---------------------------------------------------------------------------
# Custom events: the user's own estimates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EventEstimate:
    event: CustomEvent
    probability: float
    is_default: bool        # nobody has set it: 50%
    warning: str | None


def event_estimates(db: Session, events: Sequence[CustomEvent], now: datetime) -> list[EventEstimate]:
    saved: Mapping[EventKey, float] = {
        (r.match_id, r.event_key): r.probability for r in db.scalars(select(EventProbability))
    }
    out: list[EventEstimate] = []
    for e in events:
        match = db.get(Match, e.match_id)
        assert match is not None
        kickoff = market_data.kickoff_for(db, match.oddspapi_fixture_id)
        live = live_scores.live_score(db, match, kickoff, now)
        started = live is not None or match_status(kickoff, match, now) == "started"
        out.append(EventEstimate(
            event=e,
            probability=saved.get(e.key, DEFAULT_EVENT_PROBABILITY),
            is_default=e.key not in saved,
            # It's the user's own number, so it isn't wrong by itself after kick-off, only maybe old.
            warning="The match has kicked off. Check that your estimate still holds." if started else None,
        ))
    return out
