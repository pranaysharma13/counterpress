"""The live scores the user entered, and which matches have started.

One rule for both: a KNOWN kick-off time always wins. If it's still in the future (the match
was postponed, or linked to another fixture), an entered live score is ignored completely. It
stays ignored after the new kick-off, because it was about the match that didn't happen.
Without a known kick-off, entering a live score means the match has started.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.in_play import LiveScore, LiveScoreError, Phase, check_minute
from app.data import market_data
from app.models import LiveScoreEntry, Match


def _live(row: LiveScoreEntry) -> LiveScore:
    return LiveScore(row.home_goals, row.away_goals, row.phase, row.minute, row.added_time,  # type: ignore[arg-type]
                     market_data.utc(row.entered_at))


def stored_score(db: Session, match_id: int) -> LiveScore | None:
    """What was entered, even if it's ignored right now."""
    row = db.get(LiveScoreEntry, match_id)
    return None if row is None else _live(row)


def live_score(db: Session, match: Match, kickoff: datetime | None, now: datetime) -> LiveScore | None:
    """The live score in use, or None."""
    if match.home_goals is not None or (kickoff is not None and now < kickoff):
        return None
    live = stored_score(db, match.id)
    if live is not None and kickoff is not None and live.entered_at < kickoff:
        return None
    return live


def current_scores(db: Session, now: datetime) -> dict[int, tuple[int, int]]:
    """Match id -> goals so far, for every match with a live score in use."""
    rows: Iterable[Match] = db.scalars(select(Match).join(LiveScoreEntry, LiveScoreEntry.match_id == Match.id))
    out: dict[int, tuple[int, int]] = {}
    for match in rows:
        live = live_score(db, match, market_data.kickoff_for(db, match.oddspapi_fixture_id), now)
        if live is not None:
            out[match.id] = live.score
    return out


def odds_closed(db: Session, match: Match, now: datetime) -> bool:
    """Has it started, so that odds fetched now wouldn't be pre-match any more?"""
    kickoff = market_data.kickoff_for(db, match.oddspapi_fixture_id)
    if kickoff is not None:
        return now >= kickoff
    return live_score(db, match, None, now) is not None


def save(
    db: Session, match: Match, home_goals: int, away_goals: int, phase: Phase, minute: int | None,
    added_time: int, now: datetime,
) -> None:
    if match.home_goals is not None:
        raise LiveScoreError("This match already has a final score. Clear it on the Bet Slip first.")
    kickoff = market_data.kickoff_for(db, match.oddspapi_fixture_id)
    if kickoff is not None and now < kickoff:
        raise LiveScoreError("This match hasn't kicked off yet, according to the linked fixture.")
    db.merge(LiveScoreEntry(match_id=match.id, home_goals=home_goals, away_goals=away_goals, phase=phase,
                            minute=check_minute(phase, minute), added_time=added_time, entered_at=now))
    db.commit()


def clear(db: Session, match_id: int) -> None:
    """No commit: the final score is saved in the same step."""
    row = db.get(LiveScoreEntry, match_id)
    if row is not None:
        db.delete(row)
