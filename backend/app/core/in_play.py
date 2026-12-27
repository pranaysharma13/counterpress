"""In-play probabilities: the final score of a match that is already under way.

You enter the current score and minute. Before kick-off we expected `lam` home goals and `mu`
away goals over the whole match. If a share `s` of a match's goals is usually still to come,

    remaining home goals ~ Poisson(lam * s)
    remaining away goals ~ Poisson(mu * s)
    final score = current score + remaining goals

THE SHARE STILL TO COME. Goals are treated as evenly spread within each half, but the second
half has more of them, so each half gets its own share (`first_half_share`, about 0.45):

    first half, m minutes played:   s = share * (48 - m) / 48 + (1 - share)
    half-time:                      s = 1 - share
    second half, m on the clock:    s = (1 - share) * (45 + added - (m - 45)) / (45 + added)

WHO IS AHEAD. That gives both teams their normal scoring rate whatever the score. In past seasons
trailing teams scored more than that after half-time, and level teams and leaders less. So an
adjustment multiplies each team's remaining goals by a number for its lead now
(`lead_multipliers`). It is switched on (`ADJUST_FOR_LEAD`), because it passed the backtest's exam
under a rule fixed beforehand. The exam tested it at half-time only: other minutes are an
assumption, and leading teams may still be somewhat overrated.

WHAT IT DOESN'T KNOW: red cards or injuries. It covers 90 minutes plus added time, not extra time.

FRESHNESS. The minute stays as entered: it doesn't tick, because a goal may have gone in since.
So an entry gets old quickly. First it gets a warning, then it's too old to use.

Pure logic: no database, no web.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

from app.core.goals_model import MAX_GOALS, MatchResult, ScoreMatrix, score_matrix

Phase = Literal["first_half", "half_time", "second_half"]
Freshness = Literal["fresh", "aging", "expired"]

HALF = 45
FIRST_HALF_ADDED = 3          # assumed: first halves usually run a few minutes over
DEFAULT_ADDED_TIME = 5        # second half, unless the user says otherwise
MAX_FIRST_HALF_ADDED = 15
MAX_ADDED_TIME = 30

DEFAULT_FIRST_HALF_SHARE = 0.45
# Below this many goals the measured share is mostly luck (give or take 2 points at 500).
MIN_GOALS_FOR_SHARE = 500

# The one switch for the adjustment, for both sources. On since the exam's conclusion was "turn on"
# (see Results in the README). The backtest never reads it.
ADJUST_FOR_LEAD = True

# A team's lead now (-2 = behind by two or more) -> what its remaining goals are multiplied by.
# These are actual / predicted second-half goals by half-time lead, measured by
# `python -m scripts.backtest second-half` on 2019/20-2021/22 in five leagues, with the expected
# goals taken from Pinnacle's closing odds. Changing them after an exam run is refused.
LEAD_MULTIPLIERS = {-2: 1.13, -1: 1.08, 0: 0.94, 1: 0.91, 2: 0.96}
# They were measured at half-time only. Before that they are phased in along a straight line that
# reaches full effect at this minute, the end of the first half: a goal in the 5th minute says
# less about who will push and who will sit back.
FULL_EFFECT_MINUTE = HALF + FIRST_HALF_ADDED

WARN_AFTER = timedelta(minutes=3)
HIDE_AFTER = timedelta(minutes=10)
# Late on, the clock itself decides matches: a 1-0 lead gets much safer in 10 minutes, so an old
# entry is wrong sooner even if nobody scored.
LATE_FROM_MINUTE = 75
HIDE_AFTER_LATE = timedelta(minutes=5)
# Nothing happens at half-time, so an entry stays right for longer.
HALF_TIME_WARN_AFTER = timedelta(minutes=15)
HALF_TIME_HIDE_AFTER = timedelta(minutes=20)


class LiveScoreError(ValueError):
    """The entry makes no sense (e.g. minute 30 of the second half). The API answers 422."""


@dataclass(frozen=True)
class LiveScore:
    home_goals: int
    away_goals: int
    phase: Phase            # 45+2 and the 47th minute are both "47", so the minute isn't enough
    minute: int | None      # minutes on the clock: 45+2 -> 47, 90+3 -> 93. None at half-time
    added_time: int         # expected added time at the end of the second half
    entered_at: datetime

    @property
    def score(self) -> tuple[int, int]:
        return self.home_goals, self.away_goals

    @property
    def score_text(self) -> str:
        return f"{self.home_goals}-{self.away_goals}"


def check_minute(phase: Phase, minute: int | None) -> int | None:
    """The minute to store, or LiveScoreError if it can't belong to that phase."""
    if phase == "half_time":
        return None
    if minute is None:
        raise LiveScoreError("Enter the minute.")
    if phase == "first_half" and not 0 <= minute <= HALF + MAX_FIRST_HALF_ADDED:
        raise LiveScoreError(f"A first-half minute goes from 0 to 45+{MAX_FIRST_HALF_ADDED}.")
    if phase == "second_half" and not HALF <= minute <= 2 * HALF + MAX_ADDED_TIME:
        raise LiveScoreError(f"A second-half minute goes from 45 to 90+{MAX_ADDED_TIME}.")
    return minute


# ---------------------------------------------------------------------------
# How much of the match is left
# ---------------------------------------------------------------------------

def goals_still_to_come(live: LiveScore, first_half_share: float = DEFAULT_FIRST_HALF_SHARE) -> float:
    """The share of a match's goals that is usually still to come (1 at kick-off)."""
    second_half_share = 1 - first_half_share
    if live.phase == "half_time":
        return second_half_share
    assert live.minute is not None  # check_minute
    if live.phase == "first_half":
        length = HALF + FIRST_HALF_ADDED
        left = max(0, length - live.minute)
        return first_half_share * left / length + second_half_share
    length = HALF + live.added_time
    # Never less than a minute: the referee hasn't blown the whistle, so a goal is still possible.
    left = max(1, length - (live.minute - HALF))
    return second_half_share * left / length


def measure_first_half_share(matches: Iterable[MatchResult]) -> float | None:
    """The share of all goals scored before half-time, or None with too few goals to tell.

    Every season counts the same. Recent seasons alone would be noisier, and the share barely
    changes from year to year.
    """
    first = total = 0
    for m in matches:
        if m.first_half_goals is not None:
            first += m.first_half_goals
            total += m.home_goals + m.away_goals
    return first / total if total >= MIN_GOALS_FOR_SHARE else None


# ---------------------------------------------------------------------------
# Who is ahead
# ---------------------------------------------------------------------------

def lead_multipliers(live: LiveScore, adjust: bool) -> tuple[float, float]:
    """What the (home, away) remaining goals are multiplied by. Exactly 1 without the adjustment.

    `adjust` has no default, here or in `in_play_score_matrix`: the app passes ADJUST_FOR_LEAD,
    while the backtest compares both, so its results can't depend on the app's switch.
    """
    if not adjust:
        return 1.0, 1.0
    progress = 1.0
    if live.phase == "first_half":
        assert live.minute is not None  # check_minute
        progress = min(1.0, live.minute / FULL_EFFECT_MINUTE)
    lead = live.home_goals - live.away_goals

    def multiplier(own_lead: int) -> float:
        full = LEAD_MULTIPLIERS[max(min(LEAD_MULTIPLIERS), min(max(LEAD_MULTIPLIERS), own_lead))]
        return 1 + (full - 1) * progress

    return multiplier(lead), multiplier(-lead)


def adjustment_settings() -> dict[str, Any]:
    """Everything the adjustment consists of, as JSON, for the exam's lock. Not the switch:
    turning it on or off doesn't change what the exam measured."""
    return {
        "multipliers": {str(lead): m for lead, m in LEAD_MULTIPLIERS.items()},
        "phase_in": {"shape": "linear", "from_minute": 0, "full_effect_minute": FULL_EFFECT_MINUTE},
    }


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def in_play_score_matrix(
    lam: float, mu: float, live: LiveScore, share_left: float, *, adjust: bool, max_goals: int = MAX_GOALS
) -> ScoreMatrix:
    """The probability of every FINAL score, given the score now.

    `lam` and `mu` are the pre-match expected goals. rho is 0 on purpose: Dixon-Coles corrects
    final scores of whole matches counted from 0-0 (too few 0-0 and 1-1 draws). It says nothing
    about the goals added to, say, 2-1 after the 60th minute.
    """
    # At most this many more goals fit in the table, for either team.
    room = max(1, max_goals - min(live.score))
    home, away = lead_multipliers(live, adjust)
    more = score_matrix(lam * share_left * home, mu * share_left * away, rho=0.0, max_goals=room)
    # score_matrix rescales to sum to 1; undo that to know the true probabilities.
    more_probs = more.probs * (1 - more.tail_mass)

    h, a = live.score
    probs = np.zeros((max_goals + 1, max_goals + 1))
    probs[h:, a:] = more_probs[: max_goals + 1 - h, : max_goals + 1 - a]
    inside = float(probs.sum())
    return ScoreMatrix(probs=probs / inside, tail_mass=max(0.0, 1 - inside))


# ---------------------------------------------------------------------------
# Freshness
# ---------------------------------------------------------------------------

def limits(live: LiveScore) -> tuple[timedelta, timedelta]:
    """(warn after, hide the probabilities after). The entered minute decides, not the time now."""
    if live.phase == "half_time":
        return HALF_TIME_WARN_AFTER, HALF_TIME_HIDE_AFTER
    if live.phase == "second_half" and live.minute is not None and live.minute >= LATE_FROM_MINUTE:
        return WARN_AFTER, HIDE_AFTER_LATE
    return WARN_AFTER, HIDE_AFTER


def age(live: LiveScore, now: datetime) -> timedelta:
    return max(timedelta(0), now - live.entered_at)


def freshness(live: LiveScore, now: datetime) -> Freshness:
    warn, hide = limits(live)
    old = age(live, now)
    return "expired" if old >= hide else "aging" if old >= warn else "fresh"


def until_next_limit(live: LiveScore, now: datetime) -> timedelta | None:
    """How long until `freshness` changes (None once expired), so an open page can update itself."""
    old = age(live, now)
    return next((limit - old for limit in limits(live) if old < limit), None)
