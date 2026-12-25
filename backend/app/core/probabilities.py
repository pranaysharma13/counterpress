"""Put probabilities on the exposure scenarios, and sum them up.

A scenario (see portfolio.py) says which group of scores each match ends in, and yes/no for
each custom event. Its probability is a product:

    P(scenario) = product over matches of P(the match ends in one of the group's scores)
                x product over events of P(yes) or 1 - P(yes)

This assumes matches and events are INDEPENDENT of each other. For different matches that's
reasonable. For an event on the same match ("Arsenal win the next corner") it's a
simplification, so the pages say so.

These are PRE-MATCH probabilities: once a match kicks off they're simply wrong, so
`kickoff_status` decides whether they may still be used.

Pure logic: no database, no web.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import numpy as np

from app.core.portfolio import EventKey, Exposure

DEFAULT_EVENT_PROBABILITY = 0.5
MAX_BARS = 20

KickoffStatus = Literal["upcoming", "started", "unknown_today"]


def kickoff_status(kickoff: datetime | None, match_date: date, now: datetime, today: date) -> KickoffStatus:
    """Has the match started?

    An exact kick-off time is a moment, the same everywhere, so it's compared with `now` (UTC).
    Without one we only have the date the user typed. They typed it from their own calendar, so
    it's compared with `today`, the user's LOCAL date: in Arizona, UTC is already on tomorrow's
    date from 5 pm. An earlier day has started; today might have, which only the user can tell.
    """
    if kickoff is not None:
        return "started" if now >= kickoff else "upcoming"
    if match_date < today:
        return "started"
    return "unknown_today" if match_date == today else "upcoming"


def scenario_probabilities(
    exposure: Exposure,
    score_probs: Mapping[int, np.ndarray],       # match id -> table of final-score probabilities
    event_probs: Mapping[EventKey, float],       # event -> P(yes)
) -> np.ndarray:
    """One probability per scenario, in the same order as `exposure.scenarios`."""
    by_match: list[list[float]] = []
    for match in exposure.matches:
        table = score_probs[match.match_id]
        if table.shape != (exposure.max_goals + 1, exposure.max_goals + 1):
            raise ValueError("The score table must cover the same scores as the scenarios.")
        by_match.append([sum(float(table[h, a]) for h, a in s.scores) for s in match.scenarios])
    yes = [event_probs[e.key] for e in exposure.events]

    return np.array([
        math.prod(by_match[i][choice] for i, choice in enumerate(s.match_scenarios))
        * math.prod(p if happened == "yes" else 1 - p for p, happened in zip(yes, s.events))
        for s in exposure.scenarios
    ])


def expected_cents(totals: Sequence[int], probs: np.ndarray) -> float:
    """The average profit if this could be played out many times."""
    return float(np.dot(np.asarray(totals, dtype=float), probs))


def chance_above(totals: Sequence[int], probs: np.ndarray, cents: int) -> float:
    return _chance(probs, np.asarray(totals) > cents)


def chance_below(totals: Sequence[int], probs: np.ndarray, cents: int) -> float:
    return _chance(probs, np.asarray(totals) < cents)


def _chance(probs: np.ndarray, mask: np.ndarray) -> float:
    return min(1.0, max(0.0, float(probs[mask].sum())))  # rounding could give 1.0000000000000002


# ---------------------------------------------------------------------------
# Distribution chart
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bar:
    low_cents: int              # the slice of the axis this bar covers
    high_cents: int
    probability: float
    min_total: int | None       # the actual totals inside it (None = empty)
    max_total: int | None


def _bar_width(losses: int, gains: int, max_bars: int) -> int:
    """The smallest round width (1, 2, 5, 10, 20, 50 ... cents) that needs at most max_bars."""
    scale = 1
    while True:
        for step in (1, 2, 5):
            width = step * scale
            if math.ceil(losses / width) + math.ceil(gains / width) <= max_bars:
                return width
        scale *= 10


def distribution(totals: Sequence[int], probs: np.ndarray, max_bars: int = MAX_BARS) -> tuple[Bar, ...]:
    """Bars of equal width along the profit axis, always with an edge at $0, so no bar mixes
    winning with losing. Breaking even exactly gets its own zero-width bar.

    Losses go in [-2w, -w), [-w, 0) and profits in (0, w], (w, 2w]. Empty bars are kept so
    the axis stays to scale.
    """
    if len(totals) == 0:
        return ()
    losses, gains = max(0, -min(totals)), max(0, max(totals))
    width = _bar_width(losses, gains, max_bars)

    # Slot 0 is break-even, 1, 2, ... are profits and -1, -2, ... are losses.
    groups: dict[int, list[tuple[int, float]]] = {}
    for total, p in zip(totals, probs):
        slot = 0 if total == 0 else int(math.copysign((abs(total) - 1) // width + 1, total))
        groups.setdefault(slot, []).append((total, float(p)))

    bars: list[Bar] = []
    for slot in range(min(groups), max(groups) + 1):
        inside = groups.get(slot, [])
        if slot == 0 and not inside:
            continue
        low = slot * width if slot <= 0 else (slot - 1) * width
        high = low if slot == 0 else low + width
        values = [t for t, _ in inside]
        bars.append(Bar(low, high, sum(p for _, p in inside), min(values, default=None), max(values, default=None)))
    return tuple(bars)
