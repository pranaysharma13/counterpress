"""Exposure: what every open bet pays in every way the remaining games can still go.

The idea in three steps:

1. Find what is still UNCERTAIN:
   - each match with no final score yet that an open bet has a score-based leg on, and
   - each unsettled custom yes/no EVENT. Custom legs on the same match with the same
     description ("Next corner: Arsenal", "next corner: arsenal ") are one event.
   Everything else (finished matches, settled events) is fixed at what really happened.

2. Shrink each uncertain match to a few MATCH SCENARIOS. We try every score from 0-0 to
   10-10 and settle every open leg on that match. Scores that give exactly the same leg
   results are the same scenario as far as our money is concerned, so we group them.
   ("Arsenal to win" on its own only has two scenarios: Arsenal win, or not.)

3. Combine: every match scenario x every yes/no of every event is one GLOBAL SCENARIO.
   For each one we settle every open bet with `bet_payout` and add up the profits.

HEDGE CANDIDATES (Milestone 5): `compute_exposure` can also take hypothetical legs that the
hedge optimizer is considering. They take part in the grouping (a "Draw" candidate splits
"Arsenal don't win" into "draw" and "Chelsea win") and get a result in every scenario, but
they're not bets: they never change any bet's profit. With no candidates, the output is
exactly what it was before (see tests/test_exposure_golden.py).

CURRENT SCORES (in-play): for a match that's under way, `compute_exposure` can take the score
right now. A final score can't be below it, so those scores are left out, which changes the
worst and best case too. A leg that's already decided simply gets the same result in every
scenario; its bet stays open until the final score is entered.

Pure logic: no database, no web. Settlement itself comes from `settlement.py`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from app.core.hedge import round_money
from app.core.settlement import LegResult, LegSpec, MatchOutcome, bet_payout, multiplier, settle_leg

MAX_GOALS = 10          # we try every score from 0 to MAX_GOALS goals per team
MAX_SCENARIOS = 10_000  # refuse to build a table bigger than this
MAX_EXAMPLES = 5        # example scores shown for each match scenario

YesNo = Literal["yes", "no"]
EventKey = tuple[int, str]  # (match id, normalized description)


class ExposureError(ValueError):
    """Raised when the exposure can't be calculated (too many scenarios, conflicting results)."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PortfolioLeg:
    id: int
    match_id: int
    match_label: str      # only used to name the match in error messages
    spec: LegSpec
    known: MatchOutcome   # the match's real final score (if any) and this leg's own custom_result


@dataclass(frozen=True)
class PortfolioBet:
    id: int
    stake_cents: int
    legs: tuple[PortfolioLeg, ...]


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchScenario:
    leg_results: dict[int, LegResult]              # leg id -> result, for every open leg on the match
    score_count: int                               # how many scores (0-0 .. 10-10) end up here
    example_scores: tuple[tuple[int, int], ...]    # up to MAX_EXAMPLES, most "typical" first
    scores: tuple[tuple[int, int], ...] = ()       # all of them, to add up their probabilities


@dataclass(frozen=True)
class UncertainMatch:
    match_id: int
    match_label: str
    leg_ids: tuple[int, ...]
    scenarios: tuple[MatchScenario, ...]


@dataclass(frozen=True)
class CustomEvent:
    key: EventKey
    match_id: int
    match_label: str
    description: str
    leg_ids: tuple[int, ...]
    result: YesNo | None  # None while nobody has said whether it happened (or while conflicting)
    conflicting: bool = False  # settled legs disagree: some say it happened, some say it didn't


@dataclass(frozen=True)
class Scenario:
    match_scenarios: tuple[int, ...]   # for each uncertain match, the index of its match scenario
    events: tuple[YesNo, ...]          # for each uncertain event, what happened
    bet_profit_cents: tuple[int, ...]  # one per open bet, in the same order as Exposure.bets
    total_cents: int                   # sum of bet_profit_cents, so a row always adds up exactly
    candidate_results: tuple[LegResult, ...] = ()  # one per hedge candidate (empty without any)


@dataclass(frozen=True)
class Exposure:
    bets: tuple[PortfolioBet, ...]     # the open bets
    open_stake_cents: int
    worst_case_cents: int | None       # None when there are no open bets
    best_case_cents: int | None
    scenario_count: int
    matches: tuple[UncertainMatch, ...]
    events: tuple[CustomEvent, ...]    # uncertain events only
    scenarios: tuple[Scenario, ...]    # worst first
    max_goals: int
    candidates: tuple[PortfolioLeg, ...] = ()  # hedge candidates, same order as candidate_results


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def event_key(match_id: int, description: str | None) -> EventKey:
    """Two custom legs are the same event when they're on the same match with the same
    description, ignoring case and surrounding spaces."""
    return (match_id, (description or "").strip().casefold())


def to_cents(amount: float) -> int:
    """Dollars -> whole cents, rounded the same way as everywhere else (`round_money`)."""
    return round(round_money(amount) * 100)


def typical_scores(max_goals: int = MAX_GOALS) -> list[tuple[int, int]]:
    """Every score up to max_goals each, most "typical" first: fewer goals, then closer games
    (0-0, 1-0, 0-1, 1-1, 2-0, 0-2, 2-1, 1-2, 3-0, ...).

    The order doesn't change any result. It just makes the first few example scores of each
    scenario the realistic ones (1-0, 2-0, 2-1) rather than 1-0, 2-0, ... 10-0.
    """
    scores = [(h, a) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    return sorted(scores, key=lambda s: (s[0] + s[1], abs(s[0] - s[1]), -s[0]))


# ---------------------------------------------------------------------------
# Step 1: custom events
# ---------------------------------------------------------------------------

def find_custom_events(
    bets: Sequence[PortfolioBet], extra_legs: Sequence[PortfolioLeg] = ()
) -> list[CustomEvent]:
    """Group every custom leg into events.

    If any leg of an event has a result, the whole event has that result (it's one real-world
    thing, so it can't have happened for one bet and not another). If settled legs disagree,
    the event is marked `conflicting` with no result. `compute_exposure` decides whether that
    matters: only when an open bet depends on it.

    `extra_legs` are hedge candidates: they join an event with the same key, or start a new one.
    """
    groups: dict[EventKey, list[PortfolioLeg]] = {}
    all_legs = [leg for bet in bets for leg in bet.legs] + list(extra_legs)
    for leg in all_legs:
        if leg.spec.market == "custom":
            groups.setdefault(event_key(leg.match_id, leg.spec.description), []).append(leg)

    events: list[CustomEvent] = []
    for key, legs in groups.items():
        first = legs[0]
        results = {leg.known.custom_result for leg in legs if leg.known.custom_result is not None}
        conflicting = len(results) > 1
        events.append(
            CustomEvent(
                key=key,
                match_id=first.match_id,
                match_label=first.match_label,
                description=first.spec.description or "",
                leg_ids=tuple(sorted(leg.id for leg in legs)),
                result=None if conflicting else next(iter(results), None),
                conflicting=conflicting,
            )
        )
    return sorted(events, key=lambda e: (e.match_id, e.leg_ids[0]))


# ---------------------------------------------------------------------------
# Step 2: match scenarios
# ---------------------------------------------------------------------------

def possible_final_scores(current: tuple[int, int] = (0, 0), max_goals: int = MAX_GOALS) -> list[tuple[int, int]]:
    """Every final score that can still happen from the current one, most "typical" first."""
    return [(h, a) for h, a in typical_scores(max_goals) if h >= current[0] and a >= current[1]]


def build_match_scenarios(
    match_id: int,
    match_label: str,
    legs: list[PortfolioLeg],
    max_goals: int = MAX_GOALS,
    current: tuple[int, int] = (0, 0),
) -> UncertainMatch:
    """Try every score that's still possible and group those that settle every leg the same way."""
    leg_ids = tuple(leg.id for leg in legs)
    groups: dict[tuple[LegResult, ...], list[tuple[int, int]]] = {}
    for home, away in possible_final_scores(current, max_goals):
        outcome = MatchOutcome(home_goals=home, away_goals=away)
        results: list[LegResult] = []
        for leg in legs:
            result = settle_leg(leg.spec, outcome)
            assert result is not None  # a score always settles a score-based leg
            results.append(result)
        groups.setdefault(tuple(results), []).append((home, away))

    scenarios = tuple(
        MatchScenario(
            leg_results=dict(zip(leg_ids, results)),
            score_count=len(scores),
            example_scores=tuple(scores[:MAX_EXAMPLES]),
            scores=tuple(scores),
        )
        for results, scores in groups.items()
    )
    return UncertainMatch(match_id, match_label, leg_ids, scenarios)


# ---------------------------------------------------------------------------
# What's already decided
# ---------------------------------------------------------------------------

def _known_results(
    bets: Sequence[PortfolioBet], events_by_key: Mapping[EventKey, CustomEvent]
) -> tuple[dict[int, LegResult | None], tuple[PortfolioBet, ...]]:
    """Every leg's result so far (None = still uncertain), and the bets that are still open."""

    def known_outcome(leg: PortfolioLeg) -> MatchOutcome:
        # A custom leg takes its event's result, which may come from another leg of the event.
        if leg.spec.market != "custom":
            return leg.known
        event = events_by_key[event_key(leg.match_id, leg.spec.description)]
        if event.conflicting:
            # No single answer for the event, so each leg keeps its own result. That's only
            # used to find out whether its bet is open; compute_exposure raises if it is.
            return leg.known
        return replace(leg.known, custom_result=event.result)

    fixed: dict[int, LegResult | None] = {
        leg.id: settle_leg(leg.spec, known_outcome(leg)) for bet in bets for leg in bet.legs
    }
    open_bets = tuple(
        bet for bet in bets
        if bet_payout(bet.stake_cents / 100, [(leg.spec.odds, fixed[leg.id]) for leg in bet.legs]) is None
    )
    return fixed, open_bets


def open_bets_with_results(
    bets: Sequence[PortfolioBet],
) -> tuple[tuple[PortfolioBet, ...], dict[int, LegResult | None]]:
    """The open bets, and each leg's result so far. Same rules as compute_exposure, but without
    building any scenarios (so it can't hit the scenario cap)."""
    events_by_key = {e.key: e for e in find_custom_events(bets)}
    fixed, open_bets = _known_results(bets, events_by_key)
    return open_bets, fixed


def _refuse_decided_candidate(number: int, c: PortfolioLeg, current: tuple[int, int], max_goals: int) -> None:
    """A bet that can't lose any more looks like free money to the optimizer, and one that can't
    win any more is money thrown away. The typed odds can't be on offer for either."""
    returns: list[float] = []
    for home, away in possible_final_scores(current, max_goals):
        result = settle_leg(c.spec, MatchOutcome(home_goals=home, away_goals=away))
        assert result is not None  # a score always settles a score-based leg
        returns.append(multiplier(result, c.spec.odds))
    # A multiplier of 1 is the stake back: below 1 loses something, above 1 wins something.
    if min(returns) >= 1:
        why = "can no longer lose"
    elif max(returns) <= 1:
        why = "can no longer win"
    else:
        return
    raise ExposureError(
        f"Candidate {number} ({c.match_label}) is already decided at {current[0]}-{current[1]}: it {why}. "
        "Remove it, or correct the score."
    )


# ---------------------------------------------------------------------------
# Step 3: put it all together
# ---------------------------------------------------------------------------

def compute_exposure(
    bets: Sequence[PortfolioBet],
    max_goals: int = MAX_GOALS,
    max_scenarios: int = MAX_SCENARIOS,
    candidates: Sequence[PortfolioLeg] = (),
    current_scores: Mapping[int, tuple[int, int]] | None = None,
) -> Exposure:
    """Profit/loss of all open bets in every distinct scenario, worst first.

    `bets` can include settled bets: they're filtered out here, because whether a bet is
    still open depends on settlement (a parlay with one lost leg is settled already).

    `candidates` are hypothetical single legs (hedges being considered). Give them ids that
    no real leg uses (the optimizer uses -1, -2, ...).

    `current_scores` (match id -> goals so far) is for matches under way: see the module docstring.
    """
    candidates = tuple(candidates)
    current_scores = current_scores or {}
    candidate_ids = {c.id for c in candidates}
    real_ids = {leg.id for bet in bets for leg in bet.legs}
    if len(candidate_ids) != len(candidates) or candidate_ids & real_ids:
        raise ValueError("Candidate leg ids must be unique and different from every real leg id.")

    all_events = find_custom_events(bets, candidates)
    events_by_key = {e.key: e for e in all_events}
    fixed, open_bets = _known_results(bets, events_by_key)
    # Candidates count as "open" legs: they're bets you could still place.
    open_leg_ids = {leg.id for bet in open_bets for leg in bet.legs} | candidate_ids

    # You can't hedge on something that has already happened.
    for number, c in enumerate(candidates, start=1):
        if c.spec.market != "custom" and c.known.has_score:
            raise ExposureError(f"{c.match_label} already has a final score, so there's nothing left to hedge on it.")
        if c.spec.market != "custom" and c.match_id in current_scores:
            _refuse_decided_candidate(number, c, current_scores[c.match_id], max_goals)
        event = events_by_key.get(event_key(c.match_id, c.spec.description))
        if c.spec.market == "custom" and event is not None and event.result is not None:
            raise ExposureError(
                f'The custom event "{event.description}" ({event.match_label}) is already settled, '
                "so there's nothing left to hedge on it."
            )

    # A conflict only matters if an open bet (or a candidate) has a leg on that event. Old
    # conflicts between settled bets can't change the exposure, so they're ignored.
    for e in all_events:
        if e.conflicting and any(i in open_leg_ids for i in e.leg_ids):
            raise ExposureError(
                f'The custom event "{e.description}" ({e.match_label}) is marked as both '
                "happened and didn't happen on different bets. Set its result again on the Bet Slip "
                "so every bet agrees."
            )

    open_stake_cents = sum(bet.stake_cents for bet in open_bets)
    if not open_bets:
        return Exposure((), 0, None, None, 0, (), (), (), max_goals, candidates)

    # --- the uncertain dimensions -------------------------------------------------

    score_legs_by_match: dict[int, list[PortfolioLeg]] = {}
    labels: dict[int, str] = {}
    for bet in open_bets:
        for leg in bet.legs:
            if leg.spec.market != "custom" and fixed[leg.id] is None:
                score_legs_by_match.setdefault(leg.match_id, []).append(leg)
                labels[leg.match_id] = leg.match_label
    # Candidates go after the real legs, so without candidates nothing changes.
    for c in candidates:
        if c.spec.market != "custom":
            score_legs_by_match.setdefault(c.match_id, []).append(c)
            labels[c.match_id] = c.match_label
    matches = tuple(
        build_match_scenarios(match_id, labels[match_id], legs, max_goals, current_scores.get(match_id, (0, 0)))
        for match_id, legs in sorted(score_legs_by_match.items())
    )

    # Only events that an open bet (or a candidate) still depends on; list only those legs.
    events = tuple(
        replace(e, leg_ids=tuple(i for i in e.leg_ids if i in open_leg_ids))
        for e in all_events
        if e.result is None and not e.conflicting and any(i in open_leg_ids for i in e.leg_ids)
    )

    # Count before building anything, so a huge table fails fast instead of hanging.
    scenario_count = math.prod(len(m.scenarios) for m in matches) * 2 ** len(events)
    if scenario_count > max_scenarios:
        raise ExposureError(
            f"There are {scenario_count:,} possible scenarios, more than the limit of {max_scenarios:,}. "
            "Enter some final scores or custom results, or close some bets, to bring it down."
        )

    # --- every combination ---------------------------------------------------------
    match_position = {m.match_id: i for i, m in enumerate(matches)}
    event_position = {e.key: i for i, e in enumerate(events)}

    scenarios: list[Scenario] = []
    for match_choice in itertools.product(*(range(len(m.scenarios)) for m in matches)):
        for event_choice in itertools.product(("yes", "no"), repeat=len(events)):

            def leg_result(leg: PortfolioLeg) -> LegResult:
                known = fixed.get(leg.id)  # candidates aren't in `fixed`: they're never settled
                if known is not None:
                    return known
                if leg.spec.market == "custom":
                    happened = event_choice[event_position[event_key(leg.match_id, leg.spec.description)]]
                    result = settle_leg(leg.spec, MatchOutcome(custom_result=happened))
                    assert result is not None
                    return result
                i = match_position[leg.match_id]
                return matches[i].scenarios[match_choice[i]].leg_results[leg.id]

            profits: list[int] = []
            for bet in open_bets:
                stake = bet.stake_cents / 100
                payout = bet_payout(stake, [(leg.spec.odds, leg_result(leg)) for leg in bet.legs])
                assert payout is not None  # every leg has a result in a scenario
                # Round each bet first, then add cents, so the row's total matches what's shown.
                profits.append(to_cents(payout - stake))

            hedges = tuple(leg_result(c) for c in candidates)
            scenarios.append(Scenario(match_choice, event_choice, tuple(profits), sum(profits), hedges))

    # Ties are broken by the scenario itself, so the order never changes between requests.
    scenarios.sort(key=lambda s: (s.total_cents, s.match_scenarios, s.events))

    return Exposure(
        bets=open_bets,
        open_stake_cents=open_stake_cents,
        worst_case_cents=scenarios[0].total_cents,
        best_case_cents=scenarios[-1].total_cents,
        scenario_count=len(scenarios),
        matches=matches,
        events=events,
        scenarios=tuple(scenarios),
        max_goals=max_goals,
        candidates=candidates,
    )
