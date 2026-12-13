"""Parsing OddsPapi odds into our markets: best price (your books), Pinnacle, fair price, edge."""

from datetime import datetime, timezone

import pytest

from app.core import markets as mk
from app.core.settlement import LegSpec
from tests import oddspapi_shapes as S

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
DEFS = mk.select_definitions(S.MARKETS)


def view(views, kind, line=None):
    return next(v for v in views if v.kind == kind and (line is None or v.line == line))


def outcome(v, selection):
    return next(o for o in v.outcomes if o.selection == selection)


def parse(raw, mine=("bookA", "bookB")):
    return mk.parse_odds(mk.trim_odds(raw, DEFS), DEFS, mine)


# --- definitions ---------------------------------------------------------------------

def test_select_definitions_keeps_only_our_four_full_time_markets():
    assert sorted(DEFS) == [101, 9010, 9020, 9030]
    assert DEFS[101].outcomes == {101: "home", 102: "draw", 103: "away"}
    assert (DEFS[9010].kind, DEFS[9010].line) == ("over_under", 2.5)
    assert (DEFS[9020].kind, DEFS[9020].line) == ("handicap", -0.25)
    assert DEFS[9030].outcomes == {9030: "yes", 9031: "no"}


def test_definitions_round_trip_through_json():
    assert mk.definitions_from_json(mk.definitions_to_json(DEFS)) == DEFS


def test_trim_keeps_only_our_markets_and_the_flags():
    trimmed = mk.trim_odds(S.standard_odds(), DEFS)
    assert set(trimmed["bookmakerOdds"]["pinnacle"]["markets"]) == {"101", "9010", "9020", "9030"}
    assert set(trimmed["bookmakerOdds"]["pinnacle"]) == {"bookmakerIsActive", "suspended", "markets"}


# --- best price, fair price, edge --------------------------------------------------------

def test_best_price_fair_price_and_edge():
    v = view(parse(S.standard_odds()), "match_result")
    home = outcome(v, "home")
    assert (home.best.bookmaker, home.best.price) == ("bookA", 2.10)
    assert home.pinnacle.price == 2.00
    # Pinnacle 2.00 / 3.60 / 4.00 -> fair probabilities 0.48649 / 0.27027 / 0.24324.
    assert home.fair_prob == pytest.approx(0.5 / (0.5 + 1 / 3.6 + 0.25))
    assert home.fair_price == pytest.approx(1 / home.fair_prob)
    assert home.best_edge == pytest.approx(2.10 * home.fair_prob - 1)   # +2.16%
    assert sum(o.fair_prob for o in v.outcomes) == pytest.approx(1.0)
    draw = outcome(v, "draw")
    assert (draw.best.bookmaker, draw.best.price) == ("bookB", 3.75)


def test_best_price_ignores_books_you_did_not_pick():
    # bookC has 2.50 on the home win, the best of all, but you can't bet there.
    home = outcome(view(parse(S.standard_odds(), mine=("bookA", "bookB")), "match_result"), "home")
    assert home.best.bookmaker == "bookA" and home.best.price == 2.10
    # Once you pick it, it wins.
    home = outcome(view(parse(S.standard_odds(), mine=("bookA", "bookC")), "match_result"), "home")
    assert home.best.bookmaker == "bookC"


def test_pinnacle_counts_for_best_price_only_if_picked():
    raw = S.odds({"pinnacle": S.book({101: S.market({101: S.price(2.30), 102: S.price(3.4), 103: S.price(3.5)})}),
                  "bookA": S.book({101: S.market({101: S.price(2.10), 102: S.price(3.3), 103: S.price(3.4)})})})
    home = outcome(view(parse(raw, mine=("bookA",)), "match_result"), "home")
    assert home.best.bookmaker == "bookA" and home.fair_price is not None  # Pinnacle still gives the fair price
    home = outcome(view(parse(raw, mine=("bookA", "pinnacle")), "match_result"), "home")
    assert home.best.bookmaker == "pinnacle"


def test_no_bookmakers_chosen_means_no_best_price_but_fair_still_shown():
    v = view(parse(S.standard_odds(), mine=()), "match_result")
    assert all(o.best is None and o.best_edge is None for o in v.outcomes)
    assert all(o.fair_price is not None for o in v.outcomes)


def test_missing_pinnacle_means_no_fair_price():
    raw = S.standard_odds()
    del raw["bookmakerOdds"]["pinnacle"]
    v = view(parse(raw), "match_result")
    home = outcome(v, "home")
    assert home.best.price == 2.10            # best prices are still shown
    assert home.pinnacle is None and home.fair_price is None and home.best_edge is None


def test_pinnacle_with_one_inactive_outcome_gives_no_fair_price():
    raw = S.standard_odds()
    raw["bookmakerOdds"]["pinnacle"]["markets"]["101"]["outcomes"]["102"] = S.price(3.60, active=False)
    v = view(parse(raw), "match_result")
    assert all(o.fair_price is None for o in v.outcomes)
    assert outcome(v, "home").pinnacle.price == 2.00   # the active Pinnacle prices are still shown


# --- handicaps (home line; away is flipped) -----------------------------------------------------

def test_handicap_lines_are_home_side():
    v = view(parse(S.standard_odds()), "handicap")
    assert v.line == -0.25
    assert outcome(v, "home").line == -0.25
    assert outcome(v, "away").line == 0.25
    assert outcome(v, "away").best.price == 1.95


def test_handicap_legs_map_to_the_right_side():
    views = parse(S.standard_odds())
    away_plus = mk.leg_edge(LegSpec("handicap", "away", 2.10, 0.25), views)
    assert away_plus is not None and away_plus.outcome.selection == "away"
    # Pinnacle 1.85 / 2.02 -> fair away probability; your 2.10 x that - 1.
    fair_away = (1 / 2.02) / (1 / 1.85 + 1 / 2.02)
    assert away_plus.edge == pytest.approx(2.10 * fair_away - 1)
    assert mk.leg_edge(LegSpec("handicap", "home", 1.9, -0.25), views).outcome.selection == "home"
    assert mk.leg_edge(LegSpec("handicap", "home", 1.9, 0.25), views) is None   # no such line here


def test_other_leg_markets():
    views = parse(S.standard_odds())
    assert mk.leg_edge(LegSpec("over_under", "under", 2.0, 2.5), views).outcome.best.price == 1.85
    assert mk.leg_edge(LegSpec("btts", "no", 2.0), views).outcome.best.bookmaker == "bookB"
    assert mk.leg_edge(LegSpec("match_result", "draw", 3.5), views) is not None
    assert mk.leg_edge(LegSpec("correct_score", "1-0", 7.0), views) is None
    assert mk.leg_edge(LegSpec("over_under", "over", 2.0, 3.5), views) is None


# --- what doesn't count as a price ----------------------------------------------------------------

@pytest.mark.parametrize("make_bad", [
    lambda: S.book({101: S.market({101: S.price(9.0), 102: S.price(9.0), 103: S.price(9.0)})}, suspended=True),
    lambda: S.book({101: S.market({101: S.price(9.0), 102: S.price(9.0), 103: S.price(9.0)})}, active=False),
    lambda: S.book({101: S.market({101: S.price(9.0), 102: S.price(9.0), 103: S.price(9.0)}, active=False)}),
    lambda: S.book({101: S.market({101: S.price(9.0, active=False), 102: S.price(9.0, active=False), 103: S.price(9.0, active=False)})}),
    lambda: S.book({101: S.market({101: S.price(9.0, exchange=True), 102: S.price(9.0, exchange=True), 103: S.price(9.0, exchange=True)})}),
    lambda: S.book({101: S.market({101: S.price(1.0), 102: S.price(0.5), 103: S.price(1.0)})}),
])
def test_unusable_prices_are_skipped(make_bad):
    raw = S.standard_odds()
    raw["bookmakerOdds"]["bookBad"] = make_bad()
    home = outcome(view(parse(raw, mine=("bookA", "bookBad")), "match_result"), "home")
    assert home.best.bookmaker == "bookA"


def test_book_without_flags_counts_as_active():
    raw = S.standard_odds()
    raw["bookmakerOdds"]["bookNoFlags"] = S.book({101: S.market({101: S.price(2.40), 102: S.price(3), 103: S.price(3)})},
                                                active=None, suspended=None)
    home = outcome(view(parse(raw, mine=("bookA", "bookNoFlags")), "match_result"), "home")
    assert home.best.bookmaker == "bookNoFlags"


def test_old_prices_are_shown_and_flagged_not_hidden():
    raw = S.standard_odds()
    raw["bookmakerOdds"]["bookOld"] = S.book({101: S.market({101: S.price(2.45, changed=S.OLD), 102: S.price(3), 103: S.price(3)})})
    home = outcome(view(parse(raw, mine=("bookA", "bookOld")), "match_result"), "home")
    assert home.best.bookmaker == "bookOld"           # still the best price
    assert home.best.is_stale(NOW)                    # but flagged
    assert home.best.hours_since_change(NOW) == pytest.approx(76.0)
    fresh = outcome(view(parse(raw), "match_result"), "draw").best
    assert not fresh.is_stale(NOW) and fresh.hours_since_change(NOW) == pytest.approx(1.0)


def test_ties_go_to_the_first_bookmaker_name():
    raw = S.odds({"zeta": S.book({101: S.market({101: S.price(2.2), 102: S.price(3), 103: S.price(3)})}),
                  "alpha": S.book({101: S.market({101: S.price(2.2), 102: S.price(3), 103: S.price(3)})})})
    home = outcome(view(parse(raw, mine=("zeta", "alpha")), "match_result"), "home")
    assert home.best.bookmaker == "alpha"
