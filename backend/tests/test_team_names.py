"""Matching typed team names to the model's names. Only names here, no results."""

import pytest

from app.core.team_names import normalize, suggest_match, suggest_team

ENGLAND = ["Arsenal", "Brighton", "Leeds", "Man City", "Man United", "Newcastle", "Nott'm Forest", "Tottenham"]
SPAIN = ["Alaves", "Ath Bilbao", "Ath Madrid", "Betis", "Espanol", "La Coruna", "Real Madrid", "Sociedad"]
ITALY = ["Inter", "Juventus", "Milan", "Roma"]
GERMANY = ["Bayern Munich", "Dortmund", "FC Koln", "Leverkusen", "M'gladbach", "RB Leipzig"]
FRANCE = ["Le Mans", "Lyon", "Marseille", "Paris FC", "Paris SG", "Rennes"]


@pytest.mark.parametrize("typed, teams, expected", [
    # The three that plain difflib gets wrong.
    ("Leeds United", ENGLAND, "Leeds"),
    ("Inter Milan", ITALY, "Inter"),
    ("Olympique Lyonnais", FRANCE, "Lyon"),
    ("Manchester United", ENGLAND, "Man United"),
    ("Manchester City", ENGLAND, "Man City"),
    ("Man Utd", ENGLAND, "Man United"),
    ("Newcastle United", ENGLAND, "Newcastle"),
    ("Nottingham Forest", ENGLAND, "Nott'm Forest"),
    ("Brighton & Hove Albion", ENGLAND, "Brighton"),
    ("Spurs", ENGLAND, "Tottenham"),
    ("Atlético de Madrid", SPAIN, "Ath Madrid"),
    ("Athletic Club", SPAIN, "Ath Bilbao"),
    ("Real Sociedad", SPAIN, "Sociedad"),
    ("Deportivo Alavés", SPAIN, "Alaves"),
    ("AC Milan", ITALY, "Milan"),
    ("1. FC Köln", GERMANY, "FC Koln"),
    ("Borussia Mönchengladbach", GERMANY, "M'gladbach"),
    ("Paris Saint-Germain", FRANCE, "Paris SG"),
    ("Paris FC", FRANCE, "Paris FC"),
])
def test_common_names(typed, teams, expected):
    found = suggest_team(typed, teams)
    assert found is not None and found[0] == expected


def test_an_unknown_team_gets_no_suggestion():
    assert suggest_team("Grasshoppers", ENGLAND) is None
    assert suggest_team("Arsenal", []) is None


def test_the_league_is_the_one_both_names_fit():
    leagues = {"E0": ENGLAND, "SP1": SPAIN, "I1": ITALY}
    found = suggest_match("Inter Milan", "AC Milan", leagues)
    assert found is not None and (found.league, found.home, found.away) == ("I1", "Inter", "Milan")
    # A Champions League match fits no single league.
    assert suggest_match("Real Madrid", "Manchester City", leagues) is None


def test_normalize():
    assert normalize("  Atlético  de-Madrid ") == "atletico de madrid"
