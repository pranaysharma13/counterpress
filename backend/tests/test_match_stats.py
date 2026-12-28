"""Checking the match statistics. Small made-up files only: invented teams and numbers."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.core.match_stats import STAT_COLUMNS, STATS, StatsRow, jumps, other_statistics, read_number, season_stats
from app.data.match_stats_data import read_stats
from scripts import check_match_stats

NORMAL = dict(HS=12, AS=10, HST=5, AST=4, HC=6, AC=4, HF=11, AF=12, HY=2, AY=2, HR=0, AR=0)


def write(folder, season, rows, league="E0", without=(), extra=()):
    """One file; each row is a dict of the cells that differ from a normal match."""
    columns = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
               *(c for c in STAT_COLUMNS if c not in without), "B365H", *extra]
    normal = {"Div": league, "Date": "15/08/2020", "HomeTeam": "Reds", "AwayTeam": "Blues", "FTHG": 1, "FTAG": 1,
              "FTR": "D", "HTHG": 0, "HTAG": 0, "HTR": "D", "B365H": 2.1, **NORMAL}
    path = folder / season / f"{league}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([",".join(columns), *(",".join(str({**normal, **r}.get(c, "")) for c in columns) for r in rows)]) + "\n")
    return path


def stats_of(path, season="2021", use_goals=True):
    return season_stats(read_stats(path, season)[1], use_goals=use_goals)


@pytest.mark.parametrize("text, expected", [
    ("7", (7, None)), (" 7 ", (7, None)), ("7.0", (7, None)), ("0", (0, None)), ("", (None, "missing")), ("  ", (None, "missing")),
    ("n/a", (None, "unreadable")), ("nan", (None, "unreadable")), ("inf", (None, "unreadable")),
    ("-1", (None, "odd")), ("7.5", (None, "odd")),
])
def test_reading_a_cell(text, expected):
    assert read_number(text) == expected


def test_gaps_and_oddities_are_counted(tmp_path):
    s = stats_of(write(tmp_path, "2021", [
        {}, {"HS": ""}, {"AS": "", "HS": "x"}, {"HC": "many"},    # blank wins over text in the same pair
        {"HST": 13}, {"HST": 13, "AST": 11},                      # on target above shots: 1 team, then 2
        {"HS": 0, "AS": 0, "HST": 0, "AST": 0, "FTHG": 0, "FTAG": 0},
        {"HF": -1, "AF": "2.5"},
        {"FTHG": 6}, {"FTHG": 6, "FTAG": 5},                      # goals above on target: 1 team, then 2
        {"HomeTeam": "", "AwayTeam": ""},                         # an empty row isn't a match
    ]))
    assert s.matches == 10
    assert s.missing == {**dict.fromkeys(STATS, 0), "Shots": 2}
    assert s.unreadable == {**dict.fromkeys(STATS, 0), "Corners": 1}
    assert (s.target_above_shots, s.both_without_shots, s.odd_numbers, s.goals_above_target) == (3, 1, 2, 3)
    assert s.averages["Shots"] == pytest.approx(7 * 22 / 8)       # the two matches with a gap are left out
    assert s.averages["Fouls"] == pytest.approx(23)               # so is the one with odd numbers


def test_a_missing_column_is_named_and_counts_as_a_gap_in_every_match(tmp_path, capsys):
    write(tmp_path, "2021", [{}, {}], without=["HST"])
    write(tmp_path, "2122", [{}], extra=["HxG", "AxG"])
    s = stats_of(tmp_path / "2021" / "E0.csv")
    assert s.missing["On target"] == 2 and s.averages["On target"] is None and s.missing["Shots"] == 0
    assert check_match_stats.main(tmp_path) == 0
    out = capsys.readouterr().out
    assert "HST  1 of 2   not in: 2021/E0" in out and "AST  2 of 2\n" in out
    assert "HxG   1 of 2: 2122/E0" in out and "B365H" not in out
    assert "Not imported: 2021/SP1.csv" in out


def test_other_columns_leaves_out_odds_and_match_details():
    odds = ["B365H", "PSCD", "P<2.5", "PC>2.5", "MaxCAHA", "AHh", "AHCh", "Bb1X2", "BbAHh", "BbMx>2.5", "1XBCA", "BFECAHH", "SKBD"]
    assert other_statistics([*odds, "Div", "Referee", "FTHG", *STAT_COLUMNS, "HxG", "HO", "Attendance", ""]) == ["HxG", "HO", "Attendance"]


def test_a_jump_between_seasons_is_pointed_out(tmp_path, capsys):
    write(tmp_path, "1920", [{}] * 3)
    write(tmp_path, "2021", [{"HC": 7}] * 3)                        # corners 10 -> 11: 10%, fine
    write(tmp_path, "2122", [{"HC": 7, "HST": 2, "HS": 14}] * 3)    # on target 9 -> 6: -33%; shots +9%
    check_match_stats.main(tmp_path)
    out = capsys.readouterr().out
    flagged = out.split("away from the season before:")[1].split("Not imported")[0].strip().splitlines()
    assert len(flagged) == 1 and "2021/22" in flagged[0] and "On target: 9.00 -> 6.00 (-33%)" in flagged[0]


def test_jumps_compares_only_seasons_that_follow_each_other():
    assert jumps({"1718": {"Shots": 20.0}, "1920": {"Shots": 30.0}}) == []
    assert [j.season for j in jumps({"1920": {"Shots": 20.0}, "2021": {"Shots": 30.0}})] == ["2021"]
    assert jumps({"1920": {"Shots": 20.0}, "2021": {"Shots": 23.0}}) == []    # exactly 15% isn't more than 15%
    assert jumps({"1920": {"Shots": 0.0}, "2021": {"Shots": None}, "2122": {"Shots": 9.0}}) == []


def test_goals_in_the_test_seasons_never_affect_the_output(tmp_path, capsys):
    def output(season, changes):
        write(tmp_path, season, [{**r, **changes} for r in ({}, {"HS": ""}, {"HST": 13})])
        assert check_match_stats.main(tmp_path) == 0
        return capsys.readouterr().out

    variants = [dict(FTHG=9, FTAG=9, FTR="H", HTHG=8, HTAG=8, HTR="A"),
                dict.fromkeys(("FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR"), ""),
                dict.fromkeys(("FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR"), "garbage")]
    write(tmp_path, "2425", [{}])
    for season in ("2526", "2627"):
        before = output(season, {})
        assert all(output(season, v) == before for v in variants)
    assert output("2425", variants[0]) != output("2425", {})    # before that, goals do count


cell = st.one_of(st.integers(-2, 9).map(str), st.sampled_from(["", "x", "2.5"]))


@given(st.lists(st.tuples(st.fixed_dictionaries({c: cell for c in STAT_COLUMNS}), st.tuples(st.integers(0, 9), st.integers(0, 9))), max_size=8))
def test_counts_match_a_plain_count(matches):
    s = season_stats([StatsRow(cells, goals) for cells, goals in matches], use_goals=True)
    ok = str.isdigit    # of the cells above, exactly the usable ones
    teams = [(c[f"{side}S"], c[f"{side}ST"], g[i]) for c, g in matches for i, side in enumerate("HA")]
    assert s.target_above_shots == len([1 for shots, on, _ in teams if ok(shots) and ok(on) and int(on) > int(shots)])
    assert s.goals_above_target == len([1 for _, on, goals in teams if ok(on) and goals > int(on)])
    assert s.odd_numbers == len([1 for c, _ in matches for v in c.values() if v in ("-1", "-2", "2.5")])
    assert s.both_without_shots == len([1 for c, _ in matches if c["HS"] == c["AS"] == "0"])
    for name, (h, a) in STATS.items():
        assert s.missing[name] == len([1 for c, _ in matches if "" in (c[h], c[a])])
        assert s.unreadable[name] == len([1 for c, _ in matches if "" not in (c[h], c[a]) and "x" in (c[h], c[a])])
    shots = [int(c["HS"]) + int(c["AS"]) for c, _ in matches if ok(c["HS"]) and ok(c["AS"])]
    assert s.averages["Shots"] == (pytest.approx(sum(shots) / len(shots)) if shots else None)
