"""The Football-Data importer, on synthetic files only (made-up teams and scores). No network."""

import os
import socket
from datetime import date, timedelta
from pathlib import Path

import pytest

from scripts import import_football_data as imp

TODAY = date(2026, 12, 15)
HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the importer must not make network requests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def season_csv(div: str, start: date, matches: int, year_digits: int = 4, extra: str = "") -> bytes:
    """A made-up season: one match a week from `start`."""
    fmt = "%d/%m/%Y" if year_digits == 4 else "%d/%m/%y"
    rows = [f"{div},{(start + timedelta(weeks=i)).strftime(fmt)},Team{i % 7},Team{(i + 3) % 7},1,0,H\n"
            for i in range(matches)]
    return (HEADER + "".join(rows) + extra).encode()


@pytest.fixture
def folders(tmp_path):
    source, dest = tmp_path / "Downloads", tmp_path / "football_data"
    source.mkdir()
    return source, dest


def write(folder, name, content: bytes, age_s: int = 0):
    path = folder / name
    path.write_bytes(content)
    if age_s:
        t = path.stat().st_mtime - age_s
        os.utime(path, (t, t))
    return path


def test_dates_in_both_formats():
    assert imp.parse_match_date("05/08/17") == date(2017, 8, 5)
    assert imp.parse_match_date("05/08/2017") == date(2017, 8, 5)
    assert imp.parse_match_date("2017-08-05") is None
    assert imp.parse_match_date("05/08/017") is None
    assert imp.parse_match_date("31/02/2020") is None


def test_seasons():
    assert imp.season_start_year(date(2026, 8, 15)) == 2026
    assert imp.season_start_year(date(2027, 1, 2)) == 2026
    assert imp.season_code(2026) == "2627" and imp.season_code(2099) == "9900"
    assert imp.expected_seasons(TODAY) == ["1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]
    assert imp.expected_seasons(date(2027, 7, 1))[-1] == "2728"


def test_imports_by_content_not_by_name(folders):
    source, dest = folders
    # Browser-renamed copies of different seasons, in both date formats.
    write(source, "E0.csv", season_csv("E0", date(2026, 8, 15), 15))
    write(source, "E0 (1).csv", season_csv("E0", date(2017, 8, 11), 38, year_digits=2))
    write(source, "something.CSV", season_csv("SP1", date(2020, 9, 12), 38))   # late start (2020/21)

    report = imp.import_folder(source, dest, TODAY)
    assert sorted((f.season, f.div, action) for f, action in report.imported) == [
        ("1718", "E0", "new"), ("2021", "SP1", "new"), ("2627", "E0", "new"),
    ]
    assert (dest / "1718" / "E0.csv").read_bytes() == (source / "E0 (1).csv").read_bytes()   # byte for byte
    assert report.skipped == []
    assert len(report.missing) == 50 - 3   # all three are among the 50 expected files
    assert ("1718", "E0") not in report.missing and ("1718", "F1") in report.missing


def test_a_season_that_ran_into_august_stays_one_season(folders):
    source, dest = folders
    # 2019/20 restarted after the pause and finished in August 2020.
    content = season_csv("I1", date(2019, 8, 24), 30) + b"I1,02/08/2020,Team1,Team2,2,2,D\n"
    write(source, "I1.csv", content)
    [(f, _)] = imp.import_folder(source, dest, TODAY).imported
    assert (f.season, f.matches, f.last) == ("1920", 31, date(2020, 8, 2))


@pytest.mark.parametrize("name, content, reason", [
    ("notes.csv", b"Some,Other,File\n1,2,3\n", "header doesn't start"),
    ("E1.csv", season_csv("E1", date(2022, 8, 6), 5), "Div E1 isn't one of the five leagues"),
    ("mixed.csv", season_csv("E0", date(2022, 8, 6), 3) + b"D1,20/08/2022,A,B,1,1,D\n", "more than one division"),
    ("bad-date.csv", season_csv("D1", date(2022, 8, 6), 3) + b"D1,2022-09-01,A,B,1,1,D\n", "unreadable date"),
    ("two-seasons.csv", season_csv("F1", date(2021, 8, 6), 3) + b"F1,01/10/2022,A,B,1,1,D\n", "more than one season"),
    ("empty.csv", HEADER.encode(), "no matches"),
    ("nodate.csv", b"Div,HomeTeam,AwayTeam\nE0,A,B\n", "no Date column"),
])
def test_files_that_are_skipped_say_why(folders, name, content, reason):
    source, dest = folders
    write(source, name, content)
    report = imp.import_folder(source, dest, TODAY)
    assert report.imported == []
    [(path, why)] = report.skipped
    assert path.name == name and reason in why
    assert not dest.exists()


def test_other_files_and_subfolders_are_ignored(folders):
    source, dest = folders
    write(source, "photo.jpg", b"\xff\xd8")
    (source / "sub").mkdir()
    write(source / "sub", "E0.csv", season_csv("E0", date(2022, 8, 6), 5))
    report = imp.import_folder(source, dest, TODAY)
    assert report.imported == [] and report.skipped == []


def test_bom_accents_and_trailing_empty_rows(folders):
    source, dest = folders
    content = (
        b"\xef\xbb\xbf" + HEADER.encode()
        + "SP1,18/08/2023,M\xe1laga CF,Team2,1,0,H\n".encode("cp1252")   # not valid UTF-8
        + b"SP1,25/08/2023,Team3,Team4,0,0,D\n,,,,,,\n,,,,,,\n"
    )
    write(source, "SP1.csv", content)
    [(f, _)] = imp.import_folder(source, dest, TODAY).imported
    assert (f.season, f.matches) == ("2324", 2)
    assert (dest / "2324" / "SP1.csv").read_bytes() == content


def test_duplicates_of_one_season_keep_the_fullest_copy(folders):
    source, dest = folders
    write(source, "D1.csv", season_csv("D1", date(2026, 8, 22), 12), age_s=3600)    # downloaded earlier
    write(source, "D1 (1).csv", season_csv("D1", date(2026, 8, 22), 14))            # more matches played
    write(source, "D1 (2).csv", season_csv("D1", date(2026, 8, 22), 14), age_s=60)  # same bytes as (1)

    report = imp.import_folder(source, dest, TODAY)
    [(f, _)] = report.imported
    assert f.path.name == "D1 (1).csv" and f.matches == 14
    reasons = dict((p.name, why) for p, why in report.skipped)
    assert "older copy" in reasons["D1.csv"] and "12 matches" in reasons["D1.csv"]
    assert reasons["D1 (2).csv"] == "same file as D1 (1).csv"


def test_reimporting_updates_a_growing_season_but_never_shrinks_one(folders):
    source, dest = folders
    write(source, "F1.csv", season_csv("F1", date(2026, 8, 15), 10))
    imp.import_folder(source, dest, TODAY)

    again = imp.import_folder(source, dest, TODAY)
    assert again.imported == [] and len(again.unchanged) == 1

    write(source, "F1.csv", season_csv("F1", date(2026, 8, 15), 13))
    [(f, action)] = imp.import_folder(source, dest, TODAY).imported
    assert (f.matches, action) == (13, "updated")

    write(source, "F1.csv", season_csv("F1", date(2026, 8, 15), 8))
    report = imp.import_folder(source, dest, TODAY)
    assert report.imported == []
    assert "would replace 13 imported matches with fewer (8)" in report.skipped[0][1]
    assert imp.inspect_file(dest / "2627" / "F1.csv").matches == 13


def test_dry_run_copies_nothing(folders, capsys):
    source, dest = folders
    write(source, "E0.csv", season_csv("E0", date(2025, 8, 16), 38))
    assert imp.main(["--source", str(source), "--dest", str(dest), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Would import 1 file(s)" in out and "2526/E0.csv" in out and "Still missing 49 of 50" in out
    assert not dest.exists()


def test_all_fifty_in_place(folders, capsys):
    source, dest = folders
    for season in imp.expected_seasons(TODAY):
        start = date(2000 + int(season[:2]), 8, 10)
        for div in imp.LEAGUES:
            (dest / season).mkdir(parents=True, exist_ok=True)
            (dest / season / f"{div}.csv").write_bytes(season_csv(div, start, 3))
    assert imp.main(["--source", str(source), "--dest", str(dest)]) == 0
    assert "All 50 league/season files are in place." in capsys.readouterr().out


def test_missing_source_folder(tmp_path, capsys):
    assert imp.main(["--source", str(tmp_path / "nope")]) == 2


# --- where it looks by default, and --move ---------------------------------------------------

def test_default_source_is_the_repo_root():
    root = Path(imp.__file__).resolve().parents[2]
    assert imp.DEFAULT_SOURCE == root
    assert (root / "backend").is_dir() and (root / "frontend").is_dir()
    assert imp.DEFAULT_DEST == root / "backend" / "data" / "football_data"


def test_main_scans_the_default_source_unless_told_otherwise(folders, tmp_path, monkeypatch, capsys):
    source, dest = folders
    write(source, "E0.csv", season_csv("E0", date(2025, 8, 16), 5))
    other = tmp_path / "other"
    other.mkdir()
    write(other, "D1.csv", season_csv("D1", date(2025, 8, 23), 5))
    monkeypatch.setattr(imp, "DEFAULT_SOURCE", source)   # never scan the real repo root in a test

    assert imp.main(["--dest", str(dest)]) == 0
    assert (dest / "2526" / "E0.csv").exists() and not (dest / "2526" / "D1.csv").exists()
    assert imp.main(["--source", str(other), "--dest", str(dest)]) == 0
    assert (dest / "2526" / "D1.csv").exists()


def test_originals_stay_without_move(folders):
    source, dest = folders
    path = write(source, "E0.csv", season_csv("E0", date(2025, 8, 16), 5))
    report = imp.import_folder(source, dest, TODAY)
    assert len(report.imported) == 1 and report.removed == [] and path.exists()


def test_move_deletes_only_files_that_were_imported(folders, capsys):
    source, dest = folders
    content = season_csv("E0", date(2026, 8, 15), 14)
    write(source, "E0.csv", content)
    skipped = {
        "E0 (1).csv": season_csv("E0", date(2026, 8, 15), 10),    # older copy of the same season
        "E1.csv": season_csv("E1", date(2026, 8, 15), 5),         # not one of the five leagues
        "budget.csv": b"Month,Amount\nJan,10\n",                  # nothing to do with football
    }
    for name, body in skipped.items():
        write(source, name, body)
    already = season_csv("D1", date(2025, 8, 23), 6)              # imported earlier, so not imported now
    (dest / "2526").mkdir(parents=True)
    write(dest / "2526", "D1.csv", already)
    write(source, "D1.csv", already)

    assert imp.main(["--source", str(source), "--dest", str(dest), "--move"]) == 0
    assert not (source / "E0.csv").exists()
    assert (dest / "2627" / "E0.csv").read_bytes() == content
    for name, body in skipped.items():
        assert (source / name).read_bytes() == body
    assert (source / "D1.csv").read_bytes() == already
    assert "Deleted 1 imported original(s)" in capsys.readouterr().out


def test_move_never_deletes_a_file_refused_for_having_fewer_matches(folders):
    source, dest = folders
    write(source, "F1.csv", season_csv("F1", date(2026, 8, 15), 13))
    imp.import_folder(source, dest, TODAY)
    path = write(source, "F1.csv", season_csv("F1", date(2026, 8, 15), 8))
    report = imp.import_folder(source, dest, TODAY, move=True)
    assert report.imported == [] and report.removed == [] and path.exists()


def test_move_with_dry_run_deletes_nothing(folders):
    source, dest = folders
    path = write(source, "E0.csv", season_csv("E0", date(2025, 8, 16), 5))
    report = imp.import_folder(source, dest, TODAY, dry_run=True, move=True)
    assert len(report.imported) == 1 and report.removed == []
    assert path.exists() and not dest.exists()


def test_move_keeps_the_original_if_the_copy_fails(folders, monkeypatch):
    source, dest = folders
    path = write(source, "E0.csv", season_csv("E0", date(2025, 8, 16), 5))

    def disk_full(self, target):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", disk_full)
    with pytest.raises(OSError):
        imp.import_folder(source, dest, TODAY, move=True)
    assert path.exists()
