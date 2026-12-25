"""Import Football-Data.co.uk CSVs that you downloaded BY HAND, for the goals model.

Run from the backend/ folder:

    python scripts/import_football_data.py                  # scans the repo root
    python scripts/import_football_data.py --source DIR     # scans another folder
    python scripts/import_football_data.py --dry-run        # only report, change nothing
    python scripts/import_football_data.py --move           # delete each original once imported

What it does (no network requests, ever):
  - looks at every .csv file directly inside the folder (not subfolders);
  - keeps files whose header starts with "Div," and whose Div is E0, SP1, I1, D1 or F1;
  - works out the season from the match dates, not the file name: every season's file is
    called E0.csv on their site, so browsers save extra copies as "E0 (1).csv", "E0 (2).csv";
  - copies each one to backend/data/football_data/<season>/<Div>.csv, e.g. 2627/E0.csv;
  - reports what it imported, what it skipped and why, and which of the 50 files it expects
    (five leagues, last 10 seasons) are still missing.

That folder is git-ignored, and so are .csv files in the repo root. Football-Data says its data is for private individuals, for league
match prediction, and not for commercial use: never commit or share these files.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}
SEASON_COUNT = 10
MAX_BYTES = 5_000_000  # a full season is a few hundred KB; anything far bigger isn't a season file
# Worked out from this file's own location (<repo>/backend/scripts/), so it works on any machine.
BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = BACKEND_DIR.parent   # the repo root: the folder containing backend/ and frontend/
DEFAULT_DEST = BACKEND_DIR / "data" / "football_data"


# ---------------------------------------------------------------------------
# Dates and seasons
# ---------------------------------------------------------------------------

def parse_match_date(text: str) -> date | None:
    """Their dates are dd/mm/yy in older seasons and dd/mm/yyyy in newer ones."""
    parts = text.strip().split("/")
    if len(parts) != 3:
        return None
    # Pick the format from the year's length: strptime's %Y would happily read "20" as year 20.
    fmt = {4: "%d/%m/%Y", 2: "%d/%m/%y"}.get(len(parts[2]))
    if fmt is None:
        return None
    try:
        return datetime.strptime(text.strip(), fmt).date()
    except ValueError:
        return None


def season_start_year(first_match: date) -> int:
    """Seasons start in August (July at the earliest) and end in May."""
    return first_match.year if first_match.month >= 7 else first_match.year - 1


def season_code(start_year: int) -> str:
    """2026 -> "2627", the same code Football-Data uses in its links."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(code: str) -> str:
    """ "2627" -> "2026/27" (fine for the 2000s, which is all we import)."""
    return f"20{code[:2]}/{code[2:]}"


def expected_seasons(today: date, count: int = SEASON_COUNT) -> list[str]:
    """The last `count` seasons, oldest first, ending with the one running now."""
    newest = today.year if today.month >= 7 else today.year - 1
    return [season_code(y) for y in range(newest - count + 1, newest + 1)]


# ---------------------------------------------------------------------------
# Looking at one file
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeasonFile:
    path: Path
    div: str
    season: str         # e.g. "2627"
    matches: int
    first: date
    last: date
    content: bytes


def decode(content: bytes) -> str:
    """Their files are mostly plain ASCII; some have a BOM or Windows-1252 accents (e.g. Málaga)."""
    content = content.removeprefix(b"\xef\xbb\xbf")   # strip the BOM first, whichever encoding follows
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def inspect_file(path: Path) -> SeasonFile | str:
    """A SeasonFile, or the reason the file is skipped."""
    size = path.stat().st_size
    if size > MAX_BYTES:
        return f"too large for a season file ({size // 1024} KB)"
    content = path.read_bytes()
    text = decode(content)
    if not text.lstrip().startswith("Div,"):
        return "not a Football-Data match file (the header doesn't start with \"Div,\")"

    reader = csv.DictReader(io.StringIO(text.lstrip()))
    if "Date" not in (reader.fieldnames or []):
        return "no Date column"
    # Some files end with empty rows like ",,,,": ignore rows without a division.
    rows = [r for r in reader if (r.get("Div") or "").strip()]
    if not rows:
        return "no matches in the file"

    divs = {r["Div"].strip() for r in rows}
    if len(divs) > 1:
        return f"more than one division in one file ({', '.join(sorted(divs))})"
    div = divs.pop()
    if div not in LEAGUES:
        return f"Div {div} isn't one of the five leagues ({', '.join(LEAGUES)})"

    dates: list[date] = []
    for line, row in enumerate(rows, start=2):
        d = parse_match_date(row.get("Date") or "")
        if d is None:
            return f"unreadable date {row.get('Date')!r} on line {line}"
        dates.append(d)

    first, last = min(dates), max(dates)
    start = season_start_year(first)
    # A season ends by August of the next year at the latest (2019/20 finished in August 2020).
    if last > date(start + 1, 8, 31):
        return f"dates span more than one season ({first:%d/%m/%Y} to {last:%d/%m/%Y})"
    return SeasonFile(path, div, season_code(start), len(rows), first, last, content)


# ---------------------------------------------------------------------------
# Planning and importing a folder
# ---------------------------------------------------------------------------

@dataclass
class Report:
    imported: list[tuple[SeasonFile, str]] = field(default_factory=list)   # (file, "new" or "updated")
    unchanged: list[SeasonFile] = field(default_factory=list)              # already imported, same bytes
    skipped: list[tuple[Path, str]] = field(default_factory=list)          # (file, why)
    missing: list[tuple[str, str]] = field(default_factory=list)           # (season, div) still missing
    removed: list[Path] = field(default_factory=list)                      # originals deleted by --move


def _rank(f: SeasonFile) -> tuple[int, date, float]:
    """Prefer the copy with the most matches, then the latest match, then the newest download."""
    return (f.matches, f.last, f.path.stat().st_mtime)


def _existing_matches(path: Path) -> int:
    found = inspect_file(path)
    return found.matches if isinstance(found, SeasonFile) else 0


def import_folder(source: Path, dest: Path, today: date, dry_run: bool = False, move: bool = False) -> Report:
    """Import every season file in `source`. With `move`, delete the originals that were imported."""
    report = Report()
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".csv")

    groups: dict[tuple[str, str], list[SeasonFile]] = {}
    for path in files:
        found = inspect_file(path)
        if isinstance(found, str):
            report.skipped.append((path, found))
        else:
            groups.setdefault((found.season, found.div), []).append(found)

    for (season, div), copies in sorted(groups.items()):
        best = max(copies, key=_rank)
        for other in copies:
            if other is best:
                continue
            why = ("same file as " + best.path.name) if other.content == best.content else (
                f"older copy of {season_label(season)} {div} ({other.matches} matches; "
                f"{best.path.name} has {best.matches})"
            )
            report.skipped.append((other.path, why))

        target = dest / season / f"{div}.csv"
        if target.exists():
            if target.read_bytes() == best.content:
                report.unchanged.append(best)
                continue
            have = _existing_matches(target)
            if have > best.matches:
                report.skipped.append((best.path, f"would replace {have} imported matches with fewer ({best.matches})"))
                continue
        action = "updated" if target.exists() else "new"
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".csv.part")
            tmp.write_bytes(best.content)   # copied byte for byte
            tmp.replace(target)             # never leave a half-written file behind
            # Only now is it safe to delete, and only if the copy really matches the original.
            if move and target.read_bytes() == best.content:
                best.path.unlink()
                report.removed.append(best.path)
        report.imported.append((best, action))

    planned = {(f.season, f.div) for f, _ in report.imported} | {(f.season, f.div) for f in report.unchanged}
    for season in expected_seasons(today):
        for div in LEAGUES:
            if (season, div) not in planned and not (dest / season / f"{div}.csv").exists():
                report.missing.append((season, div))
    return report


def print_report(report: Report, source: Path, dest: Path, dry_run: bool) -> None:
    verb = "Would import" if dry_run else "Imported"
    print(f"Scanned {source}")
    print(f"{verb} {len(report.imported)} file(s) into {dest}:")
    for f, action in report.imported:
        print(f"  {f.path.name:<16} -> {f.season}/{f.div}.csv  {LEAGUES[f.div]} {season_label(f.season)}, "
              f"{f.matches} matches to {f.last:%d/%m/%Y} ({action})")
    if report.removed:
        print(f"Deleted {len(report.removed)} imported original(s) from {source}")
    if report.unchanged:
        print(f"Already imported, unchanged: {len(report.unchanged)}")
        for f in report.unchanged:
            print(f"  {f.path.name:<16} = {f.season}/{f.div}.csv")
    if report.skipped:
        print(f"Skipped {len(report.skipped)}:")
        for path, why in report.skipped:
            print(f"  {path.name:<16} {why}")
    total = SEASON_COUNT * len(LEAGUES)
    if report.missing:
        print(f"Still missing {len(report.missing)} of {total}:")
        for season, div in report.missing:
            print(f"  {LEAGUES[div]} {season_label(season)} ({season}/{div}.csv)")
    else:
        print(f"All {total} league/season files are in place.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import hand-downloaded Football-Data.co.uk CSVs.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="folder to scan, top level only (default: the repo root)")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="report what would be imported, change nothing")
    parser.add_argument("--move", action="store_true",
                        help="delete each original after it is imported (skipped files are never deleted)")
    args = parser.parse_args(argv)

    source = args.source.expanduser()
    if not source.is_dir():
        print(f"Not a folder: {source}")
        return 2
    report = import_folder(source, args.dest, date.today(), dry_run=args.dry_run, move=args.move)
    print_report(report, source, args.dest, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
