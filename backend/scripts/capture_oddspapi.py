"""Capture a few real OddsPapi responses, so the parser can be written against the real shape.

Run from the backend/ folder, with the key loaded from .env (nothing is printed from it):

    python -m dotenv -f .env run -- python scripts/capture_oddspapi.py

Makes AT MOST 4 requests:
    1. /v4/account                 (free: quota before)
    2. /v4/markets                 (1 request: market and outcome ids)
    3. /v4/fixtures                (1 request: soccer fixtures for the next 3 days)
    4. /v4/odds?fixtureId=...      (1 request: every market and bookmaker for ONE fixture)
Pass --fixture-id ID to choose the fixture yourself instead of the automatic pick, which looks
for an upcoming top-league fixture (3+ hours away, hasOdds, a Pinnacle id).

    python -m dotenv -f .env run -- python scripts/capture_oddspapi.py --odds-only --fixture-id ID
makes ONLY the /odds request (1 paid request) and saves odds.json.

The /account response is never saved (it contains the account's email); only its quota
numbers are printed.

Responses are saved to backend/data/oddspapi_samples/ (git-ignored: OddsPapi's terms don't
allow redistributing their data, so these files must never be committed). The API key is
removed from everything that is saved or printed. The summary shows only counts and key names,
never prices.

Standard library only (urllib), so no HTTP library logs a URL with the key in it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_URL = "https://api.oddspapi.io/v4"
SOCCER_SPORT_ID = 10  # believed to be soccer; the fixtures response should confirm it
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "oddspapi_samples"
MIN_SPACING_S = 0.3   # OddsPapi asks for at least 0.25 s between odds calls
TIMEOUT_S = 20

# (categoryName, tournamentName) as they appear in /v4/fixtures.
TOP_LEAGUES = {
    ("england", "premier league"), ("spain", "laliga"), ("italy", "serie a"), ("germany", "bundesliga"),
    ("france", "ligue 1"), ("international clubs", "uefa champions league"),
    ("international clubs", "uefa europa league"),
}
MIN_HOURS_BEFORE_KICKOFF = 3

_KEY_PARAM = re.compile(r"(apiKey=)[^&\s\"'<>]+", re.IGNORECASE)


def redact(text: str, key: str) -> str:
    """Remove the key wherever it appears, and any apiKey=... parameter."""
    if key:
        text = text.replace(key, "[REDACTED]")
        text = text.replace(urllib.parse.quote(key, safe=""), "[REDACTED]")
    return _KEY_PARAM.sub(r"\1[REDACTED]", text)


class Client:
    def __init__(self, key: str) -> None:
        self.key = key
        self.paid_calls = 0
        self._last_call = 0.0

    def get(self, path: str, params: dict[str, Any], paid: bool) -> tuple[int, Any, str]:
        """Returns (HTTP status, parsed JSON or None, redacted body text). Never raises with the key."""
        wait = MIN_SPACING_S - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        query = urllib.parse.urlencode({**params, "apiKey": self.key})
        request = urllib.request.Request(f"{BASE_URL}{path}?{query}", headers={"Accept": "application/json"})
        if paid:
            self.paid_calls += 1
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                status, body = response.status, response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:  # 4xx/5xx: still has a body worth saving
            status, body = exc.code, exc.read().decode("utf-8", errors="replace")
        except Exception as exc:  # network errors: the message could contain the URL
            raise SystemExit(f"Request to {path} failed: {redact(str(exc), self.key)}") from None
        finally:
            self._last_call = time.monotonic()
        body = redact(body, self.key)
        try:
            return status, json.loads(body), body
        except json.JSONDecodeError:
            return status, None, body


def save(name: str, status: int, data: Any, body: str) -> Path:
    """Write a response (already redacted) to the samples folder."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "json" if data is not None else "txt"
    path = OUT_DIR / f"{name}{'' if status == 200 else f'.http{status}'}.{suffix}"
    path.write_text(json.dumps(data, indent=1) if data is not None else body)
    return path


def shape(obj: Any, depth: int = 0, max_depth: int = 3) -> str:
    """Key names and list lengths only: never any values (so never any prices)."""
    pad = "    " * (depth + 1)
    if isinstance(obj, dict):
        keys = list(obj)
        line = f"dict with {len(keys)} keys: {', '.join(map(str, keys[:15]))}{' ...' if len(keys) > 15 else ''}"
        if depth >= max_depth:
            return line
        first_nested = next(((k, v) for k, v in obj.items() if isinstance(v, (dict, list))), None)
        if first_nested:
            line += f"\n{pad}[{first_nested[0]}] -> {shape(first_nested[1], depth + 1, max_depth)}"
        return line
    if isinstance(obj, list):
        line = f"list of {len(obj)}"
        if obj and depth < max_depth:
            line += f"\n{pad}[0] -> {shape(obj[0], depth + 1, max_depth)}"
        return line
    return type(obj).__name__


def find_numbers(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """Find quota fields (e.g. request_limit, request_count) anywhere in the account response."""
    found: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower().replace("_", "") in names and isinstance(v, (int, float)):
                found[k] = v
            found.update(find_numbers(v, names))
    elif isinstance(obj, list):
        for item in obj:
            found.update(find_numbers(item, names))
    return found


def report_quota(label: str, account: Any) -> None:
    quota = find_numbers(account, ("requestlimit", "requestcount", "requestsremaining", "remaining"))
    print(f"  quota {label}: {quota or '(fields not found, see account.json)'}")


def fixture_dicts(obj: Any) -> list[dict]:
    """Every dict that looks like a fixture (has a fixture id), wherever the list is nested."""
    out: list[dict] = []
    if isinstance(obj, dict):
        if any(k in obj for k in ("fixtureId", "fixture_id")):
            out.append(obj)
        else:
            for v in obj.values():
                out.extend(fixture_dicts(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(fixture_dicts(item))
    return out


def describe_fixture(f: dict) -> str:
    """e.g. "Crystal Palace vs Manchester United (England / Premier League), 2026-12-13T19:00:00.000Z" """
    return (f"{f.get('participant1Name', '?')} vs {f.get('participant2Name', '?')} "
            f"({f.get('categoryName', '?')} / {f.get('tournamentName', '?')}), kick-off {f.get('startTime', '?')}")


def _start(f: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(str(f["startTime"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None


def pick_fixture(fixtures: list[dict]) -> dict | None:
    """The soonest top-league fixture that's 3+ hours away, has odds and a Pinnacle id."""
    earliest = datetime.now(timezone.utc) + timedelta(hours=MIN_HOURS_BEFORE_KICKOFF)
    candidates = [
        f for f in fixtures
        if f.get("hasOdds")
        and (f.get("externalProviders") or {}).get("pinnacleId")
        and (start := _start(f)) is not None and start >= earliest
        and (str(f.get("categoryName", "")).lower(), str(f.get("tournamentName", "")).lower()) in TOP_LEAGUES
    ]
    return min(candidates, key=lambda f: _start(f) or earliest, default=None)


def fetch_odds(client: Client, fixture_id: str) -> None:
    """One paid request: every market from every bookmaker for one fixture."""
    status, odds, body = client.get("/odds", {"fixtureId": fixture_id}, paid=True)
    print(f"\n/odds (fixtureId={fixture_id}) -> HTTP {status}, saved {save('odds', status, odds, body).name}")
    print(f"  shape: {shape(odds, max_depth=5)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture-id", help="fixture to fetch odds for (skips the automatic pick)")
    parser.add_argument("--odds-only", action="store_true",
                        help="make ONLY the /odds request for --fixture-id (1 paid request)")
    args = parser.parse_args()
    if args.odds_only and not args.fixture_id:
        parser.error("--odds-only needs --fixture-id ID")

    key = os.environ.get("ODDSPAPI_API_KEY", "").strip()
    if not key:
        sys.exit("ODDSPAPI_API_KEY isn't set. Run: python -m dotenv -f .env run -- python scripts/capture_oddspapi.py")
    client = Client(key)
    print(f"Saving to {OUT_DIR}")

    if args.odds_only:
        fetch_odds(client, args.fixture_id)
        print(f"\nDone: {client.paid_calls} paid request(s) made.")
        return

    # 1. Account (free). Not saved: it contains the account's email.
    status, account, _ = client.get("/account", {}, paid=False)
    print(f"\n/account -> HTTP {status} (not saved)")
    if status != 200:
        sys.exit("  Stopping: the account check failed, so no paid requests were made.")
    report_quota("before", account)

    # 2. Markets.
    status, markets, body = client.get("/markets", {}, paid=True)
    print(f"\n/markets -> HTTP {status}, saved {save('markets', status, markets, body).name}")
    print(f"  shape: {shape(markets)}")

    # 3. Soccer fixtures for the next 3 days.
    # Plain dates (YYYY-MM-DD), as in OddsPapi's docs example: today and today + 3 days, UTC.
    today = datetime.now(timezone.utc).date()
    params = {
        "sportId": SOCCER_SPORT_ID,
        "from": today.isoformat(),
        "to": (today + timedelta(days=3)).isoformat(),
    }
    status, fixtures_json, body = client.get("/fixtures", params, paid=True)
    print(f"\n/fixtures (sportId={SOCCER_SPORT_ID}, {params['from']} to {params['to']}) -> HTTP {status}, "
          f"saved {save('fixtures', status, fixtures_json, body).name}")
    print(f"  shape: {shape(fixtures_json)}")
    fixtures = fixture_dicts(fixtures_json)
    print(f"  fixtures found: {len(fixtures)}")

    # 4. Odds for one fixture.
    fixture_id = args.fixture_id
    if fixture_id is None:
        chosen = pick_fixture(fixtures)
        if chosen is None:
            print("\nNo upcoming top-league fixture with odds; skipping /odds (no request spent).")
        else:
            fixture_id = str(chosen.get("fixtureId", chosen.get("fixture_id")))
            print(f"  picked {fixture_id}: {describe_fixture(chosen)}")
    if fixture_id is not None:
        fetch_odds(client, fixture_id)

    print(f"\nDone: {client.paid_calls} paid request(s) made (plus the free /account check).")


if __name__ == "__main__":
    main()
