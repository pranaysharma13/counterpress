"""A fake OddsPapi server for tests: an injected transport, so nothing touches the network.

It answers like OddsPapi (with the hand-written data in oddspapi_shapes.py), counts requests
the way the real quota does (/account is free, everything else costs 1), and records each
request's path and query so tests can check what was asked for.
"""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable
from typing import Any

from app.data.oddspapi_client import OddsPapiClient
from tests import oddspapi_shapes as S

FAKE_KEY = "FAKEKEY123-do-not-leak"


class FakeOddsPapi:
    def __init__(self, request_count: int = 5, request_limit: int = 250) -> None:
        self.request_count = request_count
        self.request_limit = request_limit
        self.calls: list[tuple[str, dict[str, str]]] = []   # (path, query without the key)
        self.odds_response: dict[str, Any] = S.standard_odds()
        self.fixtures_response: list[dict[str, Any]] = [
            S.fixture("idTEST1", "Home Town", "Away United"),
            S.fixture("idTEST2", "Other City", "Rovers"),
        ]
        self.fail_on: dict[str, Callable[[str], tuple[int, bytes]]] = {}  # path -> what to do instead
        self.now = 0.0
        self.sleeps: list[float] = []

    # The transport: (url, timeout, max_bytes) -> (status, body)
    def __call__(self, url: str, timeout: float, max_bytes: int) -> tuple[int, bytes]:
        parsed = urllib.parse.urlparse(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        assert query.pop("apiKey") == FAKE_KEY
        path = parsed.path.removeprefix("/v4")
        self.calls.append((path, query))
        if path != "/account":
            self.request_count += 1   # every call but /account costs 1, even a failed one
        if path in self.fail_on:
            return self.fail_on[path](url)
        body: Any = {
            "/account": lambda: S.account(self.request_limit, self.request_count),
            "/markets": lambda: S.MARKETS,
            "/fixtures": lambda: self.fixtures_response,
            "/odds": lambda: self.odds_response,
        }[path]()
        return 200, json.dumps(body).encode()

    def paid_calls(self) -> list[str]:
        return [path for path, _ in self.calls if path != "/account"]

    def client(self) -> OddsPapiClient:
        return OddsPapiClient(FAKE_KEY, transport=self, clock=lambda: self.now, sleep=self.sleeps.append)
