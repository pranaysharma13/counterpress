"""OddsPapi v4 client: the only code that talks to api.oddspapi.io.

Security first. OddsPapi takes the API key as a QUERY PARAMETER (`apiKey=...`), so any URL
we build contains the key. Rules followed here:
  - The key comes only from the server's environment (ODDSPAPI_API_KEY), never the browser.
  - A URL with the key never leaves this file: it isn't logged, returned or put in an error.
  - Every error is rebuilt as an OddsPapiError with the key removed (`redact`), and raised
    OUTSIDE the `except` block, so the original exception (whose text or traceback may hold
    the URL) isn't attached to it.
  - HTTP goes through the standard library (urllib), so no client library logs request URLs.

Quota. The free plan has 250 requests a month. /v4/account is free and tells us how many are
used, so every paid call checks it first and refuses if fewer than MIN_REMAINING would be left.

The transport (the function that actually does the HTTP request) is injected, so tests never
touch the network or need a real key.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

BASE_URL = "https://api.oddspapi.io/v4"
ENV_VAR = "ODDSPAPI_API_KEY"

MIN_REMAINING = 10          # refuse a paid call that would leave fewer requests than this
ACCOUNT_CACHE_S = 60        # the page's quota counter may be up to a minute old
MIN_SPACING_S = 0.3         # OddsPapi asks for at least 0.25 s between /v4/odds calls
TIMEOUT_S = 30
ODDS_TIMEOUT_S = 90
MAX_BYTES = 30 * 1024 * 1024           # /v4/odds and /v4/fixtures
MAX_MARKETS_BYTES = 80 * 1024 * 1024   # /v4/markets is a big catalog (~30 MB)

# A transport takes (url, timeout seconds, max bytes) and returns (HTTP status, body bytes).
# It raises ResponseTooLarge if the body is bigger than max bytes.
Transport = Callable[[str, float, int], tuple[int, bytes]]


class OddsPapiError(Exception):
    """Something went wrong talking to OddsPapi. The message never contains the key."""

    status_code = 502  # what our API answers with

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotConfigured(OddsPapiError):
    status_code = 503


class QuotaGuard(OddsPapiError):
    status_code = 429


class ResponseTooLarge(Exception):
    """Raised by a transport when the body is over the size limit."""


# ---------------------------------------------------------------------------
# Key removal
# ---------------------------------------------------------------------------

_KEY_PARAM = re.compile(r"(apiKey=)[^&\s\"'<>]+", re.IGNORECASE)


def redact(text: str, key: str | None) -> str:
    """Remove the key (as typed and URL-encoded) and any apiKey=... parameter from text."""
    if key:
        text = text.replace(key, "[REDACTED]")
        text = text.replace(urllib.parse.quote(key, safe=""), "[REDACTED]")
        text = text.replace(urllib.parse.quote_plus(key), "[REDACTED]")
    return _KEY_PARAM.sub(r"\1[REDACTED]", text)


# ---------------------------------------------------------------------------
# The real transport
# ---------------------------------------------------------------------------

def urllib_transport(url: str, timeout: float, max_bytes: int) -> tuple[int, bytes]:
    """GET with the standard library, reading at most max_bytes (streams, so a huge response
    is refused without loading it all into memory)."""
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:  # 4xx / 5xx still have a (small) body
        response = exc
    with response:
        status = response.status if hasattr(response, "status") else response.code
        chunks: list[bytes] = []
        size = 0
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise ResponseTooLarge(f"response larger than {max_bytes // (1024 * 1024)} MB")
            chunks.append(chunk)
    return status, b"".join(chunks)


# ---------------------------------------------------------------------------
# Account (quota and bookmakers)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Account:
    """Only the numbers and bookmaker names we need. The rest (e.g. the email) is dropped."""

    request_limit: int
    request_count: int
    bookmakers: tuple[str, ...]

    @property
    def remaining(self) -> int:
        return max(0, self.request_limit - self.request_count)


def next_reset(now: datetime) -> datetime:
    """The free quota resets at 00:00 UTC on the 1st of each month."""
    if now.month == 12:
        return datetime(now.year + 1, 1, 1, tzinfo=timezone.utc)
    return datetime(now.year, now.month + 1, 1, tzinfo=timezone.utc)


def _find_number(obj: Any, key: str) -> int | None:
    """The first numeric value of `key` anywhere in a JSON object."""
    if isinstance(obj, dict):
        value = obj.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        for v in obj.values():
            found = _find_number(v, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_number(v, key)
            if found is not None:
                return found
    return None


def parse_account(data: Any) -> Account:
    limit = _find_number(data, "request_limit")
    count = _find_number(data, "request_count")
    if limit is None or count is None:
        raise OddsPapiError("OddsPapi's account response didn't include the request quota.")
    books: list[str] = []
    subscriptions = data.get("subscriptions") if isinstance(data, dict) else None
    if isinstance(subscriptions, list) and subscriptions and isinstance(subscriptions[0], dict):
        raw = subscriptions[0].get("bookmakers")
        if isinstance(raw, dict):
            books = [str(k) for k in raw]       # keys only: the slugs, e.g. "bet365"
        elif isinstance(raw, list):
            books = [str(b) for b in raw if isinstance(b, str)]
    return Account(limit, count, tuple(sorted(set(books))))


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------

class OddsPapiClient:
    def __init__(
        self,
        api_key: str,
        transport: Transport = urllib_transport,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise NotConfigured(not_configured_message())
        self._key = api_key
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()  # one request in flight at a time
        self._last_call: float | None = None
        self._account: tuple[float, Account] | None = None  # (when, account) for the quota counter
        self.paid_requests = 0         # for tests and logging

    # --- requests ------------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any], timeout: float = TIMEOUT_S, max_bytes: int = MAX_BYTES) -> Any:
        """GET path and parse the JSON. Any failure becomes an OddsPapiError without the key."""
        error: str | None = None
        status, body = 0, b""
        with self._lock:
            if self._last_call is not None:
                wait = MIN_SPACING_S - (self._clock() - self._last_call)
                if wait > 0:
                    self._sleep(wait)
            url = f"{BASE_URL}{path}?{urllib.parse.urlencode({**params, 'apiKey': self._key})}"
            try:
                status, body = self._transport(url, timeout, max_bytes)
            except ResponseTooLarge:
                error = (f"OddsPapi's response for {path} was too large (over {max_bytes // (1024 * 1024)} MB). "
                         "Pick fewer bookmakers and try again.")
            except Exception as exc:  # noqa: BLE001 - every failure must be redacted
                error = f"Couldn't reach OddsPapi ({type(exc).__name__}: {exc})."
            finally:
                self._last_call = self._clock()
                del url  # don't keep the keyed URL around longer than needed
        # Raised here, outside `except`, so the original exception isn't chained to ours.
        if error is not None:
            raise OddsPapiError(redact(error, self._key))

        log.info("OddsPapi %s -> HTTP %s", path, status)  # the path only, never the URL
        if status != 200:
            raise OddsPapiError(self._http_error(path, status, body))
        try:
            return json.loads(body)
        except ValueError:
            raise OddsPapiError(f"OddsPapi sent a response for {path} that isn't valid JSON.") from None

    def _http_error(self, path: str, status: int, body: bytes) -> str:
        if status in (401, 403):
            return "OddsPapi rejected the API key. Check ODDSPAPI_API_KEY in backend/.env."
        if status == 429:
            return "OddsPapi says we're sending requests too fast (that attempt still counted against the quota)."
        detail = ""
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                detail = str(data.get("message") or data.get("error") or "")[:200]
        except ValueError:
            pass
        message = f"OddsPapi returned HTTP {status} for {path}" + (f": {detail}" if detail else ".")
        return redact(message, self._key)

    def _paid_get(self, path: str, params: dict[str, Any], **kwargs: Any) -> Any:
        """Check the (free) quota first, then make the paid request."""
        self.check_quota()
        self.paid_requests += 1
        self._account = None  # the count just changed
        return self._get(path, params, **kwargs)

    # --- endpoints -----------------------------------------------------------------

    def account(self) -> Account:
        """Free: quota and the bookmakers on this plan."""
        account = parse_account(self._get("/account", {}))
        self._account = (self._clock(), account)
        return account

    def cached_account(self) -> Account:
        """For display only: reuse an account lookup from the last minute."""
        if self._account is not None and self._clock() - self._account[0] < ACCOUNT_CACHE_S:
            return self._account[1]
        return self.account()

    def check_quota(self) -> Account:
        """Always a fresh lookup: this is what stops a paid call."""
        account = self.account()
        if account.remaining - 1 < MIN_REMAINING:
            raise QuotaGuard(
                f"Only {account.remaining} OddsPapi requests left this month. Counterpress keeps the last "
                f"{MIN_REMAINING} in reserve, so it won't make this request. The quota resets at 00:00 UTC on the 1st."
            )
        return account

    def markets(self) -> list[Any]:
        data = self._paid_get("/markets", {}, max_bytes=MAX_MARKETS_BYTES)
        if not isinstance(data, list):
            raise OddsPapiError("OddsPapi's market list wasn't in the expected format.")
        return data

    def fixtures(self, sport_id: int, date_from: date, date_to: date) -> list[Any]:
        data = self._paid_get("/fixtures", {"sportId": sport_id, "from": date_from.isoformat(), "to": date_to.isoformat()})
        if not isinstance(data, list):
            raise OddsPapiError("OddsPapi's fixture list wasn't in the expected format.")
        return data

    def odds(self, fixture_id: str, bookmakers: Sequence[str]) -> dict[str, Any]:
        """Every market, for the given bookmakers only (comma-separated `bookmakers` filter)."""
        params = {"fixtureId": fixture_id, "bookmakers": ",".join(bookmakers)}
        data = self._paid_get("/odds", params, timeout=ODDS_TIMEOUT_S)
        if not isinstance(data, dict):
            raise OddsPapiError("OddsPapi's odds weren't in the expected format.")
        return data


def not_configured_message() -> str:
    return (f"Live prices aren't set up: add {ENV_VAR} to backend/.env and start the server with "
            "`uvicorn app.main:app --reload --port 8000 --env-file .env`.")


_client: OddsPapiClient | None = None
_client_key: str | None = None
_client_lock = threading.Lock()


def get_oddspapi() -> OddsPapiClient:
    """FastAPI dependency: the shared client (so the rate-limit lock is shared too).
    Raises NotConfigured when there's no key. Tests override this dependency."""
    global _client, _client_key
    key = os.environ.get(ENV_VAR, "").strip()
    if not key:
        raise NotConfigured(not_configured_message())
    with _client_lock:
        if _client is None or _client_key != key:
            _client, _client_key = OddsPapiClient(key), key
        return _client
