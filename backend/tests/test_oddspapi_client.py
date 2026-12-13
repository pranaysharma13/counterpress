"""The OddsPapi client: key never leaks, quota guard, spacing, size limit. No network."""

import io
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pytest

from app.data import oddspapi_client as op
from tests import oddspapi_shapes as S
from tests.fake_oddspapi import FAKE_KEY, FakeOddsPapi


def leaky_error(url: str):
    raise urllib.error.URLError(f"connection reset while fetching {url}")


# --- the key never leaves the client --------------------------------------------------------

def test_redact_removes_the_key_in_every_form():
    text = f"GET https://x/v4/odds?fixtureId=1&apiKey={FAKE_KEY} key={FAKE_KEY} apiKey=other"
    out = op.redact(text, FAKE_KEY)
    assert FAKE_KEY not in out
    assert "apiKey=other" not in out
    assert op.redact("key with spaces: a b&c", "a b&c") == "key with spaces: [REDACTED]"


def test_transport_error_is_redacted_and_not_chained():
    fake = FakeOddsPapi()
    fake.fail_on["/odds"] = leaky_error
    with pytest.raises(op.OddsPapiError) as info:
        fake.client().odds("id1", ["pinnacle"])
    assert FAKE_KEY not in str(info.value)
    assert "[REDACTED]" in str(info.value)
    # Raised outside the `except`: the original exception (which holds the URL) isn't attached.
    assert info.value.__cause__ is None and info.value.__context__ is None


def test_http_error_body_echoing_the_url_is_redacted():
    fake = FakeOddsPapi()
    fake.fail_on["/odds"] = lambda url: (500, f'{{"message": "bad request {url}"}}'.encode())
    with pytest.raises(op.OddsPapiError) as info:
        fake.client().odds("id1", ["pinnacle"])
    assert FAKE_KEY not in info.value.message
    assert "HTTP 500" in info.value.message


def test_rejected_key_and_rate_limit_messages():
    fake = FakeOddsPapi()
    fake.fail_on["/fixtures"] = lambda url: (401, b"{}")
    with pytest.raises(op.OddsPapiError, match="rejected the API key"):
        fake.client().fixtures(10, datetime(2026, 12, 13).date(), datetime(2026, 12, 14).date())
    fake.fail_on["/fixtures"] = lambda url: (429, b"{}")
    with pytest.raises(op.OddsPapiError, match="still counted"):
        fake.client().fixtures(10, datetime(2026, 12, 13).date(), datetime(2026, 12, 14).date())


def test_no_key_means_not_configured(monkeypatch):
    monkeypatch.delenv(op.ENV_VAR, raising=False)
    with pytest.raises(op.NotConfigured):
        op.get_oddspapi()
    with pytest.raises(op.NotConfigured):
        op.OddsPapiClient("")


# --- account: quota and bookmakers, nothing else ----------------------------------------------

def test_account_keeps_only_quota_and_bookmaker_names():
    account = op.parse_account(S.account(limit=250, count=40, bookmakers=("bookB", "bookA")))
    assert (account.request_limit, account.request_count, account.remaining) == (250, 40, 210)
    assert account.bookmakers == ("bookA", "bookB")
    assert "example.invalid" not in repr(account)


def test_next_reset_is_the_first_of_next_month_utc():
    assert op.next_reset(datetime(2026, 12, 13, tzinfo=timezone.utc)) == datetime(2027, 1, 1, tzinfo=timezone.utc)
    assert op.next_reset(datetime(2026, 6, 30, 23, 59, tzinfo=timezone.utc)) == datetime(2026, 7, 1, tzinfo=timezone.utc)


# --- quota guard ---------------------------------------------------------------------------------

def test_quota_guard_refuses_when_fewer_than_10_would_remain():
    fake = FakeOddsPapi(request_count=240, request_limit=250)   # 10 left; after a call, 9
    with pytest.raises(op.QuotaGuard, match="Only 10"):
        fake.client().odds("id1", ["pinnacle"])
    assert fake.paid_calls() == []                               # nothing was spent


def test_quota_guard_allows_a_call_that_leaves_exactly_10():
    fake = FakeOddsPapi(request_count=239, request_limit=250)   # 11 left; after the call, 10
    fake.client().odds("id1", ["pinnacle"])
    assert fake.paid_calls() == ["/odds"]


def test_every_paid_call_checks_the_free_account_first():
    fake = FakeOddsPapi()
    client = fake.client()
    client.markets()
    client.odds("id1", ["pinnacle", "bookA"])
    assert [p for p, _ in fake.calls] == ["/account", "/markets", "/account", "/odds"]


# --- requests ---------------------------------------------------------------------------------

def test_odds_request_filters_bookmakers():
    fake = FakeOddsPapi()
    fake.client().odds("idTEST1", ["bookA", "pinnacle"])
    path, query = fake.calls[-1]
    assert path == "/odds"
    assert query == {"fixtureId": "idTEST1", "bookmakers": "bookA,pinnacle"}


def test_fixtures_request_uses_plain_dates():
    fake = FakeOddsPapi()
    fake.client().fixtures(10, datetime(2026, 12, 13).date(), datetime(2026, 12, 15).date())
    assert fake.calls[-1] == ("/fixtures", {"sportId": "10", "from": "2026-12-13", "to": "2026-12-15"})


def test_requests_are_spaced_out():
    fake = FakeOddsPapi()
    client = fake.client()
    client.account()
    fake.now += 0.1          # the next call comes 0.1 s later: wait the other 0.2 s
    client.account()
    assert fake.sleeps == [pytest.approx(op.MIN_SPACING_S - 0.1)]


def test_too_large_response_suggests_fewer_bookmakers():
    fake = FakeOddsPapi()

    def too_big(url):
        raise op.ResponseTooLarge("too big")

    fake.fail_on["/odds"] = too_big
    with pytest.raises(op.OddsPapiError, match="fewer bookmakers"):
        fake.client().odds("id1", ["pinnacle"])


def test_urllib_transport_streams_and_stops_at_the_limit(monkeypatch):
    class Body(io.BytesIO):
        status = 200

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: Body(b"x" * 5000))
    with pytest.raises(op.ResponseTooLarge):
        op.urllib_transport("https://example.invalid/", 5, max_bytes=4000)
    assert op.urllib_transport("https://example.invalid/", 5, max_bytes=6000) == (200, b"x" * 5000)
