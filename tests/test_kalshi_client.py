"""
Unit tests for KalshiClient: pagination, normalization, retry on 429.
Uses `responses` library to mock HTTP.
"""

import sys
import json
from pathlib import Path

import pytest
import responses as resp_lib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kalshi_client import KalshiClient, KalshiAPIError

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"


def _client() -> KalshiClient:
    return KalshiClient(base_url=BASE_URL, requests_per_second=100.0)


# ------------------------------------------------------------------
# Normalization: dollars schema
# ------------------------------------------------------------------

def test_normalize_market_dollars_schema():
    raw = {
        "ticker": "TEST-1",
        "series_ticker": "TEST",
        "event_ticker": "TEST-EV",
        "title": "Will it rain?",
        "open_time": "2024-01-01T00:00:00Z",
        "close_time": "2024-01-02T00:00:00Z",
        "result": "yes",
        "yes_bid_dollars": "0.60",
        "yes_ask_dollars": "0.65",
        "last_price_dollars": "0.62",
        "volume_fp": "120.5",
        "open_interest_fp": "50.0",
    }
    norm = KalshiClient.normalize_market(raw)
    assert norm["ticker"] == "TEST-1"
    assert norm["outcome"] == 1
    import math
    assert math.isclose(norm["yes_bid"], 0.60, abs_tol=1e-9)
    assert math.isclose(norm["yes_ask"], 0.65, abs_tol=1e-9)
    assert math.isclose(norm["last_price"], 0.62, abs_tol=1e-9)
    assert math.isclose(norm["volume"], 120.5, abs_tol=1e-9)
    assert norm["open_time"].tzinfo is not None  # tz-aware


def test_normalize_market_cents_schema():
    """Legacy integer-cent fields should be divided by 100."""
    raw = {
        "ticker": "TEST-2",
        "series_ticker": "TEST",
        "event_ticker": "TEST-EV",
        "title": "Legacy market",
        "open_time": "2024-01-01T00:00:00Z",
        "close_time": "2024-01-02T00:00:00Z",
        "result": "no",
        "yes_bid": 40,
        "yes_ask": 45,
        "last_price": 42,
        "volume": 200,
        "open_interest": 100,
    }
    norm = KalshiClient.normalize_market(raw)
    assert norm["outcome"] == 0
    import math
    assert math.isclose(norm["yes_bid"], 0.40, abs_tol=1e-9)
    assert math.isclose(norm["yes_ask"], 0.45, abs_tol=1e-9)
    assert math.isclose(norm["last_price"], 0.42, abs_tol=1e-9)


def test_normalize_market_result_void():
    raw = {
        "ticker": "TEST-3",
        "series_ticker": "TEST",
        "event_ticker": "TEST-EV",
        "title": "Voided",
        "open_time": "2024-01-01T00:00:00Z",
        "close_time": "2024-01-02T00:00:00Z",
        "result": "",
        "yes_bid_dollars": "0.50",
        "yes_ask_dollars": "0.55",
        "last_price_dollars": "0.50",
        "volume_fp": "0.0",
        "open_interest_fp": "0.0",
    }
    norm = KalshiClient.normalize_market(raw)
    assert norm["outcome"] is None


# ------------------------------------------------------------------
# normalize_price
# ------------------------------------------------------------------

def test_normalize_price_dollars():
    import math
    raw = {"yes_bid_dollars": "0.4", "yes_ask_dollars": "0.6"}
    price = KalshiClient.normalize_price(raw)
    assert price is not None
    assert math.isclose(price, 0.5, abs_tol=1e-9)


def test_normalize_price_cents():
    import math
    raw = {"yes_bid": 40, "yes_ask": 60}
    price = KalshiClient.normalize_price(raw)
    assert price is not None
    assert math.isclose(price, 0.5, abs_tol=1e-9)


def test_normalize_price_fallback_last():
    import math
    raw = {"last_price_dollars": "0.55"}
    price = KalshiClient.normalize_price(raw)
    assert price is not None
    assert math.isclose(price, 0.55, abs_tol=1e-9)


# ------------------------------------------------------------------
# Pagination via cursor
# ------------------------------------------------------------------

@resp_lib.activate
def test_pagination_follows_cursor():
    """Client should follow cursor until it's empty, collecting all items."""
    page1 = {
        "markets": [{"ticker": "M1"}, {"ticker": "M2"}],
        "cursor": "cursor_page2",
    }
    page2 = {
        "markets": [{"ticker": "M3"}],
        "cursor": "",
    }

    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/markets",
        json=page1,
        status=200,
        match_querystring=False,
    )
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/markets",
        json=page2,
        status=200,
        match_querystring=False,
    )

    client = _client()
    items = list(client._paginate("/markets", "markets", params={"status": "settled"}))
    assert len(items) == 3
    assert items[0]["ticker"] == "M1"
    assert items[2]["ticker"] == "M3"


@resp_lib.activate
def test_pagination_stops_when_no_cursor():
    """Single-page response with no cursor yields items without looping."""
    page = {"markets": [{"ticker": "ONLY"}], "cursor": ""}
    resp_lib.add(resp_lib.GET, f"{BASE_URL}/markets", json=page, status=200, match_querystring=False)

    client = _client()
    items = list(client._paginate("/markets", "markets"))
    assert len(items) == 1


@resp_lib.activate
def test_pagination_max_items():
    """max_items should stop pagination early."""
    page1 = {"markets": [{"ticker": f"M{i}"} for i in range(5)], "cursor": "next"}
    resp_lib.add(resp_lib.GET, f"{BASE_URL}/markets", json=page1, status=200, match_querystring=False)

    client = _client()
    items = list(client._paginate("/markets", "markets", max_items=3))
    assert len(items) == 3


# ------------------------------------------------------------------
# Retry on 429
# ------------------------------------------------------------------

@resp_lib.activate
def test_retry_on_429_then_succeeds():
    """A 429 response should trigger retry; second call succeeds."""
    resp_lib.add(resp_lib.GET, f"{BASE_URL}/markets/TEST", json={"error": "rate limited"}, status=429)
    resp_lib.add(resp_lib.GET, f"{BASE_URL}/markets/TEST", json={"market": {"ticker": "TEST"}}, status=200)

    client = _client()
    data = client._get("/markets/TEST")
    assert data["market"]["ticker"] == "TEST"
    assert len(resp_lib.calls) == 2


@resp_lib.activate
def test_non_retryable_error_raises():
    """A 404 should raise KalshiAPIError immediately."""
    resp_lib.add(resp_lib.GET, f"{BASE_URL}/markets/NOPE", json={"error": "not found"}, status=404)

    client = _client()
    with pytest.raises(KalshiAPIError) as exc_info:
        client._get("/markets/NOPE")
    assert exc_info.value.status == 404
