"""
Kalshi API HTTP client.

Handles pagination, rate limiting, retries, field normalization.
Unauthenticated - all endpoints used are public market data.
Auth skeleton (RSA-PSS) is included but only activated if a 401/403 is returned.
"""

from __future__ import annotations

import base64
import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import urlparse

import requests
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)


class KalshiAPIError(Exception):
    def __init__(self, url: str, status: int, body: str) -> None:
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")
        self.url = url
        self.status = status
        self.body = body


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, KalshiAPIError):
        return exc.status in (429, 500, 502, 503, 504)
    return False


class KalshiClient:
    """
    Thin wrapper around the Kalshi v2 REST API.

    Parameters
    ----------
    base_url : str
        API base, e.g. "https://external-api.kalshi.com/trade-api/v2".
    requests_per_second : float
        Max requests per second; client sleeps to enforce this.
    """

    def __init__(self, base_url: str, requests_per_second: float = 4.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._min_interval = 1.0 / requests_per_second
        self._last_request_ts: float = 0.0
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})

    # ------------------------------------------------------------------
    # Core request logic
    # ------------------------------------------------------------------

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(5),
        wait=wait_exponential_jitter(initial=1.0, max=30.0),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self._throttle()
        url = f"{self.base_url}{path}"
        resp = self._session.get(url, params=params, timeout=10)
        if resp.status_code in (401, 403):
            # Auth required - try signing and retry once
            self._add_auth_headers("GET", path)
            resp = self._session.get(url, params=params, timeout=10)
        if not resp.ok:
            raise KalshiAPIError(url, resp.status_code, resp.text)
        return resp.json()

    def _add_auth_headers(self, method: str, path: str) -> None:
        """
        RSA-PSS signed headers per Kalshi auth spec.
        Only called if a public endpoint unexpectedly demands auth.
        """
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import padding
        except ImportError as exc:
            raise RuntimeError(
                "Install 'cryptography' to use authenticated endpoints."
            ) from exc

        key_id = os.environ.get("KALSHI_KEY_ID", "")
        key_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
        if not key_id or not key_path:
            raise RuntimeError(
                "Set KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH env vars for auth."
            )
        ts_ms = str(int(time.time() * 1000))
        # path must include /trade-api/v2 prefix, no query string
        parsed = urlparse(f"{self.base_url}{path}")
        sign_str = f"{ts_ms}{method.upper()}{parsed.path}".encode()
        with open(key_path, "rb") as f:
            private_key = serialization.load_pem_private_key(f.read(), password=None)
        sig = private_key.sign(
            sign_str,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=32,
            ),
            hashes.SHA256(),
        )
        self._session.headers.update(
            {
                "KALSHI-ACCESS-KEY": key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts_ms,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            }
        )

    # ------------------------------------------------------------------
    # Pagination helper
    # ------------------------------------------------------------------

    def _paginate(
        self,
        path: str,
        list_key: str,
        params: dict[str, Any] | None = None,
        max_items: int | None = None,
    ) -> Iterator[dict]:
        """Yield items from a cursor-paginated endpoint."""
        params = dict(params or {})
        params.setdefault("limit", 1000)
        collected = 0
        while True:
            data = self._get(path, params)
            items = data.get(list_key, [])
            for item in items:
                yield item
                collected += 1
                if max_items and collected >= max_items:
                    return
            cursor = data.get("cursor", "")
            if not cursor:
                break
            params["cursor"] = cursor

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    def get_markets(
        self,
        status: str = "settled",
        series_ticker: str | None = None,
        max_items: int | None = None,
    ) -> Iterator[dict]:
        params: dict[str, Any] = {"status": status}
        if series_ticker:
            params["series_ticker"] = series_ticker
        yield from self._paginate("/markets", "markets", params=params, max_items=max_items)

    def get_historical_markets(
        self,
        series_ticker: str | None = None,
        max_items: int | None = None,
    ) -> Iterator[dict]:
        params: dict[str, Any] = {}
        if series_ticker:
            params["series_ticker"] = series_ticker
        yield from self._paginate(
            "/historical/markets", "markets", params=params, max_items=max_items
        )

    def get_market(self, ticker: str) -> dict:
        data = self._get(f"/markets/{ticker}")
        return data.get("market", data)

    def get_series(self, series_ticker: str) -> dict:
        return self._get(f"/series/{series_ticker}")

    def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        start_ts: int,
        end_ts: int,
        period_interval: int = 60,
    ) -> list[dict]:
        """
        Fetch candlesticks for a market.

        Parameters
        ----------
        period_interval : int
            Candle width in minutes. Allowed: 1, 60, 1440.
        """
        path = f"/series/{series_ticker}/markets/{ticker}/candlesticks"
        params = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "period_interval": period_interval,
        }
        data = self._get(path, params)
        return data.get("candlesticks", [])

    # ------------------------------------------------------------------
    # Field normalization
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_price(raw_market: dict) -> float | None:
        """
        Return YES mid-price in [0, 1], or None if unavailable.

        Handles both schemas:
        - *_dollars float fields (current, post-March-2026 migration)
        - integer-cent fields yes_bid / yes_ask / last_price in 0-100 (legacy)
        """
        # Current schema: *_dollars fields
        yes_bid_d = raw_market.get("yes_bid_dollars")
        yes_ask_d = raw_market.get("yes_ask_dollars")
        last_d = raw_market.get("last_price_dollars")

        if yes_bid_d is not None and yes_ask_d is not None:
            bid = float(yes_bid_d)
            ask = float(yes_ask_d)
            if bid > 0 or ask > 0:
                return (bid + ask) / 2.0
            if last_d is not None:
                return float(last_d)

        if last_d is not None:
            val = float(last_d)
            if val > 0:
                return val

        # Legacy schema: integer cents
        yes_bid = raw_market.get("yes_bid")
        yes_ask = raw_market.get("yes_ask")
        last_p = raw_market.get("last_price")

        if yes_bid is not None and yes_ask is not None:
            bid = int(yes_bid) / 100.0
            ask = int(yes_ask) / 100.0
            if bid > 0 or ask > 0:
                return (bid + ask) / 2.0
            if last_p is not None:
                return int(last_p) / 100.0

        if last_p is not None:
            val = int(last_p) / 100.0
            if val > 0:
                return val

        return None

    @staticmethod
    def normalize_market(raw: dict) -> dict:
        """
        Produce a canonical market dict from a raw API response.

        Canonical fields:
            ticker, series_ticker, event_ticker, title,
            open_time, close_time, result, outcome,
            yes_bid, yes_ask, last_price, volume, open_interest
        """

        def _parse_dt(val: str | None) -> datetime | None:
            if not val:
                return None
            if not val.endswith("Z") and "+" not in val:
                val = val + "Z"
            try:
                return datetime.fromisoformat(val.replace("Z", "+00:00"))
            except ValueError:
                return None

        def _float_field(raw_market: dict, *keys: str) -> float | None:
            for k in keys:
                v = raw_market.get(k)
                if v is not None:
                    try:
                        return float(v)
                    except (ValueError, TypeError):
                        pass
            return None

        result_str = (raw.get("result") or "").strip().lower()
        outcome: int | None = None
        if result_str == "yes":
            outcome = 1
        elif result_str == "no":
            outcome = 0

        # Price normalization - prefer *_dollars; fall back to integer cents / 100
        def _price(dollars_key: str, cents_key: str) -> float | None:
            v = raw.get(dollars_key)
            if v is not None:
                return float(v)
            v = raw.get(cents_key)
            if v is not None:
                return int(v) / 100.0
            return None

        yes_bid = _price("yes_bid_dollars", "yes_bid")
        yes_ask = _price("yes_ask_dollars", "yes_ask")
        last_price = _price("last_price_dollars", "last_price")
        volume = _float_field(raw, "volume_fp", "volume")
        open_interest = _float_field(raw, "open_interest_fp", "open_interest")

        return {
            "ticker": raw.get("ticker", ""),
            "series_ticker": raw.get("series_ticker", ""),
            "event_ticker": raw.get("event_ticker", ""),
            "title": raw.get("title", ""),
            "open_time": _parse_dt(raw.get("open_time")),
            "close_time": _parse_dt(raw.get("close_time") or raw.get("settlement_ts")),
            "result": result_str,
            "outcome": outcome,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "last_price": last_price,
            "volume": volume,
            "open_interest": open_interest,
        }

    @staticmethod
    def normalize_candlestick_price(candle: dict) -> float | None:
        """
        Extract YES mid price from a candlestick dict.

        Tries yes bid/ask distribution first, falls back to trade price close.
        All values in dollar units [0, 1].
        """
        # yes_bid and yes_ask distributions
        yes_bid_dist = candle.get("yes_bid") or {}
        yes_ask_dist = candle.get("yes_ask") or {}

        bid_close = yes_bid_dist.get("close_dollars")
        ask_close = yes_ask_dist.get("close_dollars")

        if bid_close is not None and ask_close is not None:
            b, a = float(bid_close), float(ask_close)
            if b > 0 or a > 0:
                return (b + a) / 2.0

        # Fall back to trade price close
        price_dist = candle.get("price") or {}
        close_d = price_dist.get("close_dollars")
        if close_d is not None:
            val = float(close_d)
            if val > 0:
                return val

        # Try flat fields (some API versions)
        for key in ("close_dollars", "last_price_dollars"):
            v = candle.get(key)
            if v is not None:
                val = float(v)
                if val > 0:
                    return val

        return None
