"""
Data collection: pull settled markets + candlesticks from Kalshi API.

For each series in config:
1. Page through /markets?status=settled to get live-accessible settled markets.
2. Page through /historical/markets to get older settled markets.
3. Merge and dedupe by ticker.
4. For each valid market, fetch candlesticks over [open_time, close_time].
5. Cache raw JSON per ticker under data/raw/. Re-runs skip already-collected tickers.
6. Write data/raw/markets.parquet with flattened market rows + market_prob.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Allow running as script
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kalshi_client import KalshiClient

log = logging.getLogger(__name__)


def _load_config() -> dict:
    import yaml
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _cache_dir(raw_dir: Path, ticker: str) -> Path:
    return raw_dir / f"{ticker}.json"


def _market_valid(m: dict) -> bool:
    """Keep only markets with binary result and open/close times."""
    result = (m.get("result") or "").strip().lower()
    if result not in ("yes", "no"):
        return False
    if not m.get("open_time") or not (m.get("close_time") or m.get("settlement_ts")):
        return False
    return True


def _open_ts(m: dict) -> int:
    from datetime import datetime, timezone
    ot = m.get("open_time") or ""
    if not ot:
        return 0
    try:
        dt = datetime.fromisoformat(ot.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except ValueError:
        return 0


def _close_ts(m: dict) -> int:
    from datetime import datetime, timezone
    ct = m.get("close_time") or m.get("settlement_ts") or ""
    if not ct:
        return 0
    try:
        dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except ValueError:
        return 0


def collect(cfg: dict | None = None) -> None:
    if cfg is None:
        cfg = _load_config()

    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = KalshiClient(
        base_url=cfg["api"]["base_url"],
        requests_per_second=cfg["api"]["requests_per_second"],
    )

    lead_hours = cfg["data"]["lead_time_hours"]
    max_markets = cfg["data"]["max_markets"]
    series_list = cfg["data"]["series_tickers"]

    all_markets: dict[str, dict] = {}  # ticker -> raw market dict

    for series_ticker in series_list:
        log.info("Collecting settled markets for series: %s", series_ticker)

        # --- live settled markets ---
        # These are recently settled markets that have candlestick data available.
        # Historical markets (pre-cutoff) are accessible via /historical/markets but
        # their candlestick data is not retained by Kalshi, so they are omitted here.
        count_live = 0
        for m in client.get_markets(status="settled", series_ticker=series_ticker):
            if _market_valid(m):
                all_markets[m["ticker"]] = m
                count_live += 1

        log.info("Series %s: %d live settled markets", series_ticker, count_live)

    # Sort chronologically; cap at max_markets (newest first if over limit).
    sorted_tickers = sorted(all_markets.keys(), key=lambda t: _close_ts(all_markets[t]))
    if len(sorted_tickers) > max_markets:
        sorted_tickers = sorted_tickers[-max_markets:]
    log.info("Processing %d markets after max_markets cap", len(sorted_tickers))

    # --- fetch candlesticks per market ---
    rows: list[dict] = []
    skipped_no_candle = 0
    failed = 0

    for ticker in tqdm(sorted_tickers, desc="Fetching candlesticks"):
        cache_file = _cache_dir(raw_dir, ticker)
        m = all_markets[ticker]

        if cache_file.exists():
            with open(cache_file) as f:
                cached = json.load(f)
            candles = cached.get("candlesticks", [])
        else:
            open_ts = _open_ts(m)
            close_ts_val = _close_ts(m)
            if open_ts == 0 or close_ts_val == 0:
                failed += 1
                continue
            try:
                series_ticker = m.get("series_ticker") or series_list[0]
                candles = client.get_candlesticks(
                    series_ticker=series_ticker,
                    ticker=ticker,
                    start_ts=open_ts,
                    end_ts=close_ts_val,
                    period_interval=60,  # 1-hour candles
                )
                with open(cache_file, "w") as f:
                    json.dump({"market": m, "candlesticks": candles}, f)
            except Exception as e:
                log.warning("Candlestick fetch failed for %s: %s", ticker, e)
                failed += 1
                continue

        market_prob, volume_at_lead = _extract_lead_price(m, candles, lead_hours)
        if market_prob is None:
            skipped_no_candle += 1
            continue

        norm = KalshiClient.normalize_market(m)
        row = {
            "ticker": norm["ticker"],
            "series_ticker": norm["series_ticker"],
            "event_ticker": norm["event_ticker"],
            "title": norm["title"],
            "open_time": norm["open_time"],
            "close_time": norm["close_time"],
            "result": norm["result"],
            "outcome": norm["outcome"],
            "yes_bid": norm["yes_bid"],
            "yes_ask": norm["yes_ask"],
            "last_price": norm["last_price"],
            "volume": norm["volume"],
            "open_interest": norm["open_interest"],
            "market_prob": market_prob,
            "volume_at_lead": volume_at_lead,
        }
        rows.append(row)

    log.info(
        "Done. Markets with valid lead-time price: %d | skipped (no candle): %d | fetch errors: %d",
        len(rows), skipped_no_candle, failed,
    )

    if rows:
        df = pd.DataFrame(rows)
        out_path = ROOT / "data" / "raw" / "markets.parquet"
        df.to_parquet(out_path, index=False)
        log.info("Wrote %s (%d rows)", out_path, len(df))
    else:
        log.warning("No rows collected - markets.parquet not written")


def _extract_lead_price(
    m: dict, candles: list[dict], lead_hours: float
) -> tuple[float | None, float | None]:
    """
    Find the candle closest to (close_time - lead_hours) and extract YES price.

    Returns (market_prob, volume_at_lead) or (None, None) if no valid candle found.
    Never uses candles after the lead cutoff (strict no-lookahead).
    """
    close_ts_val = _close_ts(m)
    if close_ts_val == 0 or not candles:
        return None, None

    cutoff_ts = close_ts_val - int(lead_hours * 3600)

    # Filter to candles at or before the cutoff
    valid = []
    for c in candles:
        ts = c.get("end_period_ts") or c.get("ts") or c.get("start_ts") or 0
        if ts and int(ts) <= cutoff_ts:
            valid.append((int(ts), c))

    if not valid:
        return None, None

    # Take candle with timestamp closest to cutoff (but not after)
    valid.sort(key=lambda x: x[0])
    _, best_candle = max(valid, key=lambda x: x[0])

    price = KalshiClient.normalize_candlestick_price(best_candle)
    if price is None or price <= 0.0 or price >= 1.0:
        return None, None

    # Volume at lead time
    volume_at_lead = None
    vfp = best_candle.get("volume_fp")
    if vfp is not None:
        try:
            volume_at_lead = float(vfp)
        except (ValueError, TypeError):
            pass

    return price, volume_at_lead


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    collect()
