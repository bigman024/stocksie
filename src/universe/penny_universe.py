"""
penny_universe.py — Filter NYSE/NASDAQ stocks to a penny/small-float universe.

Criteria:
  - Price $0.50–$20
  - Daily volume > 500K (from grouped daily aggs)
  - Float < 50M shares (from reference/tickers detail, checked only after price/volume filter)
  - Listed on NYSE or NASDAQ
  - Active

Requires POLYGON_API_KEY environment variable (no fallback — will raise if missing).
Uses Authorization: Bearer header — key never appears in URLs or logs.
Caches result to ~/.stock_predictor_cache/penny_universe.json with 24h TTL.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List
from urllib.parse import urlparse, parse_qs

import requests

logger = logging.getLogger(__name__)

_POLYGON_BASE = "https://api.polygon.io"
_CACHE_DIR = Path.home() / ".stock_predictor_cache"
_UNIVERSE_CACHE = _CACHE_DIR / "penny_universe.json"
_CACHE_TTL_HOURS = 24


def _get_key() -> str:
    key = os.environ.get("POLYGON_API_KEY")
    if not key:
        raise RuntimeError("POLYGON_API_KEY environment variable not set")
    return key


def _headers() -> dict:
    return {"Authorization": f"Bearer {_get_key()}"}


def _sanitize_url(url: str) -> str:
    return re.sub(r"apiKey=[^&\s]+", "apiKey=***", str(url))


def _polygon_get(path: str, params: dict | None = None, retries: int = 3) -> dict:
    url = f"{_POLYGON_BASE}{path}"
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params or {}, headers=_headers(), timeout=15)
            if r.status_code == 429:
                time.sleep(60)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            safe_msg = _sanitize_url(str(exc))
            if attempt == retries - 1:
                logger.warning("Polygon request failed %s: %s", path, safe_msg)
                return {}
            time.sleep(2 ** attempt)
    return {}


def _load_cache() -> list | None:
    try:
        if not _UNIVERSE_CACHE.exists():
            return None
        data = json.loads(_UNIVERSE_CACHE.read_text())
        saved_at = datetime.fromisoformat(data["saved_at"])
        tickers = data["tickers"]
        if datetime.utcnow() - saved_at < timedelta(hours=_CACHE_TTL_HOURS) and tickers:
            return tickers
    except Exception:
        pass
    return None


def _save_cache(tickers: list) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _UNIVERSE_CACHE.write_text(json.dumps({"saved_at": datetime.utcnow().isoformat(), "tickers": tickers}))


def _get_recent_trading_date() -> str:
    """Return most recent settled trading day (yesterday or earlier) for grouped daily aggs."""
    d = datetime.utcnow().date() - timedelta(days=1)
    # Step back until weekday (Mon-Fri)
    for _ in range(7):
        if d.weekday() < 5:
            return str(d)
        d = d - timedelta(days=1)
    return str(d)


def _fetch_grouped_daily(date: str) -> dict:
    """
    Fetch all stocks' OHLCV for a single day via grouped daily aggs.
    Returns {ticker: {"c": close, "v": volume}} for NYSE/NASDAQ common stocks.
    One API call for ~8000+ tickers.
    """
    data = _polygon_get(f"/v2/aggs/grouped/locale/us/market/stocks/{date}",
                        params={"adjusted": "true"})
    results = data.get("results", [])
    out = {}
    for r in results:
        t = r.get("T", "")
        if t:
            out[t] = {"c": r.get("c", 0), "v": r.get("v", 0)}
    return out


def _fetch_valid_tickers() -> set:
    """Page through reference/tickers to get the set of active NYSE/NASDAQ common stocks."""
    valid = set()
    for exchange in ("XNYS", "XNAS"):
        cursor = None
        page = 0
        while True:
            params = {"market": "stocks", "exchange": exchange, "active": "true",
                      "type": "CS", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            data = _polygon_get("/v3/reference/tickers", params)
            results = data.get("results", [])
            valid.update(r["ticker"] for r in results if r.get("ticker"))
            next_url = data.get("next_url", "")
            if next_url:
                qs = parse_qs(urlparse(next_url).query)
                cursor = qs.get("cursor", [None])[0]
            else:
                cursor = None
            page += 1
            if not cursor or page > 100:
                break
            time.sleep(0.1)
    return valid


def _check_float(ticker: str) -> bool:
    """Return True if ticker has float < 50M shares (or float data unavailable)."""
    ref = _polygon_get(f"/v3/reference/tickers/{ticker}")
    results = ref.get("results", {})
    shares = results.get("share_class_shares_outstanding") or results.get("weighted_shares_outstanding")
    if shares and shares > 50_000_000:
        return False
    return True


def get_penny_universe(force_refresh: bool = False) -> List[str]:
    """Return filtered list of penny/small-float tickers."""
    if not force_refresh:
        cached = _load_cache()
        if cached is not None:
            logger.info("Penny universe loaded from cache: %d tickers", len(cached))
            return cached

    # Step 1: One call — get all stocks' price+volume for most recent trading day
    date = _get_recent_trading_date()
    print(f"  Fetching grouped daily aggs for {date} (one call for all stocks)...")
    day_data = _fetch_grouped_daily(date)
    print(f"  Grouped daily returned {len(day_data)} tickers")

    # Step 2: Price + volume filter in memory (no API calls)
    price_vol_passed = {
        t: d for t, d in day_data.items()
        if 0.50 <= d["c"] <= 20.0 and d["v"] >= 500_000
    }
    print(f"  After price ($0.50-$20) + volume (>500K) filter: {len(price_vol_passed)} tickers")

    # Step 3: Cross-reference with active NYSE/NASDAQ common stocks
    print("  Fetching active NYSE/NASDAQ common stock list...")
    valid_tickers = _fetch_valid_tickers()
    print(f"  Active NYSE/NASDAQ common stocks: {len(valid_tickers)}")
    exchange_passed = [t for t in price_vol_passed if t in valid_tickers]
    print(f"  After exchange filter: {len(exchange_passed)} tickers")

    # Step 4: Float filter — only for the reduced candidate list
    print(f"  Checking float for {len(exchange_passed)} candidates...")
    passed = []
    for i, ticker in enumerate(exchange_passed):
        if i % 20 == 0:
            print(f"  Float check: {i}/{len(exchange_passed)}...", end="\r")
        if _check_float(ticker):
            passed.append(ticker)
        time.sleep(0.08)

    print(f"\n  Final universe: {len(passed)} tickers passed all filters")
    _save_cache(passed)
    return passed
