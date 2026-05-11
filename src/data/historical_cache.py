"""
historical_cache.py — Bulk OHLCV fetch and SQLite cache for the pattern universe.

Uses Authorization: Bearer header — key never appears in URLs or logs.
Requires POLYGON_API_KEY env var (no fallback — raises if missing).
Falls back to yfinance if Polygon call fails.
Rate-limits Polygon requests to ~12/min for Starter tier.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from price_cache import _POLYGON_BASE, _db_conn

_FETCH_DELAY = 5.0  # seconds between Polygon requests (~12/min Starter limit)


def _get_key() -> str:
    key = os.environ.get("POLYGON_API_KEY")
    if not key:
        raise RuntimeError("POLYGON_API_KEY environment variable not set")
    return key


def _has_polygon() -> bool:
    return bool(os.environ.get("POLYGON_API_KEY"))


def _headers() -> dict:
    return {"Authorization": f"Bearer {_get_key()}"}


def _sanitize_url(url: str) -> str:
    return re.sub(r"apiKey=[^&\s]+", "apiKey=***", str(url))


def _fetch_polygon_daily(ticker: str, years: int = 5) -> pd.DataFrame:
    end = datetime.utcnow().date()
    start = end - timedelta(days=years * 365)
    url = f"{_POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    params = {"adjusted": "true", "sort": "asc", "limit": 50000}
    try:
        r = requests.get(url, params=params, headers=_headers(), timeout=20)
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        if not results:
            return pd.DataFrame()
        df = pd.DataFrame(results)
        df["date"] = pd.to_datetime(df["t"], unit="ms").dt.date.astype(str)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        df = df[["date", "Open", "High", "Low", "Close", "Volume"]].set_index("date")
        df.index = pd.DatetimeIndex(df.index)
        return df.sort_index()
    except Exception as exc:
        logger.warning("Polygon daily fetch failed for %s: %s", ticker, _sanitize_url(str(exc)))
        return pd.DataFrame()


def _fetch_yfinance_daily(ticker: str, years: int = 5) -> pd.DataFrame:
    try:
        import yfinance as yf
        df = yf.Ticker(ticker).history(period=f"{years}y", interval="1d", auto_adjust=True)
        if df.empty:
            return pd.DataFrame()
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index = pd.DatetimeIndex(df.index.tz_localize(None) if df.index.tzinfo else df.index)
        return df.sort_index()
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame()


def _read_cached(ticker: str, years: int = 5) -> pd.DataFrame:
    cutoff = (datetime.utcnow() - timedelta(days=years * 365)).strftime("%Y-%m-%d")
    try:
        with _db_conn() as conn:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM prices "
                "WHERE ticker=? AND date>=? ORDER BY date",
                (ticker, cutoff),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["date", "Open", "High", "Low", "Close", "Volume"])
        df.index = pd.DatetimeIndex(df["date"])
        return df.drop(columns=["date"])
    except Exception:
        return pd.DataFrame()


def _write_cache(ticker: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    try:
        rows = [
            (ticker, str(idx.date()), row["Open"], row["High"], row["Low"],
             row["Close"], int(row["Volume"]), datetime.utcnow().isoformat())
            for idx, row in df.iterrows()
        ]
        with _db_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO prices "
                "(ticker, date, open, high, low, close, volume, saved_at) VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()
    except Exception as exc:
        logger.warning("Cache write failed for %s: %s", ticker, exc)


def _is_fresh(ticker: str, years: int = 5) -> bool:
    cutoff = (datetime.utcnow() - timedelta(days=years * 365)).strftime("%Y-%m-%d")
    today = datetime.utcnow().strftime("%Y-%m-%d")
    try:
        with _db_conn() as conn:
            row = conn.execute(
                "SELECT MIN(date), MAX(saved_at) FROM prices WHERE ticker=? AND date>=?",
                (ticker, cutoff),
            ).fetchone()
        if not row or not row[0]:
            return False
        return row[0] <= cutoff and (row[1] or "")[:10] >= today
    except Exception:
        return False


def bulk_fetch_universe(tickers: List[str], years: int = 5) -> Dict[str, pd.DataFrame]:
    """Return {ticker: OHLCV DataFrame}. Checks SQLite cache first; fetches if stale."""
    result: Dict[str, pd.DataFrame] = {}
    need_fetch = [t for t in tickers if not _is_fresh(t, years)]
    cached_tickers = [t for t in tickers if t not in need_fetch]

    if cached_tickers:
        print(f"  Loading {len(cached_tickers)} tickers from cache...")
        for t in cached_tickers:
            df = _read_cached(t, years)
            if not df.empty:
                result[t] = df

    if need_fetch:
        source = "Polygon" if _has_polygon() else "yfinance"
        print(f"  Fetching {len(need_fetch)} tickers from {source}...")
        for i, ticker in enumerate(need_fetch):
            print(f"  [{i+1}/{len(need_fetch)}] {ticker}     ", end="\r")
            if _has_polygon():
                df = _fetch_polygon_daily(ticker, years)
                if df.empty:
                    df = _fetch_yfinance_daily(ticker, years)
                time.sleep(_FETCH_DELAY)
            else:
                df = _fetch_yfinance_daily(ticker, years)
                time.sleep(0.3)
            if not df.empty:
                _write_cache(ticker, df)
                result[ticker] = df

    print(f"\n  Data loaded for {len(result)}/{len(tickers)} tickers")
    return result
