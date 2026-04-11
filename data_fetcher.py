"""
data_fetcher.py — Retrieves historical stock prices and insider-trading filings.

Sources
-------
* Stock prices : Yahoo Finance via the `yfinance` library (primary).
* Stock prices : Alpha Vantage (fallback; requires ALPHA_VANTAGE_KEY env var).
* Insider trades: SEC EDGAR full-text search (EFTS) for Form-4 filings,
  which every officer / director / 10 %+ owner must file within two
  business days of a trade.

Vendor routing
--------------
Set DATA_VENDOR env var to "alpha_vantage" to prefer Alpha Vantage for OHLCV.
Default is "yfinance".  On rate-limit or error, the system auto-falls back.
"""

import datetime as dt
import logging
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

# ── Vendor configuration ────────────────────────────────────────────────
_DEFAULT_VENDOR = os.environ.get("DATA_VENDOR", "yfinance").lower()
_AV_BASE = "https://www.alphavantage.co/query"

# ── SEC EDGAR configuration ─────────────────────────────────────────
SEC_EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
SEC_FULL_TEXT = "https://efts.sec.gov/LATEST/search-index"
SEC_COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_HEADERS = {
    "User-Agent": "StockPredictorApp/1.0 (educational-project@example.com)",
    "Accept-Encoding": "gzip, deflate",
}


# =====================================================================
#  Stock price helpers
# =====================================================================


def _fetch_stock_data_alpha_vantage(
    ticker: str,
    period: str = "2y",
) -> pd.DataFrame:
    """
    Fetch daily OHLCV from Alpha Vantage (fallback vendor).

    Requires ALPHA_VANTAGE_KEY environment variable.
    Free tier: 25 requests/day, 5 req/min.
    """
    api_key = os.environ.get("ALPHA_VANTAGE_KEY", "")
    if not api_key:
        raise ValueError("ALPHA_VANTAGE_KEY not set — cannot use Alpha Vantage.")

    logger.info("Fetching OHLCV from Alpha Vantage for %s", ticker)
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": ticker,
        "outputsize": "full",
        "apikey": api_key,
        "datatype": "json",
    }
    resp = requests.get(_AV_BASE, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    if "Note" in data or "Information" in data:
        raise RuntimeError(
            f"Alpha Vantage rate limit hit: {data.get('Note') or data.get('Information')}"
        )
    if "Time Series (Daily)" not in data:
        raise ValueError(f"Unexpected Alpha Vantage response for {ticker}: {list(data.keys())}")

    ts = data["Time Series (Daily)"]
    rows = []
    for date_str, vals in ts.items():
        rows.append({
            "Date": pd.to_datetime(date_str),
            "Open":   float(vals.get("1. open", 0)),
            "High":   float(vals.get("2. high", 0)),
            "Low":    float(vals.get("3. low", 0)),
            "Close":  float(vals.get("5. adjusted close", vals.get("4. close", 0))),
            "Volume": float(vals.get("6. volume", 0)),
        })

    df = pd.DataFrame(rows).set_index("Date").sort_index()

    # Apply period filter (approximate)
    period_days = {"1y": 365, "2y": 730, "3y": 1095, "5y": 1825}
    days = period_days.get(period.lower(), 730)
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
    df = df[df.index >= cutoff]

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.dropna(inplace=True)
    logger.info("Alpha Vantage: fetched %d rows for %s", len(df), ticker)
    return df


def fetch_stock_data(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    vendor: Optional[str] = None,
) -> pd.DataFrame:
    """Return OHLCV DataFrame for *ticker*.

    Tries the preferred vendor first; auto-falls back to the other on error.

    Parameters
    ----------
    ticker  : stock symbol
    period  : data period ("1y", "2y", "5y" etc.)
    interval: bar interval ("1d" daily; Alpha Vantage only supports daily)
    vendor  : "yfinance" | "alpha_vantage" | None (uses DATA_VENDOR env var)
    """
    preferred = (vendor or _DEFAULT_VENDOR).lower()
    vendors = (
        ["yfinance", "alpha_vantage"]
        if preferred == "yfinance"
        else ["alpha_vantage", "yfinance"]
    )

    last_exc: Exception = RuntimeError("No vendor succeeded.")
    for v in vendors:
        try:
            if v == "alpha_vantage":
                return _fetch_stock_data_alpha_vantage(ticker, period=period)
            else:
                return _fetch_stock_data_yfinance(ticker, period=period, interval=interval)
        except Exception as exc:
            logger.warning("Vendor '%s' failed for %s: %s — trying fallback.", v, ticker, exc)
            last_exc = exc

    raise last_exc


def _fetch_stock_data_yfinance(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Original Yahoo Finance implementation (internal)."""
    logger.info("Fetching stock data for %s  period=%s  interval=%s", ticker, period, interval)
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    if df.empty:
        raise ValueError(f"No price data returned for '{ticker}'.")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    logger.info("Fetched %d rows for %s", len(df), ticker)
    return df


def fetch_company_info(ticker: str) -> dict:
    """Return basic company metadata from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    return {
        "name": info.get("shortName", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "market_cap": info.get("marketCap", 0),
        "employees": info.get("fullTimeEmployees", 0),
    }


# =====================================================================
#  Insider-trading helpers  (SEC EDGAR)
# =====================================================================
def _resolve_cik(ticker: str) -> Optional[str]:
    """Map a ticker symbol to its zero-padded CIK via SEC's tickers file."""
    try:
        resp = requests.get(SEC_COMPANY_TICKERS, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
    except Exception as exc:
        logger.warning("CIK lookup failed: %s", exc)
    return None


def fetch_insider_trades(ticker: str, months_back: int = 12) -> pd.DataFrame:
    """
    Pull recent Form-4 insider-transaction data from SEC EDGAR.

    Returns a DataFrame with columns:
        date, insider_name, title, transaction_type, shares, price, value, ownership_type
    """
    logger.info("Fetching insider trades for %s (last %d months)", ticker, months_back)
    cik = _resolve_cik(ticker)
    if cik is None:
        logger.warning("Could not resolve CIK for %s — returning empty frame", ticker)
        return _empty_insider_df()

    try:
        url = SEC_SUBMISSIONS.format(cik=cik)
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("SEC submission fetch failed: %s", exc)
        return _empty_insider_df()

    filings = data.get("filings", {}).get("recent", {})
    if not filings:
        return _empty_insider_df()

    forms = filings.get("form", [])
    dates = filings.get("filingDate", [])
    accessions = filings.get("accessionNumber", [])

    cutoff = (dt.datetime.now() - dt.timedelta(days=months_back * 30)).strftime("%Y-%m-%d")

    rows = []
    for form, date_str, acc in zip(forms, dates, accessions):
        if form not in ("4", "4/A"):
            continue
        if date_str < cutoff:
            continue
        rows.append({
            "date": pd.to_datetime(date_str),
            "insider_name": "Officer/Director",
            "title": "Insider",
            "transaction_type": "Form-4 Filing",
            "shares": np.nan,
            "price": np.nan,
            "value": np.nan,
            "accession": acc,
        })

    if not rows:
        return _empty_insider_df()

    df = pd.DataFrame(rows)
    df.sort_values("date", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info("Found %d Form-4 filings for %s", len(df), ticker)
    return df


def fetch_insider_trades_yf(ticker: str) -> pd.DataFrame:
    """
    Fallback: pull insider-transaction table that Yahoo Finance exposes.
    This often contains richer per-transaction detail (buyer name, shares, value).
    """
    logger.info("Fetching Yahoo Finance insider data for %s", ticker)
    stock = yf.Ticker(ticker)
    try:
        insider_df = stock.insider_transactions
        if insider_df is None or insider_df.empty:
            insider_df = stock.get_insider_transactions()
    except Exception:
        insider_df = None

    if insider_df is None or insider_df.empty:
        return _empty_insider_df()

    rename_map = {}
    for col in insider_df.columns:
        cl = col.lower()
        if "date" in cl or "start" in cl:
            rename_map[col] = "date"
        elif "insider" in cl or "name" in cl:
            rename_map[col] = "insider_name"
        elif "title" in cl or "relation" in cl or "position" in cl:
            rename_map[col] = "title"
        elif "transaction" in cl or "type" in cl or "text" in cl:
            rename_map[col] = "transaction_type"
        elif "share" in cl or "unit" in cl:
            rename_map[col] = "shares"
        elif "value" in cl:
            rename_map[col] = "value"
        elif "price" in cl:
            rename_map[col] = "price"

    insider_df.rename(columns=rename_map, inplace=True)
    for need in ("date", "insider_name", "title", "transaction_type", "shares", "value"):
        if need not in insider_df.columns:
            insider_df[need] = np.nan

    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.sort_values("date", ascending=False, inplace=True)
    insider_df.reset_index(drop=True, inplace=True)
    return insider_df


def fetch_all_insider_data(ticker: str) -> pd.DataFrame:
    """Merge SEC EDGAR + Yahoo Finance insider data, deduplicate by date."""
    sec_df = fetch_insider_trades(ticker)
    yf_df = fetch_insider_trades_yf(ticker)

    combined = pd.concat([yf_df, sec_df], ignore_index=True)
    if combined.empty:
        return _empty_insider_df()

    combined.sort_values("date", ascending=False, inplace=True)
    combined.drop_duplicates(subset=["date", "insider_name", "shares"], keep="first", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


def _empty_insider_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "date", "insider_name", "title", "transaction_type",
        "shares", "price", "value",
    ])


# =====================================================================
#  Enhanced macro context (multi-API)
# =====================================================================

def fetch_current_macro_context(ticker: str = "", company_name: str = "") -> dict:
    """
    Fetch current-state macro and social signals for a ticker from multiple
    free public APIs.  Returns a flat dict suitable for UI display or
    injection into the inference pipeline as constant features.

    Sources (all fail-safe):
        - Blockchain.com  — BTC network stats
        - Stocktwits      — social bullish/bearish % for the ticker
        - Reddit          — WSB/stocks mention count
        - Alpha Vantage   — FinBERT news sentiment (requires ALPHA_VANTAGE_KEY)
        - Alpha Vantage   — earnings surprise history (requires ALPHA_VANTAGE_KEY)
        - USPTO PatentsView — patent pipeline for tech/pharma stocks
        - Open-Meteo      — weather context (energy demand proxy)
    """
    try:
        from api_integrations import fetch_current_macro_context as _fetch
        return _fetch(ticker=ticker, company_name=company_name)
    except Exception as exc:
        logger.warning("fetch_current_macro_context failed: %s", exc)
        return {}
