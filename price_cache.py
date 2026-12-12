"""
price_cache.py — SQLite-backed price data cache for the momentum screener.

Uses Python's built-in sqlite3 (zero extra dependencies for caching).
Price data fetched from Polygon.io REST API (falls back to yfinance if no key).
DB file: ~/.stock_predictor_cache/prices.db
"""

import json
import logging
import os
import sqlite3
import time
import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ── Polygon config ────────────────────────────────────────────────────────────

_POLYGON_BASE = "https://api.polygon.io"


def _has_polygon() -> bool:
    return bool(os.environ.get("POLYGON_API_KEY"))


def _polygon_headers() -> dict:
    key = os.environ.get("POLYGON_API_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


# ── SQLite setup ─────────────────────────────────────────────────────────────

_CACHE_DIR = Path.home() / ".stock_predictor_cache"
try:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _test_file = _CACHE_DIR / ".write_test"
    _test_file.write_text("ok")
    _test_file.unlink()
    print(f"price_cache: cache directory OK → {_CACHE_DIR}")
except Exception as _dir_exc:
    print(f"price_cache: WARNING — cache directory not writable: {_CACHE_DIR} ({_dir_exc})")

_DB_PATH = _CACHE_DIR / "prices.db"
print(f"price_cache: SQLite DB → {_DB_PATH}")
print(f"price_cache: data source → {'Polygon.io' if _has_polygon() else 'yfinance (fallback)'}")
# POLYGON_API_KEY kept as empty string alias for backwards compat with any callers
POLYGON_API_KEY = ""


def _db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _sqlite_init() -> None:
    try:
        with _db_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prices (
                    ticker   TEXT,
                    date     TEXT,
                    open     REAL,
                    high     REAL,
                    low      REAL,
                    close    REAL,
                    volume   INTEGER,
                    saved_at TEXT,
                    PRIMARY KEY (ticker, date)
                )
            """)
            conn.commit()
        print(f"price_cache: SQLite schema OK ({_DB_PATH})")
    except Exception as exc:
        print(f"price_cache: SQLite schema init FAILED: {exc}")


_sqlite_init()

_log_cache_reads = [0]

# ── Sector / industry JSON cache (7-day TTL, avoids repeated yfinance .info calls) ──

_SECTOR_CACHE_PATH = _CACHE_DIR / "sectors.json"
_SECTOR_TTL_DAYS = 7


def _sector_cache_load() -> dict:
    try:
        if _SECTOR_CACHE_PATH.exists():
            return json.loads(_SECTOR_CACHE_PATH.read_text())
    except Exception:
        pass
    return {}


def _sector_cache_save(data: dict) -> None:
    try:
        _SECTOR_CACHE_PATH.write_text(json.dumps(data))
    except Exception:
        pass


def get_sector_info(tickers: list) -> dict:
    """Return {ticker: {"sector": ..., "industry": ..., "name": ...}} for each ticker.

    Serves from a JSON file cache (7-day TTL) to avoid hammering Yahoo Finance.
    Only fetches tickers that are missing or stale.
    """
    cache = _sector_cache_load()
    today = dt.date.today().isoformat()
    cutoff = (dt.date.today() - dt.timedelta(days=_SECTOR_TTL_DAYS)).isoformat()

    result = {}
    to_fetch = []
    for t in tickers:
        entry = cache.get(t)
        if entry and entry.get("fetched_on", "") >= cutoff:
            result[t] = entry
        else:
            to_fetch.append(t)

    if to_fetch:
        import concurrent.futures as _cf
        import yfinance as _yf

        def _fetch_one(ticker):
            try:
                info = _yf.Ticker(ticker).info or {}
                return ticker, {
                    "sector":   info.get("sector", "Unknown") or "Unknown",
                    "industry": info.get("industry", "") or "",
                    "name":     info.get("shortName", ticker) or ticker,
                    "fetched_on": today,
                }
            except Exception:
                return ticker, {"sector": "Unknown", "industry": "", "name": ticker, "fetched_on": today}

        # 3 workers max to avoid Yahoo Finance rate limits
        with _cf.ThreadPoolExecutor(max_workers=3) as ex:
            for ticker, entry in ex.map(_fetch_one, to_fetch):
                result[ticker] = entry
                cache[ticker] = entry

        _sector_cache_save(cache)

    return result


def _sqlite_is_fresh(ticker: str) -> bool:
    today = dt.date.today().isoformat()
    try:
        with _db_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM prices WHERE ticker=? AND saved_at>=? LIMIT 1",
                (ticker, today),
            ).fetchone()
        return row is not None
    except Exception:
        return False


def _sqlite_read(ticker: str) -> Optional[pd.DataFrame]:
    try:
        with _db_conn() as conn:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM prices WHERE ticker=? ORDER BY date ASC",
                (ticker,),
            ).fetchall()
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        return df if not df.empty else None
    except Exception as exc:
        logger.debug("price_cache read error for %s: %s", ticker, exc)
        return None


def _sqlite_write(ticker: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    saved_at = dt.datetime.utcnow().isoformat()
    try:
        rows = []
        for idx, row in df.iterrows():
            close_val = row.get("Close")
            if close_val is None or (hasattr(close_val, '__class__') and str(close_val) == "nan"):
                continue
            try:
                if float(close_val) == 0:
                    continue
            except (TypeError, ValueError):
                continue
            date_str = idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10]
            rows.append((
                ticker, date_str,
                _safe_float(row.get("Open")),
                _safe_float(row.get("High")),
                _safe_float(row.get("Low")),
                _safe_float(close_val),
                _safe_int(row.get("Volume")),
                saved_at,
            ))
        if not rows:
            return
        with _db_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO prices "
                "(ticker, date, open, high, low, close, volume, saved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
    except Exception as exc:
        print(f"price_cache: FAILED writing {ticker}: {exc}")


# ── Config ─────────────────────────────────────────────────────────────────

_CONFIG_PATH = Path(__file__).with_name("config.json")


def _load_config() -> dict:
    try:
        if _CONFIG_PATH.exists():
            return json.loads(_CONFIG_PATH.read_text())
    except Exception:
        pass
    return {}


def _save_config(data: dict) -> None:
    try:
        existing = _load_config()
        existing.update(data)
        _CONFIG_PATH.write_text(json.dumps(existing, indent=2))
    except Exception:
        pass


def get_cache_ttl_hours() -> float:
    return float(_load_config().get("cache_ttl_hours", 24))


def is_cache_enabled() -> bool:
    return bool(_load_config().get("cache_enabled", True))


def _ensure_config_defaults():
    cfg = _load_config()
    changed = False
    if "cache_ttl_hours" not in cfg:
        cfg["cache_ttl_hours"] = 24
        changed = True
    if "cache_enabled" not in cfg:
        cfg["cache_enabled"] = True
        changed = True
    if changed:
        try:
            _CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
        except Exception:
            pass


_ensure_config_defaults()


# ── Helpers ─────────────────────────────────────────────────────────────────

def _safe_float(v) -> Optional[float]:
    try:
        return None if v is None or (hasattr(v, "__class__") and str(v) == "nan") else float(v)
    except Exception:
        return None


def _safe_int(v) -> Optional[int]:
    try:
        return None if v is None else int(v)
    except Exception:
        return None


def _trading_days_back(n: int) -> list:
    """Return list of the last n completed trading day date strings (YYYY-MM-DD), newest first."""
    days = []
    d = dt.date.today() - dt.timedelta(days=1)  # never include today (incomplete)
    while len(days) < n:
        if d.weekday() < 5:  # Mon–Fri only
            days.append(d.isoformat())
        d -= dt.timedelta(days=1)
    return days


# ── Polygon API ──────────────────────────────────────────────────────────────

def _polygon_grouped_daily(date_str: str) -> dict:
    """
    Fetch OHLCV for ALL US stocks on one trading day via Polygon grouped daily endpoint.
    Returns {ticker: {"Open": float, "High": float, "Low": float, "Close": float, "Volume": int}}
    Returns {} on error or if market was closed that day.
    """
    url = f"{_POLYGON_BASE}/v2/aggs/grouped/locale/us/market/stocks/{date_str}"
    try:
        resp = requests.get(url, params={"adjusted": "true"}, headers=_polygon_headers(), timeout=15)
        if resp.status_code == 403:
            print(f"price_cache: Polygon 403 — check API key")
            return {}
        if resp.status_code != 200:
            return {}
        data = resp.json()
        if data.get("resultsCount", 0) == 0:
            return {}
        result = {}
        for bar in data.get("results", []):
            ticker = bar.get("T")
            if not ticker:
                continue
            result[ticker] = {
                "Open":   bar.get("o"),
                "High":   bar.get("h"),
                "Low":    bar.get("l"),
                "Close":  bar.get("c"),
                "Volume": bar.get("v"),
            }
        return result
    except Exception as exc:
        logger.debug("Polygon grouped daily error for %s: %s", date_str, exc)
        return {}


def _polygon_ticker_aggs(ticker: str, from_date: str, to_date: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV for one ticker over a date range from Polygon.
    Returns DataFrame with DatetimeIndex and columns [Open, High, Low, Close, Volume].
    """
    url = f"{_POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{from_date}/{to_date}"
    try:
        resp = requests.get(url, params={"adjusted": "true", "limit": 500}, headers=_polygon_headers(), timeout=15)
        if resp.status_code != 200:
            return pd.DataFrame()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return pd.DataFrame()
        rows = []
        for bar in results:
            rows.append({
                "Date":   pd.Timestamp(bar["t"], unit="ms", tz="UTC").normalize().tz_localize(None),
                "Open":   bar.get("o"),
                "High":   bar.get("h"),
                "Low":    bar.get("l"),
                "Close":  bar.get("c"),
                "Volume": bar.get("v"),
            })
        df = pd.DataFrame(rows).set_index("Date").sort_index()
        return df
    except Exception as exc:
        logger.debug("Polygon ticker aggs error for %s: %s", ticker, exc)
        return pd.DataFrame()


def _fetch_polygon(ticker: str, period_days: int = 90) -> pd.DataFrame:
    """Fetch single ticker history from Polygon. Never requests today — no NaN rows."""
    to_date = (dt.date.today() - dt.timedelta(days=1)).isoformat()
    from_date = (dt.date.today() - dt.timedelta(days=period_days + 30)).isoformat()
    return _polygon_ticker_aggs(ticker, from_date, to_date)


# ── yfinance fallback (used only when no Polygon key) ────────────────────────

def _fetch_yf(ticker: str, period: str) -> pd.DataFrame:
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False,
                         auto_adjust=True, interval="1d")
        if df is not None and not df.empty:
            # Drop today's incomplete row
            yesterday = (dt.date.today() - dt.timedelta(days=1)).isoformat()
            df = df[df.index.strftime("%Y-%m-%d") <= yesterday]
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _bulk_yf_download(tickers: list, period: str) -> dict:
    try:
        import yfinance as yf
        raw = yf.download(
            tickers, period=period,
            group_by="ticker", auto_adjust=True,
            threads=True, progress=False,
        )
        return _split_batch(raw, tickers)
    except Exception:
        return {t: pd.DataFrame() for t in tickers}


# ── Public API ──────────────────────────────────────────────────────────────

def get_cached_price_data(ticker: str, period: str = "60d") -> pd.DataFrame:
    """Return price DataFrame for ticker. SQLite-first, then Polygon, then yfinance."""
    if not is_cache_enabled():
        if _has_polygon():
            return _fetch_polygon(ticker)
        return _fetch_yf(ticker, period)

    if _sqlite_is_fresh(ticker):
        df = _sqlite_read(ticker)
        if df is not None and len(df) >= 5:
            return df

    if _has_polygon():
        df = _fetch_polygon(ticker)
    else:
        df = _fetch_yf(ticker, period)

    if df is not None and not df.empty:
        _sqlite_write(ticker, df)
    return df if df is not None else pd.DataFrame()


def bulk_cache_universe(tickers: list, period: str = "60d") -> dict:
    """Return {ticker: DataFrame} for all tickers. SQLite-first, Polygon for misses."""
    if not tickers:
        return {}
    if not is_cache_enabled():
        if _has_polygon():
            return _bulk_polygon_download(tickers)
        return _bulk_yf_download(tickers, period)
    return _bulk_sqlite_cache(tickers)


def _bulk_sqlite_cache(tickers: list) -> dict:
    """SQLite-backed bulk cache. Fresh = saved today. Downloads missing via Polygon."""
    _log_cache_reads[0] = 0
    fresh = [t for t in tickers if _sqlite_is_fresh(t)]
    to_dl = [t for t in tickers if not _sqlite_is_fresh(t)]

    source = "Polygon.io" if _has_polygon() else "Yahoo Finance"
    print(f"Loaded {len(fresh)} from cache, downloading {len(to_dl)} from {source}")

    result: dict = {}
    for t in fresh:
        df = _sqlite_read(t)
        if df is not None and not df.empty:
            result[t] = df

    if not to_dl:
        return result

    if _has_polygon():
        _bulk_polygon_fill(to_dl, result)
    else:
        _bulk_yf_fill(to_dl, result)

    return result


def _bulk_polygon_fill(to_dl: list, result: dict) -> None:
    """
    Fill missing tickers using Polygon grouped daily endpoint.
    Strategy: fetch last 90 trading days (one call per day).
    Free tier = 5 calls/min → sleep 12s between calls.
    Saves to SQLite after each day so progress is preserved.
    """
    trading_days = _trading_days_back(90)
    total_days = len(trading_days)

    # Accumulate per-ticker rows across all days: {ticker: [{date, o, h, l, c, v}, ...]}
    ticker_rows: dict = {t: [] for t in to_dl}
    to_dl_set = set(to_dl)

    for day_num, date_str in enumerate(reversed(trading_days), 1):  # oldest first
        print(f"Polygon: fetching day {day_num}/{total_days} ({date_str})...")
        day_data = _polygon_grouped_daily(date_str)

        hits = 0
        for ticker in to_dl_set:
            bar = day_data.get(ticker)
            if bar and bar.get("Close"):
                ticker_rows[ticker].append({
                    "Date":   pd.Timestamp(date_str),
                    "Open":   bar["Open"],
                    "High":   bar["High"],
                    "Low":    bar["Low"],
                    "Close":  bar["Close"],
                    "Volume": bar["Volume"],
                })
                hits += 1

        print(f"  → {hits}/{len(to_dl)} tickers had data on {date_str}")

        # Free tier: 5 calls/min. Sleep 12s between calls to stay under limit.
        if day_num < total_days:
            time.sleep(12)

    # Build DataFrames and write to SQLite
    saved = 0
    for ticker, rows in ticker_rows.items():
        if rows:
            df = pd.DataFrame(rows).set_index("Date").sort_index()
            _sqlite_write(ticker, df)
            result[ticker] = df
            saved += 1
        else:
            result[ticker] = pd.DataFrame()

    print(f"Polygon: saved {saved}/{len(to_dl)} tickers to SQLite → {_DB_PATH}")


def _bulk_yf_fill(to_dl: list, result: dict) -> None:
    """yfinance fallback for bulk fill when no Polygon key."""
    import concurrent.futures as _cf

    CHUNK = 50
    fetched_count = 0
    total_chunks = (len(to_dl) + CHUNK - 1) // CHUNK

    for i in range(0, len(to_dl), CHUNK):
        chunk = to_dl[i:i + CHUNK]
        chunk_num = i // CHUNK + 1
        first_t, last_t = chunk[0], chunk[-1]
        print(f"Downloading chunk {chunk_num}/{total_chunks} ({first_t}–{last_t})... saved {fetched_count} tickers so far")
        try:
            import yfinance as yf
            with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
                _fut = _ex.submit(
                    yf.download, chunk,
                    period="90d", group_by="ticker",
                    auto_adjust=True, threads=True, progress=False,
                )
                try:
                    raw = _fut.result(timeout=30)
                except _cf.TimeoutError:
                    print(f"price_cache: chunk {chunk_num} timed out after 30s — skipping")
                    for t in chunk:
                        result[t] = pd.DataFrame()
                    time.sleep(2)
                    continue

            if raw is None or (hasattr(raw, "empty") and raw.empty):
                for t in chunk:
                    result[t] = pd.DataFrame()
                time.sleep(2)
                continue

            chunk_written = 0
            for t in chunk:
                try:
                    df = _extract_ticker(raw, t, len(chunk))
                    if df is not None and not df.empty:
                        if isinstance(df.columns, pd.MultiIndex):
                            df.columns = [c[0] for c in df.columns]
                        _sqlite_write(t, df)
                        result[t] = df
                        fetched_count += 1
                        chunk_written += 1
                    else:
                        result[t] = pd.DataFrame()
                except Exception as exc:
                    print(f"price_cache: error extracting {t}: {exc}")
                    result[t] = pd.DataFrame()

            print(f"price_cache: chunk {chunk_num}/{total_chunks}: saved {chunk_written}/{len(chunk)} tickers")

        except Exception as exc:
            print(f"price_cache: batch download error (chunk {chunk_num}): {exc}")
            for t in chunk:
                result[t] = pd.DataFrame()

        time.sleep(2)

    print(f"price_cache: total saved {fetched_count}/{len(to_dl)} tickers → {_DB_PATH}")


def _bulk_polygon_download(tickers: list) -> dict:
    """Direct Polygon download (cache disabled path)."""
    result = {}
    for ticker in tickers:
        result[ticker] = _fetch_polygon(ticker)
        time.sleep(0.2)
    return result


def _extract_ticker(raw: pd.DataFrame, ticker: str, chunk_size: int) -> Optional[pd.DataFrame]:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        if ticker in lvl0:
            return raw[ticker].copy()
        elif ticker in lvl1:
            return raw.xs(ticker, axis=1, level=1).copy()
        return None
    elif chunk_size == 1:
        return raw.copy()
    return None


def _split_batch(raw: pd.DataFrame, tickers: list) -> dict:
    result = {}
    if raw is None or raw.empty:
        return {t: pd.DataFrame() for t in tickers}
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            lvl1 = set(raw.columns.get_level_values(1))
            for t in tickers:
                try:
                    if t in lvl0:
                        df = raw[t].copy()
                    elif t in lvl1:
                        df = raw.xs(t, axis=1, level=1).copy()
                    else:
                        df = pd.DataFrame()
                    result[t] = df if not df.empty else pd.DataFrame()
                except Exception:
                    result[t] = pd.DataFrame()
        else:
            if len(tickers) == 1:
                result[tickers[0]] = raw.copy()
            else:
                return {t: pd.DataFrame() for t in tickers}
    except Exception:
        return {t: pd.DataFrame() for t in tickers}
    return result


def get_cache_stats(tickers: list) -> dict:
    """Return {"fresh": int, "stale": int, "missing": int} for a list of tickers."""
    fresh_count = stale_count = missing_count = 0
    today = dt.date.today().isoformat()
    try:
        with _db_conn() as conn:
            for t in tickers:
                row = conn.execute(
                    "SELECT MAX(saved_at) FROM prices WHERE ticker=?", (t,)
                ).fetchone()
                if not row or not row[0]:
                    missing_count += 1
                elif row[0][:10] >= today:
                    fresh_count += 1
                else:
                    stale_count += 1
    except Exception:
        missing_count = len(tickers)
    return {"fresh": fresh_count, "stale": stale_count, "missing": missing_count}


def update_price_cache(ticker: str, df: pd.DataFrame) -> None:
    """Public alias — used by external callers."""
    _sqlite_write(ticker, df)
