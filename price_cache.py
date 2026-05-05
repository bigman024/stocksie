"""
price_cache.py — SQLite-backed price data cache for the momentum screener.

Uses Python's built-in sqlite3 (zero extra dependencies).
DB file: ~/.stock_predictor_cache/prices.db
"""

import json
import logging
import sqlite3
import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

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
            print(f"price_cache: no rows to write for {ticker}")
            return
        with _db_conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO prices "
                "(ticker, date, open, high, low, close, volume, saved_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        print(f"price_cache: wrote {len(rows)} rows for {ticker}")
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


# ── Public API ──────────────────────────────────────────────────────────────

def get_cached_price_data(ticker: str, period: str = "60d") -> pd.DataFrame:
    """Return price DataFrame for ticker. SQLite-first, falls back to yfinance."""
    if not is_cache_enabled():
        return _fetch_yf(ticker, period)

    if _sqlite_is_fresh(ticker):
        df = _sqlite_read(ticker)
        if df is not None and len(df) >= 5:
            return df

    df = _fetch_yf(ticker, period)
    if df is not None and not df.empty:
        _sqlite_write(ticker, df)
    return df if df is not None else pd.DataFrame()


def _fetch_yf(ticker: str, period: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, progress=False,
                         auto_adjust=True, interval="1d")
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def bulk_cache_universe(tickers: list, period: str = "60d") -> dict:
    """Return {ticker: DataFrame} for all tickers. SQLite-first, batch yfinance for misses."""
    if not tickers:
        return {}
    if not is_cache_enabled():
        return _bulk_yf_download(tickers, period)
    return _bulk_sqlite_cache(tickers, period)


def _bulk_sqlite_cache(tickers: list, period: str) -> dict:
    """SQLite-backed bulk cache. Fresh = saved today. Downloads stale/missing in chunks."""
    import time
    import concurrent.futures as _cf
    _log_cache_reads[0] = 0
    fresh = [t for t in tickers if _sqlite_is_fresh(t)]
    to_dl = [t for t in tickers if not _sqlite_is_fresh(t)]

    print(f"Loaded {len(fresh)} from cache, downloading {len(to_dl)} from Yahoo")

    result: dict = {}
    for t in fresh:
        df = _sqlite_read(t)
        if df is not None and not df.empty:
            result[t] = df

    CHUNK = 50
    fetched_count = 0
    total_chunks = (len(to_dl) + CHUNK - 1) // CHUNK if to_dl else 0

    for i in range(0, len(to_dl), CHUNK):
        chunk = to_dl[i:i + CHUNK]
        chunk_num = i // CHUNK + 1
        first_t, last_t = chunk[0], chunk[-1]
        print(f"Downloading chunk {chunk_num}/{total_chunks} ({first_t}–{last_t})... saved {fetched_count} tickers so far")
        try:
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
                print(f"price_cache: chunk {chunk_num} returned empty — skipping")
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

    if to_dl:
        print(f"price_cache: total saved {fetched_count}/{len(to_dl)} tickers → {_DB_PATH}")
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


def _bulk_yf_download(tickers: list, period: str) -> dict:
    try:
        raw = yf.download(
            tickers, period=period,
            group_by="ticker", auto_adjust=True,
            threads=True, progress=False,
        )
        return _split_batch(raw, tickers)
    except Exception:
        return {t: pd.DataFrame() for t in tickers}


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
