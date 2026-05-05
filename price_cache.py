"""
price_cache.py — PostgreSQL-backed price data cache for the momentum screener.

Uses the same DATABASE_URL / psycopg2 connection pattern as api.py.
All functions fall back to direct yfinance fetches if the database is unavailable.
"""

import os
import json
import logging
import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ── File cache (pickle — no extra dependencies) ─────────────────────────────

_PARQUET_DIR = Path.home() / ".stock_predictor_cache"
try:
    _PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    _test_file = _PARQUET_DIR / ".write_test"
    _test_file.write_text("ok")
    _test_file.unlink()
    print(f"price_cache: cache directory OK → {_PARQUET_DIR}")
except Exception as _dir_exc:
    print(f"price_cache: WARNING — cache directory not writable: {_PARQUET_DIR} ({_dir_exc})")

def _parquet_path(ticker: str) -> Path:
    safe = ticker.replace("/", "_").replace(".", "_")
    return _PARQUET_DIR / f"{safe}.pkl"

def _parquet_is_fresh(ticker: str) -> bool:
    p = _parquet_path(ticker)
    if not p.exists():
        return False
    age = dt.datetime.utcnow() - dt.datetime.utcfromtimestamp(p.stat().st_mtime)
    return age.total_seconds() < get_cache_ttl_hours() * 3600

def _parquet_read(ticker: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_pickle(_parquet_path(ticker))
        return df if not df.empty else None
    except Exception:
        return None

def _parquet_write(ticker: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    try:
        df.to_pickle(_parquet_path(ticker))
    except Exception as exc:
        print(f"price_cache: write FAILED for {ticker}: {exc}")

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

# Ensure config has cache keys on first import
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

# ── Database connection ─────────────────────────────────────────────────────

_db_pool = None

_log_cache_reads = [0]  # counter for limiting "Loaded from cache" prints

def _get_pool():
    global _db_pool
    if _db_pool is not None:
        return _db_pool
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        print("price_cache: DATABASE_URL not set — running without DB cache")
        return None
    try:
        import psycopg2.pool
        _db_pool = psycopg2.pool.ThreadedConnectionPool(1, 5, db_url)
        print("price_cache: DB connected")
        logger.info("price_cache: DB pool created")
        _init_schema()
    except Exception as exc:
        print(f"price_cache: DB connection failed: {exc}")
        logger.warning("price_cache: DB pool creation failed: %s", exc)
    return _db_pool


def _init_schema() -> None:
    pool = _get_pool()
    if not pool:
        return
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS price_cache (
                    ticker      TEXT NOT NULL,
                    date        DATE NOT NULL,
                    open        FLOAT,
                    high        FLOAT,
                    low         FLOAT,
                    close       FLOAT,
                    volume      BIGINT,
                    updated_at  TIMESTAMP DEFAULT NOW(),
                    PRIMARY KEY (ticker, date)
                )
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_price_cache_ticker
                ON price_cache(ticker)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_price_cache_date
                ON price_cache(date)
            """)
        conn.commit()
        logger.info("price_cache: schema ready")
    except Exception as exc:
        logger.warning("price_cache: schema init failed: %s", exc)
        conn.rollback()
    finally:
        pool.putconn(conn)


# ── Staleness check ─────────────────────────────────────────────────────────

def _cache_cutoff() -> dt.datetime:
    """Return the datetime before which cached data is considered stale."""
    ttl = dt.timedelta(hours=get_cache_ttl_hours())
    now = dt.datetime.utcnow()
    # On weekends, treat Friday close as acceptable
    weekday = now.weekday()
    if weekday == 5:  # Saturday
        now -= dt.timedelta(days=1)
    elif weekday == 6:  # Sunday
        now -= dt.timedelta(days=2)
    return now - ttl


def _is_ticker_fresh(ticker: str, pool) -> bool:
    """Return True if this ticker has rows updated after the cache cutoff."""
    conn = pool.getconn()
    try:
        cutoff = _cache_cutoff()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM price_cache WHERE ticker = %s "
                "AND updated_at > %s LIMIT 1",
                (ticker, cutoff),
            )
            return cur.fetchone() is not None
    except Exception:
        return False
    finally:
        pool.putconn(conn)


# ── Read from cache ─────────────────────────────────────────────────────────

def _read_cached(ticker: str, period: str, pool) -> Optional[pd.DataFrame]:
    """Return a DataFrame from the cache, or None if not enough data."""
    conn = pool.getconn()
    try:
        days_back = _period_to_days(period) + 10  # small buffer
        since = dt.date.today() - dt.timedelta(days=days_back)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM price_cache "
                "WHERE ticker = %s AND date >= %s "
                "ORDER BY date ASC",
                (ticker, since),
            )
            rows = cur.fetchall()
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        if _log_cache_reads[0] < 3:
            print(f"price_cache: loaded {ticker} from cache: {len(df)} rows")
            _log_cache_reads[0] += 1
        return df
    except Exception as exc:
        logger.debug("price_cache read error for %s: %s", ticker, exc)
        return None
    finally:
        pool.putconn(conn)


def _period_to_days(period: str) -> int:
    unit = period[-1].lower()
    val = int(period[:-1])
    return {"d": val, "mo": val * 31, "y": val * 365}.get(unit, 60)


# ── Write to cache ──────────────────────────────────────────────────────────

def update_price_cache(ticker: str, df: pd.DataFrame) -> None:
    """Upsert DataFrame rows into price_cache for the given ticker."""
    if df is None or df.empty:
        return
    pool = _get_pool()
    if not pool:
        return
    conn = pool.getconn()
    try:
        rows = []
        for idx, row in df.iterrows():
            date = idx.date() if hasattr(idx, "date") else idx
            rows.append((
                ticker, date,
                _safe_float(row.get("Open")),
                _safe_float(row.get("High")),
                _safe_float(row.get("Low")),
                _safe_float(row.get("Close")),
                _safe_int(row.get("Volume")),
            ))
        if not rows:
            return
        with conn.cursor() as cur:
            from psycopg2.extras import execute_values
            execute_values(cur, """
                INSERT INTO price_cache (ticker, date, open, high, low, close, volume, updated_at)
                VALUES %s
                ON CONFLICT (ticker, date) DO UPDATE SET
                    open       = EXCLUDED.open,
                    high       = EXCLUDED.high,
                    low        = EXCLUDED.low,
                    close      = EXCLUDED.close,
                    volume     = EXCLUDED.volume,
                    updated_at = NOW()
            """, rows)
        conn.commit()
        print(f"price_cache: cached {len(rows)} rows for {ticker}")
        logger.debug("price_cache: upserted %d rows for %s", len(rows), ticker)
    except Exception as exc:
        print(f"price_cache: upsert FAILED for {ticker}: {exc}")
        logger.warning("price_cache upsert failed for %s: %s", ticker, exc)
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        pool.putconn(conn)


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
    """
    Return price DataFrame for ticker. Reads from cache if fresh, else
    fetches from yfinance, stores to cache, and returns.
    Falls back to parquet file cache, then direct yfinance fetch if DB unavailable.
    """
    if not is_cache_enabled():
        return _fetch_yf(ticker, period)

    pool = _get_pool()
    if pool and _is_ticker_fresh(ticker, pool):
        df = _read_cached(ticker, period, pool)
        if df is not None and len(df) >= 10:
            return df

    # Parquet fallback when no DB
    if not pool and _parquet_is_fresh(ticker):
        df = _parquet_read(ticker)
        if df is not None and len(df) >= 5:
            return df

    df = _fetch_yf(ticker, period)
    if df is not None and not df.empty:
        if pool:
            update_price_cache(ticker, df)
        else:
            _parquet_write(ticker, df)
    return df


def _fetch_yf(ticker: str, period: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, progress=False,
                         auto_adjust=True, interval="1d")
        return df if df is not None else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def bulk_cache_universe(tickers: list, period: str = "60d") -> dict:
    """
    Return {ticker: DataFrame} for all tickers.
    Serves fresh tickers from cache; batch-downloads stale/missing ones from yfinance.
    Falls back to a full yfinance batch if DB unavailable.
    """
    if not tickers:
        return {}

    if not is_cache_enabled():
        return _bulk_yf_download(tickers, period)

    pool = _get_pool()
    if not pool:
        return _bulk_parquet_cache(tickers, period)

    # Reset cache-read log counter for this scan
    _log_cache_reads[0] = 0

    # Classify tickers
    fresh, stale = [], []
    for t in tickers:
        (fresh if _is_ticker_fresh(t, pool) else stale).append(t)

    print(f"Cache: {len(fresh)} fresh, {len(stale)} downloading from Yahoo Finance...")

    # Batch-download stale tickers
    stale_data: dict = {}
    if stale:
        try:
            raw = yf.download(
                " ".join(stale), period=period,
                group_by="ticker", auto_adjust=True,
                threads=True, progress=False,
            )
            stale_data = _split_batch(raw, stale)
        except Exception as exc:
            logger.warning("bulk yf.download failed: %s — trying individually", exc)
            stale_data = {}

        # Upsert downloaded data to cache
        cached_tickers = 0
        cached_rows = 0
        for t, df in stale_data.items():
            if df is not None and not df.empty:
                update_price_cache(t, df)
                cached_tickers += 1
                cached_rows += len(df)
        if cached_tickers:
            print(f"price_cache: bulk upsert complete — {cached_rows} rows for {cached_tickers} tickers")

        # For stale tickers that didn't come back in batch, try individually
        for t in stale:
            if t not in stale_data or stale_data[t] is None or stale_data[t].empty:
                stale_data[t] = get_cached_price_data(t, period)

    # Read fresh tickers from cache
    result: dict = {}
    for t in fresh:
        df = _read_cached(t, period, pool)
        result[t] = df if (df is not None and not df.empty) else stale_data.get(t, pd.DataFrame())

    result.update(stale_data)
    return result


def _bulk_parquet_cache(tickers: list, period: str) -> dict:
    """Parquet-backed bulk cache.
    - Fresh tickers: served from disk instantly.
    - Stale tickers (parquet exists but old): delta-fetch only the missing days.
    - Missing tickers: initial 30d download.
    - Per-ticker 10s timeout; slow/bad tickers are skipped and logged.
    """
    import concurrent.futures as _cf

    _log_cache_reads[0] = 0
    fresh   = [t for t in tickers if _parquet_is_fresh(t)]
    stale   = [t for t in tickers if _parquet_path(t).exists() and not _parquet_is_fresh(t)]
    missing = [t for t in tickers if not _parquet_path(t).exists()]

    print(f"Cache: {len(fresh)} fresh, {len(stale)} stale (delta), {len(missing)} missing (30d)...")

    result: dict = {}
    for t in fresh:
        df = _parquet_read(t)
        if df is not None and not df.empty:
            result[t] = df
            if _log_cache_reads[0] < 3:
                print(f"price_cache: loaded {t} from parquet: {len(df)} rows")
                _log_cache_reads[0] += 1

    def _fetch_one(ticker: str, existing_df):
        try:
            if existing_df is not None and not existing_df.empty:
                last_date = existing_df.index.max()
                if hasattr(last_date, "date"):
                    last_date = last_date.date()
                start = last_date + dt.timedelta(days=1)
                today = dt.date.today()
                if start > today:
                    return ticker, existing_df
                new_df = yf.download(
                    ticker, start=str(start),
                    end=str(today + dt.timedelta(days=1)),
                    progress=False, auto_adjust=True, interval="1d",
                )
                if new_df is not None and not new_df.empty:
                    if isinstance(new_df.columns, pd.MultiIndex):
                        new_df = new_df.copy()
                        new_df.columns = [c[0] for c in new_df.columns]
                    combined = pd.concat([existing_df, new_df])
                    combined = combined[~combined.index.duplicated(keep="last")]
                    combined.sort_index(inplace=True)
                    return ticker, combined
                return ticker, existing_df
            else:
                df = yf.download(ticker, period="90d", progress=False,
                                 auto_adjust=True, interval="1d")
                if df is not None and not df.empty and isinstance(df.columns, pd.MultiIndex):
                    df = df.copy()
                    df.columns = [c[0] for c in df.columns]
                return ticker, (df if df is not None and not df.empty else pd.DataFrame())
        except Exception as exc:
            print(f"price_cache: download error for {ticker}: {exc}")
            return ticker, pd.DataFrame()

    to_download = (
        [(t, _parquet_read(t)) for t in stale] +
        [(t, None) for t in missing]
    )

    if to_download:
        fetched_count = 0
        with _cf.ThreadPoolExecutor(max_workers=20) as ex:
            futs = {ex.submit(_fetch_one, t, existing): t for t, existing in to_download}
            for fut, ticker in list(futs.items()):
                try:
                    _, df = fut.result(timeout=10)
                    if df is not None and not df.empty:
                        _parquet_write(ticker, df)
                        result[ticker] = df
                        fetched_count += 1
                    else:
                        result[ticker] = pd.DataFrame()
                except _cf.TimeoutError:
                    print(f"skipped {ticker} — timeout")
                    result[ticker] = pd.DataFrame()
                except Exception:
                    result[ticker] = pd.DataFrame()
        if fetched_count:
            print(f"price_cache: parquet wrote {fetched_count} tickers to {_PARQUET_DIR}")

    return result


def _bulk_yf_download(tickers: list, period: str) -> dict:
    """Direct yfinance batch download with no caching."""
    try:
        raw = yf.download(
            " ".join(tickers), period=period,
            group_by="ticker", auto_adjust=True,
            threads=True, progress=False,
        )
        return _split_batch(raw, tickers)
    except Exception:
        return {t: pd.DataFrame() for t in tickers}


def _split_batch(raw: pd.DataFrame, tickers: list) -> dict:
    """Split a group_by='ticker' batch download result into per-ticker DataFrames."""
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
            # Non-MultiIndex result — only valid if exactly one ticker was requested
            if len(tickers) == 1:
                result[tickers[0]] = raw.copy()
            else:
                # Can't safely attribute a flat DataFrame to multiple tickers
                return {t: pd.DataFrame() for t in tickers}
    except Exception:
        return {t: pd.DataFrame() for t in tickers}
    return result


def get_cache_stats(tickers: list) -> dict:
    """Return {"fresh": int, "stale": int, "missing": int} for a list of tickers."""
    pool = _get_pool()
    if not pool:
        fresh = sum(1 for t in tickers if _parquet_is_fresh(t))
        stale = sum(1 for t in tickers if _parquet_path(t).exists() and not _parquet_is_fresh(t))
        return {"fresh": fresh, "stale": stale, "missing": len(tickers) - fresh - stale}
    fresh_count = stale_count = missing_count = 0
    cutoff = _cache_cutoff()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            for t in tickers:
                cur.execute(
                    "SELECT MAX(updated_at) FROM price_cache WHERE ticker = %s",
                    (t,),
                )
                row = cur.fetchone()
                if row and row[0]:
                    if row[0] > cutoff:
                        fresh_count += 1
                    else:
                        stale_count += 1
                else:
                    missing_count += 1
    except Exception:
        missing_count = len(tickers)
    finally:
        pool.putconn(conn)
    return {"fresh": fresh_count, "stale": stale_count, "missing": missing_count}
