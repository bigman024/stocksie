"""
FastAPI backend for Stock Predictor web app.
Serves REST + SSE; delegates to main.py and valuation_engine / market_news.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

# Headless matplotlib before any main import that might use it
os.environ.setdefault("MPLBACKEND", "Agg")

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

# Import app logic from main (after MPLBACKEND so matplotlib doesn't need display)
from main import (
    ScreenerResult,
    _load_index_universe,
    fetch_bond_market_sentiment,
    fetch_company_info,
    fetch_market_sentiment,
    fetch_sector_sentiment,
    fetch_stock_data,
    generate_market_alerts,
    screen_single_stock,
)
from main import _get_data_fetcher, google_style_stock_search
from main import MLPipeline, analyze_insider_activity, _empty_insider_df
from valuation_engine import run_valuation, generate_valuation_report, ValuationResult
import market_news
from backtest import run_walk_forward_backtest, format_backtest_report, WalkForwardConfig
import cache

logger = logging.getLogger("api")

# TTLs (seconds)
_DASHBOARD_CACHE_TTL = 6 * 3600   # 6h — dashboard result keyed by ticker+date
_SCREENER_CACHE_TTL = 15 * 60     # 15min — per-ticker screener row

app = FastAPI(title="Stock Predictor API", version="1.0.0")

# ─── PostgreSQL connection pool ────────────────────────────────────────
_db_pool = None

def _get_db_pool():
    global _db_pool
    if _db_pool is not None:
        return _db_pool
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        return None
    try:
        import psycopg2.pool
        _db_pool = psycopg2.pool.ThreadedConnectionPool(1, 10, db_url)
        logger.info("PostgreSQL pool created")
        _init_db_schema()
    except Exception as exc:
        logger.warning("DB pool creation failed: %s", exc)
    return _db_pool


def _init_db_schema():
    pool = _get_db_pool()
    if not pool:
        return
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS screener_results (
                    ticker TEXT PRIMARY KEY,
                    company_name TEXT,
                    sector TEXT,
                    industry TEXT,
                    asset_type TEXT,
                    last_price REAL,
                    combined_score REAL,
                    signal TEXT,
                    insider_score REAL,
                    ml_bullish_pct REAL,
                    fair_value REAL,
                    valuation_verdict TEXT,
                    return_1d_pct REAL,
                    return_1w_pct REAL,
                    return_1m_pct REAL,
                    return_1y_pct REAL,
                    dividend_yield REAL,
                    flags INTEGER,
                    net_insider REAL,
                    updated_at TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS stocks (
                    ticker TEXT PRIMARY KEY,
                    company_name TEXT,
                    sector TEXT,
                    industry TEXT,
                    asset_type TEXT,
                    last_price REAL,
                    market_cap REAL,
                    updated_at TIMESTAMP DEFAULT NOW()
                )
            """)
        conn.commit()
        logger.info("DB schema ready")
    except Exception as exc:
        logger.warning("DB schema init failed: %s", exc)
        conn.rollback()
    finally:
        pool.putconn(conn)


def _upsert_stocks(results: list):
    """Upsert lightweight price/sector data into the stocks table."""
    pool = _get_db_pool()
    if not pool or not results:
        return
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            for r in results:
                cur.execute("""
                    INSERT INTO stocks (ticker, company_name, sector, industry, asset_type,
                        last_price, market_cap, updated_at)
                    VALUES (%(ticker)s, %(company_name)s, %(sector)s, %(industry)s, %(asset_type)s,
                        %(last_price)s, %(market_cap)s, NOW())
                    ON CONFLICT (ticker) DO UPDATE SET
                        company_name = EXCLUDED.company_name,
                        sector = EXCLUDED.sector,
                        industry = EXCLUDED.industry,
                        last_price = EXCLUDED.last_price,
                        market_cap = EXCLUDED.market_cap,
                        updated_at = NOW()
                """, r)
        conn.commit()
    except Exception as exc:
        logger.warning("stocks upsert failed: %s", exc)
        conn.rollback()
    finally:
        pool.putconn(conn)


def _refresh_prices():
    """Fetch fast_info for all universe tickers and upsert to stocks table."""
    import yfinance as yf
    import concurrent.futures as _cf
    universe = _load_index_universe()

    def _fetch_one(ticker):
        try:
            t = yf.Ticker(ticker)
            fi = t.fast_info
            info = t.info or {}
            price = getattr(fi, "last_price", None) or getattr(fi, "regularMarketPrice", None)
            if not price:
                return None
            return {
                "ticker": ticker,
                "company_name": info.get("longName") or info.get("shortName") or ticker,
                "sector": info.get("sector") or "",
                "industry": info.get("industry") or "",
                "asset_type": "stock",
                "last_price": float(price),
                "market_cap": getattr(fi, "market_cap", None),
            }
        except Exception:
            return None

    with _cf.ThreadPoolExecutor(max_workers=20) as ex:
        rows = [r for r in ex.map(_fetch_one, universe) if r]
    _upsert_stocks(rows)
    logger.info("Price refresh: upserted %d tickers", len(rows))


def _start_price_refresh_loop():
    def _loop():
        while True:
            try:
                _refresh_prices()
            except Exception as exc:
                logger.warning("Price refresh loop error: %s", exc)
            time.sleep(60)
    threading.Thread(target=_loop, daemon=True).start()


def _query_stocks_by_sector(sectors: list, limit: int = 12) -> list:
    """Return tickers from the stocks table matching given sectors/industries."""
    pool = _get_db_pool()
    if pool and sectors:
        conn = pool.getconn()
        try:
            with conn.cursor() as cur:
                placeholders = " OR ".join(
                    ["(sector ILIKE %s OR industry ILIKE %s)"] * len(sectors)
                )
                params = [p for s in sectors for p in (f"%{s}%", f"%{s}%")] + [limit]
                cur.execute(
                    f"SELECT ticker FROM stocks WHERE {placeholders} "
                    f"ORDER BY market_cap DESC NULLS LAST LIMIT %s",
                    params,
                )
                return [row[0] for row in cur.fetchall()]
        except Exception as exc:
            logger.warning("stocks sector query failed: %s", exc)
        finally:
            pool.putconn(conn)
    # fallback: filter universe by name heuristic
    universe = _load_index_universe()
    return universe[:limit]


def _upsert_screener_results(results: List[Dict[str, Any]]):
    pool = _get_db_pool()
    if not pool:
        return
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            for r in results:
                cur.execute("""
                    INSERT INTO screener_results (
                        ticker, company_name, sector, industry, asset_type,
                        last_price, combined_score, signal, insider_score, ml_bullish_pct,
                        fair_value, valuation_verdict,
                        return_1d_pct, return_1w_pct, return_1m_pct, return_1y_pct,
                        dividend_yield, flags, net_insider, updated_at
                    ) VALUES (
                        %(ticker)s, %(company_name)s, %(sector)s, %(industry)s, %(asset_type)s,
                        %(last_price)s, %(combined_score)s, %(signal)s, %(insider_score)s, %(ml_bullish_pct)s,
                        %(fair_value)s, %(valuation_verdict)s,
                        %(return_1d_pct)s, %(return_1w_pct)s, %(return_1m_pct)s, %(return_1y_pct)s,
                        %(dividend_yield)s, %(flags)s, %(net_insider)s, NOW()
                    )
                    ON CONFLICT (ticker) DO UPDATE SET
                        company_name = EXCLUDED.company_name,
                        sector = EXCLUDED.sector,
                        industry = EXCLUDED.industry,
                        asset_type = EXCLUDED.asset_type,
                        last_price = EXCLUDED.last_price,
                        combined_score = EXCLUDED.combined_score,
                        signal = EXCLUDED.signal,
                        insider_score = EXCLUDED.insider_score,
                        ml_bullish_pct = EXCLUDED.ml_bullish_pct,
                        fair_value = EXCLUDED.fair_value,
                        valuation_verdict = EXCLUDED.valuation_verdict,
                        return_1d_pct = EXCLUDED.return_1d_pct,
                        return_1w_pct = EXCLUDED.return_1w_pct,
                        return_1m_pct = EXCLUDED.return_1m_pct,
                        return_1y_pct = EXCLUDED.return_1y_pct,
                        dividend_yield = EXCLUDED.dividend_yield,
                        flags = EXCLUDED.flags,
                        net_insider = EXCLUDED.net_insider,
                        updated_at = NOW()
                """, {
                    "ticker": r.get("ticker"),
                    "company_name": r.get("company_name"),
                    "sector": r.get("sector"),
                    "industry": r.get("industry"),
                    "asset_type": r.get("asset_type"),
                    "last_price": r.get("last_price"),
                    "combined_score": r.get("combined_score"),
                    "signal": r.get("signal"),
                    "insider_score": r.get("insider_score"),
                    "ml_bullish_pct": r.get("ml_bullish_pct"),
                    "fair_value": r.get("fair_value"),
                    "valuation_verdict": r.get("valuation_verdict"),
                    "return_1d_pct": r.get("return_1d_pct"),
                    "return_1w_pct": r.get("return_1w_pct"),
                    "return_1m_pct": r.get("return_1m_pct"),
                    "return_1y_pct": r.get("return_1y_pct"),
                    "dividend_yield": r.get("dividend_yield"),
                    "flags": r.get("flags", 0),
                    "net_insider": r.get("net_insider"),
                })
        conn.commit()
        logger.info("Upserted %d screener results to DB", len(results))
    except Exception as exc:
        logger.warning("DB upsert failed: %s", exc)
        conn.rollback()
    finally:
        pool.putconn(conn)

@app.on_event("startup")
async def _startup():
    _get_db_pool()
    threading.Thread(target=_start_price_refresh_loop, daemon=True).start()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://stocksie.netlify.app",
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Screener background tasks ─────────────────────────────────────────
_screener_tasks: Dict[str, Dict[str, Any]] = {}
_screener_tasks_lock = threading.Lock()
_latest_screener_results: List[Dict[str, Any]] = []
_latest_screener_ts: float = 0.0


def _screener_result_to_dict(r: ScreenerResult) -> dict:
    """Convert ScreenerResult to JSON-serializable dict."""
    d = {}
    for f in (
        "ticker", "company_name", "sector", "last_price", "insider_score", "ml_bullish_pct",
        "combined_score", "total_buys", "total_sells", "net_insider", "notable_insiders",
        "most_recent_trade", "price_change_since", "signal", "flags",
        "trade_frequency_adv", "trade_frequency_label", "volume_trend",
        "fair_value", "valuation_verdict", "short_term_fv", "short_term_verdict",
        "dividend_yield", "asset_type",
        "return_1d_pct", "return_1w_pct", "return_1m_pct", "return_1y_pct",
    ):
        v = getattr(r, f, None)
        if v is not None and (isinstance(v, float) and (v != v or abs(v) == float("inf"))):
            v = None  # NaN/Inf
        d[f] = v
    return d


def _run_screener_scan(task_id: str) -> None:
    """Background thread: run full screener and update _screener_tasks[task_id]."""
    global _latest_screener_results, _latest_screener_ts
    universe = _load_index_universe()
    total = len(universe)
    results: List[ScreenerResult] = []
    start_time = time.time()
    max_workers = min(20, total)

    import concurrent.futures

    def scan_one(t: str):
        try:
            return (t, screen_single_stock(t))
        except Exception as exc:
            logger.debug("Screener skip %s: %s", t, exc)
            return (t, None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(scan_one, ticker): ticker for ticker in universe}
        for fut in concurrent.futures.as_completed(futures):
            ticker = futures[fut]
            try:
                _, result = fut.result()
                if result is not None:
                    results.append(result)
            except Exception:
                pass
            completed = sum(1 for f in futures if f.done())
            total_flags = sum(r.flags for r in results)
            with _screener_tasks_lock:
                if task_id in _screener_tasks:
                    _screener_tasks[task_id]["completed"] = completed
                    _screener_tasks[task_id]["total"] = total
                    _screener_tasks[task_id]["signals_found"] = total_flags
                    _screener_tasks[task_id]["progress"] = (
                        f"Loading {completed}/{total} | {total_flags} insider trading signals found"
                    )

    # Sort: signal group then score
    _SG = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
    results.sort(key=lambda r: (_SG.get(r.signal, 2), -r.combined_score))
    elapsed = time.time() - start_time
    with _screener_tasks_lock:
        _screener_tasks[task_id]["status"] = "done"
        _screener_tasks[task_id]["results"] = [_screener_result_to_dict(r) for r in results]
        _screener_tasks[task_id]["elapsed_sec"] = round(elapsed, 1)
        _screener_tasks[task_id]["progress"] = (
            f"Loaded {len(results)} stocks | {sum(r.flags for r in results)} insider signals | {elapsed:.1f}s"
        )
    _latest_screener_results = [_screener_result_to_dict(r) for r in results]
    _latest_screener_ts = time.time()
    threading.Thread(target=_upsert_screener_results, args=(_latest_screener_results,), daemon=True).start()


@app.get("/api/cache/stats")
async def cache_stats():
    return cache.stats()


@app.post("/api/cache/clear")
async def cache_clear(namespace: Optional[str] = None):
    if namespace:
        n = cache.delete(namespace)
    else:
        n = sum(cache.delete(ns) for ns in ("dashboard", "screener", "valuation"))
    return {"deleted": n}


@app.get("/api/screener/start")
async def screener_start():
    """Start a full screener scan. Returns task_id for SSE stream."""
    task_id = str(uuid.uuid4())
    with _screener_tasks_lock:
        _screener_tasks[task_id] = {
            "status": "running",
            "completed": 0,
            "total": 0,
            "signals_found": 0,
            "progress": "Loading 0/0 | 0 insider trading signals found",
            "results": [],
            "elapsed_sec": None,
        }
    threading.Thread(target=_run_screener_scan, args=(task_id,), daemon=True).start()
    return {"task_id": task_id}


@app.get("/api/screener/stream/{task_id}")
async def screener_stream(task_id: str):
    """SSE stream of screener progress and final results."""

    async def event_gen():
        with _screener_tasks_lock:
            state = _screener_tasks.get(task_id)
        if not state:
            yield {"data": json.dumps({"error": "unknown task_id"})}
            return
        while state.get("status") == "running":
            with _screener_tasks_lock:
                state = dict(_screener_tasks.get(task_id, {}))
            yield {"data": json.dumps(state)}
            await asyncio.sleep(1)
        with _screener_tasks_lock:
            state = dict(_screener_tasks.get(task_id, {}))
        yield {"data": json.dumps(state)}

    return EventSourceResponse(event_gen())


@app.get("/api/screener/results")
async def screener_results():
    """Latest cached screener results (e.g. after page reload)."""
    return {"results": _latest_screener_results, "timestamp": _latest_screener_ts}


# ─── Database: persistent screener results ────────────────────────────
@app.get("/api/db/stocks")
async def db_stocks(
    q: str = "",
    sector: str = "",
    signal: str = "",
    min_score: float = 0,
    limit: int = 200,
):
    """Query persisted screener results from PostgreSQL."""
    pool = _get_db_pool()
    if not pool:
        # Fall back to latest in-memory results if DB not configured
        results = _latest_screener_results
        if q:
            q_up = q.upper()
            results = [r for r in results if q_up in (r.get("ticker") or "") or q_up in (r.get("company_name") or "").upper()]
        if sector:
            results = [r for r in results if (r.get("sector") or "") == sector]
        if signal:
            results = [r for r in results if (r.get("signal") or "") == signal.upper()]
        if min_score:
            results = [r for r in results if (r.get("combined_score") or 0) >= min_score]
        return {"source": "memory", "count": len(results[:limit]), "stocks": results[:limit]}

    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            where, params = ["1=1"], []
            if q:
                where.append("(ticker ILIKE %s OR company_name ILIKE %s)")
                params += [f"%{q}%", f"%{q}%"]
            if sector:
                where.append("sector = %s")
                params.append(sector)
            if signal:
                where.append("signal = %s")
                params.append(signal.upper())
            if min_score:
                where.append("combined_score >= %s")
                params.append(min_score)
            params.append(limit)
            cur.execute(
                f"SELECT ticker, company_name, sector, industry, asset_type, "
                f"last_price, combined_score, signal, insider_score, ml_bullish_pct, "
                f"fair_value, valuation_verdict, return_1d_pct, return_1w_pct, "
                f"return_1m_pct, return_1y_pct, dividend_yield, flags, net_insider, updated_at "
                f"FROM screener_results WHERE {' AND '.join(where)} "
                f"ORDER BY combined_score DESC NULLS LAST LIMIT %s",
                params,
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
            for row in rows:
                if row.get("updated_at"):
                    row["updated_at"] = row["updated_at"].isoformat()
        return {"source": "database", "count": len(rows), "stocks": rows}
    except Exception as exc:
        logger.warning("DB query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        pool.putconn(conn)


# ─── Dashboard: full analysis for one ticker ──────────────────────────
def _dashboard_cache_key(ticker: str) -> str:
    # Key includes UTC date so cache invalidates at midnight.
    return f"{ticker.strip().upper()}:{time.strftime('%Y-%m-%d', time.gmtime())}"


def _run_dashboard_analysis(ticker: str) -> dict:
    """Run full dashboard pipeline (price, insider, ML, valuation, news). Returns JSON-serializable dict."""
    cache_key = _dashboard_cache_key(ticker)
    cached = cache.get("dashboard", cache_key)
    if cached is not None:
        return cached
    fetcher = _get_data_fetcher()
    pipeline = MLPipeline()
    period = "2y"
    horizon = 5

    price_df = fetcher.fetch_stock_data(ticker, period=period)
    if price_df is None or len(price_df) < 30:
        raise ValueError(f"Insufficient price data for {ticker}")
    info = fetcher.fetch_company_info(ticker)
    if not info:
        info = {"name": ticker, "sector": "N/A", "industry": "N/A"}
    insider_df = fetcher.fetch_all_insider_data(ticker)
    if insider_df is None or insider_df.empty:
        insider_df = _empty_insider_df()

    flags = analyze_insider_activity(insider_df, price_df)
    feature_df = pipeline.build_features(price_df, insider_df, target_horizon=horizon)
    results, best_name, direction, confidence = pipeline.train_and_predict(feature_df)
    multi_horizon = pipeline.multi_horizon_predict(
        price_df, insider_df,
        prebuilt_feature_df=feature_df, prebuilt_horizon=horizon,
    )

    last_close = float(price_df["Close"].iloc[-1])
    valuation = None
    try:
        valuation = run_valuation(ticker, info, current_price_override=last_close)
    except Exception as e:
        logger.warning("Valuation failed for %s: %s", ticker, e)
    news_items = []
    try:
        news_items = fetcher.fetch_news(ticker, info.get("name", ticker))
    except Exception:
        pass

    # Serialize model results (no numpy arrays in JSON)
    model_summary = {}
    for name, r in results.items():
        model_summary[name] = {
            "accuracy": r.accuracy,
            "precision": r.precision,
            "recall": r.recall,
            "f1": r.f1,
            "roc_auc": r.roc_auc,
            "cv_mean": float(r.cv_scores.mean()) if r.cv_scores is not None else None,
            "feature_importances": (
                r.feature_importances.head(20).to_dict() if r.feature_importances is not None else None
            ),
        }

    multi_serialized = {}
    for k, v in (multi_horizon or {}).items():
        if isinstance(v, dict):
            multi_serialized[k] = {a: (b if not hasattr(b, "item") else b.item()) for a, b in v.items()}
        else:
            multi_serialized[k] = v

    val_dict = None
    if valuation and isinstance(valuation, ValuationResult):
        val_dict = {
            "ticker": valuation.ticker,
            "company_name": valuation.company_name,
            "current_price": valuation.current_price,
            "composite_fair_value": valuation.composite_fair_value,
            "composite_premium_pct": valuation.composite_premium_pct,
            "composite_verdict": valuation.composite_verdict,
            "methods_used": valuation.methods_used,
            "pe_analysis": _val_method_to_dict(valuation.pe_analysis),
            "peg_analysis": _val_method_to_dict(valuation.peg_analysis),
            "pb_analysis": _val_method_to_dict(valuation.pb_analysis),
            "dcf_analysis": _val_method_to_dict(valuation.dcf_analysis),
            "graham_analysis": _val_method_to_dict(valuation.graham_analysis),
        }

    flags_serialized = [
        {"date": getattr(f, "date", None), "insider_name": getattr(f, "insider_name", None),
         "title": getattr(f, "title", None), "reason": getattr(f, "reason", None),
         "severity": getattr(f, "severity", None), "score": getattr(f, "score", None),
         "details": getattr(f, "details", None)}
        for f in flags
    ]

    result = {
        "ticker": ticker,
        "company_name": info.get("name", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "last_close": last_close,
        "direction": int(direction),
        "direction_label": "BULLISH" if direction == 1 else "BEARISH",
        "confidence": float(confidence),
        "best_model": best_name,
        "model_results": model_summary,
        "multi_horizon": multi_serialized,
        "valuation": val_dict,
        "insider_flags": flags_serialized,
        "news_count": len(news_items),
        "news_items": [{"title": n.get("title"), "summary": n.get("summary"), "link": n.get("link")} for n in news_items[:10]],
    }
    cache.set("dashboard", cache_key, result, _DASHBOARD_CACHE_TTL)
    return result


def _val_method_to_dict(m) -> Optional[dict]:
    if m is None:
        return None
    return {
        "name": getattr(m, "name", None),
        "fair_value": getattr(m, "fair_value", None),
        "current_price": getattr(m, "current_price", None),
        "premium_pct": getattr(m, "premium_pct", None),
        "verdict": getattr(m, "verdict", None),
        "explanation": getattr(m, "explanation", None),
    }


@app.get("/api/dashboard/{ticker}")
async def dashboard(ticker: str):
    """Full analysis for one ticker (ML, valuation, insider, news)."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")
    try:
        return _run_dashboard_analysis(ticker)
    except Exception as e:
        logger.exception("Dashboard failed for %s", ticker)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/relationships/{ticker}")
async def relationships(ticker: str):
    """
    Returns industry peers (competitors/related companies) and business partners
    for the given ticker, discovered live from Yahoo Finance and yfinance data.
    """
    import re
    import concurrent.futures
    import asyncio
    import yfinance as yf

    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")

    def _run():
        import requests as _requests

        def _yf_key(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

        _YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StockAnalyzer/1.0)"}

        def _fetch_price_card(sym: str, name: str = "", industry: str = "",
                              rel_type: str = "") -> dict:
            """Fetch live price + 1d change (and name/industry if missing)."""
            resolved_name = name if name and name != sym else ""
            resolved_industry = industry
            try:
                t_obj = yf.Ticker(sym)
                hist = t_obj.history(period="5d")
                # Enrich name/industry when not provided
                if not resolved_name or not resolved_industry:
                    try:
                        inf = t_obj.info or {}
                        if not resolved_name:
                            resolved_name = (inf.get("longName") or
                                             inf.get("shortName") or sym)
                        if not resolved_industry:
                            resolved_industry = inf.get("industry", "")
                    except Exception:
                        pass
                if hist is not None and not hist.empty:
                    price = round(float(hist["Close"].iloc[-1]), 2)
                    chg = None
                    if len(hist) >= 2:
                        prev = float(hist["Close"].iloc[-2])
                        if prev > 0:
                            chg = round((price - prev) / prev * 100, 2)
                    return {"ticker": sym, "name": resolved_name or sym,
                            "price": price, "change_pct": chg,
                            "industry": resolved_industry, "rel_type": rel_type}
            except Exception:
                pass
            return {"ticker": sym, "name": resolved_name or sym,
                    "price": None, "change_pct": None,
                    "industry": resolved_industry, "rel_type": rel_type}

        # ── Step 1: company info ──────────────────────────────────────────
        info = {}
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            pass

        company_name = info.get("longName") or info.get("shortName") or ticker
        industry = info.get("industry", "")
        sector = info.get("sector", "")

        # ── Step 2: Industry peers via yfinance taxonomy ──────────────────
        # Fetches top companies in the exact same industry category
        peer_meta: dict = {}   # sym -> {name, industry}
        if industry:
            try:
                df = yf.Industry(_yf_key(industry)).top_companies
                if df is not None and not df.empty:
                    name_col = next(
                        (c for c in ["name", "longName", "shortName", "displayName"]
                         if c in df.columns), None)
                    for sym in df.index.tolist()[:12]:
                        if sym == ticker:
                            continue
                        nm = str(df.loc[sym, name_col]) if name_col else sym
                        peer_meta[sym] = {"name": nm, "industry": industry}
            except Exception:
                pass

        # ── Step 3: Yahoo Finance "related stocks" recommendations ─────────
        # Yahoo's recommendationsbysymbol endpoint returns stocks that investors
        # who own this stock also own — a co-investment similarity score.
        # This surfaces partners, suppliers, customers, and ecosystem players.
        related_meta: dict = {}   # sym -> {name, industry, score}
        try:
            url = (f"https://query2.finance.yahoo.com/v6/finance/"
                   f"recommendationsbysymbol/{ticker}")
            resp = _requests.get(url, headers=_YF_HEADERS, timeout=10)
            if resp.ok:
                result = resp.json().get("finance", {}).get("result", [])
                if result:
                    for item in result[0].get("recommendedSymbols", [])[:12]:
                        sym = item.get("symbol", "")
                        score = item.get("score", 0)
                        if sym and sym != ticker and "." not in sym:
                            related_meta[sym] = {
                                "name": sym, "industry": "", "score": score}
        except Exception:
            pass

        # Enrich related stocks with names + industry via yfinance Search
        if related_meta:
            try:
                syms_str = " ".join(related_meta.keys())
                raw = yf.Search(syms_str, max_results=20, news_count=0).quotes
                for q in raw:
                    sym = q.get("symbol", "")
                    if sym in related_meta:
                        related_meta[sym]["name"] = (
                            q.get("longname") or q.get("shortname") or sym)
                        related_meta[sym]["industry"] = (
                            q.get("industryDisp") or q.get("industry") or "")
            except Exception:
                pass

        # Remove peers that are already in the peer_meta set
        for sym in list(peer_meta.keys()):
            related_meta.pop(sym, None)

        # ── Step 4: SEC EDGAR supply chain — companies that file 10-Ks ──────
        # mentioning this company as their customer (= our suppliers) or
        # mentioning this company as their supplier (= our customers).
        _EDGAR_HEADERS = {"User-Agent": "stock-predictor-app contact@example.com"}
        # Normalise: strip legal suffixes that hurt exact-match queries
        _clean_name = re.sub(
            r",?\s+(Inc\.?|Corp\.?|LLC\.?|Ltd\.?|Co\.?|PLC\.?|N\.V\.?|S\.A\.?)$",
            "", company_name, flags=re.IGNORECASE).strip()

        def _edgar_search(query: str, limit: int = 50) -> list[dict]:
            """Return [{ticker, name, file_date}] from an EDGAR full-text search."""
            try:
                resp = _requests.get(
                    "https://efts.sec.gov/LATEST/search-index",
                    params={
                        "q": query,
                        "forms": "10-K",
                        "dateRange": "custom",
                        "startdt": "2022-01-01",
                    },
                    headers=_EDGAR_HEADERS,
                    timeout=12,
                )
                if not resp.ok:
                    return []
                hits = resp.json().get("hits", {}).get("hits", [])
                out, seen = [], set()
                for h in sorted(hits, key=lambda x: x.get("_source", {}).get("file_date", ""),
                                 reverse=True):
                    src = h.get("_source", {})
                    for n in src.get("display_names", []):
                        m = re.search(r"^(.+?)\s{2,}\(([A-Z]{1,5})\)\s+\(CIK", n)
                        if m:
                            t_sym, t_name = m.group(2), m.group(1).strip()
                            if t_sym not in seen and t_sym != ticker:
                                seen.add(t_sym)
                                out.append({"ticker": t_sym, "name": t_name,
                                            "file_date": src.get("file_date", "")})
                    if len(out) >= limit:
                        break
                return out
            except Exception:
                return []

        # Suppliers: other companies that say "[us]" is their customer
        supplier_queries = [
            f'"{_clean_name}" "accounted for" "of our" "revenue"',
            f'"{_clean_name}" "largest customer"',
            f'"{_clean_name}" "significant customer"',
        ]
        supplier_meta: dict = {}
        for q in supplier_queries:
            for row in _edgar_search(q, limit=30):
                sym = row["ticker"]
                if sym not in supplier_meta and sym not in peer_meta and sym not in related_meta:
                    supplier_meta[sym] = {"name": row["name"], "industry": "",
                                          "file_date": row["file_date"]}
            if len(supplier_meta) >= 12:
                break

        # Customers: other companies that say "[us]" is their supplier/vendor
        customer_queries = [
            f'"{_clean_name}" "our supplier"',
            f'"{_clean_name}" "key supplier"',
            f'"{_clean_name}" "primary supplier"',
            f'"{_clean_name}" "sole supplier"',
        ]
        customer_meta: dict = {}
        for q in customer_queries:
            for row in _edgar_search(q, limit=30):
                sym = row["ticker"]
                if (sym not in customer_meta and sym not in supplier_meta
                        and sym not in peer_meta and sym not in related_meta):
                    customer_meta[sym] = {"name": row["name"], "industry": "",
                                          "file_date": row["file_date"]}

        # ── Step 5: fetch live prices for all candidates concurrently ─────
        all_candidates = (
            [(sym, meta["name"], meta["industry"], "competitor")
             for sym, meta in peer_meta.items()] +
            [(sym, meta["name"], meta["industry"], "related")
             for sym, meta in related_meta.items()] +
            [(sym, meta["name"], meta["industry"], "supplier")
             for sym, meta in supplier_meta.items()] +
            [(sym, meta["name"], meta["industry"], "customer")
             for sym, meta in customer_meta.items()]
        )

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, max(1, len(all_candidates)))) as ex:
            cards = list(ex.map(
                lambda t4: _fetch_price_card(*t4), all_candidates))

        peers = [c for c in cards if c["rel_type"] == "competitor"]
        related = [c for c in cards if c["rel_type"] == "related"]
        suppliers = [c for c in cards if c["rel_type"] == "supplier"]
        customers = [c for c in cards if c["rel_type"] == "customer"]

        return {
            "ticker": ticker,
            "company_name": company_name,
            "industry": industry,
            "sector": sector,
            "peers": peers[:12],
            "partners": related[:10],
            "suppliers": suppliers[:12],
            "customers": customers[:10],
        }

    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, _run)
    except Exception as e:
        logger.exception("Relationships failed for %s", ticker)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Market & Sectors ──────────────────────────────────────────────────
@app.get("/api/market")
async def market():
    """Market and sector sentiment (stock index, bond index, sector ETFs)."""
    stock_sent, stock_pct = fetch_market_sentiment()
    bond_sent, bond_pct = fetch_bond_market_sentiment()
    sectors = fetch_sector_sentiment()
    return {
        "stock": {"sentiment": stock_sent, "pct_change": stock_pct},
        "bond": {"sentiment": bond_sent, "pct_change": bond_pct},
        "sectors": [{"name": n, "ticker": t, "pct_change": p, "sentiment": s} for n, t, p, s in sectors],
    }


# ─── Alerts ────────────────────────────────────────────────────────────
@app.get("/api/alerts")
async def alerts():
    """Market/sector alerts (price moves + news catalysts)."""
    alerts_list, sectors = generate_market_alerts()
    out = []
    for a in alerts_list:
        out.append({
            "level": a.level,
            "title": a.title,
            "body": a.body,
            "scope": a.scope,
            "scope_name": a.scope_name,
            "suggested_action": a.suggested_action,
            "reason": a.reason,
            "timestamp": a.timestamp,
            "full_summary": getattr(a, "full_summary", "") or a.title,
            "article_url": getattr(a, "article_url", "") or "",
        })
    return {"alerts": out, "sectors": [{"name": n, "ticker": t, "pct": p, "sentiment": s} for n, t, p, s in sectors]}


# ─── Insider Intel ────────────────────────────────────────────────────
@app.get("/api/insider/{ticker}")
async def insider(ticker: str):
    """Insider trades and suspicious-activity flags for one ticker."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")
    fetcher = _get_data_fetcher()
    price_df = fetcher.fetch_stock_data(ticker, period="1y")
    if price_df is None or len(price_df) < 10:
        raise HTTPException(status_code=400, detail="Insufficient price data")
    insider_df = fetcher.fetch_all_insider_data(ticker)
    if insider_df is None or insider_df.empty:
        insider_df = _empty_insider_df()
    flags = analyze_insider_activity(insider_df, price_df)
    # Build transaction list from insider_df
    rows = []
    for _, row in insider_df.iterrows():
        rows.append({
            "date": str(row.get("date", "")),
            "insider_name": str(row.get("insider_name", "")),
            "title": str(row.get("title", "")),
            "transaction_type": str(row.get("transaction_type", "")),
            "shares": row.get("shares"),
            "price": row.get("price"),
            "value": row.get("value"),
        })
    flags_out = [
        {"date": getattr(f, "date", None), "insider_name": getattr(f, "insider_name", None),
         "title": getattr(f, "title", None), "reason": getattr(f, "reason", None),
         "severity": getattr(f, "severity", None), "score": getattr(f, "score", None), "details": getattr(f, "details", None)}
        for f in flags
    ]
    return {"ticker": ticker, "transactions": rows, "suspicious_flags": flags_out}


# ─── Valuation ────────────────────────────────────────────────────────
@app.get("/api/valuation/{ticker}")
async def valuation(ticker: str):
    """5-method valuation breakdown for one ticker."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")
    info = fetch_company_info(ticker)
    if not info:
        info = {"name": ticker, "sector": "N/A"}
    try:
        result = run_valuation(ticker, info)
    except Exception as e:
        logger.warning("Valuation failed %s: %s", ticker, e)
        raise HTTPException(status_code=500, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail="Valuation not available")
    report = generate_valuation_report(result)
    return {
        "ticker": result.ticker,
        "company_name": result.company_name,
        "current_price": result.current_price,
        "composite_fair_value": result.composite_fair_value,
        "composite_premium_pct": result.composite_premium_pct,
        "composite_verdict": result.composite_verdict,
        "composite_confidence": result.composite_confidence,
        "methods_used": result.methods_used,
        "pe_analysis": _val_method_to_dict(result.pe_analysis),
        "peg_analysis": _val_method_to_dict(result.peg_analysis),
        "pb_analysis": _val_method_to_dict(result.pb_analysis),
        "dcf_analysis": _val_method_to_dict(result.dcf_analysis),
        "graham_analysis": _val_method_to_dict(result.graham_analysis),
        "report_text": report,
    }


# ─── Model Results (per-ticker ML metrics) ─────────────────────────────
@app.get("/api/model/{ticker}")
async def model_results(ticker: str):
    """ML model metrics and feature importance for one ticker."""
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")
    fetcher = _get_data_fetcher()
    pipeline = MLPipeline()
    price_df = fetcher.fetch_stock_data(ticker, period="2y")
    if price_df is None or len(price_df) < 30:
        raise HTTPException(status_code=400, detail="Insufficient price data")
    insider_df = fetcher.fetch_all_insider_data(ticker)
    if insider_df is None or insider_df.empty:
        insider_df = _empty_insider_df()
    feature_df = pipeline.build_features(price_df, insider_df, target_horizon=5)
    results, best_name, direction, confidence = pipeline.train_and_predict(feature_df)
    out = {"ticker": ticker, "best_model": best_name, "direction": int(direction), "confidence": float(confidence)}
    models = []
    for name, r in results.items():
        fi = None
        if r.feature_importances is not None and not r.feature_importances.empty:
            fi = r.feature_importances.head(20).to_dict()
        models.append({
            "name": name,
            "accuracy": r.accuracy,
            "precision": r.precision,
            "recall": r.recall,
            "f1": r.f1,
            "roc_auc": r.roc_auc,
            "cv_mean": float(r.cv_scores.mean()) if r.cv_scores is not None else None,
            "feature_importances": fi,
        })
    out["models"] = models
    return out


# ─── News ─────────────────────────────────────────────────────────────
@app.get("/api/news")
async def news():
    """Market headlines and news-based recommendations."""
    headlines = market_news.fetch_market_headlines()
    if headlines is None:
        headlines = []
    rec = market_news.get_news_based_recommendations(headlines)
    return {
        "headlines": [
            {
                "title": h.title,
                "summary": h.summary,
                "impact": h.impact,
                "tickers_sectors": h.tickers_sectors,
                "published_at": h.published_at,
                "source": h.source,
                "url": h.url,
            }
            for h in headlines[:50]
        ],
        "recommendation": {
            "consider_invest": rec.consider_invest,
            "consider_short": rec.consider_short,
            "avoid": rec.avoid,
            "summary": rec.summary,
        },
    }


@app.get("/api/backtest/{ticker}")
async def backtest_ticker(
    ticker: str,
    period: str = "5y",
    cost_bps: float = 20.0,
    target_horizon: int = 5,
):
    """
    Walk-forward backtest for a ticker.

    Returns signal quality metrics (IC, ICIR, hit rate), net-of-cost
    Sharpe/Sortino/Calmar, regime breakdown, and signal decay curve.

    Parameters
    ----------
    ticker         : stock symbol, e.g. AAPL
    period         : yfinance history period (default 5y; needs ≥3y)
    cost_bps       : round-trip transaction cost in basis points (default 20)
    target_horizon : ML prediction horizon in trading days (default 5)
    """
    import yfinance as yf

    ticker = ticker.upper().strip()
    try:
        stock = yf.Ticker(ticker)
        price_df = stock.history(period=period)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Price fetch failed: {exc}")

    if price_df is None or price_df.empty:
        raise HTTPException(status_code=404, detail=f"No price data for {ticker}")

    config = WalkForwardConfig(
        cost_rt_bps=float(cost_bps),
        target_horizon=int(target_horizon),
    )

    result = run_walk_forward_backtest(ticker, price_df, insider_df=None, config=config)

    if result.insufficient_data:
        raise HTTPException(status_code=422, detail=result.insufficient_reason)

    return {
        "ticker": result.ticker,
        "n_windows": len(result.windows),
        "signal_quality": {
            "mean_ic":   result.mean_ic,
            "icir":      result.icir,
            "hit_rate":  result.hit_rate,
            "ic_interpretation": (
                "strong" if result.mean_ic > 0.10
                else "useful" if result.mean_ic > 0.05
                else "weak" if result.mean_ic > 0.0
                else "none"
            ),
        },
        "strategy_performance": {
            "annualized_return_pct": round(result.annualized_return * 100, 2),
            "annualized_vol_pct":    round(result.annualized_vol * 100, 2),
            "sharpe":      result.sharpe,
            "sortino":     result.sortino,
            "max_drawdown_pct": round(result.max_drawdown * 100, 2),
            "calmar":      result.calmar,
        },
        "vs_benchmark": {
            "benchmark_ann_return_pct": round(result.benchmark_ann_return * 100, 2),
            "benchmark_sharpe": result.benchmark_sharpe,
            "alpha_pct": round((result.annualized_return - result.benchmark_ann_return) * 100, 2),
        },
        "regime_breakdown": {
            reg: {"ic": ic, "sharpe": result.regime_sharpe.get(reg, 0.0)}
            for reg, ic in result.regime_ic.items()
        },
        "signal_decay_ic": result.decay_ic,
        "windows": [
            {
                "window": w.window_idx,
                "test_start": w.test_start,
                "test_end":   w.test_end,
                "ic":         w.ic,
                "hit_rate":   w.hit_rate,
                "net_return_pct":  round(w.net_return * 100, 2),
                "bm_return_pct":   round(w.benchmark_return * 100, 2),
                "regime":     w.regime,
            }
            for w in result.windows
        ],
        "report": format_backtest_report(result),
    }


# ─── Scenario-aware chat ──────────────────────────────────────────────

def _run_chat(message: str, history: list, api_key: str) -> dict:
    """3-step chain: extract sectors → query live stocks DB → on-demand deep analysis → answer."""
    from llm_clients import create_llm_client
    import re
    import concurrent.futures as _cf

    start_t = time.time()

    try:
        client = create_llm_client("openrouter_free", max_tokens=300, api_key=api_key or None)
    except Exception as exc:
        return {"response": f"[LLM client error: {exc}]", "stocks_used": 0, "elapsed_seconds": 0}

    # ── Step 1: identify affected sectors ─────────────────────────────
    sector_system = (
        "You are a financial sector classifier. "
        "Given a scenario or question, return ONLY a JSON array of sectors/industries "
        "most affected (e.g. [\"Defense\", \"Oil & Gas\", \"Cybersecurity\"]). "
        "Return [] if no specific sectors apply. Return JSON only — no prose, no markdown."
    )
    try:
        raw = client.chat(sector_system, message)
        raw = re.sub(r"```[a-z]*", "", raw).strip().strip("`").strip()
        sectors = json.loads(raw) if raw.startswith("[") else []
        if not isinstance(sectors, list):
            sectors = []
    except Exception:
        sectors = []

    # ── Step 2: find matching tickers from live stocks table ───────────
    tickers = _query_stocks_by_sector(sectors, limit=12) if sectors else []
    if not tickers:
        # No sector match — pick top tickers by market cap from stocks table
        pool = _get_db_pool()
        if pool:
            conn = pool.getconn()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT ticker FROM stocks ORDER BY market_cap DESC NULLS LAST LIMIT 12"
                    )
                    tickers = [row[0] for row in cur.fetchall()]
            except Exception:
                pass
            finally:
                pool.putconn(conn)
        if not tickers:
            tickers = _load_index_universe()[:12]

    # ── Step 3: on-demand deep analysis for matched tickers ────────────
    with _cf.ThreadPoolExecutor(max_workers=10) as ex:
        raw_results = list(ex.map(screen_single_stock, tickers))
    rows = [_screener_result_to_dict(r) for r in raw_results if r is not None]

    # Cache results back to screener_results for /api/db/stocks
    if rows:
        threading.Thread(target=_upsert_screener_results, args=(rows,), daemon=True).start()

    elapsed = round(time.time() - start_t, 1)

    # ── Step 4: build answer ───────────────────────────────────────────
    if not rows:
        answer_system = (
            "You are a direct, no-nonsense financial assistant. "
            "Live data is temporarily unavailable. Answer from your general financial knowledge. "
            "Be specific: name real tickers with reasons. Note once that live scores are unavailable. "
            "Organize into BENEFITS and SUFFERS sections. End with '**Summary:**'."
        )
        messages = list(history[-6:]) + [{"role": "user", "content": message}]
        try:
            response = client.chat_messages(answer_system, messages)
        except Exception as exc:
            response = f"[LLM error: {exc}]"
        return {"response": response, "stocks_used": 0, "sectors": sectors, "elapsed_seconds": elapsed}

    table_lines = ["TICKER | Score | Signal | Price | Sector | Industry | Fair Value | Verdict"]
    for r in rows:
        table_lines.append(
            f"{(r.get('ticker') or ''):<6} | {(r.get('combined_score') or 0):>5.0f} | "
            f"{(r.get('signal') or ''):<12} | ${(r.get('last_price') or 0):>7.2f} | "
            f"{(r.get('sector') or 'N/A')[:18]} | {(r.get('industry') or 'N/A')[:22]} | "
            f"{'$%.2f' % r['fair_value'] if r.get('fair_value') else 'N/A':>8} | "
            f"{r.get('valuation_verdict') or 'N/A'}"
        )
    stock_table = "\n".join(table_lines)
    sector_note = f"Identified sectors: {sectors}" if sectors else "Showing top stocks by market cap."
    enriched_message = (
        f"{message}\n\n[{sector_note}]\n\n"
        f"=== LIVE STOCK DATA ({len(rows)} stocks, freshly computed) ===\n"
        f"{stock_table}\n=== END STOCK DATA ==="
    )

    answer_system = (
        "You are a direct, no-nonsense financial assistant. "
        "Use ONLY the stocks in the LIVE STOCK DATA section — these scores were just computed live. "
        "Organize into BENEFITS (stocks that gain) and SUFFERS (stocks that lose) sections. "
        "For each stock include: ticker, combined score, signal, and a one-line reason. "
        "Never invent tickers not in the data. End with '**Summary:**'."
    )
    try:
        messages = list(history[-6:]) + [{"role": "user", "content": enriched_message}]
        response = client.chat_messages(answer_system, messages)
    except Exception as exc:
        response = f"[LLM error: {exc}]"

    return {"response": response, "stocks_used": len(rows), "sectors": sectors, "elapsed_seconds": elapsed}


@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """Scenario-aware chat: extracts sectors, queries DB, answers with real stocks."""
    body = await request.json()
    message = (body.get("message") or "").strip()
    history = body.get("history") or []
    api_key = body.get("api_key") or ""
    if not message:
        raise HTTPException(status_code=400, detail="message required")
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run_chat, message, history, api_key)
    return result


@app.get("/")
async def root():
    return {"service": "Stock Predictor API", "docs": "/docs"}


# ─── LLM Multi-Agent Analysis ─────────────────────────────────────────────

_llm_analysis_tasks: Dict[str, Dict[str, Any]] = {}
_llm_tasks_lock = threading.Lock()


class LLMAnalysisRequest:
    def __init__(self, ticker: str, provider: str, thinking: str, analysts: List[str]):
        self.ticker = ticker
        self.provider = provider
        self.thinking = thinking
        self.analysts = analysts


def _run_llm_analysis(task_id: str, ticker: str, provider: str, thinking: str, analysts: List[str]) -> None:
    """Background thread: run multi-agent LLM analysis."""
    try:
        from llm_clients import create_llm_client, default_provider_from_env
        from trading_agents import TradingAgentSystem

        resolved_provider = provider or default_provider_from_env()
        quick = create_llm_client(resolved_provider, thinking="quick")
        deep = create_llm_client(resolved_provider, thinking="deep" if thinking == "deep" else "quick")
        system = TradingAgentSystem(quick_llm=quick, deep_llm=deep)

        fetcher = _get_data_fetcher()
        price_df = fetcher.fetch_stock_data(ticker, period="2y")
        info = fetcher.fetch_company_info(ticker)
        insider_df = fetcher.fetch_all_insider_data(ticker)
        news_items = []
        try:
            news_items = fetcher.fetch_news(ticker, info.get("name", ticker))
        except Exception:
            pass

        valuation_text = ""
        try:
            from valuation_engine import run_valuation, generate_valuation_report
            val = run_valuation(ticker, info)
            if val:
                valuation_text = generate_valuation_report(val)
        except Exception:
            pass

        macro_ctx = {}
        try:
            from data_fetcher import fetch_current_macro_context
            macro_ctx = fetch_current_macro_context(ticker, info.get("name", ticker))
        except Exception:
            pass

        result = system.analyze(
            ticker=ticker,
            price_df=price_df,
            info=info,
            insider_df=insider_df,
            news_items=news_items,
            valuation_text=valuation_text,
            macro_context=macro_ctx,
            analysts=analysts or ["market", "news", "fundamentals", "social"],
        )

        with _llm_tasks_lock:
            _llm_analysis_tasks[task_id] = {
                "status": "done",
                "ticker": ticker,
                "final_rating": result.final_rating,
                "final_decision": result.final_decision,
                "executive_summary": result.executive_summary,
                "market_report": result.market_report,
                "news_report": result.news_report,
                "fundamentals_report": result.fundamentals_report,
                "social_report": result.social_report,
                "bull_argument": result.bull_argument,
                "bear_argument": result.bear_argument,
                "research_recommendation": result.research_recommendation,
                "trader_recommendation": result.trader_recommendation,
                "risk_debate": result.risk_debate,
                "error": result.error,
            }
    except Exception as exc:
        logger.exception("LLM analysis failed for %s", ticker)
        with _llm_tasks_lock:
            _llm_analysis_tasks[task_id] = {"status": "error", "error": str(exc)}


@app.post("/api/llm-analysis/{ticker}")
async def llm_analysis_start(
    ticker: str,
    provider: str = "openai",
    thinking: str = "quick",
    analysts: str = "market,news,fundamentals,social",
):
    """
    Start an LLM multi-agent analysis for a ticker.

    Parameters
    ----------
    ticker   : stock symbol (e.g. AAPL)
    provider : "openai" | "anthropic" | "google"
    thinking : "quick" (fast) | "deep" (more thorough)
    analysts : comma-separated analyst types to run

    Returns a task_id — poll GET /api/llm-analysis/status/{task_id} for results.
    """
    ticker = ticker.upper().strip()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker required")

    analyst_list = [a.strip() for a in analysts.split(",") if a.strip()]
    task_id = str(uuid.uuid4())

    with _llm_tasks_lock:
        _llm_analysis_tasks[task_id] = {"status": "running", "ticker": ticker}

    threading.Thread(
        target=_run_llm_analysis,
        args=(task_id, ticker, provider, thinking, analyst_list),
        daemon=True,
    ).start()

    return {"task_id": task_id, "ticker": ticker, "status": "running"}


@app.get("/api/llm-analysis/status/{task_id}")
async def llm_analysis_status(task_id: str):
    """Poll for LLM analysis results."""
    with _llm_tasks_lock:
        state = _llm_analysis_tasks.get(task_id)
    if not state:
        raise HTTPException(status_code=404, detail="Unknown task_id")
    return state


@app.get("/api/llm-analysis/stream/{task_id}")
async def llm_analysis_stream(task_id: str):
    """SSE stream for LLM analysis progress."""
    async def event_gen():
        while True:
            with _llm_tasks_lock:
                state = dict(_llm_analysis_tasks.get(task_id, {"status": "unknown"}))
            yield {"data": json.dumps(state)}
            if state.get("status") in ("done", "error"):
                break
            await asyncio.sleep(2)
    return EventSourceResponse(event_gen())


@app.get("/api/agent-memory/{agent_type}")
async def agent_memory_get(agent_type: str, limit: int = 20):
    """Retrieve recent agent memory entries for inspection."""
    try:
        from agent_memory import get_memory, AGENT_TYPES
        if agent_type not in AGENT_TYPES:
            raise HTTPException(status_code=400, detail=f"agent_type must be one of {AGENT_TYPES}")
        mem = get_memory(agent_type)
        entries = mem._entries[-limit:]
        return {
            "agent_type": agent_type,
            "total_entries": len(mem),
            "entries": [
                {"situation": e.situation[:200], "recommendation": e.recommendation[:200],
                 "ticker": e.ticker, "outcome": e.outcome}
                for e in reversed(entries)
            ],
        }
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


# ─── Kronos Foundation Model Forecasting ──────────────────────────────────

@app.get("/api/kronos-forecast/{ticker}")
async def kronos_forecast(
    ticker: str,
    pred_len: int = 10,
    model_size: str = "mini",
    sample_count: int = 3,
):
    """
    Forecast the next pred_len trading bars using the Kronos foundation model.

    The Kronos model is a pre-trained transformer trained on 45+ global
    exchanges (AAAI 2026). First call downloads ~500 MB model weights.

    Parameters
    ----------
    ticker      : stock symbol
    pred_len    : number of future bars to forecast (default 10)
    model_size  : "mini" | "small" | "base" (mini is fastest)
    sample_count: Monte Carlo paths for uncertainty estimation (default 3)

    Returns mean forecast + uncertainty bounds (10th/90th percentile).
    """
    from kronos_integration import KronosForecaster, is_kronos_available, kronos_status

    if not is_kronos_available():
        status = kronos_status()
        raise HTTPException(
            status_code=503,
            detail={
                "message": "Kronos dependencies not installed.",
                "install": "pip install torch>=2.0.0 einops huggingface_hub safetensors",
                "status": status,
            },
        )

    ticker = ticker.upper().strip()
    fetcher = _get_data_fetcher()
    try:
        price_df = fetcher.fetch_stock_data(ticker, period="2y")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Price fetch failed: {exc}")

    if len(price_df) < 60:
        raise HTTPException(status_code=422, detail="Need at least 60 bars for Kronos forecast.")

    try:
        forecaster = KronosForecaster(
            model_size=model_size,
            sample_count=sample_count,
        )
        uncertainty = forecaster.predict_with_uncertainty(price_df, pred_len=pred_len, n_paths=sample_count)
    except Exception as exc:
        logger.exception("Kronos forecast failed for %s", ticker)
        raise HTTPException(status_code=500, detail=str(exc))

    def df_to_records(df):
        return [
            {"date": str(idx.date()), **{c: round(float(v), 4) for c, v in zip(df.columns, row)}}
            for idx, row in zip(df.index, df.values)
        ]

    return {
        "ticker": ticker,
        "model_size": model_size,
        "pred_len": pred_len,
        "sample_count": uncertainty["n_paths"],
        "forecast_mean": df_to_records(uncertainty["mean"]),
        "forecast_lower_10pct": df_to_records(uncertainty["lower"]),
        "forecast_upper_90pct": df_to_records(uncertainty["upper"]),
        "forecast_std": df_to_records(uncertainty["std"]),
    }


@app.get("/api/kronos-status")
async def kronos_status_endpoint():
    """Check whether Kronos foundation model dependencies are installed."""
    from kronos_integration import kronos_status
    return kronos_status()


# ─── Industry Search ──────────────────────────────────────────────────

_THEMES: Dict[str, dict] = {
    "quantum_computing": {
        "name": "Quantum Computing",
        "description": "Companies developing quantum processors, algorithms, error correction, and quantum-classical hybrid systems.",
        "keywords": ["quantum", "quantum computing", "quantum computer", "quantum computers", "qubit", "qubits", "quantum processor", "quantum hardware", "quantum software", "quantum algorithm", "quantum tech"],
        "proxy_ticker": "IONQ",
        "tickers": ["IBM", "GOOGL", "MSFT", "IONQ", "RGTI", "QUBT", "NVDA", "QBTS", "QTUM", "ARQQ", "QMCO", "HON", "INTC"],
    },
    "artificial_intelligence": {
        "name": "Artificial Intelligence",
        "description": "AI infrastructure, foundation models, chips, and AI-powered applications.",
        "keywords": ["ai", "artificial intelligence", "machine learning", "llm", "generative", "deep learning", "chatgpt", "neural network", "large language model", "gpt", "genai", "gen ai"],
        "proxy_ticker": "NVDA",
        "tickers": ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "AMD", "PLTR", "AI", "SOUN", "BBAI", "TSLA", "ORCL", "IBM", "SNOW", "DDOG"],
    },
    "electric_vehicles": {
        "name": "Electric Vehicles",
        "description": "EV manufacturers, battery technology, and EV charging infrastructure.",
        "keywords": ["ev", "electric vehicle", "electric vehicles", "electric car", "electric cars", "battery", "charging", "tesla", "evs"],
        "proxy_ticker": "TSLA",
        "tickers": ["TSLA", "RIVN", "LCID", "NIO", "GM", "F", "CHPT", "EVGO", "BLNK", "XPEV", "LI", "NKLA", "FSR", "QS"],
    },
    "cybersecurity": {
        "name": "Cybersecurity",
        "description": "Network security, endpoint protection, identity management, and threat intelligence.",
        "keywords": ["cyber", "cybersecurity", "security", "hacking", "firewall", "endpoint", "zero trust", "ransomware", "threat", "infosec", "data protection"],
        "proxy_ticker": "CRWD",
        "tickers": ["CRWD", "PANW", "ZS", "FTNT", "NET", "OKTA", "S", "CYBR", "TENB", "QLYS", "RPD", "VRNS", "SAIL", "HACK"],
    },
    "semiconductors": {
        "name": "Semiconductors",
        "description": "Chip design, fabrication, and semiconductor equipment manufacturers.",
        "keywords": ["semiconductor", "semiconductors", "chip", "chips", "wafer", "integrated circuit", "cpu", "gpu", "fab", "foundry", "silicon", "transistor"],
        "proxy_ticker": "NVDA",
        "tickers": ["NVDA", "AMD", "INTC", "QCOM", "AVGO", "MU", "AMAT", "LRCX", "KLAC", "TXN", "MRVL", "WOLF", "ON", "NXPI", "TSM", "ASML", "SOXX"],
    },
    "cloud_computing": {
        "name": "Cloud Computing",
        "description": "Cloud infrastructure, platform services, and SaaS providers.",
        "keywords": ["cloud", "saas", "paas", "iaas", "cloud computing", "aws", "azure", "cloud services", "cloud storage", "serverless"],
        "proxy_ticker": "AMZN",
        "tickers": ["AMZN", "MSFT", "GOOGL", "CRM", "NOW", "SNOW", "NET", "DDOG", "TEAM", "ZM", "BOX", "WDAY", "VEEV", "MDB"],
    },
    "biotech": {
        "name": "Biotechnology",
        "description": "Drug discovery, gene therapy, mRNA, and next-generation biopharmaceuticals.",
        "keywords": ["biotech", "biotechnology", "gene therapy", "mrna", "crispr", "genomics", "drug discovery", "biopharma", "gene editing", "clinical trial", "fda"],
        "proxy_ticker": "AMGN",
        "tickers": ["AMGN", "GILD", "BIIB", "MRNA", "REGN", "VRTX", "BNTX", "BEAM", "CRSP", "EDIT", "NTLA", "RXRX", "SANA", "FATE", "BLUE"],
    },
    "renewable_energy": {
        "name": "Renewable Energy",
        "description": "Solar, wind, hydrogen, and clean energy infrastructure companies.",
        "keywords": ["renewable", "renewable energy", "solar", "wind", "clean energy", "green energy", "hydrogen", "esg", "sustainable", "solar panel", "wind turbine", "clean power"],
        "proxy_ticker": "NEE",
        "tickers": ["NEE", "ENPH", "SEDG", "FSLR", "PLUG", "BE", "RUN", "CSIQ", "ARRY", "MAXN", "SPWR", "NOVA", "AY", "ICLN"],
    },
    "space_aerospace": {
        "name": "Space & Aerospace",
        "description": "Satellite operators, launch vehicle makers, and aerospace defense.",
        "keywords": ["space", "satellite", "satellites", "rocket", "rockets", "aerospace", "launch", "orbit", "nasa", "spacex", "moon", "mars", "spacecraft"],
        "proxy_ticker": "RKLB",
        "tickers": ["BA", "LMT", "NOC", "RKLB", "ASTS", "LUNR", "SPCE", "ASTR", "KTOS", "HEI", "TDG", "RHM", "MAXR", "GILT"],
    },
    "fintech": {
        "name": "Fintech & Digital Payments",
        "description": "Digital payments, neobanks, buy-now-pay-later, and embedded finance.",
        "keywords": ["fintech", "payments", "digital payments", "neobank", "bnpl", "buy now pay later", "digital banking", "payment processing", "money transfer", "wallet"],
        "proxy_ticker": "SQ",
        "tickers": ["SQ", "PYPL", "SOFI", "AFRM", "UPST", "NU", "HOOD", "V", "MA", "FI", "FIS", "ADYEN", "PAYO", "FLYW"],
    },
    "crypto_blockchain": {
        "name": "Crypto & Blockchain",
        "description": "Cryptocurrency exchanges, Bitcoin miners, and blockchain infrastructure.",
        "keywords": ["crypto", "cryptocurrency", "bitcoin", "blockchain", "defi", "web3", "btc", "mining", "ethereum", "digital currency", "nft", "coinbase"],
        "proxy_ticker": "COIN",
        "tickers": ["COIN", "MSTR", "RIOT", "MARA", "HUT", "CLSK", "IREN", "BTBT", "BITF", "CIFR", "WGMI", "BITO"],
    },
    "defense": {
        "name": "Defense & Military",
        "description": "Defense contractors, weapons systems, drones, and military technology.",
        "keywords": ["defense", "military", "weapons", "pentagon", "nato", "missile", "drone", "drones", "army", "navy", "air force", "defense contractor", "combat"],
        "proxy_ticker": "LMT",
        "tickers": ["LMT", "RTX", "NOC", "GD", "BA", "TDG", "HEI", "LDOS", "CACI", "KTOS", "AVAV", "PLTR", "AXON", "MSFT"],
    },
    "nuclear_energy": {
        "name": "Nuclear Energy",
        "description": "Nuclear power generation, uranium mining, and small modular reactors.",
        "keywords": ["nuclear", "uranium", "smr", "small modular reactor", "nuclear power", "fission", "nuclear energy", "nuclear plant", "atomic"],
        "proxy_ticker": "CEG",
        "tickers": ["CEG", "VST", "ETR", "CCJ", "UEC", "BWXT", "LEU", "NNE", "OKLO", "SMR", "URG", "DNN", "UUUU"],
    },
    "streaming_media": {
        "name": "Streaming & Media",
        "description": "Video streaming services, content studios, and digital media platforms.",
        "keywords": ["streaming", "netflix", "video", "content", "media", "ott", "entertainment", "movies", "tv", "television", "music streaming", "podcast"],
        "proxy_ticker": "NFLX",
        "tickers": ["NFLX", "DIS", "WBD", "PARA", "AMZN", "SPOT", "ROKU", "FUBO", "SIRI", "LGF.A", "IMAX"],
    },
    "gaming": {
        "name": "Gaming & Esports",
        "description": "Video game publishers, esports platforms, gaming hardware, and virtual worlds.",
        "keywords": ["gaming", "esports", "video games", "video game", "game", "games", "roblox", "metaverse", "console", "playstation", "xbox", "nintendo"],
        "proxy_ticker": "MSFT",
        "tickers": ["MSFT", "EA", "TTWO", "RBLX", "U", "ATVI", "SNY", "NTDOY", "PLTK", "MGAM", "GLBE", "NERD"],
    },
    "robotics_automation": {
        "name": "Robotics & Automation",
        "description": "Industrial robots, autonomous systems, and AI-driven factory automation.",
        "keywords": ["robotics", "robot", "robots", "automation", "autonomous", "self-driving", "industrial", "factory", "warehouse", "autonomous vehicles", "drones"],
        "proxy_ticker": "ROK",
        "tickers": ["ROK", "ISRG", "TER", "IRBT", "PATH", "AZPN", "FANUY", "ABB", "BRKS", "NVDA", "ACMR", "ONTO"],
    },
    "5g_telecom": {
        "name": "5G & Telecom",
        "description": "5G network buildout, wireless carriers, and telecom tower infrastructure.",
        "keywords": ["5g", "telecom", "telecommunications", "wireless", "spectrum", "tower", "network", "broadband", "fiber", "connectivity"],
        "proxy_ticker": "QCOM",
        "tickers": ["QCOM", "T", "VZ", "TMUS", "ERIC", "NOK", "AVGO", "AMT", "CCI", "SBAC", "LUMN", "DISH", "CHTR"],
    },
    "healthcare": {
        "name": "Healthcare & Pharma",
        "description": "Hospitals, pharma companies, medical devices, and healthcare services.",
        "keywords": ["healthcare", "health", "pharma", "pharmaceutical", "drug", "drugs", "medicine", "medical", "hospital", "insurance", "health insurance", "clinic"],
        "proxy_ticker": "JNJ",
        "tickers": ["JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY", "TMO", "ABT", "MDT", "SYK", "ISRG", "HCA", "CVS", "CI"],
    },
    "real_estate": {
        "name": "Real Estate & REITs",
        "description": "Real estate investment trusts, homebuilders, and property platforms.",
        "keywords": ["real estate", "reit", "reits", "property", "housing", "mortgage", "homebuilder", "commercial real estate", "apartments", "landlord"],
        "proxy_ticker": "VNQ",
        "tickers": ["VNQ", "AMT", "PLD", "EQIX", "CCI", "SPG", "O", "WELL", "AVB", "EQR", "DHI", "LEN", "PHM", "TOL"],
    },
    "energy_oil_gas": {
        "name": "Energy, Oil & Gas",
        "description": "Oil producers, refiners, natural gas companies, and energy infrastructure.",
        "keywords": ["oil", "gas", "energy", "petroleum", "crude", "natural gas", "lng", "pipeline", "refinery", "offshore drilling", "fossil fuel"],
        "proxy_ticker": "XOM",
        "tickers": ["XOM", "CVX", "COP", "SLB", "EOG", "PXD", "MPC", "PSX", "VLO", "OXY", "HAL", "DVN", "FANG", "BKR"],
    },
}


def _fetch_stock_price_info(ticker: str) -> dict:
    """Fetch price and basic info for one ticker. Lightweight — uses 5-day history only."""
    import yfinance as yf
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d")
        if hist is None or hist.empty:
            return {"ticker": ticker, "name": ticker, "price": None, "change_pct": None}
        price = round(float(hist["Close"].iloc[-1]), 2)
        change_pct = None
        if len(hist) >= 2:
            prev = float(hist["Close"].iloc[-2])
            if prev > 0:
                change_pct = round((price - prev) / prev * 100, 2)
        name = ticker
        try:
            fi = t.fast_info
            name = getattr(fi, "name", None) or ticker
        except Exception:
            pass
        return {"ticker": ticker, "name": name, "price": price, "change_pct": change_pct}
    except Exception:
        return {"ticker": ticker, "name": ticker, "price": None, "change_pct": None}


def _enrich_theme(theme_key: str, theme: dict) -> dict:
    """Fetch live price data for all tickers in a theme concurrently."""
    import concurrent.futures
    tickers = theme["tickers"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tickers))) as ex:
        stock_data = list(ex.map(_fetch_stock_price_info, tickers))

    # Compute theme-level week change from proxy ticker
    proxy_change = None
    for s in stock_data:
        if s["ticker"] == theme["proxy_ticker"]:
            proxy_change = s.get("change_pct")
            break

    return {
        "id": theme_key,
        "name": theme["name"],
        "description": theme["description"],
        "proxy_ticker": theme["proxy_ticker"],
        "week_change_pct": proxy_change,
        "stocks": stock_data,
    }


def _theme_matches(q_norm: str, key: str, theme: dict) -> bool:
    """
    Return True if the query matches this theme.

    Matching strategy (any one is sufficient):
    1. Any keyword is a substring of the query  ("quantum" in "quantum computers")
    2. Any query word appears in any keyword     ("computers" → matches "quantum computer")
    3. Any query word appears in the theme name  ("quantum" in "Quantum Computing")
    4. The theme key matches the query           ("quantum_computing" ↔ "quantum computing")
    """
    q_words = set(q_norm.split())

    # 1. keyword substring in query
    for kw in theme["keywords"]:
        if kw in q_norm:
            return True

    # 2. query word appears in any keyword (handles plurals, word order variants)
    all_kw_words = set()
    for kw in theme["keywords"]:
        all_kw_words.update(kw.split())
    if q_words & all_kw_words:
        return True

    # 3. query word appears in theme name
    name_words = set(theme["name"].lower().split())
    if q_words & name_words:
        return True

    # 4. theme key normalised
    if key.replace("_", " ") in q_norm or q_norm in key.replace("_", " "):
        return True

    return False


@app.get("/api/industry-search")
async def industry_search(q: str = ""):
    """
    Google-style multi-signal industry/stock search.
    - q='trending industries'  → all themes ranked by today's price change
    - q='quantum computing'    → relevant stocks found by industry, not name
    - q='restaurants'          → restaurant chains via yfinance taxonomy
    """
    import asyncio
    import concurrent.futures

    q_norm = (q or "").strip().lower()

    if not q_norm or "trending" in q_norm:
        # Trending: enrich all curated themes concurrently and sort by proxy change
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futures = {ex.submit(_enrich_theme, k, _THEMES[k]): k for k in _THEMES}
            enriched = [f.result() for f in concurrent.futures.as_completed(futures)]
        enriched.sort(key=lambda t: (t["week_change_pct"] is None, -(t["week_change_pct"] or 0)))
        return {"query": q, "is_trending": True, "themes": enriched}

    # For specific queries use the Google-style algorithm (runs in a thread pool
    # because it makes multiple yfinance HTTP calls)
    loop = asyncio.get_event_loop()
    themes = await loop.run_in_executor(None, google_style_stock_search, q)
    return {"query": q, "is_trending": False, "themes": themes}


def _build_yf_industry_lookup() -> dict:
    """Build a flat mapping: lc_hyphen_key -> (sector_lc_key, industry_display_name, sector_display_name)."""
    try:
        from yfinance.const import SECTOR_INDUSTY_MAPPING

        def _to_key(s: str) -> str:
            return s.lower().replace('& ', '').replace('- ', '').replace(', ', ' ').replace(' ', '-')

        lookup = {}
        for sector_name, industries in SECTOR_INDUSTY_MAPPING.items():
            sector_key = _to_key(sector_name)
            for ind_name in industries:
                ind_key = _to_key(ind_name)
                lookup[ind_key] = (sector_key, ind_name, sector_name)
        return lookup
    except Exception:
        return {}


_YF_INDUSTRY_LOOKUP: dict = _build_yf_industry_lookup()

_NOISE_WORDS = {'&', 'and', 'the', 'of', 'in', 'for', 'a', 'stocks', 'companies', 'sector', 'industry'}


def _yf_industry_matches(q_norm: str, ind_key: str, ind_name: str) -> bool:
    """Return True if the query is related to the given yfinance industry."""
    q_words = set(q_norm.split()) - _NOISE_WORDS
    if not q_words:
        return False
    ind_words = set(ind_key.replace('-', ' ').split())
    name_words = set(ind_name.lower().split()) - _NOISE_WORDS
    # Any query word overlaps with industry words
    if q_words & ind_words:
        return True
    if q_words & name_words:
        return True
    # Full query (space→hyphen) is a substring of the key
    if q_norm.replace(' ', '-') in ind_key:
        return True
    return False


def _enrich_yf_industry(ind_key: str, ind_name: str, sector_name: str) -> Optional[dict]:
    """Fetch top companies for a yfinance industry key and enrich with live prices."""
    import yfinance as yf
    import concurrent.futures
    try:
        ind = yf.Industry(ind_key)
        df = ind.top_companies
        if df is None or df.empty:
            return None
        tickers = list(df.index[:15])
    except Exception:
        return None

    if not tickers:
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tickers))) as ex:
        stock_data = list(ex.map(_fetch_stock_price_info, tickers))

    return {
        "id": f"yf_{ind_key}",
        "name": ind_name,
        "description": f"{ind_name} companies ({sector_name} sector).",
        "proxy_ticker": tickers[0],
        "week_change_pct": None,
        "stocks": stock_data,
    }


