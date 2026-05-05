#!/usr/bin/env python3
"""
scanner.py — Victor Harlow's Daily Market Scanner
==================================================
Standalone cross-sectional factor scanner.  Scores S&P 500 stocks on
four factor groups (momentum, quality, value, safety) and outputs
Victor Harlow's top long and short candidates.

Usage:
    python3 scanner.py                         # full S&P 500 universe
    python3 scanner.py AAPL MSFT NVDA          # specific tickers only
    python3 scanner.py --universe seed         # 50 mega-caps (faster)
    python3 scanner.py --top 20 --shorts 10
    python3 scanner.py --output json           # JSON only, no console print
    python3 scanner.py --workers 15            # parallel fetch threads
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from typing import List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ── Optional: reuse valuation helpers when running inside the app directory ──
_VALUATION_AVAILABLE = False
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from valuation_engine import compute_piotroski_f_score, compute_altman_z_score
    _VALUATION_AVAILABLE = True
except Exception:
    pass

logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Universe lists
# ─────────────────────────────────────────────────────────────────────────────

SEED_TICKERS: List[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
    "AMD", "INTC", "QCOM", "MU", "MRVL", "JPM", "BAC", "GS", "MS", "V", "MA",
    "BRK-B", "C", "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "BMY",
    "XOM", "CVX", "COP", "SLB", "WMT", "COST", "HD", "NKE", "MCD", "SBUX",
    "DIS", "BA", "LMT", "CAT", "GE", "RTX", "NFLX", "PYPL", "UBER", "PLTR",
]

SP500_FALLBACK: List[str] = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B", "AVGO", "LLY",
    "JPM", "V", "UNH", "XOM", "MA", "PG", "JNJ", "HD", "COST", "MRK", "ABBV", "CVX",
    "ORCL", "CRM", "BAC", "NFLX", "KO", "WMT", "AMD", "TMO", "ACN", "MCD", "CSCO",
    "LIN", "ABT", "CAT", "PM", "DHR", "AXP", "ISRG", "NEE", "QCOM", "TXN", "RTX",
    "AMGN", "GE", "SPGI", "BLK", "HON", "SBUX", "GILD", "MDT", "BMY", "C", "DE",
    "AMAT", "ADI", "MU", "REGN", "PLD", "SO", "DUK", "PYPL", "GS", "MS", "SCHW",
    "ITW", "MMM", "ETN", "AON", "CME", "CB", "PNC", "USB", "TGT", "LOW", "EMR",
    "F", "GM", "FCX", "COP", "EOG", "SLB", "OXY", "PSX", "VLO", "MPC", "CVS",
    "CI", "HUM", "ELV", "MCK", "ZTS", "VRTX", "IDXX", "EW", "IQV", "WM", "RSG",
    "PAYX", "ADP", "CDNS", "SNPS", "KLAC", "LRCX", "MRVL", "TER", "ANET", "PANW",
    "CRWD", "ZS", "FTNT", "NOW", "WDAY", "DDOG", "NET", "SNOW", "UBER", "ABNB",
    "PLTR", "SQ", "SOFI", "LMT", "NOC", "GD", "TDG", "LDOS", "BA", "HEI", "TXT",
    "AAL", "DAL", "UAL", "LUV", "MAR", "HLT", "RCL", "CCL", "NCLH", "MGM", "WYNN",
    "NKE", "LULU", "PVH", "RL", "TPR", "VFC", "PEG", "AEP", "EXC", "ES", "PPL",
    "D", "PCG", "SRE", "ED", "FE", "EIX", "XEL", "WEC", "DTE", "CMS", "AWK",
    "AME", "ROK", "IR", "PH", "XYL", "OTIS", "CARR", "TT", "LEN", "PHM", "DHI",
    "NVR", "TOL", "HST", "MAA", "EQR", "AVB", "UDR", "O", "NNN", "CCI", "AMT",
    "SBAC", "EQIX", "NSC", "UNP", "FDX", "UPS", "JBHT", "ODFL", "STZ", "TAP",
    "SYK", "BDX", "ZBH", "MTD", "WAT", "A", "PKG", "IP", "WRK", "ECL", "PPG",
    "SHW", "APD", "LIN", "ALB", "NEM", "FCX", "NUE", "MLM", "VMC", "URI",
]


NDX100_FALLBACK: List[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "GOOGL", "GOOG", "AVGO", "COST",
    "NFLX", "ASML", "AMD", "PEP", "LIN", "CSCO", "ADBE", "QCOM", "TMUS", "TXN",
    "INTU", "AMGN", "CMCSA", "HON", "AMAT", "BKNG", "ISRG", "VRTX", "ADP", "MU",
    "PANW", "REGN", "GILD", "SBUX", "MDLZ", "ADI", "LRCX", "KLAC", "SNPS", "CDNS",
    "MELI", "CSX", "ORLY", "CTAS", "MNST", "PCAR", "PAYX", "ROP", "MRVL", "WDAY",
    "CRWD", "FTNT", "TEAM", "DXCM", "EXC", "XEL", "IDXX", "ODFL", "FAST", "BKR",
    "KHC", "AEP", "CPRT", "VRSK", "CTSH", "CCEP", "ON", "GEHC", "NXPI", "CDW",
    "TTWO", "FANG", "CEG", "DDOG", "ZS", "ANSS", "TTD", "GFS", "ILMN", "ALGN",
    "BIIB", "SIRI", "WBA", "ZM", "DOCU", "OKTA", "SPLK", "MDB", "COUP", "VEEV",
    "ABNB", "UBER", "LYFT", "DASH", "COIN", "RBLX", "HOOD", "RIVN", "LCID", "SOFI",
]

DJIA30: List[str] = [
    "AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "DOW",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD", "MMM",
    "MRK", "MSFT", "NKE", "PG", "TRV", "UNH", "V", "VZ", "WBA", "WMT",
]


def load_universe(mode: str = "sp500") -> List[str]:
    """Fetch S&P 500 from Wikipedia; fall back to SP500_FALLBACK on error."""
    if mode == "seed":
        return list(SEED_TICKERS)
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        resp = requests.get(url, timeout=15, headers={"User-Agent": "VictorHarlowScanner/1.0"})
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if tables and "Symbol" in tables[0].columns:
            syms = (
                tables[0]["Symbol"].astype(str)
                .str.replace(".", "-", regex=False)
                .str.strip()
                .tolist()
            )
            syms = [s for s in syms if 1 <= len(s) <= 6 and s != "nan"]
            if len(syms) >= 400:
                print(f"[universe] Loaded {len(syms)} tickers from Wikipedia.", file=sys.stderr)
                return sorted(set(syms))
    except Exception as exc:
        print(f"[universe] Wikipedia fetch failed ({exc}); using embedded fallback.", file=sys.stderr)
    return sorted(set(SP500_FALLBACK))


def load_expanded_universe() -> List[str]:
    """Fetch S&P 500 + Nasdaq 100 + Dow 30 from Wikipedia; fall back to hardcoded lists."""
    sp500, ndx100 = [], []
    _headers = {"User-Agent": "VictorHarlowScanner/1.0"}

    # S&P 500
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            timeout=15, headers=_headers)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if tables and "Symbol" in tables[0].columns:
            syms = (tables[0]["Symbol"].astype(str)
                    .str.replace(".", "-", regex=False).str.strip().tolist())
            syms = [s for s in syms if 1 <= len(s) <= 6 and s != "nan"]
            if len(syms) >= 400:
                sp500 = syms
    except Exception:
        pass
    if not sp500:
        sp500 = list(SP500_FALLBACK)

    # Nasdaq 100
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/Nasdaq-100",
            timeout=15, headers=_headers)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).lower() for c in tbl.columns]
            if any("ticker" in c or "symbol" in c for c in cols):
                col = next(c for c in tbl.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
                syms = (tbl[col].astype(str)
                        .str.replace(".", "-", regex=False).str.strip().tolist())
                syms = [s for s in syms if 1 <= len(s) <= 6 and s != "nan"]
                if len(syms) >= 80:
                    ndx100 = syms
                    break
    except Exception:
        pass
    if not ndx100:
        ndx100 = list(NDX100_FALLBACK)

    combined = sorted(set(sp500 + ndx100 + DJIA30))
    print(f"[universe] Expanded: {len(combined)} tickers (SP500={len(sp500)}, NDX100={len(ndx100)}, DJIA30={len(DJIA30)})",
          file=sys.stderr)
    return combined


# ─────────────────────────────────────────────────────────────────────────────
#  Per-stock data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StockScore:
    ticker: str
    company: str
    sector: str
    price: float
    momentum_12_1: Optional[float]        # 12-month return minus last month (%)
    piotroski: Optional[int]              # 0–8 quality signal count
    altman_zone: str                      # "Safe" / "Grey" / "Distress" / "N/A"
    ev_ebitda: Optional[float]            # enterprise value / EBITDA
    gross_profitability: Optional[float]  # gross profit / total assets (Novy-Marx)
    vol_126d: Optional[float]             # 126-day annualised realised vol (%)
    # Cross-sectional percentile ranks — filled by compute_cross_sectional_scores()
    rank_momentum: float = 0.0
    rank_quality: float = 0.0
    rank_value: float = 0.0
    rank_safety: float = 0.0
    composite: float = 0.0
    stance: str = "NEUTRAL"               # LONG / SHORT / AVOID / NEUTRAL
    rationale: str = ""


# ─────────────────────────────────────────────────────────────────────────────
#  Single-stock fetch
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(v, default=None) -> Optional[float]:
    try:
        f = float(v)
        if f != f or abs(f) > 1e15:  # nan / inf guard
            return default
        return f
    except (TypeError, ValueError):
        return default


def fetch_stock_score(ticker: str) -> Optional[StockScore]:
    """Pull yfinance data and compute raw factor values for one ticker."""
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}

        # Price history (13 months = enough for 12-1 momentum)
        hist = t.history(period="13mo", interval="1d", auto_adjust=True)
        if hist is None or len(hist) < 60:
            return None
        closes = hist["Close"].dropna()
        if len(closes) < 60:
            return None
        price = float(closes.iloc[-1])
        if price <= 0:
            return None

        # ── 12-1 Momentum (Jegadeesh-Titman 1993) ────────────────────────
        momentum_12_1: Optional[float] = None
        if len(closes) >= 252:
            ret_12m = (closes.iloc[-1] / closes.iloc[-252] - 1) * 100
        elif len(closes) >= 200:
            ret_12m = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
        else:
            ret_12m = None
        ret_1m = (closes.iloc[-1] / closes.iloc[-22] - 1) * 100 if len(closes) >= 22 else None
        if ret_12m is not None and ret_1m is not None:
            momentum_12_1 = ret_12m - ret_1m  # skip last month (short-term reversal filter)

        # ── 126-day realised vol ──────────────────────────────────────────
        rets = closes.pct_change().dropna()
        vol_126d: Optional[float] = None
        if len(rets) >= 60:
            vol_126d = float(rets.tail(126).std() * (252 ** 0.5) * 100)

        # ── Piotroski F-Score & Altman Z-Score ───────────────────────────
        piotroski: Optional[int] = None
        altman_zone: str = "N/A"
        if _VALUATION_AVAILABLE and info:
            try:
                p_score, _, _ = compute_piotroski_f_score(info)
                piotroski = p_score
            except Exception:
                pass
            try:
                shares = _safe_float(info.get("sharesOutstanding"), 1e9)
                _, zone, _ = compute_altman_z_score(info, price, shares)
                altman_zone = zone
            except Exception:
                pass

        # ── EV/EBITDA ─────────────────────────────────────────────────────
        ev_ebitda: Optional[float] = None
        ev = _safe_float(info.get("enterpriseValue"))
        ebitda = _safe_float(info.get("ebitda"))
        if ev is not None and ebitda is not None and ebitda > 0 and ev > 0:
            ev_ebitda = ev / ebitda

        # ── Gross Profitability (Novy-Marx 2013) ──────────────────────────
        gross_profitability: Optional[float] = None
        gm = _safe_float(info.get("grossMargins"))
        rev = _safe_float(info.get("totalRevenue"))
        bk = _safe_float(info.get("bookValue"))
        shares_out = _safe_float(info.get("sharesOutstanding"))
        total_debt = _safe_float(info.get("totalDebt"), 0.0)
        if gm and rev and bk and shares_out and shares_out > 0:
            gross_profit = gm * rev
            total_assets_est = bk * shares_out + (total_debt or 0.0)
            if total_assets_est > 0:
                gross_profitability = gross_profit / total_assets_est

        company = info.get("longName") or info.get("shortName") or ticker
        sector = info.get("sector") or "Unknown"

        return StockScore(
            ticker=ticker,
            company=company,
            sector=sector,
            price=price,
            momentum_12_1=momentum_12_1,
            piotroski=piotroski,
            altman_zone=altman_zone,
            ev_ebitda=ev_ebitda,
            gross_profitability=gross_profitability,
            vol_126d=vol_126d,
        )
    except Exception as exc:
        logger.debug("Failed %s: %s", ticker, exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Cross-sectional ranking
# ─────────────────────────────────────────────────────────────────────────────

def _percentile_rank(values: list, ascending: bool = True) -> List[float]:
    """Rank a list of optional floats into [0, 100] percentiles. None → 50."""
    arr = np.array([v if v is not None else np.nan for v in values], dtype=float)
    n = len(arr)
    ranks = np.full(n, 50.0)
    valid = ~np.isnan(arr)
    if valid.sum() < 2:
        return ranks.tolist()
    sub = arr[valid]
    pct = (sub.argsort().argsort().astype(float) / (len(sub) - 1)) * 100.0
    if not ascending:
        pct = 100.0 - pct
    ranks[valid] = pct
    return ranks.tolist()


def compute_cross_sectional_scores(stocks: List[StockScore]) -> List[StockScore]:
    """
    Rank stocks cross-sectionally on 4 factor groups; assign composite score.

    Composite weight (longs: higher is better):
        40%  Momentum   — 12-1 return (high momentum wins)
        30%  Quality    — Piotroski F-Score + gross profitability
        20%  Value      — EV/EBITDA (low = cheap)
        10%  Safety     — Altman Z + low realised vol
    """
    if not stocks:
        return stocks

    # Momentum
    mom_pct = _percentile_rank([s.momentum_12_1 for s in stocks], ascending=True)

    # Quality: average of Piotroski rank and gross profitability rank
    p_pct = _percentile_rank([s.piotroski for s in stocks], ascending=True)
    gp_pct = _percentile_rank([s.gross_profitability for s in stocks], ascending=True)
    qual_pct = [(p + g) / 2 for p, g in zip(p_pct, gp_pct)]

    # Value: low EV/EBITDA is better (ascending=False → highest rank = lowest ratio)
    val_pct = _percentile_rank([s.ev_ebitda for s in stocks], ascending=False)

    # Safety: Altman zone (mapped to 0/50/100) + low vol
    zone_map = {"Safe": 100.0, "Grey": 50.0, "Distress": 0.0, "N/A": 50.0}
    zone_scores = [zone_map.get(s.altman_zone, 50.0) for s in stocks]
    vol_pct = _percentile_rank([s.vol_126d for s in stocks], ascending=False)
    safety_pct = [(z + v) / 2 for z, v in zip(zone_scores, vol_pct)]

    for i, s in enumerate(stocks):
        s.rank_momentum = round(mom_pct[i], 1)
        s.rank_quality = round(qual_pct[i], 1)
        s.rank_value = round(val_pct[i], 1)
        s.rank_safety = round(safety_pct[i], 1)
        s.composite = round(
            0.40 * mom_pct[i]
            + 0.30 * qual_pct[i]
            + 0.20 * val_pct[i]
            + 0.10 * safety_pct[i],
            1,
        )

    return stocks


# ─────────────────────────────────────────────────────────────────────────────
#  Quality gates & stance
# ─────────────────────────────────────────────────────────────────────────────

def assign_stance(s: StockScore) -> StockScore:
    """Apply Victor Harlow's quality gates; assign LONG / SHORT / AVOID / NEUTRAL."""
    # Hard AVOID — bankruptcy risk
    if s.altman_zone == "Distress":
        s.stance = "AVOID"
        s.rationale = "Altman Z in Distress zone. Potential bankruptcy. I don't play with fire."
        return s

    # Hard AVOID — fundamental collapse (Piotroski ≤ 1 out of 8)
    if s.piotroski is not None and s.piotroski <= 1:
        s.stance = "AVOID"
        s.rationale = (
            f"Piotroski F-Score {s.piotroski}/8 — failing on almost every quality signal. "
            "This is a value trap, not a bargain."
        )
        return s

    # Composite thresholds
    if s.composite >= 65:
        s.stance = "LONG"
    elif s.composite <= 30:
        s.stance = "SHORT"
    else:
        s.stance = "NEUTRAL"

    # Rationale string
    parts: List[str] = []
    if s.momentum_12_1 is not None:
        direction = "strong ↑" if s.momentum_12_1 > 15 else ("weak ↓" if s.momentum_12_1 < -10 else "flat")
        parts.append(f"12-1 momentum {s.momentum_12_1:+.1f}% ({direction})")
    if s.piotroski is not None:
        label = "strong" if s.piotroski >= 7 else ("decent" if s.piotroski >= 5 else "weak")
        parts.append(f"Piotroski {s.piotroski}/8 ({label})")
    if s.ev_ebitda is not None:
        parts.append(f"EV/EBITDA {s.ev_ebitda:.1f}x")
    if s.altman_zone not in ("N/A", ""):
        parts.append(f"Altman {s.altman_zone}")
    s.rationale = " | ".join(parts) if parts else "Limited fundamental data available."

    return s


# ─────────────────────────────────────────────────────────────────────────────
#  Output (Victor Harlow voice)
# ─────────────────────────────────────────────────────────────────────────────

_SEP = "═" * 68
_SEP2 = "─" * 68


def _bar(score: float) -> str:
    """10-character ASCII fill bar."""
    filled = max(0, min(10, int(round(score / 10))))
    return "█" * filled + "░" * (10 - filled)


def _fmt_optional(v: Optional[float], fmt: str, suffix: str = "") -> str:
    return f"{v:{fmt}}{suffix}" if v is not None else "N/A"


def print_results(longs: List[StockScore], shorts: List[StockScore], total: int):
    now = datetime.now().strftime("%Y-%m-%d  %H:%M")
    print(f"\n{_SEP}")
    print(f"  VICTOR HARLOW — DAILY MARKET SCAN    {now}")
    print(f"  Cross-sectional factors | {total} stocks scored")
    print(_SEP)
    print("  Harvard '76 | Goldman | 22yr hedge fund | $4.2B AUM")
    print("  Survived '87, dot-com, '08, COVID. Factor signal — not advice.")
    print(_SEP)

    print(f"\n  TOP LONG CANDIDATES  (quality · momentum · value)\n{_SEP2}")
    if not longs:
        print("  [No stocks cleared the quality gates for LONG today.]")
    for i, s in enumerate(longs, 1):
        mom = _fmt_optional(s.momentum_12_1, "+.1f", "%")
        ev  = _fmt_optional(s.ev_ebitda, ".1f", "x")
        p   = f"{s.piotroski}/8" if s.piotroski is not None else "N/A"
        print(f"\n  {i:2}. {s.ticker:<6}  ${s.price:>9.2f}   [{_bar(s.composite)}] {s.composite:.0f}/100")
        print(f"      {s.company[:44]}")
        print(f"      Sector: {s.sector}")
        print(f"      Momentum {mom}  |  Piotroski {p}  |  EV/EBITDA {ev}  |  Altman {s.altman_zone}")
        print(f"      {s.rationale}")

    print(f"\n  TOP SHORT CANDIDATES  (weak fundamentals · negative momentum)\n{_SEP2}")
    if not shorts:
        print("  [No stocks cleared the quality gates for SHORT today.]")
    for i, s in enumerate(shorts, 1):
        mom = _fmt_optional(s.momentum_12_1, "+.1f", "%")
        p   = f"{s.piotroski}/8" if s.piotroski is not None else "N/A"
        ev  = _fmt_optional(s.ev_ebitda, ".1f", "x")
        print(f"\n  {i:2}. {s.ticker:<6}  ${s.price:>9.2f}   [{_bar(s.composite)}] {s.composite:.0f}/100  ← SHORT")
        print(f"      {s.company[:44]}")
        print(f"      Sector: {s.sector}")
        print(f"      Momentum {mom}  |  Piotroski {p}  |  EV/EBITDA {ev}  |  Altman {s.altman_zone}")
        print(f"      {s.rationale}")

    print(f"\n{_SEP}")
    print("  Victor's Rule #1: The crowd is usually right in a trend and always")
    print("  wrong at the turns.  Cross-sectional rank ≠ a buy/sell recommendation.")
    print(f"{_SEP}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Core scan runner
# ─────────────────────────────────────────────────────────────────────────────

def _score_to_dict(s: StockScore) -> dict:
    return {
        "ticker": s.ticker,
        "company": s.company,
        "sector": s.sector,
        "price": s.price,
        "momentum_12_1": s.momentum_12_1,
        "piotroski": s.piotroski,
        "altman_zone": s.altman_zone,
        "ev_ebitda": s.ev_ebitda,
        "gross_profitability": s.gross_profitability,
        "vol_126d": s.vol_126d,
        "rank_momentum": s.rank_momentum,
        "rank_quality": s.rank_quality,
        "rank_value": s.rank_value,
        "rank_safety": s.rank_safety,
        "composite": s.composite,
        "stance": s.stance,
        "rationale": s.rationale,
    }


def run_scan(
    tickers: List[str],
    top_n: int = 10,
    short_n: int = 5,
    workers: int = 10,
    print_output: bool = True,
    save_path: str = "scanner_results.json",
) -> dict:
    """Fetch, score, rank, and output results for a list of tickers."""
    print(f"[scan] {len(tickers)} tickers  |  {workers} workers  |  started {datetime.now():%H:%M:%S}",
          file=sys.stderr)
    t0 = time.time()
    scored: List[StockScore] = []
    failed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_stock_score, tk): tk for tk in tickers}
        done = 0
        for fut in as_completed(futures):
            done += 1
            result = fut.result()
            if result is not None:
                scored.append(result)
            else:
                failed += 1
            if done % 50 == 0 or done == len(tickers):
                print(f"[scan]  {done}/{len(tickers)}  scored={len(scored)}  failed={failed}",
                      file=sys.stderr)

    if not scored:
        print("[scan] No stocks scored — check network / ticker list.", file=sys.stderr)
        return {}

    scored = compute_cross_sectional_scores(scored)
    for s in scored:
        assign_stance(s)

    ranked = sorted(scored, key=lambda s: s.composite, reverse=True)
    longs = [s for s in ranked if s.stance == "LONG"][:top_n]
    short_pool = sorted(
        [s for s in ranked if s.stance in ("SHORT", "AVOID")],
        key=lambda s: s.composite,
    )
    shorts = short_pool[:short_n]

    elapsed = round(time.time() - t0, 1)
    print(f"[scan] Complete: {len(scored)} scored in {elapsed}s", file=sys.stderr)

    result_dict = {
        "scan_date": datetime.now().isoformat(),
        "universe_size": len(tickers),
        "scored": len(scored),
        "failed": failed,
        "elapsed_seconds": elapsed,
        "top_longs": [_score_to_dict(s) for s in longs],
        "top_shorts": [_score_to_dict(s) for s in shorts],
        "all_scores": [_score_to_dict(s) for s in ranked],
    }

    with open(save_path, "w") as fh:
        json.dump(result_dict, fh, indent=2, default=str)
    print(f"[scan] Results saved → {save_path}", file=sys.stderr)

    if print_output:
        print_results(longs, shorts, len(scored))

    return result_dict


# ─────────────────────────────────────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Victor Harlow Daily Market Scanner — cross-sectional factor ranking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "tickers", nargs="*",
        help="Specific tickers to scan (omit to scan the full universe)",
    )
    parser.add_argument("--top", type=int, default=10, metavar="N",
                        help="Number of top long candidates to display (default: 10)")
    parser.add_argument("--shorts", type=int, default=5, metavar="N",
                        help="Number of top short candidates to display (default: 5)")
    parser.add_argument("--universe", choices=["sp500", "seed"], default="sp500",
                        help="'sp500' (default, ~500 tickers) or 'seed' (50 mega-caps, faster)")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel fetch threads (default: 10)")
    parser.add_argument("--output", choices=["text", "json"], default="text",
                        help="'text' (default, console + JSON file) or 'json' (JSON only to stdout)")
    parser.add_argument("--save", default="scanner_results.json", metavar="PATH",
                        help="JSON output file path (default: scanner_results.json)")
    args = parser.parse_args()

    if args.tickers:
        universe = [t.upper().strip() for t in args.tickers]
    else:
        universe = load_universe(args.universe)

    result = run_scan(
        tickers=universe,
        top_n=args.top,
        short_n=args.shorts,
        workers=args.workers,
        print_output=(args.output == "text"),
        save_path=args.save,
    )

    if args.output == "json":
        print(json.dumps(result, indent=2, default=str))



# ─────────────────────────────────────────────────────────────────────────────
#  Momentum screener helpers
# ─────────────────────────────────────────────────────────────────────────────

# Sector ETF map used by scan_relative_strength()
SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Financials": "XLF",
    "Healthcare": "XLV",
    "Health Care": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Discretionary": "XLY",
    "Consumer Defensive": "XLP",
    "Consumer Staples": "XLP",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
    "Basic Materials": "XLB",
    "Materials": "XLB",
}
_DEFAULT_ETF = "SPY"

# High-momentum curated additions beyond S&P 500
MOMENTUM_EXTRAS: List[str] = [
    "NVDA", "AMD", "META", "TSLA", "MRVL", "PLTR", "CRWD", "NET",
    "DDOG", "SNOW", "COIN", "MSTR", "UBER", "SHOP", "TTD",
]


def _rsi(closes: "pd.Series", period: int = 14) -> float:
    """Simple RSI calculation, returns last RSI value."""
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, float("inf"))
    rsi_series = 100 - (100 / (1 + rs))
    return float(rsi_series.iloc[-1]) if not rsi_series.empty else 50.0


def _sma(closes: "pd.Series", period: int) -> float:
    """Return last SMA value."""
    if len(closes) < period:
        return float(closes.mean())
    return float(closes.tail(period).mean())


def scan_post_earnings_momentum(
    universe: Optional[List[str]] = None,
    days_back: int = 15,
    min_gap_pct: float = 2.0,
    min_vol_ratio: float = 1.5,
    workers: int = 8,
) -> List[dict]:
    """
    Find stocks that gapped up on earnings day and are still holding.

    Returns list of dicts: ticker, gap_pct, volume_ratio, rsi,
    days_since_earnings, current_price, above_sma20.
    """
    if universe is None:
        universe = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))

    # Batch-download all price history upfront (avoids per-ticker download in threads)
    hist_map: dict = {}
    CHUNK = 100
    for ci in range(0, len(universe), CHUNK):
        chunk = universe[ci:ci + CHUNK]
        try:
            raw = yf.download(chunk, period="3mo", group_by="ticker",
                              auto_adjust=True, threads=True, progress=False)
            if raw is None or raw.empty:
                continue
            for t in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        lvl0 = set(raw.columns.get_level_values(0))
                        lvl1 = set(raw.columns.get_level_values(1))
                        if t in lvl0:
                            df = raw[t].copy()
                        elif t in lvl1:
                            df = raw.xs(t, axis=1, level=1).copy()
                        else:
                            continue
                    elif len(chunk) == 1:
                        df = raw.copy()
                    else:
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = [c[0] for c in df.columns]
                    if len(df) >= 22:
                        hist_map[t] = df
                except Exception:
                    pass
        except Exception:
            pass

    results: List[dict] = []
    lock = __import__("threading").Lock()

    def _check(ticker: str):
        try:
            t = yf.Ticker(ticker)
            cal = t.earnings_dates
            if cal is None or cal.empty:
                return
            now = pd.Timestamp.utcnow().tz_localize(None)
            cutoff = now - pd.Timedelta(days=days_back)
            cal_naive = cal.copy()
            cal_naive.index = cal_naive.index.tz_localize(None) if cal_naive.index.tz is not None else cal_naive.index
            recent = cal_naive[(cal_naive.index >= cutoff) & (cal_naive.index <= now)]
            if recent.empty:
                return

            hist = hist_map.get(ticker)
            if hist is None or len(hist) < 22:
                return
            hist_naive = hist.copy()
            hist_naive.index = hist_naive.index.tz_localize(None) if hist_naive.index.tz is not None else hist_naive.index
            closes = hist_naive["Close"].squeeze().dropna()
            if len(closes) < 22:
                return

            for earn_date in recent.index:
                earn_ts = pd.Timestamp(earn_date).tz_localize(None)
                after = hist_naive[hist_naive.index.normalize() >= earn_ts.normalize()]
                if after.empty:
                    continue
                gap_row_idx = after.index[0]
                gap_row_pos = list(hist_naive.index).index(gap_row_idx)
                if gap_row_pos == 0:
                    continue
                prior_close = float(hist_naive["Close"].squeeze().iloc[gap_row_pos - 1])
                gap_open = float(hist_naive["Open"].squeeze().iloc[gap_row_pos])
                if prior_close <= 0:
                    continue
                gap_pct = (gap_open / prior_close - 1) * 100
                if gap_pct < min_gap_pct:
                    continue
                gap_vol = float(hist_naive["Volume"].squeeze().iloc[gap_row_pos])
                vol_avg = float(hist_naive["Volume"].squeeze().iloc[max(0, gap_row_pos - 20):gap_row_pos].mean())
                if vol_avg <= 0:
                    continue
                vol_ratio = gap_vol / vol_avg
                if vol_ratio < min_vol_ratio:
                    continue
                current_price = float(closes.iloc[-1])
                rsi_val = _rsi(closes)
                sma20_val = _sma(closes, 20)
                days_since = (pd.Timestamp.now() - earn_ts).days
                with lock:
                    results.append({
                        "ticker": ticker,
                        "gap_pct": round(gap_pct, 2),
                        "volume_ratio": round(vol_ratio, 2),
                        "rsi": round(rsi_val, 1),
                        "days_since_earnings": days_since,
                        "current_price": round(current_price, 2),
                        "above_sma20": current_price > sma20_val,
                        "gap_open": round(gap_open, 2),
                    })
                break
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_check, universe))

    results.sort(key=lambda r: r["gap_pct"], reverse=True)
    return results


def scan_relative_strength(
    universe: Optional[List[str]] = None,
    periods: Optional[List[int]] = None,
    workers: int = 8,
) -> List[dict]:
    """Rank stocks by relative strength vs SPY using a single batch download."""
    if universe is None:
        universe = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))
    if periods is None:
        periods = [5, 10, 20]

    # Fetch SPY benchmark
    spy_closes = None
    try:
        spy_raw = yf.download("SPY", period="2mo", interval="1d",
                              progress=False, auto_adjust=True)
        if isinstance(spy_raw.columns, pd.MultiIndex):
            spy_raw.columns = [c[0] for c in spy_raw.columns]
        spy_closes = spy_raw["Close"].squeeze().dropna()
    except Exception:
        pass
    if spy_closes is None or len(spy_closes) < max(periods) + 1:
        return []

    # Batch-download all tickers in chunks of 100
    price_map: dict = {}
    CHUNK = 100
    for i in range(0, len(universe), CHUNK):
        chunk = universe[i:i + CHUNK]
        try:
            raw = yf.download(chunk, period="2mo", group_by="ticker",
                              auto_adjust=True, threads=True, progress=False)
            if raw is None or raw.empty:
                continue
            for t in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        lvl0 = set(raw.columns.get_level_values(0))
                        lvl1 = set(raw.columns.get_level_values(1))
                        if t in lvl0:
                            df = raw[t].copy()
                        elif t in lvl1:
                            df = raw.xs(t, axis=1, level=1).copy()
                        else:
                            continue
                    elif len(chunk) == 1:
                        df = raw.copy()
                    else:
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = [c[0] for c in df.columns]
                    closes = df["Close"].squeeze().dropna()
                    if len(closes) >= max(periods) + 1:
                        price_map[t] = closes
                except Exception:
                    pass
        except Exception:
            pass

    results: List[dict] = []
    for ticker, closes in price_map.items():
        try:
            row: dict = {"ticker": ticker, "sector": "Market"}
            scores = []
            for p in periods:
                if len(closes) < p + 1 or len(spy_closes) < p + 1:
                    rs = None
                else:
                    stock_ret = (float(closes.iloc[-1]) / float(closes.iloc[-(p + 1)]) - 1) * 100
                    etf_ret = (float(spy_closes.iloc[-1]) / float(spy_closes.iloc[-(p + 1)]) - 1) * 100
                    rs = round(stock_ret - etf_ret, 2)
                row[f"rs_{p}d"] = rs
                if rs is not None:
                    scores.append(rs)
            row["composite_rs_score"] = round(sum(scores) / len(scores), 2) if scores else None
            results.append(row)
        except Exception:
            pass

    results.sort(key=lambda r: (r.get("composite_rs_score") or -999), reverse=True)
    return results


def scan_gaps(
    universe: Optional[List[str]] = None,
    min_gap_pct: float = 3.0,
    min_vol_ratio: float = 1.5,
    workers: int = 8,
) -> List[dict]:
    """
    Find stocks that gapped up this week and are still holding the gap.

    Returns list of dicts: ticker, gap_pct, gap_date, vol_ratio,
    gap_holding, current_price.
    """
    if universe is None:
        universe = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))

    cutoff = pd.Timestamp.now() - pd.Timedelta(days=7)

    # Batch-download all tickers in chunks of 100
    hist_map: dict = {}
    CHUNK = 100
    for i in range(0, len(universe), CHUNK):
        chunk = universe[i:i + CHUNK]
        try:
            raw = yf.download(chunk, period="3mo", group_by="ticker",
                              auto_adjust=True, threads=True, progress=False)
            if raw is None or raw.empty:
                continue
            for t in chunk:
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        lvl0 = set(raw.columns.get_level_values(0))
                        lvl1 = set(raw.columns.get_level_values(1))
                        if t in lvl0:
                            df = raw[t].copy()
                        elif t in lvl1:
                            df = raw.xs(t, axis=1, level=1).copy()
                        else:
                            continue
                    elif len(chunk) == 1:
                        df = raw.copy()
                    else:
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = [c[0] for c in df.columns]
                    if len(df) >= 22:
                        hist_map[t] = df
                except Exception:
                    pass
        except Exception:
            pass

    results: List[dict] = []
    for ticker, hist_raw in hist_map.items():
        try:
            hist_naive = hist_raw.copy()
            hist_naive.index = hist_naive.index.tz_localize(None) if hist_naive.index.tz is not None else hist_naive.index
            closes = hist_naive["Close"].squeeze().dropna()
            volumes = hist_naive["Volume"].squeeze().dropna()
            if len(closes) < 22:
                continue

            vol_avg_20 = float(volumes.iloc[-21:-1].mean()) if len(volumes) >= 21 else float(volumes.mean())

            for i in range(1, min(len(hist_naive), 6)):
                idx = len(hist_naive) - i
                if idx <= 0:
                    continue
                day_ts = hist_naive.index[idx]
                if pd.Timestamp(day_ts) < cutoff:
                    continue
                prior_close = float(hist_naive["Close"].iloc[idx - 1])
                day_open = float(hist_naive["Open"].iloc[idx])
                if prior_close <= 0:
                    continue
                gap_pct = (day_open / prior_close - 1) * 100
                if gap_pct < min_gap_pct:
                    continue
                day_vol = float(hist_naive["Volume"].iloc[idx])
                if vol_avg_20 <= 0:
                    continue
                vol_ratio = day_vol / vol_avg_20
                if vol_ratio < min_vol_ratio:
                    continue
                current_price = float(closes.iloc[-1])
                gap_holding = current_price >= day_open
                results.append({
                    "ticker": ticker,
                    "gap_pct": round(gap_pct, 2),
                    "gap_date": str(day_ts.date()),
                    "vol_ratio": round(vol_ratio, 2),
                    "gap_holding": gap_holding,
                    "current_price": round(current_price, 2),
                    "gap_open": round(day_open, 2),
                })
                break
        except Exception:
            pass

    results.sort(key=lambda r: r["gap_pct"], reverse=True)
    return results

if __name__ == "__main__":
    main()
