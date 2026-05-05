"""
valuation_engine.py — Stock Over/Under-Valuation Engine
=========================================================

Composite valuation formula combining five methods:

1. P/E Ratio Analysis       — Price vs earnings, benchmarked to sector
2. PEG Ratio                — P/E adjusted for earnings growth rate
3. Price/Book Ratio         — Market price vs book value of equity
4. Simplified DCF           — Discounted Cash Flow fair value estimate
5. Graham Number            — Benjamin Graham's intrinsic value formula

Each method produces a % premium/discount vs fair value.
The composite score is a weighted average:

    Composite = 0.25*PE + 0.20*PEG + 0.15*PB + 0.25*DCF + 0.15*Graham

A positive composite  = OVERVALUED  (trading above fair value)
A negative composite  = UNDERVALUED (trading below fair value)

Verdict thresholds:
    > +25%   SIGNIFICANTLY OVERVALUED
    > +10%   OVERVALUED
    -10% to +10%  FAIRLY VALUED
    < -10%   UNDERVALUED
    < -25%   SIGNIFICANTLY UNDERVALUED
"""

import logging
import math
import time as _time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np
import yfinance as yf

logger = logging.getLogger(__name__)


def normalize_dividend_yield_pct(info: Optional[Dict[str, Any]]) -> float:
    """
    Annual dividend yield in percentage points (e.g. 1.03 means 1.03%).

    Prefer (annual dividend per share / price) * 100 when both exist — matches Yahoo's
    own implied yield and avoids bad ``dividendYield`` scalars (e.g. 0.98 shown as 98%).

    Fallback: ``dividend_yield`` or ``dividendYield``; values in (0, 1) are treated as
    Yahoo-style decimals (0.04 → 4%) unless scaling would exceed ~40%, in which case the
    raw number is treated as already being percent points (0.98 → 0.98%).
    """
    if not info:
        return 0.0

    def _pos_float(x: Any) -> float:
        try:
            v = float(x)
            if v <= 0 or math.isnan(v) or math.isinf(v):
                return 0.0
            return v
        except (TypeError, ValueError):
            return 0.0

    price = 0.0
    for k in (
        "currentPrice",
        "regularMarketPrice",
        "previousClose",
        "current_price",
    ):
        price = _pos_float(info.get(k))
        if price > 0:
            break

    annual = max(
        _pos_float(info.get("dividendRate")),
        _pos_float(info.get("trailingAnnualDividendRate")),
    )
    if price > 0 and annual > 0:
        pct = 100.0 * annual / price
        if 0 < pct <= 55.0:
            return round(pct, 4)

    raw = info.get("dividend_yield")
    if raw is None or raw == "":
        raw = info.get("dividendYield")
    if raw is None or raw == "":
        return 0.0
    dy = _pos_float(raw)
    if dy <= 0:
        return 0.0
    if dy < 1.0:
        scaled = dy * 100.0
        if scaled > 40.0:
            return round(dy, 4)
        return round(scaled, 4)
    return round(dy, 4)


# Yahoo sometimes returns 0 or empty strings for missing fields — don't clobber good caller data.
_SKIP_YAHOO_ZERO_NUMERIC_KEYS = frozenset({
    "trailingEps", "forwardEps", "epsTrailingTwelveMonths", "bookValue",
    "freeCashflow", "marketCap", "sharesOutstanding", "floatShares",
    "operatingCashflow", "totalCashFromOperatingActivities",
})


def _info_scalar_meaningful(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return False
    if isinstance(value, str) and not str(value).strip():
        return False
    if isinstance(value, (dict, list)) and len(value) == 0:
        return False
    return True


def _merge_info_layer(base: Dict[str, Any], layer: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge one Yahoo/fast_info layer into base; only copy meaningful values."""
    if not layer:
        return base
    for k, v in layer.items():
        if not _info_scalar_meaningful(v):
            continue
        if k in _SKIP_YAHOO_ZERO_NUMERIC_KEYS:
            try:
                if float(v) == 0.0:
                    continue
            except (TypeError, ValueError):
                pass
        old = base.get(k)
        if k in _SKIP_YAHOO_ZERO_NUMERIC_KEYS and old not in (None, "", 0, 0.0):
            try:
                if float(old) != 0.0 and float(v) == 0.0:
                    continue
            except (TypeError, ValueError):
                pass
        if k == "sector":
            v_up = str(v).strip().upper()
            old_up = str(old).strip().upper() if old is not None else ""
            if v_up in ("N/A", "NONE", "") and old_up and old_up not in ("N/A", "NONE"):
                continue
        base[k] = v
    return base


def _build_merged_info(
    company_info: Optional[Dict[str, Any]],
    raw_info: Dict[str, Any],
    fast_layer: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Start from main.py company_info, then fast_info, then full Yahoo info.
    Later layers only overwrite with non-empty / non-degenerate values.
    """
    out: Dict[str, Any] = dict(company_info or {})
    _merge_info_layer(out, fast_layer)
    _merge_info_layer(out, raw_info or {})
    return out


def _fast_info_layer(stock: yf.Ticker) -> Dict[str, Any]:
    """Normalize yfinance fast_info into keys run_valuation already understands."""
    layer: Dict[str, Any] = {}
    try:
        fi = getattr(stock, "fast_info", None)
        if fi is None:
            return layer
        if callable(fi):
            fi = fi()
        if not isinstance(fi, dict):
            return layer
        layer.update(fi)
        # Map common fast_info names → Yahoo `info`-style keys
        if fi.get("last_price") is not None:
            layer.setdefault("currentPrice", fi["last_price"])
            layer.setdefault("regularMarketPrice", fi["last_price"])
        pc = fi.get("previous_close") or fi.get("regular_market_previous_close")
        if pc is not None:
            layer.setdefault("previousClose", pc)
        sh = fi.get("shares")
        if sh is not None and _info_scalar_meaningful(sh):
            layer.setdefault("sharesOutstanding", sh)
        mc = fi.get("market_cap")
        if mc is not None and _info_scalar_meaningful(mc):
            layer.setdefault("marketCap", mc)
    except Exception as e:
        logger.debug("fast_info for %s: %s", getattr(stock, "ticker", "?"), e)
    return layer


def _sanitize_eps_for_price(eps: float, current_price: float) -> float:
    """Drop absurd derived EPS (wrong units / bad shares) before running P/E, PEG, Graham."""
    try:
        e = float(eps)
    except (TypeError, ValueError):
        return 0.0
    if e <= 0 or not current_price or current_price <= 0:
        return 0.0 if e <= 0 else e
    pe = current_price / e
    if pe < 0.25 or pe > 600:
        logger.debug("EPS sanity: implied P/E %.2f for eps=%s price=%s — treating as unusable", pe, e, current_price)
        return 0.0
    if e > current_price * 2.5:
        logger.debug("EPS sanity: eps > 2.5x price — treating as unusable")
        return 0.0
    return e


def _statement_line_series(df: Any, candidate_names: tuple) -> Optional[Any]:
    """
    Return the first non-empty pandas Series for a financial statement line item.
    yfinance layouts vary: line items may be column labels (wide) or row index (tall).
    """
    if df is None or getattr(df, "empty", True):
        return None
    for name in candidate_names:
        try:
            if name in df.columns:
                s = df[name]
            elif name in df.index:
                s = df.loc[name]
            else:
                continue
            if s is None:
                continue
            if hasattr(s, "dropna"):
                s = s.dropna()
            if hasattr(s, "__len__") and len(s) > 0:
                return s
        except Exception:
            continue
    return None


# ── Sector average P/E benchmarks ────────────────────────────────────
# Approximate trailing P/E norms calibrated to the 2025-2026 market cycle.
# These should be reviewed annually; sector multiples shift with the rate
# environment, earnings cycle, and sector-level growth expectations.
# Source: S&P 500 sector trailing P/E medians (Damodaran/FactSet 2025).
SECTOR_PE_AVERAGES = {
    "Technology":               33.0,   # AI premium intact; slight multiple compression from 2024
    "Communication Services":   19.0,
    "Consumer Discretionary":   26.0,
    "Consumer Staples":         21.0,
    "Health Care":              20.0,
    "Financials":               16.0,   # banks re-rated on deregulation/rate tailwinds
    "Industrials":              23.0,
    "Energy":                   12.0,   # compressed on softer oil outlook
    "Materials":                17.0,
    "Real Estate":              37.0,   # REITs valued on FFO; rate pressure easing
    "Utilities":                18.0,   # still pressured by higher-for-longer rates
    "N/A":                      21.0,
}

# ── Sector average P/B benchmarks ─────────────────────────────────────
# Approximate P/B norms (2025-2026). Asset-light sectors (tech, software)
# carry very high P/B; capital-intensive sectors (financials, utilities) low.
SECTOR_PB_AVERAGES = {
    "Technology":               9.5,   # AI capex driving book value growth; multiples hold
    "Communication Services":   4.2,
    "Consumer Discretionary":   5.5,
    "Consumer Staples":         5.0,
    "Health Care":              4.8,
    "Financials":               1.8,   # higher ROE lifting P/B
    "Industrials":              4.2,
    "Energy":                   2.0,
    "Materials":                2.6,
    "Real Estate":              2.0,
    "Utilities":                1.7,
    "N/A":                      3.5,
}

# ── Sector average EV/EBITDA benchmarks ───────────────────────────────
# Primary institutional screening metric (Damodaran 2026 estimates).
# More capital-structure-neutral than P/E; preferred by hedge funds and PE.
SECTOR_EVEBITDA_AVERAGES = {
    "Technology":               21.0,
    "Communication Services":   12.0,
    "Consumer Discretionary":   13.0,
    "Consumer Staples":         12.5,
    "Health Care":              15.0,
    "Financials":               13.0,   # financials re-rated higher
    "Industrials":              14.0,
    "Energy":                    7.0,   # softer commodity cycle
    "Materials":                 9.5,
    "Real Estate":              19.0,   # REITs — EV/EBITDA more meaningful than P/E
    "Utilities":                11.0,
    "N/A":                      13.5,
}

# ── Sector average P/FCF benchmarks ───────────────────────────────────
# Free cash flow yield is Buffett's preferred metric; hedge funds widely use it.
SECTOR_PFCF_AVERAGES = {
    "Technology":               28.0,   # heavy AI capex compressing FCF yields
    "Communication Services":   19.0,
    "Consumer Discretionary":   21.0,
    "Consumer Staples":         21.0,
    "Health Care":              24.0,
    "Financials":               19.0,
    "Industrials":              21.0,
    "Energy":                   11.0,
    "Materials":                14.0,
    "Real Estate":              21.0,
    "Utilities":                17.0,
    "N/A":                      20.0,
}

# Cap PEG growth so fair value = EPS × growth doesn't explode (e.g. 200% growth → $2000/share)
PEG_MAX_GROWTH_PCT = 50.0
# When Yahoo reports zero/negative growth, PEG would rarely run; floor keeps it in the composite.
PEG_MIN_GROWTH_PCT = 3.0
# Composite fair value sanity cap: never report above this multiple of current price
COMPOSITE_FV_MAX_MULTIPLE = 3.0


@dataclass
class ValuationMethod:
    name: str
    fair_value: Optional[float]     # estimated fair value per share
    current_price: float
    premium_pct: Optional[float]    # positive = overvalued, negative = undervalued
    metric_value: Optional[float]   # the raw metric (PE, PEG, PB, etc.)
    benchmark: Optional[float]      # sector or normal benchmark for that metric
    weight: float                   # weight in composite score
    verdict: str                    # SHORT verdict string
    explanation: str                # plain-english explanation


@dataclass
class ValuationResult:
    ticker: str
    company_name: str
    sector: str
    current_price: float

    # Individual method results
    pe_analysis: Optional[ValuationMethod] = None
    peg_analysis: Optional[ValuationMethod] = None
    pb_analysis: Optional[ValuationMethod] = None
    dcf_analysis: Optional[ValuationMethod] = None
    graham_analysis: Optional[ValuationMethod] = None
    ev_ebitda_analysis: Optional[ValuationMethod] = None   # EV/EBITDA (institutional)
    pfcf_analysis: Optional[ValuationMethod] = None        # Price/FCF (Buffett)

    # Composite
    composite_premium_pct: Optional[float] = None   # weighted average
    composite_fair_value: Optional[float] = None    # weighted average fair value
    composite_verdict: str = "INSUFFICIENT DATA"
    composite_confidence: str = "LOW"               # LOW / MEDIUM / HIGH

    # Supporting data
    eps: Optional[float] = None
    eps_growth_5y: Optional[float] = None
    book_value_per_share: Optional[float] = None
    free_cash_flow: Optional[float] = None
    revenue_growth: Optional[float] = None
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    peg_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    debt_to_equity: Optional[float] = None
    roe: Optional[float] = None
    ebitda: Optional[float] = None                         # EBITDA ($)
    ev_ebitda: Optional[float] = None                      # EV/EBITDA ratio
    pfcf: Optional[float] = None                           # P/FCF ratio
    piotroski_score: Optional[int] = None                  # 0–8 quality score
    piotroski_label: str = ""                              # e.g. "Strong (7/8)"
    altman_z_score: Optional[float] = None                 # bankruptcy risk score
    altman_zone: str = ""                                  # "Safe", "Grey", "Distress"
    methods_used: int = 0
    raw_info: Dict[str, Any] = field(default_factory=dict)

    def upside_downside(self) -> Optional[float]:
        """% gain/loss if stock returns to composite fair value."""
        if self.composite_fair_value and self.current_price:
            return (self.composite_fair_value / self.current_price - 1) * 100
        return None


# ─────────────────────────────────────────────────────────────────────
#  FORMULA IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────

def _pe_fair_value(
    current_price: float,
    eps: float,
    sector: str,
) -> ValuationMethod:
    """
    P/E Method:
        Fair Value = EPS × Sector Average P/E

    If actual P/E > sector average → overvalued
    If actual P/E < sector average → undervalued

    Weight reduced from 0.25 → 0.15 now that EV/EBITDA (weight 0.20) and
    P/FCF (weight 0.10) are included.  P/E is distorted by capital structure
    and one-time items; EV/EBITDA and P/FCF are more capital-structure-neutral.
    """
    benchmark_pe = SECTOR_PE_AVERAGES.get(sector, 20.0)
    actual_pe = current_price / eps if eps > 0 else None

    if actual_pe is None or actual_pe <= 0 or actual_pe > 500:
        return ValuationMethod(
            name="P/E Ratio", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=actual_pe, benchmark=benchmark_pe,
            weight=0.15, verdict="N/A",
            explanation=f"P/E method skipped: EPS is {eps:.2f} (negative/zero earnings).",
        )

    fair_value = eps * benchmark_pe
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_premium(premium)

    return ValuationMethod(
        name="P/E Ratio",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(actual_pe, 1),
        benchmark=benchmark_pe,
        weight=0.15,
        verdict=verdict,
        explanation=(
            f"Current P/E: {actual_pe:.1f}x vs sector avg {benchmark_pe:.1f}x. "
            f"At the sector P/E, fair value = ${fair_value:.2f}. "
            f"Stock is {abs(premium):.1f}% {'above' if premium > 0 else 'below'} that level."
        ),
    )


def _peg_fair_value(
    current_price: float,
    eps: float,
    eps_growth_pct: float,
    sector: str,
) -> ValuationMethod:
    """
    PEG Method (Peter Lynch):
        PEG = P/E ÷ EPS Growth Rate (%)
        Fair PEG = 1.0  →  Fair Value = EPS × EPS_Growth_Rate × 1.0

    PEG < 1.0  →  undervalued relative to growth
    PEG > 1.5  →  expensive relative to growth
    PEG > 2.0  →  significantly overvalued
    """
    if eps <= 0 or eps_growth_pct <= 0:
        return ValuationMethod(
            name="PEG Ratio", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None, benchmark=1.0,
            weight=0.12, verdict="N/A",
            explanation="PEG method skipped: requires positive EPS and positive growth rate.",
        )

    actual_pe = current_price / eps
    peg = actual_pe / eps_growth_pct
    # Fair value = EPS × growth_rate (PEG of 1.0 is fair); cap growth so we don't get $5000+ FV
    growth_capped = min(eps_growth_pct, PEG_MAX_GROWTH_PCT)
    fair_value = eps * growth_capped
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_peg(peg)

    return ValuationMethod(
        name="PEG Ratio",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(peg, 2),
        benchmark=1.0,
        weight=0.12,
        verdict=verdict,
        explanation=(
            f"PEG ratio: {peg:.2f}x (fair = 1.0, overvalued > 1.5). "
            f"EPS growth est: {eps_growth_pct:.1f}%/yr. "
            f"At PEG=1.0, fair value = ${fair_value:.2f}."
        ),
    )


def _pb_fair_value(
    current_price: float,
    book_value_per_share: float,
    sector: str,
) -> ValuationMethod:
    """
    Price/Book Method:
        Fair Value = Book Value × Sector Average P/B

    Tells us how much investors are paying per $1 of net assets.
    """
    if book_value_per_share <= 0:
        return ValuationMethod(
            name="Price/Book", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None, benchmark=None,
            weight=0.10, verdict="N/A",
            explanation="P/B method skipped: book value is zero or negative.",
        )

    benchmark_pb = SECTOR_PB_AVERAGES.get(sector, 3.0)
    actual_pb = current_price / book_value_per_share
    fair_value = book_value_per_share * benchmark_pb
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_premium(premium)

    return ValuationMethod(
        name="Price/Book",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(actual_pb, 1),
        benchmark=benchmark_pb,
        weight=0.10,
        verdict=verdict,
        explanation=(
            f"P/B ratio: {actual_pb:.1f}x vs sector avg {benchmark_pb:.1f}x. "
            f"Book value/share: ${book_value_per_share:.2f}. "
            f"Sector-normal fair value = ${fair_value:.2f}."
        ),
    )


def _beta_adjusted_discount_rate(
    beta: Optional[float],
    risk_free_rate: float = 0.045,   # ~10-yr Treasury yield (update periodically)
    equity_risk_premium: float = 0.055,  # long-run US ERP estimate (Damodaran)
    min_rate: float = 0.07,
    max_rate: float = 0.18,
) -> float:
    """
    CAPM-based cost of equity: r = Rf + β × ERP.

    A flat 10% for all stocks misprices the discount rate systematically:
    - Low-beta defensives (β≈0.5) should use ~7%, not 10% → undervalued by DCF
    - High-beta growth names (β≈2.0) should use ~15.5%, not 10% → overvalued by DCF

    Falls back to 10% when beta is unavailable.
    """
    if beta is None or not math.isfinite(beta) or beta <= 0:
        return 0.10   # conservative default
    rate = risk_free_rate + float(beta) * equity_risk_premium
    return round(max(min_rate, min(rate, max_rate)), 4)


def _dcf_fair_value(
    current_price: float,
    free_cash_flow: float,         # TTM free cash flow ($)
    shares_outstanding: float,
    revenue_growth: float,         # expected annual growth % (decimal)
    discount_rate: float = 0.10,   # WACC / cost of equity
    terminal_growth: float = 0.03, # long-run terminal growth
    years: int = 10,
) -> ValuationMethod:
    """
    Simplified DCF (Discounted Cash Flow):

        Step 1: Project FCF for `years` years using `revenue_growth`
                (growth tapers linearly to terminal_growth by year 10)
        Step 2: Calculate Terminal Value  = FCF_yr10 × (1 + g) / (r - g)
        Step 3: Discount all cash flows at `discount_rate`
        Step 4: Fair Value = Total PV / shares_outstanding

    Conservative: growth tapers from revenue_growth to terminal_growth.
    Pass a beta-adjusted discount_rate via _beta_adjusted_discount_rate()
    rather than using the 10% flat default for all stocks.
    """
    if free_cash_flow <= 0 or shares_outstanding <= 0:
        return ValuationMethod(
            name="DCF (Simplified)", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None, benchmark=None,
            weight=0.25, verdict="N/A",
            explanation="DCF method skipped: free cash flow is zero or negative.",
        )

    fcf_per_share = free_cash_flow / shares_outstanding

    # Taper growth rate from projected → terminal over 10 years
    growth_rates = []
    for yr in range(1, years + 1):
        blend = (years - yr) / (years - 1) if years > 1 else 0
        g = revenue_growth * blend + terminal_growth * (1 - blend)
        g = max(terminal_growth, min(g, 0.30))  # cap at 30%
        growth_rates.append(g)

    # Project and discount FCF
    total_pv = 0.0
    fcf = fcf_per_share
    for yr, g in enumerate(growth_rates, 1):
        fcf *= (1 + g)
        pv = fcf / (1 + discount_rate) ** yr
        total_pv += pv

    # Terminal value (Gordon Growth Model)
    terminal_fcf = fcf * (1 + terminal_growth)
    terminal_value = terminal_fcf / (discount_rate - terminal_growth)
    terminal_pv = terminal_value / (1 + discount_rate) ** years
    total_pv += terminal_pv

    fair_value = total_pv
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_premium(premium)

    growth_pct = revenue_growth * 100
    return ValuationMethod(
        name="DCF (Simplified)",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(fcf_per_share, 2),
        benchmark=discount_rate,
        weight=0.25,
        verdict=verdict,
        explanation=(
            f"10-yr DCF at {discount_rate*100:.1f}% discount rate (CAPM-adjusted). "
            f"FCF/share (TTM): ${fcf_per_share:.2f}. "
            f"Growth assumption: {growth_pct:.1f}% → {terminal_growth*100:.1f}%. "
            f"DCF fair value: ${fair_value:.2f}."
        ),
    )


def _graham_number(
    current_price: float,
    eps: float,
    book_value_per_share: float,
) -> ValuationMethod:
    """
    Graham Number (Benjamin Graham):
        Graham Number = sqrt(22.5 × EPS × Book Value Per Share)

    Represents the maximum price a defensive investor should pay.
    The constant 22.5 = 15 (max P/E) × 1.5 (max P/B).
    """
    if eps <= 0 or book_value_per_share <= 0:
        return ValuationMethod(
            name="Graham Number", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None, benchmark=None,
            weight=0.08, verdict="N/A",
            explanation="Graham Number skipped: requires positive EPS AND positive book value.",
        )

    graham = np.sqrt(22.5 * eps * book_value_per_share)
    premium = (current_price / graham - 1) * 100
    verdict = _verdict_from_premium(premium)

    return ValuationMethod(
        name="Graham Number",
        fair_value=round(graham, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(graham, 2),
        benchmark=22.5,
        weight=0.08,
        verdict=verdict,
        explanation=(
            f"Graham Number = √(22.5 × EPS × Book/Share) "
            f"= √(22.5 × ${eps:.2f} × ${book_value_per_share:.2f}) "
            f"= ${graham:.2f}. "
            f"Stock is {abs(premium):.1f}% {'above' if premium > 0 else 'below'} "
            f"Graham's max fair price."
        ),
    )


def _ev_ebitda_fair_value(
    current_price: float,
    ebitda: float,
    enterprise_value: float,
    shares: float,
    sector: str,
) -> ValuationMethod:
    """
    EV/EBITDA Method — the primary institutional screening metric.

    Logic:
        1. Compute the stock's current EV/EBITDA.
        2. Compare to the sector-average EV/EBITDA benchmark.
        3. Fair EV = EBITDA × sector_avg_multiple.
        4. Fair Equity = Fair EV − Net Debt  (where Net Debt = EV − Market Cap).
        5. Fair Value per share = Fair Equity / shares.

    Why this matters: EV/EBITDA is capital-structure-neutral (includes debt),
    so it's a more apples-to-apples comparison than P/E for levered companies.
    Preferred by Citadel, Two Sigma equity analysts, and most PE/credit shops.
    """
    if ebitda <= 0 or shares <= 0:
        return ValuationMethod(
            name="EV/EBITDA", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None,
            benchmark=SECTOR_EVEBITDA_AVERAGES.get(sector, 14.0),
            weight=0.20, verdict="N/A",
            explanation="EV/EBITDA skipped: requires positive EBITDA.",
        )

    benchmark_multiple = SECTOR_EVEBITDA_AVERAGES.get(sector, 14.0)
    actual_multiple = enterprise_value / ebitda if enterprise_value > 0 else None

    # Net Debt = Enterprise Value − Market Cap
    market_cap = current_price * shares
    net_debt = enterprise_value - market_cap

    # Fair Equity = (EBITDA × sector multiple) − Net Debt
    fair_ev = ebitda * benchmark_multiple
    fair_equity = fair_ev - net_debt
    if fair_equity <= 0:
        return ValuationMethod(
            name="EV/EBITDA", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=actual_multiple,
            benchmark=benchmark_multiple, weight=0.20, verdict="N/A",
            explanation="EV/EBITDA skipped: fair equity calculation negative (heavily levered).",
        )

    fair_value = fair_equity / shares
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_premium(premium)

    actual_str = f"{actual_multiple:.1f}x" if actual_multiple else "N/A"
    return ValuationMethod(
        name="EV/EBITDA",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(actual_multiple, 1) if actual_multiple else None,
        benchmark=benchmark_multiple,
        weight=0.20,
        verdict=verdict,
        explanation=(
            f"EV/EBITDA: {actual_str} vs sector avg {benchmark_multiple:.1f}x. "
            f"Fair EV at sector multiple = ${fair_ev/1e9:.2f}B → "
            f"fair value/share = ${fair_value:.2f}."
        ),
    )


def _pfcf_fair_value(
    current_price: float,
    free_cash_flow: float,
    shares: float,
    sector: str,
) -> ValuationMethod:
    """
    Price/Free Cash Flow Method — Warren Buffett's preferred valuation lens.

    Logic:
        FCF per share = Free Cash Flow / Shares Outstanding
        Fair Value = FCF/share × Sector Avg P/FCF multiple

    Why this matters: FCF is harder to manipulate than EPS (accounting choices
    can inflate earnings; cash is cash). FCF yield (1/P/FCF) is how hedge
    funds screen for cheap, cash-generative businesses.
    """
    if free_cash_flow <= 0 or shares <= 0:
        return ValuationMethod(
            name="Price/FCF", fair_value=None, current_price=current_price,
            premium_pct=None, metric_value=None,
            benchmark=SECTOR_PFCF_AVERAGES.get(sector, 20.0),
            weight=0.10, verdict="N/A",
            explanation="P/FCF skipped: requires positive free cash flow.",
        )

    benchmark_multiple = SECTOR_PFCF_AVERAGES.get(sector, 20.0)
    fcf_per_share = free_cash_flow / shares
    actual_pfcf = current_price / fcf_per_share

    fair_value = fcf_per_share * benchmark_multiple
    premium = (current_price / fair_value - 1) * 100
    verdict = _verdict_from_premium(premium)

    return ValuationMethod(
        name="Price/FCF",
        fair_value=round(fair_value, 2),
        current_price=current_price,
        premium_pct=round(premium, 1),
        metric_value=round(actual_pfcf, 1),
        benchmark=benchmark_multiple,
        weight=0.10,
        verdict=verdict,
        explanation=(
            f"P/FCF: {actual_pfcf:.1f}x vs sector avg {benchmark_multiple:.1f}x. "
            f"FCF/share (TTM): ${fcf_per_share:.2f}. "
            f"At sector P/FCF, fair value = ${fair_value:.2f}."
        ),
    )


def compute_piotroski_f_score(info: Dict[str, Any]) -> tuple:
    """
    Piotroski F-Score (2000) — 8-signal quality screen from Yahoo Finance data.

    Each signal scores 0 or 1; total 0–8:
        7–8 = Strong quality (HIGH conviction long)
        5–6 = Moderate quality
        3–4 = Mixed / neutral
        0–2 = Weak quality (potential short or avoid)

    Returns (score: int, label: str, detail: str)
    """
    def _f(k: str) -> float:
        v = info.get(k)
        try:
            x = float(v)
            return x if (x == x) else 0.0
        except (TypeError, ValueError):
            return 0.0

    roa        = _f("returnOnAssets")
    roe        = _f("returnOnEquity")
    ocf        = _f("operatingCashflow")
    net_margin = _f("profitMargins")
    gross_m    = _f("grossMargins")
    revenue    = _f("totalRevenue")
    de_ratio   = _f("debtToEquity")
    cur_ratio  = _f("currentRatio")
    rev_growth = _f("revenueGrowth")

    net_income = net_margin * revenue if revenue > 0 else 0.0

    signals = {
        "ROA > 0 (profitable)":            1 if roa > 0 else 0,
        "Operating CF > 0 (cash gen.)":    1 if ocf > 0 else 0,
        "Accruals: CF > Net Income":       1 if ocf > net_income and net_income != 0 or (ocf > 0 and net_income <= 0) else 0,
        "Low leverage (D/E < 1)":          1 if 0 < de_ratio < 1.0 or de_ratio == 0 else 0,
        "Current ratio > 1.5 (liquid)":   1 if cur_ratio >= 1.5 else 0,
        "Gross margin > 15% (pricing)":   1 if gross_m > 0.15 else 0,
        "ROE > 8% (capital efficient)":   1 if roe > 0.08 else 0,
        "Revenue growth > 0 (momentum)":  1 if rev_growth > 0 else 0,
    }
    score = sum(signals.values())

    if score >= 7:
        label = f"Strong ({score}/8) — HIGH quality"
    elif score >= 5:
        label = f"Moderate ({score}/8) — decent fundamentals"
    elif score >= 3:
        label = f"Mixed ({score}/8) — several weaknesses"
    else:
        label = f"Weak ({score}/8) — significant fundamental risk"

    detail_lines = [f"  {'✓' if v else '✗'}  {k}" for k, v in signals.items()]
    detail = "\n".join(detail_lines)
    return score, label, detail


def compute_altman_z_score(
    info: Dict[str, Any],
    current_price: float,
    shares: float,
) -> tuple:
    """
    Altman Z-Score (1968) — bankruptcy risk predictor.

    Z = 1.2×X1 + 1.4×X2 + 3.3×X3 + 0.6×X4 + 1.0×X5

    Where:
        X1 = Working Capital / Total Assets
        X2 = Retained Earnings / Total Assets
        X3 = EBIT / Total Assets
        X4 = Market Cap / Total Liabilities
        X5 = Revenue / Total Assets

    Zones:
        Z > 2.99  → Safe zone
        1.81–2.99 → Grey zone (caution)
        Z < 1.81  → Distress zone (elevated bankruptcy risk)

    Returns (z_score: float | None, zone: str, explanation: str)
    """
    def _f(k: str, default: float = 0.0) -> float:
        v = info.get(k)
        try:
            x = float(v)
            return x if (x == x and abs(x) < 1e13) else default
        except (TypeError, ValueError):
            return default

    total_revenue  = _f("totalRevenue")
    ebitda         = _f("ebitda")
    total_debt     = _f("totalDebt")
    book_value_ps  = _f("bookValue")
    current_ratio  = _f("currentRatio")
    roe            = _f("returnOnEquity")
    net_margin     = _f("profitMargins")
    operating_m    = _f("operatingMargins")

    if total_revenue <= 0 or shares <= 0:
        return None, "N/A", "Altman Z unavailable: insufficient financial data."

    market_cap     = current_price * shares
    book_equity    = book_value_ps * shares if book_value_ps > 0 else 0.0

    # Estimate total assets (book equity + total debt is a reasonable proxy)
    est_assets = max(book_equity + total_debt, total_revenue * 0.5, 1.0)

    # X1: Working Capital / Total Assets
    # Working capital proxy: (current ratio − 1) × current liabilities
    # When current_ratio > 1, working capital is positive.
    # Approximate current liabilities = total_debt * 0.4 (rough)
    curr_liab_est  = total_debt * 0.4 if total_debt > 0 else est_assets * 0.15
    working_cap    = (current_ratio - 1.0) * curr_liab_est if current_ratio > 0 else 0.0
    X1 = working_cap / est_assets

    # X2: Retained Earnings / Total Assets  (proxy: book equity − paid-in capital)
    # Simplified: use net margin × revenue as a retained earnings proxy
    net_income = net_margin * total_revenue
    X2 = max(net_income, 0.0) / est_assets

    # X3: EBIT / Total Assets
    ebit = operating_m * total_revenue if operating_m > -5 else 0.0
    X3 = ebit / est_assets

    # X4: Market Cap / Total Liabilities
    total_liabilities = max(est_assets - book_equity, total_debt, 1.0)
    X4 = market_cap / total_liabilities

    # X5: Revenue / Total Assets
    X5 = total_revenue / est_assets

    z = 1.2 * X1 + 1.4 * X2 + 3.3 * X3 + 0.6 * X4 + 1.0 * X5
    z = round(float(z), 2)

    if z > 2.99:
        zone = "Safe"
        expl = f"Z={z:.2f} → Safe zone (>2.99). Low near-term bankruptcy risk."
    elif z >= 1.81:
        zone = "Grey"
        expl = f"Z={z:.2f} → Grey zone (1.81–2.99). Moderate caution warranted."
    else:
        zone = "Distress"
        expl = f"Z={z:.2f} → DISTRESS zone (<1.81). Elevated bankruptcy risk signal."

    return z, zone, expl


# ─────────────────────────────────────────────────────────────────────
#  COMPOSITE SCORER
# ─────────────────────────────────────────────────────────────────────

def _composite(methods: list) -> tuple:
    """
    Weighted average of available method premiums.
    Caps composite fair value at 3x current price so display never shows $5000+.
    Returns (composite_premium_pct, composite_fair_value, methods_used, confidence)
    """
    total_weight = 0.0
    weighted_premium = 0.0
    weighted_fv = 0.0
    methods_used = 0
    current_price = None

    for m in methods:
        if m is None or m.premium_pct is None or m.fair_value is None:
            continue
        if current_price is None:
            current_price = m.current_price
        total_weight += m.weight
        weighted_premium += m.premium_pct * m.weight
        weighted_fv += m.fair_value * m.weight
        methods_used += 1

    if total_weight == 0:
        return None, None, 0, "LOW"

    composite_premium = weighted_premium / total_weight
    composite_fv = weighted_fv / total_weight
    # Sanity cap: never report composite fair value above 3x current price
    if current_price and current_price > 0 and composite_fv > current_price * COMPOSITE_FV_MAX_MULTIPLE:
        composite_fv = current_price * COMPOSITE_FV_MAX_MULTIPLE

    confidence = "LOW" if methods_used <= 1 else "MEDIUM" if methods_used <= 3 else "HIGH"
    return round(composite_premium, 1), round(composite_fv, 2), methods_used, confidence


# ─────────────────────────────────────────────────────────────────────
#  VERDICT HELPERS
# ─────────────────────────────────────────────────────────────────────

def _verdict_from_premium(premium: float) -> str:
    if premium > 40:
        return "SIGNIFICANTLY OVERVALUED"
    elif premium > 15:
        return "OVERVALUED"
    elif premium > 5:
        return "SLIGHTLY OVERVALUED"
    elif premium >= -5:
        return "FAIRLY VALUED"
    elif premium >= -15:
        return "SLIGHTLY UNDERVALUED"
    elif premium >= -35:
        return "UNDERVALUED"
    else:
        return "SIGNIFICANTLY UNDERVALUED"


def _verdict_from_peg(peg: float) -> str:
    if peg > 3.0:
        return "SIGNIFICANTLY OVERVALUED"
    elif peg > 2.0:
        return "OVERVALUED"
    elif peg > 1.5:
        return "SLIGHTLY OVERVALUED"
    elif peg >= 0.8:
        return "FAIRLY VALUED"
    elif peg >= 0.5:
        return "SLIGHTLY UNDERVALUED"
    else:
        return "UNDERVALUED"


def _composite_verdict(premium: float) -> str:
    if premium > 40:
        return "SIGNIFICANTLY OVERVALUED"
    elif premium > 15:
        return "OVERVALUED"
    elif premium > 5:
        return "SLIGHTLY OVERVALUED"
    elif premium >= -5:
        return "FAIRLY VALUED"
    elif premium >= -15:
        return "SLIGHTLY UNDERVALUED"
    elif premium >= -35:
        return "UNDERVALUED"
    else:
        return "SIGNIFICANTLY UNDERVALUED"


# ─────────────────────────────────────────────────────────────────────
#  MAIN PUBLIC FUNCTION
# ─────────────────────────────────────────────────────────────────────

def run_valuation(ticker: str, company_info: dict = None, current_price_override: float = None) -> ValuationResult:
    """
    Fetch fundamentals from Yahoo Finance and run all five valuation methods.
    Uses company_info if provided (e.g. from main) to supplement Yahoo data.
    When no method succeeds, sets composite_fair_value = current_price so UI can always show a number.
    If current_price_override is provided (e.g. from already-fetched price_df), use it when Yahoo fails.
    Returns a ValuationResult dataclass (never raises).
    """
    logger.info("Running valuation analysis for %s", ticker)

    # If company_info already has price data (fetched + cached by DataFetcher),
    # skip the yfinance re-fetch — avoids rate limits hitting every Search & Analyze
    _has_price = company_info and (
        company_info.get("currentPrice") or company_info.get("regularMarketPrice")
    )
    if _has_price:
        raw_info = {}
        fast_layer = {}
        stock = None
    else:
        stock = yf.Ticker(ticker)
        raw_info = {}
        for attempt in range(2):
            try:
                raw_info = stock.info or {}
                if raw_info:
                    break
                if attempt == 0:
                    _time.sleep(0.65)
            except Exception as e:
                logger.debug("Yahoo info failed for %s (attempt %s): %s", ticker, attempt + 1, e)
                if attempt == 0:
                    _time.sleep(0.65)
        fast_layer = _fast_info_layer(stock)
    # company_info first; fast_info fills gaps when full `info` is empty/rate-limited; raw_info wins when good
    info = _build_merged_info(company_info, raw_info, fast_layer)
    # Normalize main.py keys to Yahoo-style so valuation sees them
    if info.get("dividend_yield") is not None and "dividendYield" not in info:
        info["dividendYield"] = info["dividend_yield"]
    if info.get("market_cap") is not None and "marketCap" not in info:
        info["marketCap"] = info["market_cap"]
    # Normalize keys from fetch_company_info (main.py) to Yahoo-style
    if "name" in info and "shortName" not in info:
        info["shortName"] = info["name"]
    if "sector" in info and info.get("sector") == "N/A" and "industry" in info:
        pass  # keep sector

    name = info.get("shortName") or info.get("name", ticker)
    sector = info.get("sector", "N/A")
    def _coerce_price(v: Any) -> float:
        try:
            if v is None:
                return 0.0
            x = float(v)
            return x if x > 0 else 0.0
        except (TypeError, ValueError):
            return 0.0

    current_price = (
        _coerce_price(info.get("currentPrice"))
        or _coerce_price(info.get("regularMarketPrice"))
        or _coerce_price(info.get("previousClose"))
    )

    if not current_price and current_price_override is not None:
        current_price = _coerce_price(current_price_override)

    if not current_price and stock is not None:
        # History often works when `info` / fast_info are blocked (401 / rate limit)
        for period in ("5d", "1mo", "3mo", "1y"):
            try:
                hist = stock.history(period=period)
                if not hist.empty and "Close" in hist.columns:
                    current_price = _coerce_price(hist["Close"].iloc[-1])
                    if current_price:
                        break
            except Exception:
                continue
    if not current_price:
        logger.warning("Could not get price for %s", ticker)
        return ValuationResult(
            ticker=ticker, company_name=name, sector=sector,
            current_price=0.0, composite_verdict="INSUFFICIENT DATA",
        )

    if _coerce_price(info.get("currentPrice")) <= 0 and _coerce_price(
        info.get("regularMarketPrice")
    ) <= 0:
        info["currentPrice"] = current_price

    dy_pct = normalize_dividend_yield_pct(info)
    if dy_pct > 0:
        info["dividend_yield"] = dy_pct
        info["dividendYield"] = dy_pct

    result = ValuationResult(
        ticker=ticker,
        company_name=name,
        sector=sector,
        current_price=current_price,
        raw_info=info,
    )
    result.dividend_yield = dy_pct or None

    try:
        shares = (info.get("sharesOutstanding") or info.get("floatShares") or 0.0) or 0.0
        if not shares and current_price and current_price > 0:
            mcap = info.get("marketCap") or info.get("market_cap")
            if mcap and float(mcap) > 0:
                shares = float(mcap) / float(current_price)
        # ── Extract fundamentals (with fallbacks when Yahoo blocks detailed info) ─
        eps = info.get("trailingEps") or info.get("epsTrailingTwelveMonths", 0.0) or 0.0
        # Try income statement DataFrames with multiple possible column names (yfinance version variance)
        ni_cols = (
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income From Continuing Operation Net Minority Interest",
            "NetIncome",
            "Normalized Income",
        )
        _income_attrs = (
            "income_stmt", "financials", "quarterly_income_stmt",
            "quarterly_financials", "ttm_income_stmt",
        )
        _quarterly_income_attrs = frozenset(
            ("quarterly_income_stmt", "quarterly_financials")
        )
        for attr in _income_attrs:
            if eps and eps != 0:
                break
            try:
                fin = getattr(stock, attr, None)
                if fin is None or fin.empty:
                    continue
                ni = _statement_line_series(fin, ni_cols)
                if ni is not None and shares and shares > 0:
                    if attr in _quarterly_income_attrs:
                        ttm_ni = (
                            float(ni.iloc[:4].sum())
                            if len(ni) >= 4
                            else float(ni.iloc[0])
                        )
                        eps = ttm_ni / float(shares)
                    else:
                        # Annual / TTM statement: most recent column (yfinance: newest first)
                        eps = float(ni.iloc[0]) / float(shares)
                if eps and eps != 0:
                    break
            except Exception:
                pass
        if (not eps or eps == 0) and shares:
            try:
                q = getattr(stock, "quarterly_income_stmt", None)
                if q is not None and not q.empty:
                    ni = _statement_line_series(q, ni_cols)
                    if ni is not None and len(ni) > 0:
                        ttm_ni = float(ni.iloc[:4].sum()) if len(ni) >= 4 else float(ni.iloc[0])
                        if ttm_ni and shares > 0:
                            eps = ttm_ni / float(shares)
            except Exception:
                pass
        # Forward / analyst EPS when TTM still missing (common for IPOs or sparse Yahoo info)
        if (not eps or eps == 0) and shares and shares > 0:
            fe = info.get("forwardEps") or info.get("expectedEps")
            try:
                if fe is not None and float(fe) != 0:
                    eps = float(fe)
            except (TypeError, ValueError):
                pass
        eps = _sanitize_eps_for_price(float(eps or 0), float(current_price))
        result.eps = eps

        # EPS growth: use 5-year expected or fall back to historical
        eps_growth = (
            info.get("earningsGrowth")
            or info.get("revenueGrowth")
            or info.get("earningsQuarterlyGrowth")
            or 0.08   # default 8% if unavailable
        )
        # Convert to percentage if expressed as decimal
        if eps_growth and abs(eps_growth) < 2.0:
            eps_growth_pct = eps_growth * 100
        else:
            eps_growth_pct = eps_growth or 8.0
        result.eps_growth_5y = eps_growth_pct

        book_value = info.get("bookValue", 0.0) or 0.0
        eq_cols = (
            "Total Stockholder Equity", "Stockholders Equity", "StockholdersEquity",
            "TotalEquityGrossMinorityInterest", "Common Stock Equity", "CommonStockEquity",
        )
        if (not book_value or book_value <= 0) and shares > 0:
            for attr in ("balance_sheet", "quarterly_balance_sheet"):
                try:
                    bal = getattr(stock, attr, None)
                    if bal is None or bal.empty:
                        continue
                    eq_s = _statement_line_series(bal, eq_cols)
                    if eq_s is not None and len(eq_s) > 0 and shares > 0:
                        book_value = float(eq_s.iloc[0]) / float(shares)
                    if book_value and book_value > 0:
                        break
                except Exception:
                    pass
        result.book_value_per_share = book_value

        fcf = info.get("freeCashflow", 0.0) or 0.0
        fcf_cols = ("Free Cash Flow", "FreeCashFlow")
        if (not fcf or fcf == 0) and shares > 0:
            for cf_attr in ("cashflow", "quarterly_cashflow"):
                try:
                    cf = getattr(stock, cf_attr, None)
                    if cf is None or cf.empty:
                        continue
                    fcf_series = _statement_line_series(cf, fcf_cols)
                    if fcf_series is not None and len(fcf_series) > 0:
                        fcf = float(fcf_series.iloc[0])
                    if fcf and fcf > 0:
                        break
                except Exception:
                    pass
        # FCF proxies when Yahoo line-item FCF is missing (still conservative)
        if (not fcf or fcf <= 0) and shares > 0:
            ocf_info = info.get("operatingCashflow") or info.get("totalCashFromOperatingActivities")
            try:
                if ocf_info is not None and float(ocf_info) > 0:
                    fcf = float(ocf_info) * 0.75
            except (TypeError, ValueError):
                pass
        if (not fcf or fcf <= 0) and shares > 0:
            try:
                cf = None
                for cf_attr in ("cashflow", "quarterly_cashflow"):
                    cf = getattr(stock, cf_attr, None)
                    if cf is not None and not cf.empty:
                        break
                if cf is not None and not cf.empty:
                    ocf_row = None
                    capex_row = None
                    for name in (
                        "Operating Cash Flow",
                        "Cash Flow From Continuing Operating Activities",
                        "Total Cash From Operating Activities",
                    ):
                        if name in cf.index:
                            ocf_row = cf.loc[name].dropna()
                            break
                    for name in ("Capital Expenditure", "Capital Expenditures"):
                        if name in cf.index:
                            capex_row = cf.loc[name].dropna()
                            break
                    if ocf_row is not None and len(ocf_row) > 0:
                        ocf_val = float(ocf_row.iloc[0])
                        capex_val = (
                            float(capex_row.iloc[0])
                            if capex_row is not None and len(capex_row) > 0
                            else 0.0
                        )
                        cand = ocf_val + capex_val  # Capex usually negative
                        if cand > 0:
                            fcf = cand
            except Exception:
                pass
        result.free_cash_flow = fcf

        rev_growth = info.get("revenueGrowth", 0.0) or 0.0

        result.pe_ratio = info.get("trailingPE") or (current_price / eps if eps > 0 else None)
        result.pb_ratio = info.get("priceToBook")
        result.peg_ratio = info.get("pegRatio")
        result.debt_to_equity = info.get("debtToEquity")
        result.roe = info.get("returnOnEquity")
        result.revenue_growth = rev_growth

        # ── Run each valuation method ────────────────────────────────────
        if eps != 0.0:
            result.pe_analysis = _pe_fair_value(current_price, eps, sector)

        if eps > 0:
            peg_growth = max(float(eps_growth_pct or 0), PEG_MIN_GROWTH_PCT)
            peg_growth = min(peg_growth, PEG_MAX_GROWTH_PCT)
            result.peg_analysis = _peg_fair_value(
                current_price, eps, peg_growth, sector)

        if book_value > 0:
            result.pb_analysis = _pb_fair_value(current_price, book_value, sector)

        if fcf > 0 and shares > 0:
            beta = info.get("beta") or info.get("beta3Year")
            try:
                beta_val = float(beta) if beta is not None else None
            except (TypeError, ValueError):
                beta_val = None
            wacc = _beta_adjusted_discount_rate(beta_val)
            result.dcf_analysis = _dcf_fair_value(
                current_price, fcf, shares,
                revenue_growth=max(rev_growth, 0.03),
                discount_rate=wacc,
            )

        if eps > 0 and book_value > 0:
            result.graham_analysis = _graham_number(current_price, eps, book_value)

        # ── EV/EBITDA (institutional primary metric) ─────────────────────
        ebitda_val = float(info.get("ebitda") or 0.0)
        ev_val = float(info.get("enterpriseValue") or 0.0)
        result.ebitda = ebitda_val if ebitda_val > 0 else None
        if ebitda_val > 0 and shares > 0:
            result.ev_ebitda = ev_val / ebitda_val if ev_val > 0 else None
            result.ev_ebitda_analysis = _ev_ebitda_fair_value(
                current_price, ebitda_val, ev_val, shares, sector
            )

        # ── Price/FCF (Buffett / cash generation screen) ──────────────────
        result.pfcf = (
            current_price / (fcf / shares)
            if fcf > 0 and shares > 0 and (fcf / shares) > 0
            else None
        )
        if fcf > 0 and shares > 0:
            result.pfcf_analysis = _pfcf_fair_value(
                current_price, fcf, shares, sector
            )

        # ── Piotroski F-Score ─────────────────────────────────────────────
        try:
            p_score, p_label, _ = compute_piotroski_f_score(info)
            result.piotroski_score = p_score
            result.piotroski_label = p_label
        except Exception as _pe:
            logger.debug("Piotroski failed: %s", _pe)

        # ── Altman Z-Score ────────────────────────────────────────────────
        try:
            z, zone, _ = compute_altman_z_score(info, current_price, shares)
            result.altman_z_score = z
            result.altman_zone = zone
        except Exception as _ze:
            logger.debug("Altman Z failed: %s", _ze)

        # ── Composite ────────────────────────────────────────────────────
        methods = [
            result.pe_analysis,
            result.peg_analysis,
            result.pb_analysis,
            result.dcf_analysis,
            result.graham_analysis,
            result.ev_ebitda_analysis,
            result.pfcf_analysis,
        ]
        comp_prem, comp_fv, methods_used, confidence = _composite(methods)
        result.composite_premium_pct = comp_prem
        result.composite_fair_value = comp_fv
        result.methods_used = methods_used
        result.composite_confidence = confidence
        if comp_prem is not None:
            result.composite_verdict = _composite_verdict(comp_prem)
        else:
            # No method succeeded (e.g. Yahoo 401 or missing fundamentals): show current price as reference
            result.composite_fair_value = current_price
            result.composite_premium_pct = 0.0
            result.composite_verdict = "DATA LIMITED"
            result.composite_confidence = "LOW"
    except Exception as e:
        logger.warning("Valuation methods failed for %s: %s", ticker, e)
        result.composite_fair_value = current_price
        result.composite_premium_pct = 0.0
        result.composite_verdict = "DATA LIMITED"
        result.composite_confidence = "LOW"

    logger.info(
        "Valuation for %s: %s (%.1f%% premium, %d methods, %s confidence)",
        ticker,
        result.composite_verdict,
        result.composite_premium_pct or 0.0,
        result.methods_used,
        result.composite_confidence,
    )
    return result


# ─────────────────────────────────────────────────────────────────────
#  REPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────

def _dividend_yield_to_pct(dy: Optional[float]) -> float:
    """Valuation result stores yield as percent points (from ``normalize_dividend_yield_pct``)."""
    if dy is None or dy == 0:
        return 0.0
    return float(dy)


def generate_valuation_report(result: ValuationResult) -> str:
    """Format a ValuationResult into a readable text report."""
    lines = []
    v = result

    # Header
    lines += [
        "=" * 65,
        f"  VALUATION ANALYSIS — {v.ticker}",
        f"  {v.company_name}  |  Sector: {v.sector}",
        "=" * 65,
        "",
    ]

    # Composite verdict banner
    prem = v.composite_premium_pct
    if prem is not None:
        updown = v.upside_downside()
        sign = "+" if (prem or 0) >= 0 else ""
        lines += [
            f"  VERDICT:  {v.composite_verdict}",
            f"  Premium vs fair value:  {sign}{prem:.1f}%",
            f"  Current price:  ${v.current_price:,.2f}",
        ]
        if v.composite_fair_value:
            lines.append(f"  Composite fair value:   ${v.composite_fair_value:,.2f}")
        if updown is not None:
            ud_sign = "+" if updown >= 0 else ""
            lines.append(
                f"  Potential upside/downside to fair value: {ud_sign}{updown:.1f}%")
        lines += [
            f"  Confidence: {v.composite_confidence}  ({v.methods_used}/7 methods available)",
            "",
        ]
        # Quality & Risk scores
        if v.piotroski_score is not None:
            lines.append(f"  Piotroski Quality:  {v.piotroski_label}")
        if v.altman_z_score is not None:
            z_str = f"{v.altman_z_score:.2f}"
            zone_note = {"Safe": "✓ Low distress risk", "Grey": "⚠ Moderate risk", "Distress": "✗ HIGH risk"}.get(v.altman_zone, "")
            lines.append(f"  Altman Z-Score:     {z_str}  ({v.altman_zone})  {zone_note}")
        if v.piotroski_score is not None or v.altman_z_score is not None:
            lines.append("")
    else:
        lines += [
            f"  VERDICT:  {v.composite_verdict}",
            f"  Not enough data to compute fair value for {v.ticker}.",
            "",
        ]

    # Key fundamentals
    lines += [
        "─" * 65,
        "  KEY FUNDAMENTALS",
        "─" * 65,
    ]
    fmts = [
        ("EPS (TTM)", v.eps, "${:.2f}"),
        ("P/E Ratio", v.pe_ratio, "{:.1f}x"),
        ("PEG Ratio", v.peg_ratio, "{:.2f}x"),
        ("Price/Book", v.pb_ratio, "{:.2f}x"),
        ("EV/EBITDA", v.ev_ebitda, "{:.1f}x"),
        ("Price/FCF", v.pfcf, "{:.1f}x"),
        ("Book Value/Share", v.book_value_per_share, "${:.2f}"),
        ("EBITDA", v.ebitda, "${:,.0f}"),
        ("Free Cash Flow", v.free_cash_flow, "${:,.0f}"),
        ("EPS Growth Est", v.eps_growth_5y, "{:.1f}%/yr"),
        ("Revenue Growth", (v.revenue_growth or 0) * 100, "{:.1f}%/yr"),
        ("Dividend Yield", _dividend_yield_to_pct(v.dividend_yield), "{:.2f}%"),
        ("Debt/Equity", v.debt_to_equity, "{:.2f}"),
        ("Return on Equity", (v.roe or 0) * 100, "{:.1f}%"),
    ]
    for label, val, fmt in fmts:
        if val is not None and val != 0.0:
            try:
                formatted = fmt.format(val)
                lines.append(f"  {label:<25s}  {formatted}")
            except Exception:
                pass
    lines.append("")

    # Individual method breakdown
    lines += [
        "─" * 65,
        "  METHOD BREAKDOWN (seven-method composite)",
        "  Weights: DCF 25% | EV/EBITDA 20% | PE 15% | PEG 12% | P/FCF 10% | PB 10% | Graham 8%",
        "─" * 65,
        "",
    ]
    method_items = [
        ("DCF Analysis        (25%)", v.dcf_analysis),
        ("EV/EBITDA Analysis  (20%)", v.ev_ebitda_analysis),
        ("P/E Ratio Analysis  (15%)", v.pe_analysis),
        ("PEG Ratio Analysis  (12%)", v.peg_analysis),
        ("Price/FCF Analysis  (10%)", v.pfcf_analysis),
        ("Price/Book Analysis (10%)", v.pb_analysis),
        ("Graham Number        (8%)", v.graham_analysis),
    ]
    for label, m in method_items:
        if m is None:
            lines.append(f"  {label}: N/A")
            continue
        if m.premium_pct is not None:
            sign = "+" if m.premium_pct >= 0 else ""
            lines.append(
                f"  {label}: {m.verdict}  ({sign}{m.premium_pct:.1f}%)"
                f"  →  Fair value: ${m.fair_value:,.2f}"
            )
        else:
            lines.append(f"  {label}: N/A (insufficient data)")
        lines.append(f"    {m.explanation}")
        lines.append("")

    # Interpretation guide
    lines += [
        "─" * 65,
        "  HOW TO INTERPRET THIS",
        "─" * 65,
        "",
        "  Premium %  =  how much MORE you are paying vs estimated fair value.",
        "  Negative % =  the stock is CHEAPER than estimated fair value.",
        "",
        "  SIGNIFICANTLY OVERVALUED  >  +40%  premium to fair value",
        "  OVERVALUED                >  +15%  premium to fair value",
        "  SLIGHTLY OVERVALUED       >   +5%  premium to fair value",
        "  FAIRLY VALUED             -5% to +5%  of fair value",
        "  SLIGHTLY UNDERVALUED      < -5%  below fair value",
        "  UNDERVALUED               < -15% below fair value",
        "  SIGNIFICANTLY UNDERVALUED < -35% below fair value",
        "",
        "  Composite weights:  P/E 25% + DCF 25% + PEG 20% + P/B 15% + Graham 15%",
        "",
        "  ⚠  Valuation models are estimates based on available data.",
        "     Growth assumptions are key drivers of DCF and PEG results.",
        "     Use as ONE input — not the only input — in investment decisions.",
        "=" * 65,
    ]

    return "\n".join(lines)
