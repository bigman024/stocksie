"""
Tactical / short-term opportunity metrics (RVOL, ATR%, liquidity, range).
Used to surface names with room to move and unusual participation vs. fair-value alone.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def _atr_n(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """Average True Range (last value). Requires High, Low, Close."""
    if df is None or df.empty or len(df) < period + 1:
        return None
    for c in ("High", "Low", "Close"):
        if c not in df.columns:
            return None
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    v = atr.iloc[-1]
    return float(v) if pd.notna(v) else None


def compute_tactical_metrics(
    price_df: pd.DataFrame,
    last_price: float,
    short_term_premium_pct: Optional[float] = None,
    volume_trend: str = "—",
    adv: float = 0.0,
) -> Dict[str, Any]:
    """
    Expert-style metrics for short-term tradeability:
    - RVOL: last session volume vs 20d average (unusual activity)
    - ATR%: ATR(14) / price — typical daily range as % of price ("room to move")
    - Dollar ADV: average dollar volume (liquidity)
    - Range%: 20d high-low range vs price (expansion / not dead chop)
    - tactical_score: 0–100 blend; tactical_tier: A/B/C/D
    """
    out: Dict[str, Any] = {
        "atr_pct": 0.0,
        "rvol": 1.0,
        "dollar_adv_millions": 0.0,
        "range_pct_20d": 0.0,
        "tactical_score": 0.0,
        "tactical_tier": "—",
    }
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return out
    if last_price is None or last_price <= 0:
        return out

    closes = price_df["Close"].dropna()
    if len(closes) < 25:
        return out

    # RVOL: last bar volume vs mean of prior 20 days (exclude double-count or use full 20d incl last — standard: last / 20d SMA)
    vol_s = price_df["Volume"].replace(0, np.nan)
    if vol_s.notna().sum() >= 21:
        last_v = float(vol_s.iloc[-1])
        ma20 = float(vol_s.iloc[-21:-1].mean())
        if ma20 and ma20 > 0:
            out["rvol"] = round(last_v / ma20, 2)
        else:
            out["rvol"] = 1.0
    elif vol_s.notna().sum() >= 5:
        last_v = float(vol_s.iloc[-1])
        ma = float(vol_s.iloc[-20:].mean())
        out["rvol"] = round(last_v / ma, 2) if ma and ma > 0 else 1.0

    # ATR%
    atr = _atr_n(price_df, 14)
    if atr is not None and last_price > 0:
        out["atr_pct"] = round(atr / last_price * 100, 2)

    # 20d range % (high-low) / price — volatility of the range
    tail = price_df.tail(20)
    if "High" in price_df.columns and "Low" in price_df.columns:
        hi = float(tail["High"].max())
        lo = float(tail["Low"].min())
        if last_price > 0:
            out["range_pct_20d"] = round((hi - lo) / last_price * 100, 2)

    # Dollar ADV (millions)
    if adv and adv > 0:
        out["dollar_adv_millions"] = round(adv * last_price / 1_000_000.0, 2)

    # --- Composite tactical score 0–100 ---
    rvol = out["rvol"]
    atr_pct = out["atr_pct"]
    rng_pct = out["range_pct_20d"]
    d_adv = out["dollar_adv_millions"]

    # RVOL: 1.0 = neutral, 1.5+ good, 2.5+ very unusual (cap contribution)
    rvol_c = float(np.clip((min(rvol, 3.0) - 0.85) / 2.15 * 100, 0, 100))

    # ATR%: need meaningful daily range; 0.5% weak, 2%+ strong, 6%+ cap
    atr_c = float(np.clip((min(atr_pct, 8.0) - 0.3) / 7.7 * 100, 0, 100))

    # Liquidity: log scale from $0.5M/day
    if d_adv <= 0:
        liq_c = 0.0
    else:
        liq_c = float(np.clip(15.0 + 25.0 * math.log10(max(d_adv, 0.05)), 0, 100))

    # Range expansion
    rng_c = float(np.clip(min(rng_pct, 25.0) / 25.0 * 100, 0, 100))

    # Setup: short-term stretched below + volume picking up
    setup_c = 0.0
    if short_term_premium_pct is not None and short_term_premium_pct < -2.5 and volume_trend == "Up":
        setup_c = 85.0
    elif short_term_premium_pct is not None and short_term_premium_pct < 0 and volume_trend == "Up":
        setup_c = 50.0

    # Weights: emphasize participation + room to move, not valuation
    score = (
        0.28 * rvol_c
        + 0.24 * atr_c
        + 0.22 * liq_c
        + 0.16 * rng_c
        + 0.10 * setup_c
    )
    out["tactical_score"] = round(float(np.clip(score, 0, 100)), 1)

    ts = out["tactical_score"]
    if ts >= 75:
        out["tactical_tier"] = "A"
    elif ts >= 58:
        out["tactical_tier"] = "B"
    elif ts >= 40:
        out["tactical_tier"] = "C"
    else:
        out["tactical_tier"] = "D"

    return out
