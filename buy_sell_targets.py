"""
Buy & Sell Targets — Technical and fundamental price levels.
Calculates entry zones, take-profit targets, and stop loss from real price data.
No ML or duration-based logic; requires at least 60 days of price history.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MIN_DAYS = 60


@dataclass
class BuySellTargets:
    """Computed buy zones, exit targets, stop loss, and current position context."""
    ticker: str
    current_price: float
    # Entry zones (low, high) or None
    strong_buy_zone: Optional[Tuple[float, float]] = None
    moderate_buy_zone: Optional[Tuple[float, float]] = None
    opportunistic_buy_zone: Optional[Tuple[float, float]] = None
    # Exit targets (single price)
    take_profit_1: Optional[float] = None
    take_profit_2: Optional[float] = None
    take_profit_3: Optional[float] = None
    stop_loss: Optional[float] = None
    # For % labels: midpoint of nearest buy zone used as "entry"
    entry_midpoint: Optional[float] = None
    current_position_context: str = ""
    ok: bool = False
    insufficient_reason: str = ""


def _sma(series, window: int) -> Optional[float]:
    if series is None or len(series) < window:
        return None
    return float(series.tail(window).mean())


def _rsi(series, period: int = 14) -> Optional[float]:
    if series is None or len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    val = rsi.iloc[-1]
    return float(val) if np.isfinite(val) else None


def _support_resistance(closes: pd.Series, lookback: int, n_levels: int = 5) -> Tuple[List[float], List[float]]:
    """Return support and resistance levels from percentile levels of recent price."""
    if closes is None or len(closes) < lookback:
        return [], []
    recent = closes.iloc[-lookback:]
    supports = [
        float(np.percentile(recent, 10)),
        float(np.percentile(recent, 25)),
        float(np.percentile(recent, 33)),
    ]
    resistances = [
        float(np.percentile(recent, 67)),
        float(np.percentile(recent, 75)),
        float(np.percentile(recent, 90)),
    ]
    return supports, resistances


def _swing_low(closes, window: int = 5) -> Optional[float]:
    """Most recent swing low (local minimum over window)."""
    if closes is None or len(closes) < window:
        return None
    idx = closes.iloc[-window:].idxmin()
    return float(closes.loc[idx])


def _swing_high(closes, window: int = 5) -> Optional[float]:
    """Most recent swing high (local maximum over window)."""
    if closes is None or len(closes) < window:
        return None
    idx = closes.iloc[-window:].idxmax()
    return float(closes.loc[idx])


def get_buy_sell_targets(
    ticker: str,
    current_price: float,
    price_df: Optional[pd.DataFrame],
    fundamentals: Optional[Dict[str, Any]] = None,
) -> BuySellTargets:
    """
    Calculate buy zones, take-profit targets, and stop loss from price history and fundamentals.
    fundamentals may include: targetPrice (analyst), composite_fair_value (from valuation).
    Returns BuySellTargets; ok=False with insufficient_reason if < MIN_DAYS of data.
    """
    out = BuySellTargets(ticker=ticker, current_price=current_price)
    fundamentals = fundamentals or {}

    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        out.insufficient_reason = "Insufficient price data to calculate targets for this asset."
        return out

    closes = price_df["Close"].dropna()
    n = len(closes)
    if n < MIN_DAYS:
        out.insufficient_reason = (
            f"Insufficient price data to calculate targets for this asset. "
            f"At least {MIN_DAYS} days of price history is required (have {n})."
        )
        return out

    current = float(closes.iloc[-1])
    out.current_price = current

    # Lookback ~6 months
    lookback = min(n, 126)
    recent = closes.iloc[-lookback:]

    # 52-week (252 trading days) high/low; use lookback if shorter
    period_52w = min(n, 252)
    high_52w = float(closes.iloc[-period_52w:].max())
    low_52w = float(closes.iloc[-period_52w:].min())

    # Moving averages
    sma_50 = _sma(closes, 50)
    sma_200 = _sma(closes, 200)

    # RSI(14)
    rsi = _rsi(closes, 14)

    # Support and resistance levels
    supports, resistances = _support_resistance(closes, lookback, n_levels=5)
    swing_low = _swing_low(closes, 10)
    swing_high = _swing_high(closes, 10)

    # Analyst target and fair value
    analyst_target = fundamentals.get("targetPrice") or fundamentals.get("targetMeanPrice")
    if analyst_target is not None:
        try:
            analyst_target = float(analyst_target)
        except (TypeError, ValueError):
            analyst_target = None
    fair_value = fundamentals.get("composite_fair_value")
    if fair_value is not None:
        try:
            fair_value = float(fair_value)
        except (TypeError, ValueError):
            fair_value = None

    # --- Strong Buy Zone: key support OR (RSI<30 and price near 52w low)
    strong_low = low_52w
    if supports:
        strong_low = min(supports[0], low_52w)
    if swing_low is not None and swing_low < strong_low:
        strong_low = swing_low
    # Range: support band (e.g. 2% above strong_low)
    strong_high = strong_low * 1.02
    out.strong_buy_zone = (round(strong_low, 2), round(strong_high, 2))

    # Only tighten to RSI/52w if RSI is oversold and price near 52w low
    if rsi is not None and rsi < 30 and current <= low_52w * 1.05:
        band = (low_52w * 0.98, low_52w * 1.02)
        out.strong_buy_zone = (round(band[0], 2), round(band[1], 2))

    # --- Moderate Buy Zone: pullback to 50d or 200d MA
    mod_low = None
    mod_high = None
    if sma_50 is not None:
        mod_low = sma_50 * 0.98
        mod_high = sma_50 * 1.02
    if sma_200 is not None:
        if mod_low is None:
            mod_low = sma_200 * 0.98
            mod_high = sma_200 * 1.02
        else:
            # Use range that spans both if close
            mod_low = min(mod_low, sma_200 * 0.98)
            mod_high = max(mod_high, sma_200 * 1.02)
    if mod_low is not None and mod_high is not None:
        out.moderate_buy_zone = (round(mod_low, 2), round(mod_high, 2))
    else:
        # Fallback: recent 20d low range
        low_20 = float(recent.tail(20).min())
        out.moderate_buy_zone = (round(low_20 * 0.99, 2), round(low_20 * 1.02, 2))

    # --- Opportunistic Buy: consolidation / recent range
    low_20 = float(recent.tail(20).min())
    high_20 = float(recent.tail(20).max())
    mid_20 = (low_20 + high_20) / 2
    out.opportunistic_buy_zone = (round(mid_20 * 0.98, 2), round(mid_20 * 1.02, 2))

    # --- Entry midpoint (for % labels): use moderate buy midpoint or current if in a zone
    if out.moderate_buy_zone:
        out.entry_midpoint = (out.moderate_buy_zone[0] + out.moderate_buy_zone[1]) / 2
    elif out.strong_buy_zone:
        out.entry_midpoint = (out.strong_buy_zone[0] + out.strong_buy_zone[1]) / 2
    else:
        out.entry_midpoint = current

    # --- Take Profit 1: nearest resistance or 10-15% above entry
    tp1_candidate = current * 1.12  # 12% above current
    if resistances:
        above = [r for r in resistances if r > current]
        if above:
            tp1_candidate = min(above)
    if out.entry_midpoint and tp1_candidate < out.entry_midpoint * 1.10:
        tp1_candidate = out.entry_midpoint * 1.12
    out.take_profit_1 = round(tp1_candidate, 2)

    # --- Take Profit 2: next resistance or analyst target
    tp2_candidate = current * 1.18
    if resistances and len(resistances) >= 2:
        above = sorted([r for r in resistances if r > current])
        if len(above) >= 2:
            tp2_candidate = above[1]
        elif len(above) == 1:
            tp2_candidate = above[0] * 1.03
    if analyst_target is not None and analyst_target > current:
        tp2_candidate = analyst_target
    out.take_profit_2 = round(tp2_candidate, 2)

    # --- Take Profit 3: 52w high or fair value
    tp3_candidate = high_52w
    if fair_value is not None and fair_value > high_52w:
        tp3_candidate = fair_value
    out.take_profit_3 = round(tp3_candidate, 2)

    # --- Stop Loss: 2-5% below strong buy support or below swing low
    stop_candidate = strong_low * 0.95
    if swing_low is not None and swing_low < strong_low:
        stop_candidate = swing_low * 0.98
    out.stop_loss = round(stop_candidate, 2)

    # --- Current position context
    if current <= out.strong_buy_zone[1]:
        out.current_position_context = "Currently in Strong Buy Zone"
    elif out.moderate_buy_zone and out.moderate_buy_zone[0] <= current <= out.moderate_buy_zone[1]:
        out.current_position_context = "Currently in Moderate Buy Zone"
    elif out.opportunistic_buy_zone and out.opportunistic_buy_zone[0] <= current <= out.opportunistic_buy_zone[1]:
        out.current_position_context = "Currently in Opportunistic Buy Zone"
    elif out.take_profit_1 and current >= out.take_profit_1 * 0.98:
        if out.take_profit_2 and current >= out.take_profit_2 * 0.98:
            if out.take_profit_3 and current >= out.take_profit_3 * 0.98:
                out.current_position_context = "Currently above all target zones — exercise caution"
            else:
                out.current_position_context = "Currently approaching Take Profit Target 3"
        else:
            out.current_position_context = "Currently approaching Take Profit Target 2"
    elif out.take_profit_1 and current >= out.take_profit_1 * 0.95:
        out.current_position_context = "Currently approaching Take Profit Target 1"
    else:
        out.current_position_context = "Currently between buy zones and targets"

    out.ok = True
    return out
