"""
morning_panic_dip_buy.py

Pattern (daily approximation — no intraday bars):
  - Open gaps down ≥10% below prior close (panic open)
  - Stock recovers intraday: close > midpoint of open and prior close
  - Volume ≥ 1.5× 20-day average

LIMITATION: True pattern uses intraday 30-min bars to confirm dip support.
This daily approximation uses close vs open midpoint as a proxy for intraday recovery.
Results are directionally valid but overstate precision.

Entry: today's close (recovery confirmed).
Target: +5%, Stop: -3% below today's low, Max hold: 3 days.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from .base import Signal

NAME = "morning_panic_dip_buy"
TARGET_PCT = 0.05
MAX_HOLD = 3
GAP_DOWN_PCT = -0.10
VOL_MULT = 1.5
VOL_WINDOW = 20


def detect(price_df: pd.DataFrame) -> List[Signal]:
    if len(price_df) < VOL_WINDOW + 2:
        return []

    signals = []
    avg_vol = price_df["Volume"].rolling(VOL_WINDOW).mean()

    for i in range(VOL_WINDOW, len(price_df)):
        prior_close = price_df["Close"].iloc[i - 1]
        today_open = price_df["Open"].iloc[i]
        today_close = price_df["Close"].iloc[i]
        today_low = price_df["Low"].iloc[i]
        vol = price_df["Volume"].iloc[i]
        avg = avg_vol.iloc[i]

        if prior_close <= 0 or avg <= 0:
            continue

        gap_pct = (today_open - prior_close) / prior_close
        if gap_pct > GAP_DOWN_PCT:
            continue

        # Intraday recovery proxy: close above midpoint of (open, prior_close)
        midpoint = (today_open + prior_close) / 2
        if today_close <= midpoint:
            continue

        if vol < avg * VOL_MULT:
            continue

        stop_price = today_low * (1 - 0.03)
        stop_pct = (stop_price - today_close) / today_close  # negative

        signals.append(Signal(
            ticker=price_df.attrs.get("ticker", ""),
            date=price_df.index[i],
            entry_price=today_close,
            target_pct=TARGET_PCT,
            stop_pct=stop_pct,
            max_hold_days=MAX_HOLD,
            pattern_name=NAME,
            direction="long",
            notes=f"gap={gap_pct:.1%} vol_ratio={vol/avg:.1f}x",
        ))

    return signals
