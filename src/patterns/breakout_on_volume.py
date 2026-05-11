"""
breakout_on_volume.py

Pattern: Close breaks above 20-day high with volume ≥ 3× 20-day average.
Entry: next day's open.
Target: +10%, Trailing stop: -5% from highest close since entry, Max hold: 10 days.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from .base import Signal

NAME = "breakout_on_volume"
TARGET_PCT = 0.10
TRAIL_STOP_PCT = -0.05
MAX_HOLD = 10
VOL_MULT = 3.0
VOL_WINDOW = 20
PRICE_WINDOW = 20


def detect(price_df: pd.DataFrame) -> List[Signal]:
    if len(price_df) < PRICE_WINDOW + 2:
        return []

    signals = []
    rolling_high = price_df["Close"].rolling(PRICE_WINDOW).max().shift(1)
    avg_vol = price_df["Volume"].rolling(VOL_WINDOW).mean()

    for i in range(PRICE_WINDOW, len(price_df) - 1):
        close = price_df["Close"].iloc[i]
        high_threshold = rolling_high.iloc[i]
        vol = price_df["Volume"].iloc[i]
        avg = avg_vol.iloc[i]

        if pd.isna(high_threshold) or pd.isna(avg) or avg <= 0:
            continue
        if close <= high_threshold:
            continue
        if vol < avg * VOL_MULT:
            continue

        entry_price = price_df["Open"].iloc[i + 1]
        if entry_price <= 0:
            continue

        signals.append(Signal(
            ticker=price_df.attrs.get("ticker", ""),
            date=price_df.index[i],
            entry_price=entry_price,
            target_pct=TARGET_PCT,
            stop_pct=TRAIL_STOP_PCT,  # used as trailing stop floor; backtest handles trailing logic
            max_hold_days=MAX_HOLD,
            pattern_name=NAME,
            direction="long",
            notes=f"breakout={close:.2f}>20dH={high_threshold:.2f} vol={vol/avg:.1f}x",
        ))

    return signals
