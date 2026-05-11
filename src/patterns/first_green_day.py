"""
first_green_day.py

Pattern: Stock drops 30%+ over 3-10 consecutive red days, then closes green.
Signal fires on that first green close.
Entry: next day's open.
Target: +7%, Stop: -3%, Max hold: 5 days.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from .base import Signal

NAME = "first_green_day"
TARGET_PCT = 0.07
STOP_PCT = -0.03
MAX_HOLD = 5
MIN_DROP_PCT = 0.30
MIN_RED_DAYS = 3
MAX_RED_DAYS = 10


def detect(price_df: pd.DataFrame) -> List[Signal]:
    if len(price_df) < MAX_RED_DAYS + 2:
        return []

    signals = []
    closes = price_df["Close"].values
    opens = price_df["Open"].values
    dates = price_df.index

    for i in range(MAX_RED_DAYS, len(price_df) - 1):
        # Today must be green
        if closes[i] <= opens[i]:
            continue

        # Scan back to find a consecutive red streak ending yesterday
        streak = 0
        for j in range(1, MAX_RED_DAYS + 1):
            if closes[i - j] < closes[i - j - 1] if (i - j - 1) >= 0 else False:
                streak += 1
            else:
                break

        if streak < MIN_RED_DAYS:
            continue

        # Cumulative drop over the streak
        streak_start_close = closes[i - streak - 1] if (i - streak - 1) >= 0 else closes[i - streak]
        streak_end_close = closes[i - 1]
        if streak_start_close <= 0:
            continue
        drop = (streak_end_close - streak_start_close) / streak_start_close
        if drop > -MIN_DROP_PCT:
            continue

        # Entry is next day's open (index i+1)
        entry_price = price_df["Open"].iloc[i + 1]
        if entry_price <= 0:
            continue

        signals.append(Signal(
            ticker=price_df.attrs.get("ticker", ""),
            date=dates[i],
            entry_price=entry_price,
            target_pct=TARGET_PCT,
            stop_pct=STOP_PCT,
            max_hold_days=MAX_HOLD,
            pattern_name=NAME,
            direction="long",
            notes=f"streak={streak}d drop={drop:.1%}",
        ))

    return signals
