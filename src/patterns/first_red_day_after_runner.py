"""
first_red_day_after_runner.py

Pattern: Stock rallies ≥50% in 1-5 days (parabolic), then has its first red close.
Direction: SHORT — informational only (most retail brokers can't short low-floats).
Entry: next day's open.
Target: -5%, Stop: +3%, Max hold: 3 days.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from .base import Signal

NAME = "first_red_day_after_runner"
TARGET_PCT = -0.05
STOP_PCT = 0.03
MAX_HOLD = 3
MIN_RUN_PCT = 0.50
MAX_RUN_DAYS = 5


def detect(price_df: pd.DataFrame) -> List[Signal]:
    if len(price_df) < MAX_RUN_DAYS + 2:
        return []

    signals = []
    closes = price_df["Close"].values
    dates = price_df.index

    for i in range(MAX_RUN_DAYS, len(price_df) - 1):
        # Today must be red
        if closes[i] >= closes[i - 1]:
            continue

        # Check if any prior window of 1-MAX_RUN_DAYS days had ≥50% cumulative run
        fired = False
        for lookback in range(1, MAX_RUN_DAYS + 1):
            base = closes[i - lookback - 1] if (i - lookback - 1) >= 0 else closes[i - lookback]
            peak = closes[i - 1]
            if base <= 0:
                continue
            run = (peak - base) / base
            if run >= MIN_RUN_PCT:
                fired = True
                break

        if not fired:
            continue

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
            direction="short",
            informational_only=True,
            notes=f"run_pct={run:.1%} over {lookback}d",
        ))

    return signals
