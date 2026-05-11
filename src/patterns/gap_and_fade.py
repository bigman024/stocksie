"""
gap_and_fade.py

Pattern (daily approximation):
  - Open ≥15% above prior close (gap up on news/momentum)
  - Stock fades intraday: close < open (gap fills or reverses)
  - Volume ≥ 2× 20-day average

LIMITATION: True pattern uses intraday data to confirm break of first-30-min low.
Daily approximation: close < open is the fade proxy.

Direction: SHORT — informational only.
Entry: today's close (after fade confirmed).
Target: -5%, Stop: +3% above entry, Max hold: 2 days.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from .base import Signal

NAME = "gap_and_fade"
TARGET_PCT = -0.05
STOP_PCT = 0.03
MAX_HOLD = 2
GAP_UP_PCT = 0.15
VOL_MULT = 2.0
VOL_WINDOW = 20


def detect(price_df: pd.DataFrame) -> List[Signal]:
    if len(price_df) < VOL_WINDOW + 1:
        return []

    signals = []
    avg_vol = price_df["Volume"].rolling(VOL_WINDOW).mean()

    for i in range(VOL_WINDOW, len(price_df)):
        prior_close = price_df["Close"].iloc[i - 1]
        today_open = price_df["Open"].iloc[i]
        today_close = price_df["Close"].iloc[i]
        vol = price_df["Volume"].iloc[i]
        avg = avg_vol.iloc[i]

        if prior_close <= 0 or avg <= 0:
            continue

        gap_pct = (today_open - prior_close) / prior_close
        if gap_pct < GAP_UP_PCT:
            continue

        # Fade: close below open
        if today_close >= today_open:
            continue

        if vol < avg * VOL_MULT:
            continue

        entry_price = today_close

        signals.append(Signal(
            ticker=price_df.attrs.get("ticker", ""),
            date=price_df.index[i],
            entry_price=entry_price,
            target_pct=TARGET_PCT,
            stop_pct=STOP_PCT,
            max_hold_days=MAX_HOLD,
            pattern_name=NAME,
            direction="short",
            informational_only=True,
            notes=f"gap={gap_pct:.1%} vol={vol/avg:.1f}x",
        ))

    return signals
