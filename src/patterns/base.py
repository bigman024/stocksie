"""base.py — Shared Signal dataclass for all pattern modules."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Signal:
    ticker: str
    date: pd.Timestamp        # bar date when pattern is confirmed
    entry_price: float        # simulated entry (next open, or today's close)
    target_pct: float         # e.g. 0.07 = +7%
    stop_pct: float           # e.g. -0.03 = -3% (negative for long stops)
    max_hold_days: int
    pattern_name: str
    direction: str            # "long" or "short"
    informational_only: bool = False
    notes: str = ""
