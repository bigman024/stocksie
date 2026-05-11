"""
pattern_backtest.py — Simulate pattern signals against historical price data.

For each signal:
  1. Apply slippage on entry (1% for <$5, 0.5% for $5-20)
  2. Walk forward bar-by-bar until target, stop, or max_hold reached
  3. Record Trade result with regime tag

Reuses _detect_regime() from backtest.py.
"""

from __future__ import annotations

import sys
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backtest import _detect_regime
from src.patterns.base import Signal

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    ticker: str
    pattern: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    pnl_pct: float
    exit_type: str        # "target" | "stop" | "timeout"
    hold_days: int
    regime: str
    informational_only: bool


@dataclass
class PatternMetrics:
    pattern_name: str
    n_signals: int
    n_trades: int          # excludes informational_only for live stats
    win_rate: float
    avg_winner_pct: float
    avg_loser_pct: float
    expectancy: float      # net of slippage
    max_consecutive_losses: int
    regime_win_rates: Dict[str, float]
    p_value: float         # binomial test vs 50% base rate
    informational_only: bool


def _slippage(price: float, direction: str) -> float:
    """Return slippage-adjusted entry price."""
    pct = 0.01 if price < 5.0 else 0.005
    return price * (1 + pct) if direction == "long" else price * (1 - pct)


def simulate_signal(sig: Signal, price_df: pd.DataFrame) -> Optional[Trade]:
    """Simulate a single signal. Returns None if entry bar not found."""
    try:
        idx = price_df.index.get_loc(sig.date)
    except KeyError:
        return None

    entry_idx = idx + 1 if sig.entry_price == price_df["Open"].iloc[idx + 1 if idx + 1 < len(price_df) else idx] else idx
    # Use the actual entry_price already computed in detect()
    raw_entry = sig.entry_price
    if raw_entry <= 0:
        return None

    entry_price = _slippage(raw_entry, sig.direction)
    entry_idx = idx if sig.pattern_name in ("morning_panic_dip_buy", "gap_and_fade") else idx + 1
    if entry_idx >= len(price_df):
        return None
    entry_date = price_df.index[entry_idx]

    # Regime: 63-day window ending at entry
    regime_start = max(0, entry_idx - 63)
    regime_closes = price_df["Close"].iloc[regime_start:entry_idx + 1]
    regime = _detect_regime(regime_closes)

    # Walk forward
    peak_close = entry_price  # for trailing stop (breakout pattern)
    for day in range(entry_idx + 1, min(entry_idx + 1 + sig.max_hold_days, len(price_df))):
        bar_high = price_df["High"].iloc[day]
        bar_low = price_df["Low"].iloc[day]
        bar_close = price_df["Close"].iloc[day]
        exit_date = price_df.index[day]
        hold_days = day - entry_idx

        if sig.direction == "long":
            target_price = entry_price * (1 + sig.target_pct)
            # Trailing stop: use highest close since entry
            peak_close = max(peak_close, bar_close)
            stop_price = peak_close * (1 + sig.stop_pct)  # stop_pct is negative

            if bar_high >= target_price:
                raw_exit = target_price
                exit_type = "target"
            elif bar_low <= stop_price:
                raw_exit = stop_price
                exit_type = "stop"
            else:
                if day == entry_idx + sig.max_hold_days:
                    raw_exit = bar_close
                    exit_type = "timeout"
                else:
                    continue

        else:  # short
            target_price = entry_price * (1 + sig.target_pct)  # target_pct negative
            stop_price = entry_price * (1 + sig.stop_pct)       # stop_pct positive

            if bar_low <= target_price:
                raw_exit = target_price
                exit_type = "target"
            elif bar_high >= stop_price:
                raw_exit = stop_price
                exit_type = "stop"
            else:
                if day == entry_idx + sig.max_hold_days:
                    raw_exit = bar_close
                    exit_type = "timeout"
                else:
                    continue

        exit_price = _slippage(raw_exit, "long" if sig.direction == "short" else "short")
        if sig.direction == "long":
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price

        return Trade(
            ticker=sig.ticker,
            pattern=sig.pattern_name,
            entry_date=entry_date,
            entry_price=entry_price,
            exit_date=exit_date,
            exit_price=exit_price,
            pnl_pct=pnl_pct,
            exit_type=exit_type,
            hold_days=hold_days,
            regime=regime,
            informational_only=sig.informational_only,
        )

    return None


def simulate_pattern(signals: List[Signal], price_data: Dict[str, pd.DataFrame]) -> List[Trade]:
    trades = []
    for sig in signals:
        df = price_data.get(sig.ticker)
        if df is None or df.empty:
            continue
        trade = simulate_signal(sig, df)
        if trade:
            trades.append(trade)
    return trades


def _max_consecutive_losses(pnls: List[float]) -> int:
    max_consec = 0
    current = 0
    for p in pnls:
        if p < 0:
            current += 1
            max_consec = max(max_consec, current)
        else:
            current = 0
    return max_consec


def compute_metrics(trades: List[Trade], pattern_name: str, informational_only: bool = False) -> PatternMetrics:
    live_trades = [t for t in trades if not t.informational_only]
    all_trades = trades  # for informational patterns we still compute but flag

    eval_trades = trades if informational_only else live_trades
    n = len(eval_trades)

    if n == 0:
        return PatternMetrics(
            pattern_name=pattern_name, n_signals=len(trades), n_trades=0,
            win_rate=0.0, avg_winner_pct=0.0, avg_loser_pct=0.0,
            expectancy=0.0, max_consecutive_losses=0,
            regime_win_rates={}, p_value=1.0,
            informational_only=informational_only,
        )

    pnls = [t.pnl_pct for t in eval_trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    win_rate = len(winners) / n
    avg_win = float(np.mean(winners)) if winners else 0.0
    avg_loss = float(np.mean(losers)) if losers else 0.0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Binomial test: is win_rate significantly > 50%?
    try:
        result = stats.binomtest(len(winners), n, p=0.5, alternative="greater")
        p_value = result.pvalue
    except Exception:
        p_value = 1.0

    # Regime breakdown
    regime_wins: Dict[str, List[float]] = {}
    for t in eval_trades:
        regime_wins.setdefault(t.regime, []).append(t.pnl_pct)
    regime_win_rates = {r: sum(1 for p in ps if p > 0) / len(ps) for r, ps in regime_wins.items()}

    return PatternMetrics(
        pattern_name=pattern_name,
        n_signals=len(trades),
        n_trades=n,
        win_rate=win_rate,
        avg_winner_pct=avg_win,
        avg_loser_pct=avg_loss,
        expectancy=expectancy,
        max_consecutive_losses=_max_consecutive_losses(pnls),
        regime_win_rates=regime_win_rates,
        p_value=p_value,
        informational_only=informational_only,
    )
