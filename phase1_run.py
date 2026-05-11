"""
phase1_run.py — Phase 1 entrypoint: universe → data → patterns → backtest → verdicts.

Usage:
    python3 phase1_run.py                           # full run, all 5 patterns
    python3 phase1_run.py --dry-run                 # universe only, no backtest
    python3 phase1_run.py --pattern first_green_day # single pattern
    python3 phase1_run.py --tickers SNDL CLOV MVIS  # override universe
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.universe.penny_universe import get_penny_universe
from src.data.historical_cache import bulk_fetch_universe
from src.patterns import ALL_PATTERNS
from src.backtest.pattern_backtest import simulate_pattern, compute_metrics
from src.backtest.verdict import per_pattern_verdict, print_pattern_report, ensemble_verdict


def run(tickers: List[str] | None = None, dry_run: bool = False, pattern_filter: str | None = None) -> None:
    print("\n" + "=" * 60)
    print("  PHASE 1 — PENNY STOCK PATTERN BACKTEST")
    print("=" * 60)

    # ── Step 1: Universe ────────────────────────────────────────────────────
    print("\n[1/4] Building universe...")
    if tickers:
        universe = tickers
        print(f"  Using provided tickers: {universe}")
    else:
        universe = get_penny_universe()
    print(f"  Universe size: {len(universe)} tickers")

    if dry_run:
        print("\n  --dry-run: stopping after universe step.")
        return

    # ── Step 2: Historical data ─────────────────────────────────────────────
    print("\n[2/4] Fetching historical data (5 years daily OHLCV)...")
    price_data = bulk_fetch_universe(universe, years=5)
    print(f"  Data loaded: {len(price_data)} tickers with history")

    if not price_data:
        print("  ERROR: No price data available. Check POLYGON_API_KEY or network.")
        sys.exit(1)

    # Tag each DataFrame with its ticker (patterns use price_df.attrs["ticker"])
    for ticker, df in price_data.items():
        df.attrs["ticker"] = ticker

    # ── Step 3: Detect signals ──────────────────────────────────────────────
    print("\n[3/4] Detecting pattern signals across universe...")
    patterns_to_run = [(name, fn) for name, fn in ALL_PATTERNS
                       if pattern_filter is None or name == pattern_filter]

    if not patterns_to_run:
        print(f"  ERROR: Pattern '{pattern_filter}' not found.")
        print(f"  Available: {[n for n, _ in ALL_PATTERNS]}")
        sys.exit(1)

    all_signals = {}
    for pname, detect_fn in patterns_to_run:
        signals = []
        for ticker, df in price_data.items():
            try:
                sigs = detect_fn(df)
                signals.extend(sigs)
            except Exception as exc:
                pass  # don't let one bad ticker kill a whole pattern
        all_signals[pname] = signals
        print(f"  {pname}: {len(signals)} signals across {len(price_data)} tickers")

    # ── Step 4: Backtest + verdicts ─────────────────────────────────────────
    print("\n[4/4] Simulating trades and computing verdicts...")
    print("=" * 60)

    pattern_verdicts = []
    for pname, detect_fn in patterns_to_run:
        signals = all_signals[pname]
        informational = any(s.informational_only for s in signals[:1]) if signals else False
        trades = simulate_pattern(signals, price_data)
        metrics = compute_metrics(trades, pname, informational_only=informational)
        verdict, _ = per_pattern_verdict(metrics)
        print_pattern_report(metrics)
        pattern_verdicts.append((pname, verdict))

    if len(patterns_to_run) > 1:
        ensemble_verdict(pattern_verdicts)
    else:
        print(f"\n  (Run without --pattern to see ensemble verdict across all 5 patterns)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1 pattern backtest")
    parser.add_argument("--dry-run", action="store_true", help="Universe only, no backtest")
    parser.add_argument("--pattern", type=str, default=None, help="Run a single pattern by name")
    parser.add_argument("--tickers", nargs="+", default=None, help="Override universe with specific tickers")
    args = parser.parse_args()

    run(tickers=args.tickers, dry_run=args.dry_run, pattern_filter=args.pattern)
