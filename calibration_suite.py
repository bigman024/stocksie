"""
calibration_suite.py — Standalone calibration and benchmark validation.

Run:
    python calibration_suite.py AAPL
    python calibration_suite.py NVDA --period max

Steps:
  1. 60/20/20 chronological split
  2. Train ensemble on train, calibrate on val (isotonic regression)
  3. Reliability diagram + ECE on val set
  4. One-shot test set evaluation
  5. Walk-forward P&L vs SPY / QQQ / MTUM
  6. Regime breakdown
  7. Verdict

Educational use only — not financial advice.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score,
)

warnings.filterwarnings("ignore")

# ── Project imports ──────────────────────────────────────────────────────────
from data_fetcher import fetch_stock_data
from feature_engine import build_feature_matrix
from models import build_ensemble, _META_COLS
from backtest import (
    _annualized_return,
    _annualized_sharpe,
    _annualized_sortino,
    _max_drawdown,
    _detect_regime,
    _simulate_pnl,
    COST_RT_BPS,
    TARGET_VOL,
)

BONFERRONI_ALPHA = 0.05 / 3  # 3 benchmarks
REGIME_MIN_SAMPLES = 20
REGIME_DATES = [
    ("2020-02-01", "2020-04-30", "2020 crash"),
    ("2022-01-01", "2022-10-31", "2022 bear"),
    ("2025-01-01", "2025-04-30", "2025 pullback"),
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in _META_COLS]


def _ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, List[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    buckets = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        buckets.append({
            "lo": lo, "hi": hi,
            "mean_conf": float(probs[mask].mean()),
            "actual_rate": float(labels[mask].mean()),
            "n": int(mask.sum()),
        })
    n_total = len(probs)
    ece = sum(b["n"] / n_total * abs(b["mean_conf"] - b["actual_rate"]) for b in buckets)
    return float(ece), buckets


def _reliability_diagram(buckets: List[dict], ece: float) -> str:
    lines = [
        "",
        "  RELIABILITY DIAGRAM",
        "  Predicted prob  → Actual rate  (n)  [bar]",
        "  " + "─" * 52,
    ]
    for b in buckets:
        bar_len = int(b["actual_rate"] * 20)
        perfect = int(b["mean_conf"] * 20)
        bar = "█" * bar_len + "·" * (20 - bar_len)
        marker = "↑" if perfect < bar_len else ("↓" if perfect > bar_len else "=")
        lines.append(
            f"  {b['mean_conf']:4.0%}→{b['actual_rate']:5.1%}  ({b['n']:4d})  [{bar}] {marker}"
        )
    lines += [
        "  " + "─" * 52,
        f"  ECE = {ece:.4f}  ({'PASS ✓' if ece < 0.10 else 'FAIL ✗ (>0.10)'})",
        "",
    ]
    return "\n".join(lines)


def _check_regime_coverage(test_df: pd.DataFrame) -> None:
    test_start = str(test_df.index[0].date())
    test_end = str(test_df.index[-1].date())
    covered = []
    missing = []
    for start, end, name in REGIME_DATES:
        if test_start <= end and test_end >= start:
            covered.append(name)
        else:
            missing.append(name)
    if covered:
        print(f"  Regime coverage:  {', '.join(covered)}")
    if missing:
        print(f"  WARNING — not covered: {', '.join(missing)}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(ticker: str, period: str = "max") -> None:
    print(f"\n{'='*60}")
    print(f"  CALIBRATION SUITE — {ticker.upper()}")
    print(f"{'='*60}")

    # ── Step 1: Fetch & split ────────────────────────────────────────────────
    print("\n[1/7] Fetching data and splitting 60/20/20...")
    price_df = fetch_stock_data(ticker, period=period)
    if price_df is None or len(price_df) < 400:
        print(f"  ERROR: insufficient price data ({len(price_df) if price_df is not None else 0} rows). Need 400+.")
        sys.exit(1)

    print(f"  Price rows: {len(price_df)}  ({price_df.index[0].date()} → {price_df.index[-1].date()})")

    fm = build_feature_matrix(price_df, insider_df=None, include_macro=False)
    fm = fm.dropna(subset=["Target"])

    n = len(fm)
    train_end = int(n * 0.60)
    val_end = int(n * 0.80)

    train_df = fm.iloc[:train_end]
    val_df   = fm.iloc[train_end:val_end]
    test_df  = fm.iloc[val_end:]

    print(f"  Train: {len(train_df)} rows  ({train_df.index[0].date()} → {train_df.index[-1].date()})")
    print(f"  Val:   {len(val_df)} rows  ({val_df.index[0].date()} → {val_df.index[-1].date()})")
    print(f"  Test:  {len(test_df)} rows  ({test_df.index[0].date()} → {test_df.index[-1].date()})")
    _check_regime_coverage(test_df)

    feat = _feature_cols(fm)
    X_train, y_train = train_df[feat], train_df["Target"]
    X_val,   y_val   = val_df[feat],   val_df["Target"]
    X_test,  y_test  = test_df[feat],  test_df["Target"]

    # ── Step 2: Train + calibrate ────────────────────────────────────────────
    print("\n[2/7] Training ensemble on train set...")
    ensemble = build_ensemble()
    ensemble.fit(X_train, y_train)

    method = "isotonic" if len(val_df) >= 1000 else "sigmoid"
    print(f"  Calibrating with {method} regression on {len(val_df)} val rows...")
    import sklearn
    from packaging.version import Version
    if Version(sklearn.__version__) >= Version("1.6"):
        from sklearn.frozen import FrozenEstimator
        cal_model = CalibratedClassifierCV(FrozenEstimator(ensemble), method=method)
    else:
        cal_model = CalibratedClassifierCV(ensemble, cv="prefit", method=method)
    cal_model.fit(X_val, y_val)
    print("  Model locked.")

    # ── Step 3: Reliability diagram on val set ───────────────────────────────
    print("\n[3/7] Calibration check on val set...")
    val_probs = cal_model.predict_proba(X_val)[:, 1]
    val_ece, val_buckets = _ece(val_probs, y_val.values)
    print(_reliability_diagram(val_buckets, val_ece))

    # ── Step 4: One-shot test evaluation ────────────────────────────────────
    print("[4/7] ONE-SHOT test set evaluation...")
    test_probs = cal_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, test_preds)
    auc = roc_auc_score(y_test, test_probs)
    test_ece, test_buckets = _ece(test_probs, y_test.values)
    cm = confusion_matrix(y_test, test_preds)
    report = classification_report(y_test, test_preds, target_names=["Down", "Up"])

    print(f"  Accuracy:  {acc:.1%}")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  ECE:       {test_ece:.4f}  ({'PASS ✓' if test_ece < 0.10 else 'FAIL ✗'})")
    print(f"\n  Confusion matrix (rows=actual, cols=pred):")
    print(f"              Pred Down  Pred Up")
    print(f"  Actual Down    {cm[0,0]:5d}     {cm[0,1]:5d}")
    print(f"  Actual Up      {cm[1,0]:5d}     {cm[1,1]:5d}")
    print(f"\n  Classification report:\n{report}")

    # ── Step 5: Benchmark comparison ────────────────────────────────────────
    print("[5/7] Walk-forward P&L vs benchmarks...")
    test_start_str = str(test_df.index[0].date())
    test_end_str   = str(test_df.index[-1].date())

    # Strategy daily P&L using existing _simulate_pnl
    test_closes = test_df["Close"]
    daily_rets   = test_closes.pct_change().fillna(0).values
    realized_vol = pd.Series(daily_rets).rolling(20).std().fillna(0.01).values * np.sqrt(252)
    strat_pnl = _simulate_pnl(test_probs, daily_rets, realized_vol, COST_RT_BPS, TARGET_VOL)

    benchmarks: Dict[str, pd.Series] = {}
    for sym in ["SPY", "QQQ", "MTUM"]:
        try:
            bdf = fetch_stock_data(sym, period="5y")
            bdf = bdf.loc[test_start_str:test_end_str]
            if len(bdf) < 10:
                print(f"  WARNING: {sym} has only {len(bdf)} rows in test window — skipping")
                continue
            benchmarks[sym] = bdf["Close"].pct_change().fillna(0)
        except Exception as e:
            print(f"  WARNING: could not fetch {sym}: {e}")

    def _metrics(rets: pd.Series, label: str) -> Dict:
        return {
            "label": label,
            "total_return": float((1 + rets).prod() - 1),
            "ann_return": float(_annualized_return(rets)),
            "sharpe": float(_annualized_sharpe(rets)),
            "sortino": float(_annualized_sortino(rets)),
            "max_dd": float(_max_drawdown((1 + rets).cumprod())),
            "calmar": float(_annualized_return(rets) / max(_max_drawdown((1 + rets).cumprod()), 1e-6)),
        }

    strat_metrics = _metrics(strat_pnl, f"{ticker} Strategy")
    bench_metrics = {sym: _metrics(rets, sym) for sym, rets in benchmarks.items()}

    header = f"  {'Metric':<22} {'Strategy':>12}" + "".join(f" {s:>10}" for s in bench_metrics) + ""
    print(f"\n{header}")
    print("  " + "─" * (22 + 13 + 11 * len(bench_metrics)))

    rows = [
        ("Total Return",    "total_return", ".1%"),
        ("Ann. Return",     "ann_return",   ".1%"),
        ("Sharpe",          "sharpe",       ".2f"),
        ("Sortino",         "sortino",      ".2f"),
        ("Max Drawdown",    "max_dd",       ".1%"),
        ("Calmar",          "calmar",       ".2f"),
    ]
    for label, key, fmt in rows:
        strat_val = strat_metrics[key]
        bench_vals = [bench_metrics[s][key] for s in bench_metrics]
        formatted = f"{strat_val:{fmt}}"
        row = f"  {label:<22} {formatted:>12}"
        for bv in bench_vals:
            formatted_bv = f"{bv:{fmt}}"
            row += f" {formatted_bv:>10}"
        print(row)

    print()
    sig_results = {}
    for sym, bm in bench_metrics.items():
        alpha = strat_metrics["ann_return"] - bm["ann_return"]
        bench_daily = benchmarks[sym]
        excess = strat_pnl.values[:len(bench_daily)] - bench_daily.values[:len(strat_pnl)]
        t_stat, p_val = stats.ttest_1samp(excess, 0)
        sig = p_val < BONFERRONI_ALPHA
        sig_results[sym] = sig
        print(f"  Alpha vs {sym}: {alpha:+.1%}  (t={t_stat:.2f}, p={p_val:.4f}, {'SIGNIFICANT ✓' if sig else 'not significant'})")

    # ── Step 6: Regime breakdown ─────────────────────────────────────────────
    print("\n[6/7] Regime breakdown...")
    regime_data: Dict[str, Dict] = {}
    window = 63
    for i in range(0, len(test_df) - window, window):
        closes = test_df["Close"].iloc[i:i + window]
        regime = _detect_regime(closes)
        if regime not in regime_data:
            regime_data[regime] = {"pnl": [], "preds": [], "actuals": []}
        regime_data[regime]["pnl"].extend(strat_pnl.values[i:i + window].tolist())
        regime_data[regime]["preds"].extend(test_preds[i:i + window].tolist())
        regime_data[regime]["actuals"].extend(y_test.values[i:i + window].tolist())

    qqq_daily = benchmarks.get("QQQ")
    print(f"\n  {'Regime':<20} {'Sharpe':>8} {'Alpha/QQQ':>10} {'Hit%':>7} {'N':>5}")
    print("  " + "─" * 55)
    regime_sharpes = {}
    for regime, data in sorted(regime_data.items()):
        pnl = pd.Series(data["pnl"])
        n_r = len(pnl)
        sharpe = _annualized_sharpe(pnl)
        regime_sharpes[regime] = sharpe
        hit = accuracy_score(data["actuals"], data["preds"])
        if qqq_daily is not None and n_r >= 10:
            bm_slice = qqq_daily.values[:n_r]
            alpha_r = _annualized_return(pnl) - _annualized_return(pd.Series(bm_slice))
            alpha_str = f"{alpha_r:+.1%}"
        else:
            alpha_str = "  n/a"
        flag = " ⚠ (low n)" if n_r < REGIME_MIN_SAMPLES else ""
        print(f"  {regime:<20} {sharpe:>8.2f} {alpha_str:>10} {hit:>6.1%} {n_r:>5}{flag}")

    # ── Step 7: Verdict ──────────────────────────────────────────────────────
    print(f"\n[7/7] VERDICT")
    print("  " + "═" * 55)

    qqq_ann = bench_metrics.get("QQQ", {}).get("ann_return", None)
    qqq_sharpe = bench_metrics.get("QQQ", {}).get("sharpe", None)
    strat_ann = strat_metrics["ann_return"]
    strat_sharpe = strat_metrics["sharpe"]

    edge_conditions = [
        test_ece < 0.10,
        qqq_sharpe is not None and strat_sharpe > qqq_sharpe,
        sig_results.get("QQQ", False),
        sum(1 for s in regime_sharpes.values() if s > 0) >= 3,
    ]

    if qqq_ann is not None:
        underperforms = strat_ann < qqq_ann - 0.02
        market_only = abs(strat_ann - qqq_ann) <= 0.02
    else:
        underperforms = False
        market_only = False

    if all(edge_conditions):
        verdict = "EDGE CONFIRMED"
        detail = (
            f"  ECE={test_ece:.3f}<0.10, Sharpe vs QQQ: {strat_sharpe:.2f}>{qqq_sharpe:.2f},\n"
            f"  alpha is statistically significant, positive Sharpe in ≥3 regimes.\n"
            f"  Continue trading. Document measured accuracy: {acc:.1%} directional, AUC={auc:.3f}."
        )
    elif underperforms:
        verdict = "UNDERPERFORMS"
        diff = strat_ann - (qqq_ann or 0)
        detail = (
            f"  Strategy annualized return {strat_ann:.1%} vs QQQ {qqq_ann:.1%} ({diff:+.1%}).\n"
            f"  STOP TRADING IMMEDIATELY. The app is costing money even when individual trades are green.\n"
            f"  Investigate feature leakage or regime-specific failures before resuming."
        )
    elif market_only:
        verdict = "MARKET RETURNS ONLY"
        detail = (
            f"  Strategy return {strat_ann:.1%} ≈ QQQ {qqq_ann:.1%} — no statistically significant alpha.\n"
            f"  The $200 profit was the market. Switch to passive QQQ.\n"
            f"  No point taking on idiosyncratic risk for index returns."
        )
    else:
        # Mixed — some conditions pass, some don't
        passed = sum(edge_conditions)
        verdict = f"INCONCLUSIVE ({passed}/4 edge conditions met)"
        detail = (
            f"  ECE pass: {edge_conditions[0]} | Sharpe>QQQ: {edge_conditions[1]} | "
            f"Sig alpha: {edge_conditions[2]} | Regimes: {edge_conditions[3]}\n"
            f"  Do not increase position size until all 4 conditions are met."
        )

    print(f"\n  *** {verdict} ***\n")
    print(detail)
    print("\n  " + "═" * 55 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibration & benchmark validation suite")
    parser.add_argument("ticker", help="Stock ticker symbol (e.g. AAPL)")
    parser.add_argument("--period", default="max", help="yfinance period string (default: max)")
    args = parser.parse_args()
    run(args.ticker.upper(), args.period)
