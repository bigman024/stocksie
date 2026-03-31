"""
backtest.py — Walk-forward backtesting and signal quality evaluation.

Evaluates the stock predictor's ML signal with institutional-grade metrics:
  - Walk-forward rolling windows (no hindsight bias)
  - Information Coefficient (IC) and IC Information Ratio (ICIR)
  - Net-of-cost Sharpe, Sortino, Calmar ratios
  - Maximum drawdown analysis
  - Regime-conditional performance (bull/bear × high/low vol)
  - Signal decay curve — IC at 1, 2, 3, 5, 10, 15, 20 day horizons
  - Benchmark comparison vs. buy-and-hold

Educational use only — not financial advice.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from feature_engine import build_feature_matrix
from models import build_ensemble

logger = logging.getLogger(__name__)

# ── Defaults ────────────────────────────────────────────────────────────
TRAIN_DAYS      = 504    # ~2 trading years
TEST_DAYS       = 63     # ~1 quarter per window
STEP_DAYS       = 63     # retrain every quarter
COST_RT_BPS     = 20     # round-trip transaction cost (20 bps = 0.20%)
TARGET_VOL      = 0.10   # annualized portfolio vol target for position sizing
DECAY_HORIZONS  = [1, 2, 3, 5, 10, 15, 20]
_META           = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}
MIN_TOTAL_ROWS  = TRAIN_DAYS + TEST_DAYS + 210   # 210 for rolling-window warmup


# ── Data structures ──────────────────────────────────────────────────────

@dataclass
class WalkForwardConfig:
    train_days: int     = TRAIN_DAYS
    test_days: int      = TEST_DAYS
    step_days: int      = STEP_DAYS
    cost_rt_bps: float  = COST_RT_BPS
    target_vol: float   = TARGET_VOL
    target_horizon: int = 5
    # Purged walk-forward: skip embargo_days at each train/test boundary.
    # Prevents label-formation overlap (target_horizon days) and feature
    # autocorrelation (rolling-window) from leaking across the split.
    # Conservative: 5 days (label horizon) + 20 days (feature window) = 25.
    embargo_days: int   = 25


@dataclass
class WindowResult:
    window_idx: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    ic: float               # Spearman IC vs continuous forward return
    hit_rate: float         # fraction of correct directional calls
    net_return: float       # strategy P&L net of transaction costs
    benchmark_return: float # buy-and-hold return for same period
    n_signals: int
    regime: str


@dataclass
class BacktestResult:
    ticker: str
    config: WalkForwardConfig
    windows: List[WindowResult]     = field(default_factory=list)
    # Aggregate signal quality
    mean_ic: float                  = 0.0
    icir: float                     = 0.0   # IC / std(IC)
    hit_rate: float                 = 0.0
    # Strategy performance
    annualized_return: float        = 0.0
    annualized_vol: float           = 0.0
    sharpe: float                   = 0.0
    sortino: float                  = 0.0
    max_drawdown: float             = 0.0
    calmar: float                   = 0.0
    # Benchmark
    benchmark_sharpe: float         = 0.0
    benchmark_ann_return: float     = 0.0
    # Regime breakdown
    regime_ic: Dict[str, float]     = field(default_factory=dict)
    regime_sharpe: Dict[str, float] = field(default_factory=dict)
    # Signal decay
    decay_ic: Dict[int, float]      = field(default_factory=dict)
    # Status
    insufficient_data: bool         = False
    insufficient_reason: str        = ""


# ── Math helpers ─────────────────────────────────────────────────────────

def _spearman_ic(signals: pd.Series, returns: pd.Series) -> float:
    """Spearman rank correlation — the standard quant IC measure."""
    df = pd.DataFrame({"s": signals, "r": returns}).dropna()
    if len(df) < 5:
        return float("nan")
    return float(df["s"].rank().corr(df["r"].rank()))


def _max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline (positive fraction)."""
    cum_max = equity.cummax()
    dd = (equity - cum_max) / cum_max.replace(0, np.nan)
    v = dd.min()
    return 0.0 if (v != v) else float(abs(v))


def _annualized_sharpe(daily_rets: pd.Series, rf_daily: float = 0.0) -> float:
    excess = daily_rets - rf_daily
    std = excess.std()
    return 0.0 if std == 0 else float((excess.mean() / std) * math.sqrt(252))


def _annualized_sortino(daily_rets: pd.Series, rf_daily: float = 0.0) -> float:
    excess = daily_rets - rf_daily
    downside_std = excess[excess < 0].std()
    return 0.0 if downside_std == 0 else float((excess.mean() / downside_std) * math.sqrt(252))


def _annualized_return(daily_rets: pd.Series) -> float:
    n = len(daily_rets)
    if n == 0:
        return 0.0
    total = float((1 + daily_rets).prod())
    return float(total ** (252 / n) - 1)


def _detect_regime(closes: pd.Series) -> str:
    """
    Classify the regime of the training window.
    Combines trend direction with realized volatility level.
    """
    if len(closes) < 40:
        return "unknown"
    rets = closes.pct_change().dropna()
    ret_total = float(closes.iloc[-1] / closes.iloc[0]) - 1
    vol_ann = float(rets.std()) * math.sqrt(252)
    bull = ret_total > 0.02
    high_vol = vol_ann > 0.22
    return f"{'bull' if bull else 'bear'}_{'high' if high_vol else 'low'}_vol"


# ── Position simulation ──────────────────────────────────────────────────

def _simulate_pnl(
    probs: np.ndarray,
    daily_rets: np.ndarray,
    realized_vol: np.ndarray,
    cost_bps: float,
    target_vol: float,
) -> pd.Series:
    """
    Convert ML probability stream into daily P&L.

    Sizing:  position = signal_strength × vol_scalar
             signal_strength = (prob - 0.5) × 2  ∈ [-1, +1]
             vol_scalar = min(1, target_vol / realized_vol_annualized)

    Cost:    deducted on position changes (round-trip bps split equally
             across entry and exit).
    """
    n = len(probs)
    positions = np.zeros(n)
    cost_per_unit = cost_bps / 10_000

    for i in range(n):
        strength = float(probs[i] - 0.5) * 2.0       # [-1, +1]
        vol = max(float(realized_vol[i]), 0.05)       # floor at 5% ann to avoid div-zero
        vol_scalar = min(1.0, target_vol / vol)
        positions[i] = float(np.clip(strength * vol_scalar, -1.0, 1.0))

    pnl = np.zeros(n)
    for i in range(1, n):
        pnl[i] = positions[i - 1] * daily_rets[i]
        turnover = abs(positions[i] - positions[i - 1])
        pnl[i] -= turnover * cost_per_unit

    return pd.Series(pnl)


# ── Single window runner ─────────────────────────────────────────────────

def _run_window(
    feature_df: pd.DataFrame,
    train_end: int,
    test_end: int,
    config: WalkForwardConfig,
    window_idx: int,
) -> Optional[WindowResult]:
    """
    Train on feature_df[:train_end - embargo], predict on
    [train_end + embargo : test_end].

    Purged walk-forward (López de Prado 2018):
      embargo_days rows are removed from the end of the training set and the
      start of the test set to prevent label-formation overlap and feature
      autocorrelation from leaking across the boundary.

    Calibration (Platt scaling):
      The last 15% of the training set is held out as a calibration fold.
      The ensemble is trained on the remaining 85%, then its probabilities are
      mapped to calibrated values via sigmoid regression on the calibration fold.
      This ensures position sizes (which scale linearly with probability) are
      correct in magnitude, not just rank.
    """
    e = config.embargo_days
    effective_train_end  = max(0, train_end - e)
    effective_test_start = min(len(feature_df), train_end + e)

    train_df = feature_df.iloc[:effective_train_end]
    test_df  = feature_df.iloc[effective_test_start:test_end]

    if len(train_df) < 80 or len(test_df) < 5:
        return None

    feature_cols = [c for c in feature_df.columns if c not in _META]
    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df["Target"]
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df["Target"]

    # Split training into fit (85%) + calibration (15%) sets.
    # Platt scaling (sigmoid) is used rather than isotonic regression because
    # the calibration set is often small (~75 rows); isotonic can overfit.
    cal_split = int(len(X_train) * 0.85)
    X_fit, X_cal = X_train.iloc[:cal_split], X_train.iloc[cal_split:]
    y_fit, y_cal = y_train.iloc[:cal_split], y_train.iloc[cal_split:]

    try:
        model = build_ensemble()
        model.fit(X_fit, y_fit)

        raw_probs = model.predict_proba(X_test)[:, 1]

        # Platt scaling: fit a logistic regression that maps the model's raw
        # probability outputs to calibrated probabilities using the held-out
        # calibration fold.  This corrects systematic over/under-confidence in
        # the ensemble without depending on any sklearn version-specific API.
        if len(X_cal) >= 20 and len(y_cal.unique()) > 1:
            cal_raw = model.predict_proba(X_cal)[:, 1].reshape(-1, 1)
            platt = LogisticRegression(C=1.0, max_iter=300, random_state=42)
            platt.fit(cal_raw, y_cal)
            probs = platt.predict_proba(raw_probs.reshape(-1, 1))[:, 1]
        else:
            probs = raw_probs

        preds = (probs >= 0.5).astype(int)
    except Exception as exc:
        logger.warning("Window %d fit failed: %s", window_idx, exc)
        return None

    hit_rate = float((preds == y_test.values).mean())

    # IC vs continuous returns (not the filtered binary label)
    actual_rets = test_df["Target_Return"]
    ic = _spearman_ic(pd.Series(probs, index=test_df.index), actual_rets)

    # Daily P&L simulation
    closes = feature_df["Close"]
    all_daily = closes.pct_change().fillna(0)
    realized_vol = (
        all_daily.rolling(20).std().fillna(0) * math.sqrt(252)
    )
    test_daily   = all_daily.iloc[train_end:test_end].values
    test_vol     = realized_vol.iloc[train_end:test_end].values

    pnl = _simulate_pnl(probs, test_daily, test_vol, config.cost_rt_bps, config.target_vol)
    net_ret = float(pnl.sum())

    test_closes = test_df["Close"]
    bm_ret = float(test_closes.iloc[-1] / test_closes.iloc[0]) - 1

    regime = _detect_regime(train_df["Close"])

    return WindowResult(
        window_idx=window_idx,
        train_start=str(feature_df.index[0].date()),
        train_end=str(feature_df.index[effective_train_end - 1].date()),
        test_start=str(feature_df.index[effective_test_start].date()),
        test_end=str(feature_df.index[min(test_end - 1, len(feature_df) - 1)].date()),
        ic=round(ic, 4) if not math.isnan(ic) else 0.0,
        hit_rate=round(hit_rate, 4),
        net_return=round(net_ret, 4),
        benchmark_return=round(bm_ret, 4),
        n_signals=len(test_df),
        regime=regime,
    )


# ── Public: walk-forward backtest ────────────────────────────────────────

def run_walk_forward_backtest(
    ticker: str,
    price_df: pd.DataFrame,
    insider_df: Optional[pd.DataFrame] = None,
    config: Optional[WalkForwardConfig] = None,
) -> BacktestResult:
    """
    Run a full walk-forward backtest on price_df.

    Requires at least ~3 years of daily price data (TRAIN_DAYS + TEST_DAYS +
    rolling-window warmup).  Returns a BacktestResult with per-window
    metrics, aggregate statistics, regime breakdown, and signal decay curve.
    """
    if config is None:
        config = WalkForwardConfig()

    result = BacktestResult(ticker=ticker, config=config)

    if price_df is None or len(price_df) < MIN_TOTAL_ROWS:
        result.insufficient_data = True
        result.insufficient_reason = (
            f"Need at least {MIN_TOTAL_ROWS} trading days (~3 years) of price data; "
            f"got {len(price_df) if price_df is not None else 0}."
        )
        return result

    # Build full feature matrix once
    try:
        fm = build_feature_matrix(
            price_df, insider_df, target_horizon=config.target_horizon
        )
    except Exception as exc:
        result.insufficient_data = True
        result.insufficient_reason = f"Feature matrix build failed: {exc}"
        return result

    if len(fm) < config.train_days + config.test_days:
        result.insufficient_data = True
        result.insufficient_reason = (
            f"After rolling-window warmup only {len(fm)} rows remain "
            f"(need {config.train_days + config.test_days})."
        )
        return result

    # Walk-forward loop
    windows: List[WindowResult] = []
    idx = config.train_days
    win_num = 0
    while idx + config.test_days <= len(fm):
        w = _run_window(fm, idx, idx + config.test_days, config, win_num)
        if w is not None:
            windows.append(w)
        idx += config.step_days
        win_num += 1

    if not windows:
        result.insufficient_data = True
        result.insufficient_reason = "No walk-forward windows completed successfully."
        return result

    result.windows = windows

    # ── Aggregate metrics ──────────────────────────────────────────────
    ics = [w.ic for w in windows if not math.isnan(w.ic)]
    result.mean_ic   = round(float(np.mean(ics)), 4) if ics else 0.0
    result.icir      = round(float(np.mean(ics) / (np.std(ics) + 1e-9)), 4) if ics else 0.0
    result.hit_rate  = round(float(np.mean([w.hit_rate for w in windows])), 4)

    # Collect window net returns for aggregate stats
    all_pnl = pd.Series(dtype=float)

    net_rets = pd.Series([w.net_return for w in windows])
    bm_rets  = pd.Series([w.benchmark_return for w in windows])
    n_windows = len(windows)
    periods_per_year = 252 / max(config.test_days, 1)

    result.annualized_return = round(
        float((1 + net_rets.mean()) ** periods_per_year - 1), 4
    )
    result.annualized_vol = round(
        float(net_rets.std() * math.sqrt(periods_per_year)), 4
    )
    result.sharpe  = round(_annualized_sharpe(net_rets), 4)
    result.sortino = round(_annualized_sortino(net_rets), 4)

    equity = (1 + net_rets).cumprod()
    result.max_drawdown = round(_max_drawdown(equity), 4)
    result.calmar = round(
        result.annualized_return / result.max_drawdown
        if result.max_drawdown > 0 else 0.0, 4
    )

    result.benchmark_ann_return = round(
        float((1 + bm_rets.mean()) ** periods_per_year - 1), 4
    )
    result.benchmark_sharpe = round(_annualized_sharpe(bm_rets), 4)

    # ── Regime breakdown ───────────────────────────────────────────────
    regimes = set(w.regime for w in windows)
    for reg in regimes:
        reg_windows = [w for w in windows if w.regime == reg]
        reg_ics = [w.ic for w in reg_windows if not math.isnan(w.ic)]
        reg_rets = pd.Series([w.net_return for w in reg_windows])
        result.regime_ic[reg]    = round(float(np.mean(reg_ics)), 4) if reg_ics else 0.0
        result.regime_sharpe[reg] = round(_annualized_sharpe(reg_rets), 4)

    # ── Signal decay curve ─────────────────────────────────────────────
    result.decay_ic = _signal_decay(fm, config)

    return result


def _signal_decay(fm: pd.DataFrame, config: WalkForwardConfig) -> Dict[int, float]:
    """
    Train on the first 70% of data; measure IC at each forward horizon
    on the remaining 30%.  Shows how quickly the signal loses predictive power.
    """
    decay: Dict[int, float] = {}
    split = int(len(fm) * 0.70)
    train_df = fm.iloc[:split]
    test_df  = fm.iloc[split:]

    if len(train_df) < 60 or len(test_df) < 10:
        return decay

    feature_cols = [c for c in fm.columns if c not in _META]
    try:
        model = build_ensemble()
        model.fit(train_df[feature_cols].fillna(0), train_df["Target"])
        probs = model.predict_proba(test_df[feature_cols].fillna(0))[:, 1]
        sig   = pd.Series(probs, index=test_df.index)
    except Exception:
        return decay

    closes = fm["Close"]
    for h in DECAY_HORIZONS:
        fwd_ret = (closes.shift(-h) / closes - 1).reindex(test_df.index)
        ic = _spearman_ic(sig, fwd_ret)
        decay[h] = round(float(ic), 4) if not math.isnan(ic) else 0.0

    return decay


# ── Report formatter ────────────────────────────────────────────────────

def format_backtest_report(r: BacktestResult) -> str:
    """Plain-text backtest summary for API / console output."""
    if r.insufficient_data:
        return f"BACKTEST UNAVAILABLE — {r.insufficient_reason}"

    lines = [
        "=" * 68,
        f"  WALK-FORWARD BACKTEST REPORT — {r.ticker}",
        f"  {len(r.windows)} windows  |  "
        f"{r.config.train_days}d train / {r.config.test_days}d test  |  "
        f"{r.config.embargo_days}d embargo  |  "
        f"{r.config.cost_rt_bps}bps round-trip cost  |  Platt-calibrated",
        "=" * 68,
        "",
        "  ── SIGNAL QUALITY ──────────────────────────────────────────",
        f"  Mean IC:         {r.mean_ic:+.4f}   "
        f"(>0.05 = useful; >0.10 = good; 0 = coin-flip)",
        f"  ICIR:            {r.icir:+.4f}   "
        f"(IC / std(IC); >0.5 = consistent)",
        f"  Hit rate:        {r.hit_rate*100:.1f}%      "
        f"(directional accuracy; 50% = random)",
        "",
        "  ── NET-OF-COST STRATEGY PERFORMANCE ────────────────────────",
        f"  Annualised return: {r.annualized_return*100:+.1f}%",
        f"  Annualised vol:    {r.annualized_vol*100:.1f}%",
        f"  Sharpe ratio:      {r.sharpe:+.2f}   "
        f"(>1.0 = good; >2.0 = excellent; <0 = lose money)",
        f"  Sortino ratio:     {r.sortino:+.2f}",
        f"  Max drawdown:      {r.max_drawdown*100:.1f}%",
        f"  Calmar ratio:      {r.calmar:+.2f}   (ann.return / max.drawdown)",
        "",
        "  ── VS. BUY-AND-HOLD BENCHMARK ──────────────────────────────",
        f"  Benchmark ann. return: {r.benchmark_ann_return*100:+.1f}%",
        f"  Benchmark Sharpe:      {r.benchmark_sharpe:+.2f}",
        f"  Strategy alpha:        "
        f"{(r.annualized_return - r.benchmark_ann_return)*100:+.1f}%",
        "",
        "  ── SIGNAL DECAY (IC at each forward horizon) ────────────────",
    ]

    if r.decay_ic:
        for h, ic in sorted(r.decay_ic.items()):
            bar = "█" * max(0, int(abs(ic) * 40))
            sign = "+" if ic >= 0 else "-"
            lines.append(f"  {h:>2}d  {sign}{abs(ic):.4f}  {bar}")
        lines.append("  (IC should decay toward 0 at long horizons;")
        lines.append("   if it stays high, the model may be overfitting)")

    lines.append("")
    lines.append("  ── REGIME BREAKDOWN ─────────────────────────────────────")
    for reg, ic in sorted(r.regime_ic.items()):
        sharpe = r.regime_sharpe.get(reg, 0.0)
        lines.append(f"  {reg:<30}  IC {ic:+.4f}  Sharpe {sharpe:+.2f}")

    lines.append("")
    lines.append("  ── PER-WINDOW SUMMARY ───────────────────────────────────")
    lines.append(f"  {'#':<3} {'Test period':<22} {'IC':>7} {'Hit%':>6} "
                 f"{'NetRet':>8} {'BM Ret':>8}  Regime")
    lines.append("  " + "-" * 64)
    for w in r.windows:
        lines.append(
            f"  {w.window_idx:<3} {w.test_start} – {w.test_end}  "
            f"{w.ic:+.4f}  {w.hit_rate*100:5.1f}%  "
            f"{w.net_return*100:+7.2f}%  {w.benchmark_return*100:+7.2f}%  "
            f"{w.regime}"
        )

    lines += [
        "",
        "  ⚠ Educational only. Past backtest performance does not",
        "    guarantee future returns. No slippage or market impact modeled.",
        "=" * 68,
    ]
    return "\n".join(lines)
