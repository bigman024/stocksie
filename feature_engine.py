"""
feature_engine.py — Technical-indicator and insider-signal feature engineering.

Generates ~30+ features from raw OHLCV data and insider-trading filings,
then returns a single merged DataFrame ready for ML training / inference.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =====================================================================
#  Technical indicators
# =====================================================================

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add a broad set of technical indicators to an OHLCV DataFrame."""
    df = df.copy()

    # ── Moving averages ──────────────────────────────────────────────
    for window in (5, 10, 20, 50, 200):
        df[f"SMA_{window}"] = df["Close"].rolling(window).mean()
        df[f"EMA_{window}"] = df["Close"].ewm(span=window, adjust=False).mean()

    # ── Bollinger Bands (20-day, 2σ) ─────────────────────────────────
    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_upper"] = bb_mid + 2 * bb_std
    df["BB_lower"] = bb_mid - 2 * bb_std
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / bb_mid
    df["BB_pct"]   = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    # ── RSI (14-day) ─────────────────────────────────────────────────
    df["RSI_14"] = _rsi(df["Close"], 14)

    # ── MACD ─────────────────────────────────────────────────────────
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]

    # ── Stochastic %K / %D ──────────────────────────────────────────
    low14  = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    df["Stoch_K"] = 100 * (df["Close"] - low14) / (high14 - low14 + 1e-9)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # ── ATR (14-day) ─────────────────────────────────────────────────
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"]  - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean()

    # ── On-Balance Volume ────────────────────────────────────────────
    direction = np.where(df["Close"] > df["Close"].shift(), 1,
                np.where(df["Close"] < df["Close"].shift(), -1, 0))
    df["OBV"] = (df["Volume"] * direction).cumsum()

    # ── Returns / volatility ─────────────────────────────────────────
    df["Return_1d"]  = df["Close"].pct_change()
    df["Return_5d"]  = df["Close"].pct_change(5)
    df["Return_20d"] = df["Close"].pct_change(20)
    df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # ── Volume features ──────────────────────────────────────────────
    df["Volume_SMA_20"]  = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"]   = df["Volume"] / (df["Volume_SMA_20"] + 1)

    # ── Price momentum ───────────────────────────────────────────────
    df["Momentum_10"] = df["Close"] - df["Close"].shift(10)
    df["ROC_10"]      = df["Close"].pct_change(10) * 100

    logger.info("Added %d technical-indicator columns", df.shape[1] - 5)
    return df


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


# =====================================================================
#  Insider-trading signal features
# =====================================================================

def add_insider_signals(
    price_df: pd.DataFrame,
    insider_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create daily insider-activity features and merge them onto *price_df*.

    Features generated (rolling windows of 7 / 30 / 90 days):
        insider_buy_count_Xd   — # of buy transactions
        insider_sell_count_Xd  — # of sell transactions
        insider_net_Xd         — buys − sells  (positive = bullish)
        insider_buy_value_Xd   — total $ bought
        insider_sell_value_Xd  — total $ sold
        insider_sentiment_Xd   — net / total  (−1 … +1)
        insider_filing_count_Xd — raw SEC filing count
    """
    price_df = price_df.copy()

    if insider_df is None or insider_df.empty:
        logger.info("No insider data — adding zero-filled columns.")
        for win in (7, 30, 90):
            for col in (
                f"insider_buy_count_{win}d",
                f"insider_sell_count_{win}d",
                f"insider_net_{win}d",
                f"insider_buy_value_{win}d",
                f"insider_sell_value_{win}d",
                f"insider_sentiment_{win}d",
                f"insider_filing_count_{win}d",
            ):
                price_df[col] = 0.0
        return price_df

    # Classify buys vs. sells by keyword heuristics
    insider_df = insider_df.copy()
    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.dropna(subset=["date"], inplace=True)

    def _classify(row):
        txt = str(row.get("transaction_type", "")).lower()
        if any(k in txt for k in ("purchase", "buy", "acquisition", "award")):
            return "BUY"
        elif any(k in txt for k in ("sale", "sell", "dispos")):
            return "SELL"
        return "OTHER"

    insider_df["side"] = insider_df.apply(_classify, axis=1)

    # Build a daily summary table aligned to the price index
    daily = pd.DataFrame(index=price_df.index)
    daily.index.name = "date"

    for side, label in [("BUY", "buy"), ("SELL", "sell")]:
        sub = insider_df[insider_df["side"] == side].copy()
        sub.set_index("date", inplace=True)
        sub = sub[~sub.index.duplicated(keep="first")]
        counts = sub.groupby(sub.index).size().reindex(daily.index, fill_value=0)
        values = pd.to_numeric(sub.get("value", pd.Series(dtype=float)), errors="coerce")
        values = values.groupby(values.index).sum().reindex(daily.index, fill_value=0)
        daily[f"{label}_count"] = counts
        daily[f"{label}_value"] = values

    # All filings count
    insider_copy = insider_df.set_index("date")
    filing_counts = insider_copy.groupby(insider_copy.index).size().reindex(daily.index, fill_value=0)
    daily["filing_count"] = filing_counts

    # Rolling features
    for win in (7, 30, 90):
        bc = daily["buy_count"].rolling(win, min_periods=1).sum()
        sc = daily["sell_count"].rolling(win, min_periods=1).sum()
        bv = daily["buy_value"].rolling(win, min_periods=1).sum()
        sv = daily["sell_value"].rolling(win, min_periods=1).sum()
        fc = daily["filing_count"].rolling(win, min_periods=1).sum()

        price_df[f"insider_buy_count_{win}d"]  = bc.values
        price_df[f"insider_sell_count_{win}d"]  = sc.values
        price_df[f"insider_net_{win}d"]         = (bc - sc).values
        price_df[f"insider_buy_value_{win}d"]   = bv.values
        price_df[f"insider_sell_value_{win}d"]   = sv.values
        total = bc + sc + 1e-9
        price_df[f"insider_sentiment_{win}d"]   = ((bc - sc) / total).values
        price_df[f"insider_filing_count_{win}d"] = fc.values

    logger.info("Added insider-signal features for %d windows", 3)
    return price_df


# =====================================================================
#  Public helper — build the full feature matrix
# =====================================================================

def build_feature_matrix(
    price_df: pd.DataFrame,
    insider_df: Optional[pd.DataFrame] = None,
    target_horizon: int = 5,
) -> pd.DataFrame:
    """
    End-to-end pipeline: tech indicators ➜ insider signals ➜ target column.

    Parameters
    ----------
    target_horizon : int
        Number of trading days ahead for the binary target.
        Target = 1 if Close[t + horizon] > Close[t] else 0.
    """
    df = add_technical_indicators(price_df)
    df = add_insider_signals(df, insider_df)

    # Binary classification target
    future_return = df["Close"].shift(-target_horizon) / df["Close"] - 1
    df["Target"] = (future_return > 0).astype(int)

    # Price change magnitude (for regression models if desired)
    df["Target_Return"] = future_return

    # Drop rows with NaN from rolling windows / look-ahead
    df.dropna(inplace=True)
    logger.info("Final feature matrix: %d rows × %d cols", *df.shape)
    return df
