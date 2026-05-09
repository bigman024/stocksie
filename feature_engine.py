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

    # ── Moving averages (stored as price ratios for stationarity) ────
    # Raw SMA/EMA levels are non-stationary; Close/MA ratio is stationary
    # and captures the same information (distance from trend) without
    # regime dependency across different price eras.
    for window in (5, 10, 20, 50, 200):
        sma = df["Close"].rolling(window).mean()
        ema = df["Close"].ewm(span=window, adjust=False).mean()
        df[f"SMA_{window}"] = sma          # kept for charting / GUI display
        df[f"EMA_{window}"] = ema          # kept for charting / GUI display
        df[f"SMA_{window}_ratio"] = df["Close"] / sma   # ML feature (stationary)
        df[f"EMA_{window}_ratio"] = df["Close"] / ema   # ML feature (stationary)

    # Cross-MA ratios: short/long MA momentum (stationary, regime-independent)
    df["SMA_5_20_ratio"]  = df["SMA_5"]  / df["SMA_20"]
    df["SMA_20_200_ratio"] = df["SMA_20"] / df["SMA_200"]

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
    # Raw cumulative OBV is non-stationary (depends on dataset start date).
    # We keep it for reference but add a rolling z-score which is stationary
    # and measures whether accumulation/distribution is unusual vs recent norm.
    direction = np.where(df["Close"] > df["Close"].shift(), 1,
                np.where(df["Close"] < df["Close"].shift(), -1, 0))
    raw_obv = (df["Volume"] * direction).cumsum()
    df["OBV"] = raw_obv   # kept for charting
    obv_mean = raw_obv.rolling(20).mean()
    obv_std  = raw_obv.rolling(20).std().replace(0, np.nan)
    df["OBV_zscore"] = (raw_obv - obv_mean) / obv_std  # ML feature (stationary)

    # ── Returns / volatility ─────────────────────────────────────────
    df["Return_1d"]  = df["Close"].pct_change()
    df["Return_5d"]  = df["Close"].pct_change(5)
    df["Return_20d"] = df["Close"].pct_change(20)
    df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # ── Volume features ──────────────────────────────────────────────
    df["Volume_SMA_20"]  = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"]   = df["Volume"] / (df["Volume_SMA_20"] + 1)

    # ── Price momentum ───────────────────────────────────────────────
    # Momentum_10 as a raw price difference is non-stationary; ROC_10 (pct
    # change) carries the same signal stationarily and is preferred for ML.
    df["ROC_10"] = df["Close"].pct_change(10) * 100

    # ── ADX (Average Directional Index) — trend strength ─────────────
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"]  - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    dm_p = (df["High"] - df["High"].shift()).clip(lower=0).copy()
    dm_m = (df["Low"].shift() - df["Low"]).clip(lower=0).copy()
    dm_p[dm_p < dm_m] = 0.0
    dm_m[dm_m < dm_p] = 0.0
    _atr = tr.ewm(alpha=1/14, adjust=False).mean()
    di_p = 100 * dm_p.ewm(alpha=1/14, adjust=False).mean() / (_atr + 1e-9)
    di_m = 100 * dm_m.ewm(alpha=1/14, adjust=False).mean() / (_atr + 1e-9)
    dx   = 100 * (di_p - di_m).abs() / (di_p + di_m + 1e-9)
    df["ADX_14"]   = dx.ewm(alpha=1/14, adjust=False).mean()
    df["DI_plus"]  = di_p
    df["DI_minus"] = di_m

    # ── Williams %R ───────────────────────────────────────────────────
    h14 = df["High"].rolling(14).max()
    l14 = df["Low"].rolling(14).min()
    df["Williams_R"] = -100 * (h14 - df["Close"]) / (h14 - l14 + 1e-9)

    # ── CCI (Commodity Channel Index) ─────────────────────────────────
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    df["CCI_20"] = (tp - sma_tp) / (0.015 * mad + 1e-9)

    # ── Shorter-term ROC (1d, 3d) for momentum acceleration ──────────
    df["ROC_1d"] = df["Close"].pct_change(1) * 100
    df["ROC_3d"] = df["Close"].pct_change(3) * 100

    # ── Documented high-IC momentum factors ──────────────────────────
    df = _add_momentum_factors(df)

    logger.info("Added %d technical-indicator columns", df.shape[1] - 5)
    return df


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _add_momentum_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the three highest-IC documented equity momentum factors.

    All three are absent from standard OHLCV indicator libraries but have
    Spearman IC of 0.04-0.08 at monthly horizons (academic literature):

    1. 12-1 Month Momentum (Jegadeesh & Titman 1993)
       Formula: Close[t-21] / Close[t-252] - 1
       The last month (t to t-21) is deliberately excluded because the 1-month
       horizon exhibits short-term REVERSAL (opposite sign), which contaminates
       the 12-month momentum signal. Including it reduces IC by ~0.2-0.3 Sharpe.

    2. 52-Week High Proximity (George & Hwang 2004)
       Formula: Close[t] / max(Close[t-252 : t])
       Investors anchor to the 52-week high as a psychological reference.
       Stocks near their high tend to underreact to positive news → outperform.
       IC comparable to 12-1 momentum; not explained by industry momentum.

    3. Volatility-Normalized Momentum (Blitz, Pang & van Vliet 2011 /
       Barroso & Santa-Clara 2015)
       Formula: MOM_12_1 / realized_vol_126d_annualized
       Converts raw momentum to risk-adjusted momentum (Sharpe of look-back).
       15-20% higher IC than raw 12-1; more stable through vol spikes.

    Additional derived factors:
    4. 6-1 Month Momentum — shorter-term trend (complement to 12-1)
    5. Momentum Acceleration — 12m minus 6m (is the trend strengthening?)
    6. Volume-Price Momentum Oscillator — ROC weighted by relative volume
    7. RSI Rate-of-Change — captures RSI trend, not just level
    """
    closes = df["Close"]
    daily_ret = closes.pct_change()

    # ── 1. 12-1 Month Momentum ────────────────────────────────────────
    # Requires 252 trading days of history; NaN rows dropped by build_feature_matrix
    df["Mom_12_1"] = closes.shift(21) / closes.shift(252) - 1

    # ── 2. 6-1 Month Momentum ────────────────────────────────────────
    df["Mom_6_1"]  = closes.shift(21) / closes.shift(126) - 1

    # ── 3. Momentum Acceleration (is the trend speeding up or fading?) ─
    df["Mom_Accel"] = df["Mom_12_1"] - df["Mom_6_1"]

    # ── 4. 52-Week High Proximity ─────────────────────────────────────
    high_52w = closes.rolling(252, min_periods=126).max()
    df["Prox_52W_High"] = closes / (high_52w + 1e-9)

    # ── 5. Volatility-Normalized Momentum ────────────────────────────
    # 126-day realized vol (annualized) — 6 months, Blitz et al. standard
    vol_126 = daily_ret.rolling(126, min_periods=63).std() * np.sqrt(252)
    df["Vol_Norm_Mom"] = df["Mom_12_1"] / (vol_126 + 1e-9)

    # ── 6. Volume-Price Momentum Oscillator ───────────────────────────
    # Price momentum weighted by relative volume — conviction signal.
    # A strong price move on above-average volume carries more information.
    df["VPMO"] = df["ROC_10"] * df["Volume_Ratio"]

    # ── 7. RSI Rate-of-Change ─────────────────────────────────────────
    # Captures whether RSI is rising or falling — trend of trend.
    df["RSI_ROC_5"] = df["RSI_14"].diff(5)

    return df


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
        # Exclude awards/grants — RSU/option grants are mandatory disclosures
        # with no discretionary information content for price prediction.
        if any(k in txt for k in ("award", "grant", "option exercise", "conv")):
            return "OTHER"
        if any(k in txt for k in ("purchase", "buy", "acquisition")):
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
#  Fundamental quality signals  (Piotroski, Novy-Marx, Accruals, etc.)
# =====================================================================

def add_fundamental_quality_signals(
    df: pd.DataFrame,
    info_dict: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Broadcast fundamental quality signals across the price time series.

    Fundamentals are quarterly point-in-time values; broadcasting them as
    constants is standard quant practice for incorporating them into a
    daily ML feature matrix (they update each earnings cycle).

    Signals computed (all added as constant columns):

    Piotroski F-Score proxy (0–8):
        Simplified from Piotroski (2000).  Full 9-point score needs two
        consecutive years of financial statements; here we use 8 signals
        derivable from Yahoo Finance's `info` dict:
        1. ROA > 0                   (profitability signal)
        2. Operating CF > 0          (cash generation)
        3. Accruals quality          (CFO > Net Income → real earnings)
        4. Low leverage              (D/E < 1.0 → financial health)
        5. Good liquidity            (Current Ratio > 1.5)
        6. Positive gross margin     (> 15% → pricing power)
        7. Positive ROE              (> 8% → capital efficiency)
        8. Positive revenue growth   (> 0 → business momentum)

    Gross Profitability (Novy-Marx 2013):
        (Gross Profit) / Total Assets ≈ grossMargins × totalRevenue / estAssets
        IC 0.04–0.08 at monthly horizons — strongest documented quality signal.

    Accruals Ratio (Sloan 1996):
        (Net Income - Operating CF) / Revenue
        Low / negative accruals = high-quality earnings driven by cash, not
        accounting adjustments.  Strong negative accruals = bullish.

    Quality Composite (0–1):
        Normalised blend of Piotroski proxy + gross profitability rank.
    """
    df = df.copy()

    if not info_dict:
        # No fundamentals available — fill zeros so feature matrix stays consistent
        for col in (
            "piotroski_score", "gross_profitability", "accruals_ratio",
            "quality_composite", "roa_signal", "roe_signal",
            "leverage_inv", "current_ratio_signal",
        ):
            df[col] = 0.0
        return df

    def _f(key: str, default: float = 0.0) -> float:
        v = info_dict.get(key)
        try:
            x = float(v)
            return x if (x == x and abs(x) < 1e12) else default  # nan / inf guard
        except (TypeError, ValueError):
            return default

    roa          = _f("returnOnAssets")
    roe          = _f("returnOnEquity")
    ocf          = _f("operatingCashflow")
    fcf          = _f("freeCashflow")
    net_margin   = _f("profitMargins")
    gross_margin = _f("grossMargins")
    revenue      = _f("totalRevenue")
    de_ratio     = _f("debtToEquity")
    cur_ratio    = _f("currentRatio")
    rev_growth   = _f("revenueGrowth")
    total_debt   = _f("totalDebt")
    book_ps      = _f("bookValue")         # book value per share
    shares       = _f("sharesOutstanding")
    market_cap   = _f("marketCap")
    ebitda       = _f("ebitda")

    # Estimated total assets = book equity + total debt (rough but directionally correct)
    book_equity = book_ps * shares if book_ps > 0 and shares > 0 else 0.0
    est_assets  = max(book_equity + total_debt, revenue * 0.5, 1.0)

    # ── 1. Piotroski F-Score proxy (8-signal version) ──────────────────
    p1 = 1 if roa > 0 else 0
    p2 = 1 if ocf > 0 else 0
    # Accruals quality: operating CF > net income (Sloan accruals check)
    net_income = net_margin * revenue if revenue > 0 else 0.0
    p3 = 1 if (ocf > net_income and net_income != 0) or (ocf > 0 and net_income <= 0) else 0
    # Leverage: D/E < 1.0 (or no debt info → give benefit of doubt = 1)
    p4 = 1 if (de_ratio > 0 and de_ratio < 1.0) or de_ratio == 0.0 else 0
    # Liquidity: current ratio > 1.5
    p5 = 1 if cur_ratio >= 1.5 else 0
    # Gross margin: decent pricing power threshold
    p6 = 1 if gross_margin > 0.15 else 0
    # ROE: capital efficiency
    p7 = 1 if roe > 0.08 else 0
    # Revenue growth positive
    p8 = 1 if rev_growth > 0 else 0

    piotroski = p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8

    # ── 2. Gross Profitability (Novy-Marx 2013) ────────────────────────
    gross_profit   = gross_margin * revenue if revenue > 0 else 0.0
    gross_prof_roa = gross_profit / est_assets if est_assets > 0 else 0.0

    # ── 3. Accruals Ratio (Sloan 1996) ────────────────────────────────
    # Negative = earnings are backed by cash (bullish quality signal)
    if revenue > 0:
        accruals_ratio = (net_income - ocf) / revenue
    else:
        accruals_ratio = 0.0
    # Clip extreme outliers
    accruals_ratio = float(np.clip(accruals_ratio, -2.0, 2.0))

    # ── 4. Quality composite (0–1) ─────────────────────────────────────
    piotroski_norm = piotroski / 8.0
    # Gross profitability: typical range 0–0.5; clip/normalise to 0–1
    gp_norm = float(np.clip(gross_prof_roa / 0.5, 0.0, 1.0))
    # Accruals: lower is better; convert to 0–1 where 1 = best
    accruals_norm = float(np.clip(1.0 - (accruals_ratio + 2.0) / 4.0, 0.0, 1.0))
    quality_composite = 0.45 * piotroski_norm + 0.35 * gp_norm + 0.20 * accruals_norm

    # ── 5. Individual factor signals for ML features ───────────────────
    # Clamp to reasonable ranges; these become ML features directly.
    roa_signal     = float(np.clip(roa, -0.5, 0.5))
    roe_signal     = float(np.clip(roe, -1.0, 1.0))
    leverage_inv   = float(np.clip(1.0 / (de_ratio + 1.0), 0.0, 1.0))  # high = low leverage
    cr_signal      = float(np.clip(cur_ratio / 5.0, 0.0, 1.0))         # normalised 0–1

    # Broadcast all as constants across the time series
    df["piotroski_score"]      = float(piotroski)
    df["gross_profitability"]  = float(gross_prof_roa)
    df["accruals_ratio"]       = float(accruals_ratio)
    df["quality_composite"]    = float(quality_composite)
    df["roa_signal"]           = roa_signal
    df["roe_signal"]           = roe_signal
    df["leverage_inv"]         = leverage_inv
    df["current_ratio_signal"] = cr_signal

    logger.info(
        "Fundamental signals added: Piotroski=%d/8  GrossProfRoA=%.3f  Accruals=%.3f  QualityComposite=%.2f",
        piotroski, gross_prof_roa, accruals_ratio, quality_composite,
    )
    return df


# =====================================================================
#  Macro time-series features  (FRED, CoinGecko, Frankfurter, BLS)
# =====================================================================

# Default zero-fill columns so the feature matrix shape stays consistent
# when the macro APIs are unreachable or API keys are not configured.
_MACRO_DEFAULT_COLS = (
    "fed_funds_rate", "yield_spread_10y2y", "vix", "cpi_yoy", "unemployment_rate",
    "btc_return_1d", "btc_return_7d",
    "usd_strength", "fx_jpy", "fx_gbp",
    "bls_nonfarm_payrolls", "bls_avg_hourly_earnings",
    "yield_curve_inverted", "vix_high", "vix_extreme", "crypto_risk_on",
)


def add_macro_time_series_features(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Merge macro time-series features onto the price DataFrame by date.

    When macro_df is provided (built via api_integrations.build_macro_time_series),
    each column is aligned to the price index via forward-fill so every trading day
    carries the most recently published macro value.

    Derived binary regime flags are also added:
        yield_curve_inverted  — 1 when 10Y-2Y spread < 0 (recession warning)
        vix_high              — 1 when VIX > 25 (elevated fear)
        vix_extreme           — 1 when VIX > 35 (panic / crisis)
        crypto_risk_on        — 1 when BTC 7-day return > 5% (risk appetite on)

    All columns are zero-filled when macro_df is empty or None.
    """
    df = df.copy()

    if macro_df is None or macro_df.empty:
        for col in _MACRO_DEFAULT_COLS:
            df[col] = 0.0
        return df

    # Align macro series to the price DatetimeIndex via ffill
    macro_aligned = macro_df.reindex(df.index, method="ffill").bfill()

    for col in macro_aligned.columns:
        df[col] = macro_aligned[col].to_numpy()

    # Zero-fill any columns that were not returned by the API
    for col in _MACRO_DEFAULT_COLS:
        if col not in df.columns:
            df[col] = 0.0

    df[list(_MACRO_DEFAULT_COLS)] = df[list(_MACRO_DEFAULT_COLS)].fillna(0.0)

    # Derived regime flags
    if "yield_spread_10y2y" in df.columns:
        df["yield_curve_inverted"] = (df["yield_spread_10y2y"] < 0).astype(float)
    if "vix" in df.columns:
        df["vix_high"] = (df["vix"] > 25).astype(float)
        df["vix_extreme"] = (df["vix"] > 35).astype(float)
    if "btc_return_7d" in df.columns:
        df["crypto_risk_on"] = (df["btc_return_7d"] > 0.05).astype(float)

    logger.info("Macro time-series features merged: %d columns", len(macro_aligned.columns))
    return df


# =====================================================================
#  Public helper — build the full feature matrix
# =====================================================================

def build_feature_matrix(
    price_df: pd.DataFrame,
    insider_df: Optional[pd.DataFrame] = None,
    target_horizon: int = 5,
    min_move_pct: float = 0.3,
    fundamentals_dict: Optional[dict] = None,
    include_macro: bool = True,
) -> pd.DataFrame:
    """
    End-to-end pipeline: tech indicators ➜ insider signals ➜ macro features ➜ target.

    Parameters
    ----------
    target_horizon : int
        Number of trading days ahead for the binary target.
    min_move_pct : float
        Minimum absolute return (in %) required to label a row as 1 or 0.
        Rows where abs(future_return) < min_move_pct are dropped to avoid
        training on noise — a 0.01% up-day is not a meaningful bullish signal.
        Default 0.3% (~1 ATR-day for a typical mid-cap stock).
    include_macro : bool
        When True (default), fetch and merge macro time-series features from
        FRED, CoinGecko, Frankfurter, and BLS.  Set False to skip external
        API calls (e.g. for fast backtests or offline use).
    """
    df = add_technical_indicators(price_df)
    df = add_insider_signals(df, insider_df)
    df = add_fundamental_quality_signals(df, fundamentals_dict)

    # ── Macro time-series features (multi-API) ────────────────────────
    if include_macro:
        try:
            from api_integrations import build_macro_time_series
            start = price_df.index.min().strftime("%Y-%m-%d")
            end = price_df.index.max().strftime("%Y-%m-%d")
            macro_df = build_macro_time_series(start, end)
            df = add_macro_time_series_features(df, macro_df)
        except Exception as exc:
            logger.warning("Macro features skipped (API unavailable): %s", exc)
            df = add_macro_time_series_features(df, None)
    else:
        df = add_macro_time_series_features(df, None)

    # Drop raw price-level SMA/EMA columns from the ML feature set.
    # The ratio versions (SMA_N_ratio, EMA_N_ratio) added in
    # add_technical_indicators are stationary; the raw levels are not.
    price_level_cols = (
        [f"SMA_{w}" for w in (5, 10, 20, 50, 200)]
        + [f"EMA_{w}" for w in (5, 10, 20, 50, 200)]
        + ["BB_upper", "BB_lower", "OBV"]
    )
    df.drop(columns=[c for c in price_level_cols if c in df.columns], inplace=True)

    # Magnitude-filtered binary target.
    # Requiring a minimum move removes ambiguous near-flat days whose labels
    # are dominated by bid-ask noise, not genuine directional information.
    future_return = df["Close"].shift(-target_horizon) / df["Close"] - 1
    df["Target_Return"] = future_return
    min_move = min_move_pct / 100.0
    df["Target"] = np.where(
        future_return >  min_move, 1,
        np.where(future_return < -min_move, 0, np.nan),
    )

    # Drop rows with NaN from rolling windows, look-ahead, or flat-return filter
    df.dropna(inplace=True)
    df["Target"] = df["Target"].astype(int)
    logger.info(
        "Final feature matrix: %d rows × %d cols (min_move=%.2f%%)",
        *df.shape, min_move_pct,
    )
    return df
