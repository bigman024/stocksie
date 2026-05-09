"""
momentum_predictor.py — ARIMA + GARCH + multi-factor momentum forecasting.

Provides run_momentum_forecast(ticker, price_df) which returns a rich dict:
  - arima: 5-day direction, point forecast, 80/95% confidence intervals
  - garch: 5-day annualised volatility forecast
  - adx: trend strength (>25 = trending)
  - momentum_score: 0-10 composite (higher = stronger momentum)
  - momentum_phase: Accelerating | Decelerating | Topping | Bottoming | Ranging
  - signals: list of human-readable momentum signal strings

All heavy imports (statsmodels, arch) are guarded so the module degrades
gracefully if the libraries are not installed.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from statsmodels.tsa.arima.model import ARIMA
    _STATSMODELS_OK = True
except ImportError:
    _STATSMODELS_OK = False
    logger.debug("statsmodels not installed — ARIMA forecasts disabled. pip install statsmodels")

try:
    from arch import arch_model
    _ARCH_OK = True
except ImportError:
    _ARCH_OK = False
    logger.debug("arch not installed — GARCH forecasts disabled. pip install arch")


# ── Indicator helpers ─────────────────────────────────────────────────────────

def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index (Wilder, 1978). Range 0-100; >25 = strong trend."""
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    dm_plus  = (high - high.shift()).clip(lower=0)
    dm_minus = (low.shift() - low).clip(lower=0)
    # Zero out when opposite DM is larger
    mask = dm_plus < dm_minus
    dm_plus[mask] = 0.0
    mask2 = dm_minus < dm_plus
    dm_minus[mask2] = 0.0

    atr_s    = tr.ewm(alpha=1/period, adjust=False).mean()
    di_plus  = 100 * dm_plus.ewm(alpha=1/period, adjust=False).mean()  / (atr_s + 1e-9)
    di_minus = 100 * dm_minus.ewm(alpha=1/period, adjust=False).mean() / (atr_s + 1e-9)
    dx       = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-9)
    adx_s    = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx_s


def _williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R. Range -100 to 0; above -20 = overbought, below -80 = oversold."""
    high_max = df["High"].rolling(period).max()
    low_min  = df["Low"].rolling(period).min()
    return -100 * (high_max - df["Close"]) / (high_max - low_min + 1e-9)


def _cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Commodity Channel Index. >+100 = strong momentum, <-100 = strong downside."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp  = typical.rolling(period).mean()
    mad     = typical.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (typical - sma_tp) / (0.015 * mad + 1e-9)


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


# ── ARIMA forecast ────────────────────────────────────────────────────────────

def _arima_forecast(close: pd.Series, steps: int = 5) -> dict:
    """
    Fit ARIMA on log-returns, forecast direction for next `steps` days.

    Returns dict with keys: direction, point_chg_pct, ci_80_low, ci_80_high,
    ci_95_low, ci_95_high, order_used, error (if failed).
    """
    default = {
        "direction": "Neutral", "point_chg_pct": 0.0,
        "ci_80_low": 0.0, "ci_80_high": 0.0,
        "ci_95_low": 0.0, "ci_95_high": 0.0,
        "order_used": None, "error": "statsmodels not installed",
    }
    if not _STATSMODELS_OK:
        return default

    try:
        log_ret = np.log(close / close.shift()).dropna()
        if len(log_ret) < 60:
            default["error"] = "Insufficient history (<60 days)"
            return default

        # Try orders from most to least complex; use first that converges.
        orders = [(2, 0, 2), (1, 0, 1), (2, 0, 0), (1, 0, 0)]
        fitted = None
        used_order = None
        for order in orders:
            try:
                m = ARIMA(log_ret.values, order=order)
                res = m.fit(method_kwargs={"warn_convergence": False})
                fitted = res
                used_order = order
                break
            except Exception:
                continue

        if fitted is None:
            default["error"] = "ARIMA fit failed for all tested orders"
            return default

        fc = fitted.get_forecast(steps=steps)
        fc_mean = fc.predicted_mean
        ci = fc.conf_int(alpha=0.20)   # 80% CI
        ci95 = fc.conf_int(alpha=0.05)  # 95% CI

        # Cumulate log-return forecast → expected price change %
        cum_log_ret = fc_mean.sum()
        pct_change  = (np.exp(cum_log_ret) - 1) * 100

        ci80_low  = (np.exp(ci[:, 0].sum()) - 1) * 100
        ci80_high = (np.exp(ci[:, 1].sum()) - 1) * 100
        ci95_low  = (np.exp(ci95[:, 0].sum()) - 1) * 100
        ci95_high = (np.exp(ci95[:, 1].sum()) - 1) * 100

        if pct_change > 0.2:
            direction = "Up"
        elif pct_change < -0.2:
            direction = "Down"
        else:
            direction = "Neutral"

        return {
            "direction": direction,
            "point_chg_pct": round(float(pct_change), 2),
            "ci_80_low": round(float(ci80_low), 2),
            "ci_80_high": round(float(ci80_high), 2),
            "ci_95_low": round(float(ci95_low), 2),
            "ci_95_high": round(float(ci95_high), 2),
            "order_used": used_order,
            "error": None,
        }
    except Exception as exc:
        default["error"] = str(exc)
        return default


# ── GARCH forecast ────────────────────────────────────────────────────────────

def _garch_forecast(close: pd.Series, steps: int = 5) -> dict:
    """
    Fit GARCH(1,1) on returns, forecast annualised volatility for next `steps` days.

    Returns dict with keys: vol_5d_annualised, vol_regime, error.
    """
    default = {
        "vol_5d_annualised": None, "vol_regime": "Unknown",
        "current_vol_annualised": None, "error": "arch not installed",
    }
    if not _ARCH_OK:
        return default

    try:
        ret_pct = close.pct_change().dropna() * 100  # arch expects percentage returns
        if len(ret_pct) < 60:
            default["error"] = "Insufficient history (<60 days)"
            return default

        am = arch_model(ret_pct, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off", show_warning=False)

        fc = res.forecast(horizon=steps, reindex=False)
        # variance forecast in pct² units; convert to annualised vol %
        var_fc   = fc.variance.values[-1]        # shape (steps,)
        vol_5d   = float(np.sqrt(var_fc.mean()) * np.sqrt(252))
        cur_var  = float(res.conditional_volatility.iloc[-1])
        cur_vol  = cur_var * np.sqrt(252)         # already in %, so annualise

        if vol_5d < 20:
            regime = "Low"
        elif vol_5d < 40:
            regime = "Normal"
        elif vol_5d < 70:
            regime = "Elevated"
        else:
            regime = "Extreme"

        return {
            "vol_5d_annualised": round(vol_5d, 1),
            "vol_regime": regime,
            "current_vol_annualised": round(float(cur_vol), 1),
            "error": None,
        }
    except Exception as exc:
        default["error"] = str(exc)
        return default


# ── Momentum score ────────────────────────────────────────────────────────────

def _momentum_score(df: pd.DataFrame) -> dict:
    """
    Composite momentum score 0-10 from 8 evidence-based signals.

    Signals (each +1 when bullish):
      1. ADX > 25            — trend is strong (Wilder)
      2. ADX trending up     — trend is strengthening
      3. Price > SMA20       — above short-term trend
      4. SMA20 > SMA50       — short > medium trend alignment
      5. RSI 40-70           — momentum zone (not reversal zone)
      6. MACD hist > 0       — short-term buying pressure
      7. Williams %R > -50   — price in upper half of range
      8. CCI > 0             — above typical-price average
      +1 bonus: Volume Ratio > 1.2 (conviction)
    """
    close = df["Close"]
    n = len(close)

    score = 0
    signals = []

    # ADX
    adx_s = _adx(df)
    adx_val = float(adx_s.dropna().iloc[-1]) if not adx_s.dropna().empty else 0.0
    if adx_val > 25:
        score += 1
        signals.append(f"ADX {adx_val:.0f} — strong trend")
    if len(adx_s.dropna()) > 5 and adx_s.dropna().iloc[-1] > adx_s.dropna().iloc[-5]:
        score += 1
        signals.append("ADX rising — trend strengthening")

    # Price vs SMAs
    if n >= 20:
        sma20 = close.rolling(20).mean().iloc[-1]
        if close.iloc[-1] > sma20:
            score += 1
            signals.append("Price above SMA20")
    if n >= 50:
        sma50 = close.rolling(50).mean().iloc[-1]
        sma20v = close.rolling(20).mean().iloc[-1]
        if sma20v > sma50:
            score += 1
            signals.append("SMA20 > SMA50 (bullish alignment)")

    # RSI momentum zone
    rsi_s = _rsi(close)
    rsi_val = float(rsi_s.dropna().iloc[-1]) if not rsi_s.dropna().empty else 50.0
    if 40 <= rsi_val <= 70:
        score += 1
        signals.append(f"RSI {rsi_val:.0f} — momentum zone")
    elif rsi_val > 70:
        signals.append(f"RSI {rsi_val:.0f} — overbought (watch for reversal)")
    else:
        signals.append(f"RSI {rsi_val:.0f} — weak / oversold")

    # MACD histogram
    if n >= 26:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        hist_val = float((macd - macd_sig).iloc[-1])
        if hist_val > 0:
            score += 1
            signals.append(f"MACD histogram positive ({hist_val:+.3f})")
        else:
            signals.append(f"MACD histogram negative ({hist_val:+.3f})")

    # Williams %R
    if n >= 14:
        wr = _williams_r(df)
        wr_val = float(wr.dropna().iloc[-1])
        if wr_val > -50:
            score += 1
            signals.append(f"Williams %R {wr_val:.0f} — upper half")
        else:
            signals.append(f"Williams %R {wr_val:.0f} — lower half")

    # CCI
    if n >= 20:
        cci_s = _cci(df)
        cci_val = float(cci_s.dropna().iloc[-1])
        if cci_val > 0:
            score += 1
            signals.append(f"CCI {cci_val:.0f} — above mean")
        else:
            signals.append(f"CCI {cci_val:.0f} — below mean")

    # Volume confirmation (bonus)
    if n >= 20 and "Volume" in df.columns:
        vol_ratio = float(df["Volume"].iloc[-1] / (df["Volume"].rolling(20).mean().iloc[-1] + 1))
        if vol_ratio > 1.2:
            score += 1
            signals.append(f"Volume {vol_ratio:.1f}x avg — conviction")

    return {"score": score, "adx": adx_val, "rsi": rsi_val, "signals": signals}


def _momentum_phase(df: pd.DataFrame, score: int) -> str:
    """
    Classify the current momentum phase using ADX, ROC, and RSI.

    Phases:
      Accelerating  — ADX rising, ROC20 > ROC10, score ≥ 7
      Decelerating  — ADX falling, RSI > 60 but declining, score 4-6
      Topping       — RSI > 70, ADX < 25, 52W proximity > 0.95
      Bottoming     — RSI < 35, ADX < 20, 20d return < -10%
      Ranging       — all else
    """
    close = df["Close"]
    n = len(close)

    adx_s = _adx(df)
    adx_vals = adx_s.dropna()
    adx_now   = float(adx_vals.iloc[-1]) if len(adx_vals) > 0 else 15.0
    adx_rising = len(adx_vals) > 5 and adx_vals.iloc[-1] > adx_vals.iloc[-5]

    rsi_s = _rsi(close)
    rsi_vals = rsi_s.dropna()
    rsi_now   = float(rsi_vals.iloc[-1]) if len(rsi_vals) > 0 else 50.0
    rsi_falling = len(rsi_vals) > 5 and rsi_vals.iloc[-1] < rsi_vals.iloc[-5]

    roc20 = float(close.pct_change(20).iloc[-1]) if n >= 20 else 0.0
    roc10 = float(close.pct_change(10).iloc[-1]) if n >= 10 else 0.0

    high_52w = float(close.rolling(min(252, n)).max().iloc[-1])
    prox_52w = float(close.iloc[-1] / (high_52w + 1e-9))

    if adx_rising and adx_now > 25 and roc20 > roc10 and score >= 7:
        return "Accelerating"
    elif rsi_now > 70 and adx_now < 30 and prox_52w > 0.93:
        return "Topping"
    elif rsi_now < 35 and adx_now < 25 and roc20 < -0.08:
        return "Bottoming"
    elif not adx_rising and rsi_now > 55 and rsi_falling:
        return "Decelerating"
    else:
        return "Ranging"


# ── Public API ────────────────────────────────────────────────────────────────

def run_momentum_forecast(ticker: str, price_df) -> dict:
    """
    Run ARIMA, GARCH, ADX, and multi-factor momentum analysis.

    Parameters
    ----------
    ticker : str
    price_df : pd.DataFrame  — OHLCV with DatetimeIndex

    Returns
    -------
    dict with keys:
        arima, garch, momentum_score, momentum_phase, adx, signals
    """
    empty = {
        "arima": {"direction": "N/A", "point_chg_pct": 0.0,
                  "ci_80_low": 0.0, "ci_80_high": 0.0,
                  "ci_95_low": 0.0, "ci_95_high": 0.0,
                  "order_used": None, "error": "No price data"},
        "garch": {"vol_5d_annualised": None, "vol_regime": "Unknown",
                  "current_vol_annualised": None, "error": "No price data"},
        "momentum_score": 0,
        "momentum_phase": "Unknown",
        "adx": 0.0,
        "signals": [],
    }

    if price_df is None or price_df.empty:
        return empty

    try:
        df = price_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df = df.dropna(subset=["Close"])

        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(set(df.columns)):
            return empty

        close = df["Close"].dropna()
        if len(close) < 30:
            return empty

        arima  = _arima_forecast(close, steps=5)
        garch  = _garch_forecast(close, steps=5)
        mom    = _momentum_score(df)
        phase  = _momentum_phase(df, mom["score"])

        return {
            "arima": arima,
            "garch": garch,
            "momentum_score": mom["score"],
            "momentum_phase": phase,
            "adx": round(mom["adx"], 1),
            "signals": mom["signals"],
        }
    except Exception as exc:
        logger.exception("run_momentum_forecast failed for %s: %s", ticker, exc)
        empty["arima"]["error"] = str(exc)
        return empty
