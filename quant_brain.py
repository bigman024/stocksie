"""
quant_brain.py — Pure-Python quantitative analysis functions for the Stock Predictor app.
No Tkinter imports. All functions return plain dicts.
"""

import os
import json
import datetime as dt

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from momentum_predictor import run_momentum_forecast
    _MOMENTUM_PREDICTOR_OK = True
except Exception:
    _MOMENTUM_PREDICTOR_OK = False
    def run_momentum_forecast(ticker, price_df): return {}

# ── Path helpers ─────────────────────────────────────────────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_DIR, "config.json")


# ── Account size persistence ─────────────────────────────────────────────────

def load_account_size() -> float:
    """Load account size from config.json. Default 5000."""
    try:
        with open(_CONFIG_PATH, "r") as f:
            return float(json.load(f).get("account_size", 5000))
    except Exception:
        return 5000.0


def save_account_size(size: float):
    """Save account size to config.json."""
    try:
        try:
            with open(_CONFIG_PATH, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
        data["account_size"] = float(size)
        with open(_CONFIG_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


# ── RSI helper ───────────────────────────────────────────────────────────────

def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ── Main quant brain ──────────────────────────────────────────────────────────

def run_quant_brain(ticker: str, price_df, info: dict) -> dict:
    """
    Returns dict with keys: statistical_edge, risk_metrics, kelly, regime, factors.
    All sections wrapped in try/except for robustness.
    """
    result = {
        "statistical_edge": _default_edge(),
        "risk_metrics": _default_risk(),
        "kelly": {"kelly_fraction": 0.0, "half_kelly": 0.0},
        "regime": {"regime": "Unknown", "description": "Could not fetch SPY data.", "momentum_favorable": False},
        "factors": _default_factors(),
        "momentum_forecast": {},
    }

    # ── Need at least minimal price data for most metrics
    df = None
    if price_df is not None and not price_df.empty and "Close" in price_df.columns:
        df = price_df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception:
                df = None

    # ── statistical_edge
    try:
        if df is not None and len(df) >= 30:
            result["statistical_edge"] = _compute_statistical_edge(df)
    except Exception:
        pass

    # ── risk_metrics
    try:
        if df is not None and len(df) >= 10:
            result["risk_metrics"] = _compute_risk_metrics(df)
    except Exception:
        pass

    # ── kelly
    try:
        edge = result["statistical_edge"]
        wr = edge.get("win_rate", 0.0)
        aw = edge.get("avg_win", 1.0) or 1.0
        al = edge.get("avg_loss", 1.0) or 1.0
        if al > 0:
            k = wr - (1 - wr) / (aw / al)
        else:
            k = 0.0
        hk = max(0.0, k / 2)
        result["kelly"] = {"kelly_fraction": round(k, 4), "half_kelly": round(hk, 4)}
    except Exception:
        pass

    # ── regime
    try:
        result["regime"] = _compute_regime()
    except Exception:
        pass

    # ── factors
    try:
        result["factors"] = _compute_factors(df, info)
    except Exception:
        pass

    # ── momentum forecast (ARIMA + GARCH + ADX)
    try:
        if _MOMENTUM_PREDICTOR_OK and price_df is not None and not price_df.empty:
            result["momentum_forecast"] = run_momentum_forecast(ticker, price_df)
    except Exception:
        pass

    return result


def _default_edge():
    return {
        "occurrences": 0, "win_rate": 0.0, "avg_win": 0.0,
        "avg_loss": 0.0, "expected_value": 0.0,
        "summary": "Insufficient data for statistical edge analysis.",
    }


def _default_risk():
    return {"sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "calmar": 0.0}


def _default_factors():
    return {
        "momentum": 5, "quality": 5, "value": 5,
        "low_vol": 5, "size": 5, "composite": 5.0,
    }


def _compute_statistical_edge(df: pd.DataFrame) -> dict:
    close = df["Close"].dropna()
    if len(close) < 30:
        return _default_edge()

    # Two years lookback
    cutoff = close.index[-1] - pd.Timedelta(days=730)
    hist = df[df.index >= cutoff].copy()
    if len(hist) < 30:
        hist = df.copy()

    rsi = _compute_rsi(close)
    vol = df.get("Volume", pd.Series(dtype=float))

    # Current conditions (use last available)
    cur_rsi = float(rsi.dropna().iloc[-1]) if not rsi.dropna().empty else 50.0
    cur_vol = float(vol.iloc[-1]) if not vol.empty else 1.0
    vol_ma20 = float(vol.rolling(20).mean().iloc[-1]) if not vol.empty and len(vol) >= 20 else cur_vol
    cur_volr = cur_vol / vol_ma20 if vol_ma20 > 0 else 1.0
    cur_chg10d = (float(close.iloc[-1]) / float(close.iloc[-11]) - 1) * 100 if len(close) > 10 else 0.0

    # Build comparable signals on historical data
    h_close = hist["Close"].dropna()
    h_rsi = _compute_rsi(h_close)
    h_vol = hist.get("Volume", pd.Series(dtype=float, index=hist.index))
    h_vol_ma20 = h_vol.rolling(20).mean()
    h_volr = h_vol / h_vol_ma20.replace(0, np.nan)
    h_chg10d = h_close.pct_change(10) * 100

    # Find similar days (exclude last 10 to allow forward return measurement)
    idx = h_close.index[:-10]
    matches = []
    for i, date in enumerate(idx):
        try:
            r = h_rsi.loc[date] if date in h_rsi.index else np.nan
            vr = h_volr.loc[date] if date in h_volr.index else np.nan
            ch = h_chg10d.loc[date] if date in h_chg10d.index else np.nan
            if np.isnan(r) or np.isnan(vr) or np.isnan(ch):
                continue
            if (abs(r - cur_rsi) <= 5 and
                    vr >= cur_volr * 0.7 and vr <= cur_volr * 1.3 and
                    abs(ch - cur_chg10d) <= 3):
                # Forward 10-day return
                pos = h_close.index.get_loc(date)
                if pos + 10 < len(h_close):
                    fwd = (h_close.iloc[pos + 10] / h_close.iloc[pos] - 1) * 100
                    matches.append(fwd)
        except Exception:
            continue

    if not matches:
        return _default_edge()

    wins = [m for m in matches if m > 0]
    losses = [abs(m) for m in matches if m <= 0]
    win_rate = len(wins) / len(matches)
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    ev = win_rate * avg_win - (1 - win_rate) * avg_loss

    summary = (
        f"Found {len(matches)} similar setups in last 2 years. "
        f"Win rate: {win_rate*100:.0f}%. "
        f"Avg win: {avg_win:.1f}%, Avg loss: {avg_loss:.1f}%. "
        f"Expected value: {ev:+.2f}% per trade."
    )
    return {
        "occurrences": len(matches),
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "expected_value": round(ev, 4),
        "summary": summary,
    }


def _compute_risk_metrics(df: pd.DataFrame) -> dict:
    close = df["Close"].dropna()
    lookback = min(252, len(close))
    close = close.iloc[-lookback:]
    rets = close.pct_change().dropna()
    if len(rets) < 5:
        return _default_risk()

    ann_ret = float(rets.mean()) * 252
    ann_vol = float(rets.std()) * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    down_rets = rets[rets < 0]
    down_vol = float(down_rets.std()) * np.sqrt(252) if len(down_rets) > 1 else ann_vol
    sortino = ann_ret / down_vol if down_vol > 0 else 0.0

    roll_max = close.cummax()
    dd = (close - roll_max) / roll_max
    max_dd = float(dd.min())  # negative number

    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0.0

    return {
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd * 100, 2),  # % (negative)
        "calmar": round(calmar, 3),
    }


def _compute_regime() -> dict:
    try:
        spy = pd.DataFrame()
        # Try Polygon/SQLite cache first (avoids yfinance rate limits)
        try:
            import sys, os
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from price_cache import get_cached_price_data
            spy = get_cached_price_data("SPY", period="3mo")
        except Exception:
            pass
        if spy.empty:
            spy = yf.download("SPY", period="3mo", progress=False, auto_adjust=True,
                              timeout=15)
        if spy.empty:
            raise ValueError("No SPY data")
        # Flatten MultiIndex if needed
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = [c[0] for c in spy.columns]
        close = spy["Close"].dropna()
        sma20 = close.rolling(20).mean().iloc[-1]
        sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else sma20
        cur = float(close.iloc[-1])
        chg20d = (cur / float(close.iloc[-21]) - 1) * 100 if len(close) > 20 else 0.0
        rets = close.pct_change().dropna().iloc[-10:]
        ann_vol = float(rets.std()) * np.sqrt(252) * 100  # %

        above_20 = cur > float(sma20)
        above_50 = cur > float(sma50)

        if ann_vol > 30:
            regime = "High Volatility"
            description = f"SPY realized vol {ann_vol:.0f}% annualized — risk-off conditions."
            favorable = False
        elif above_20 and above_50 and chg20d > 2:
            regime = "Trending Up"
            description = f"SPY above SMA20 & SMA50, +{chg20d:.1f}% over 20 days — bullish backdrop."
            favorable = True
        elif not above_20 and not above_50 and chg20d < -2:
            regime = "Trending Down"
            description = f"SPY below SMA20 & SMA50, {chg20d:.1f}% over 20 days — bearish backdrop."
            favorable = False
        else:
            regime = "Choppy"
            description = f"SPY mixed signals — range-bound or transitioning."
            favorable = False

        return {"regime": regime, "description": description, "momentum_favorable": favorable}
    except Exception as e:
        return {"regime": "Unknown", "description": f"SPY fetch failed: {e}", "momentum_favorable": False}


def _compute_factors(df, info: dict) -> dict:
    # ── Momentum (1m/3m/6m returns)
    try:
        if df is not None and len(df) >= 20:
            close = df["Close"].dropna()
            r1m = (close.iloc[-1] / close.iloc[-22] - 1) * 100 if len(close) >= 22 else 0
            r3m = (close.iloc[-1] / close.iloc[-63] - 1) * 100 if len(close) >= 63 else 0
            r6m = (close.iloc[-1] / close.iloc[-126] - 1) * 100 if len(close) >= 126 else 0
            mom_score = 5
            if r1m > 10:
                mom_score += 2
            elif r1m > 5:
                mom_score += 1
            elif r1m < -10:
                mom_score -= 2
            elif r1m < -5:
                mom_score -= 1
            if r3m > 15:
                mom_score += 2
            elif r3m < -15:
                mom_score -= 2
            if r6m > 20:
                mom_score += 1
            elif r6m < -20:
                mom_score -= 1
            mom_score = max(1, min(10, mom_score))
        else:
            mom_score = 5
    except Exception:
        mom_score = 5

    # ── Quality (ROE, margins, D/E)
    try:
        roe = info.get("returnOnEquity") or 0
        margins = info.get("profitMargins") or 0
        dte = info.get("debtToEquity") or 50
        q = 5
        if roe > 0.20:
            q += 2
        elif roe > 0.10:
            q += 1
        elif roe < 0:
            q -= 2
        if margins > 0.20:
            q += 2
        elif margins > 0.10:
            q += 1
        elif margins < 0:
            q -= 2
        if dte < 30:
            q += 1
        elif dte > 150:
            q -= 2
        quality_score = max(1, min(10, q))
    except Exception:
        quality_score = 5

    # ── Value (PE, PB, EV/EBITDA)
    try:
        pe = info.get("trailingPE") or 0
        pb = info.get("priceToBook") or 0
        ev_ebitda = info.get("enterpriseToEbitda") or 0
        v = 5
        if 0 < pe < 15:
            v += 2
        elif 0 < pe < 25:
            v += 1
        elif pe > 40 or pe < 0:
            v -= 2
        elif pe > 30:
            v -= 1
        if 0 < pb < 2:
            v += 1
        elif pb > 5:
            v -= 1
        if 0 < ev_ebitda < 10:
            v += 1
        elif ev_ebitda > 25:
            v -= 1
        value_score = max(1, min(10, v))
    except Exception:
        value_score = 5

    # ── Low Vol (30-day realized vol)
    try:
        if df is not None and len(df) >= 30:
            close = df["Close"].dropna()
            rv30 = float(close.pct_change().iloc[-30:].std()) * np.sqrt(252) * 100
            if rv30 < 15:
                lv_score = 9
            elif rv30 < 20:
                lv_score = 7
            elif rv30 < 30:
                lv_score = 5
            elif rv30 < 45:
                lv_score = 3
            else:
                lv_score = 1
        else:
            lv_score = 5
    except Exception:
        lv_score = 5

    # ── Size
    try:
        cap = info.get("marketCap") or 0
        if cap < 2e9:
            size_score = 9
        elif cap < 10e9:
            size_score = 6
        else:
            size_score = 2
    except Exception:
        size_score = 5

    composite = (
        mom_score * 0.4 + quality_score * 0.25 +
        value_score * 0.15 + lv_score * 0.1 + size_score * 0.1
    )

    return {
        "momentum": mom_score,
        "quality": quality_score,
        "value": value_score,
        "low_vol": lv_score,
        "size": size_score,
        "composite": round(composite, 2),
    }


# ── Institutional analysis ────────────────────────────────────────────────────

def run_institutional_analysis(ticker: str, price_df, info: dict) -> dict:
    """Returns dict with smart_money_flow, dark_pool_proxy, sector_rotation, hedge_fund_holders."""
    result = {
        "smart_money_flow": {"ownership_pct": 0.0, "signal": "UNKNOWN", "description": "No data."},
        "dark_pool_proxy": {"count": 0, "signal": "No dark pool signals detected."},
        "sector_rotation": {"in_rotation": False, "description": "Sector not in hot list."},
        "hedge_fund_holders": {"major_funds": [], "count": 0, "signal": "No major fund data."},
    }

    # Smart money flow
    try:
        owned = info.get("heldPercentInstitutions") or info.get("institutionsPercentHeld") or 0
        chg52 = info.get("52WeekChange") or 0
        owned_pct = float(owned) * 100
        if owned_pct > 70:
            signal = "BULLISH — high institutional ownership"
        elif owned_pct > 40:
            signal = "NEUTRAL — moderate institutional interest"
        else:
            signal = "WEAK — low institutional ownership"
        desc = (f"{owned_pct:.1f}% held by institutions. "
                f"52-week stock change: {chg52*100:+.1f}%.")
        result["smart_money_flow"] = {"ownership_pct": round(owned_pct, 2), "signal": signal, "description": desc}
    except Exception:
        pass

    # Dark pool proxy
    try:
        if price_df is not None and not price_df.empty and "Volume" in price_df.columns:
            df = price_df.tail(30).copy()
            vol = df["Volume"]
            ma20 = vol.rolling(20).mean()
            close_chg = df["Close"].pct_change().abs() * 100
            count = int(((vol > ma20 * 3) & (close_chg < 1)).sum())
            if count >= 3:
                sig = f"{count} potential dark pool prints — large vol, small price move."
            elif count >= 1:
                sig = f"{count} possible dark pool day(s) detected."
            else:
                sig = "No dark pool signals in last 30 days."
            result["dark_pool_proxy"] = {"count": count, "signal": sig}
    except Exception:
        pass

    # Sector rotation
    try:
        hot_sectors = [
            "Technology", "Energy", "Defense", "Industrials",
            "Health Care", "Utilities", "Semiconductors"
        ]
        sector = info.get("sector", "") or ""
        in_rot = any(h.lower() in sector.lower() for h in hot_sectors)
        desc = (f"{sector} is in a favored rotation sector." if in_rot
                else f"{sector} is not currently in a primary rotation theme.")
        result["sector_rotation"] = {"in_rotation": in_rot, "description": desc}
    except Exception:
        pass

    # Hedge fund holders (heuristic from institutionOwnership key)
    try:
        major_funds = ["Vanguard", "BlackRock", "Berkshire", "Fidelity",
                       "State Street", "T. Rowe Price", "Citadel", "Renaissance",
                       "Two Sigma", "Bridgewater"]
        inst_own = info.get("institutionOwnership") or {}
        found = []
        if isinstance(inst_own, dict):
            holders = inst_own.get("holderList") or []
            for h in holders:
                name = h.get("organization", "")
                for mf in major_funds:
                    if mf.lower() in name.lower():
                        found.append(mf)
        cnt = len(found)
        sig = (f"{cnt} major fund(s) holding: {', '.join(found[:5])}." if found
               else "No major fund holdings identified from available data.")
        result["hedge_fund_holders"] = {"major_funds": found[:10], "count": cnt, "signal": sig}
    except Exception:
        pass

    return result


# ── Sykes scanner ─────────────────────────────────────────────────────────────

def run_sykes_scan(ticker: str, price_df, info: dict):
    """Return None if market cap > 2B. Otherwise return Sykes setup score dict."""
    try:
        cap = info.get("marketCap", 1e12) or 1e12
        if cap > 2_000_000_000:
            return None
    except Exception:
        return None

    score = 0
    signals = []

    df = None
    if price_df is not None and not price_df.empty and "Close" in price_df.columns:
        df = price_df.copy()

    # former_runner (+25)
    try:
        if df is not None and len(df) >= 60:
            close = df["Close"].dropna()
            cutoff = close.index[-1] - pd.Timedelta(days=730)
            hist = close[close.index >= cutoff]
            for i in range(len(hist) - 60):
                window = hist.iloc[i:i+60]
                peak = window.max()
                start = window.iloc[0]
                trough_after_peak = window[window.idxmax():].min()
                if start > 0 and (peak / start - 1) >= 0.50 and (trough_after_peak / peak - 1) <= -0.30:
                    score += 25
                    signals.append("Former runner (50%+ run then 30%+ pullback)")
                    break
    except Exception:
        pass

    # breakout (+20)
    try:
        if df is not None and len(df) >= 20:
            close = df["Close"].dropna()
            vol = df.get("Volume", pd.Series(dtype=float))
            atr_pct = (df.get("High", close) - df.get("Low", close)) / close
            tight = atr_pct.rolling(10).max().iloc[-11] < 0.02 if len(atr_pct) > 11 else False
            vol_avg = vol.rolling(20).mean().iloc[-1] if len(vol) >= 20 else 0
            vol_breakout = float(vol.iloc[-1]) > vol_avg * 2 if vol_avg > 0 else False
            if tight and vol_breakout:
                score += 20
                signals.append("Breakout from tight consolidation on 2x+ volume")
    except Exception:
        pass

    # low_float (+20)
    try:
        shares_out = info.get("sharesOutstanding", 1e10) or 1e10
        if shares_out < 50_000_000:
            score += 20
            signals.append(f"Low float ({shares_out/1e6:.1f}M shares)")
    except Exception:
        pass

    # catalyst_gap (+20)
    try:
        if df is not None and len(df) >= 6:
            recent = df.tail(5)
            for i in range(1, len(recent)):
                prior_close = recent["Close"].iloc[i-1]
                open_today = recent.get("Open", recent["Close"]).iloc[i]
                cur_price = float(df["Close"].iloc[-1])
                if prior_close > 0 and (open_today / prior_close - 1) >= 0.05 and cur_price >= open_today:
                    score += 20
                    signals.append("Catalyst gap-up, price holding above gap open")
                    break
    except Exception:
        pass

    # short_squeeze (+15)
    try:
        short_pct = info.get("shortPercentOfFloat", 0) or 0
        if df is not None and len(df) >= 5:
            ret5d = float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-6]) - 1
        else:
            ret5d = 0
        if short_pct > 0.20 and ret5d > 0:
            score += 15
            signals.append(f"Short squeeze potential ({short_pct*100:.0f}% short float, +{ret5d*100:.1f}% 5d)")
    except Exception:
        pass

    # Setup label
    if score >= 75:
        setup = "A+ SETUP — classic Sykes momentum play"
    elif score >= 50:
        setup = "B SETUP — decent small-cap momentum"
    elif score >= 25:
        setup = "C SETUP — some criteria met"
    else:
        setup = "No setup — criteria not met"

    key_signal = signals[0] if signals else "No clear trigger"

    return {
        "score": score,
        "max_score": 100,
        "setup": setup,
        "signals": signals,
        "key_signal": key_signal,
    }


# ── Macro framework (Anthropic / Aschenbrenner) ───────────────────────────────

def run_macro_framework(ticker: str, info: dict) -> dict:
    """Call Anthropic API with web search to get macro-informed analysis."""
    try:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            return {"error": "ANTHROPIC_API_KEY not set"}

        company_name = info.get("longName") or info.get("shortName") or info.get("name") or ticker
        sector = info.get("sector") or "Unknown sector"

        prompt = (
            f"You are applying Leopold Aschenbrenner's macro-informed investment framework to "
            f"{ticker} ({company_name}, {sector}).\n\n"
            f"Search for:\n"
            f"1. What major secular trends does this company benefit from (AI, energy transition, "
            f"defense, deglobalization, aging demographics, etc.)\n"
            f"2. What is the geopolitical and macro risk to this position right now\n"
            f"3. Is this a high conviction concentrated bet or diversified exposure\n"
            f"4. What would a macro-aware investor with a 6-18 month horizon think of this stock\n\n"
            f"Return exactly:\n"
            f"SECULAR TREND: [one sentence — what long term trend does this ride]\n"
            f"MACRO RISK: [one sentence — biggest macro threat]\n"
            f"CONVICTION LEVEL: HIGH / MEDIUM / LOW\n"
            f"HORIZON: [recommended hold period based on macro setup]\n"
            f"MACRO VERDICT: [2 sentences max — cold and direct]\n"
        )

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=800,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=[{"role": "user", "content": prompt}],
        )

        # Extract text from response
        text = ""
        for block in response.content:
            if hasattr(block, "text"):
                text += block.text

        # Parse
        lines = text.strip().split("\n")
        parsed = {}
        for line in lines:
            if line.startswith("SECULAR TREND:"):
                parsed["secular_trend"] = line.split(":", 1)[1].strip()
            elif line.startswith("MACRO RISK:"):
                parsed["macro_risk"] = line.split(":", 1)[1].strip()
            elif line.startswith("CONVICTION LEVEL:"):
                parsed["conviction"] = line.split(":", 1)[1].strip()
            elif line.startswith("HORIZON:"):
                parsed["horizon"] = line.split(":", 1)[1].strip()
            elif line.startswith("MACRO VERDICT:"):
                parsed["verdict"] = line.split(":", 1)[1].strip()

        # Fill defaults if parsing missed any
        parsed.setdefault("secular_trend", "Could not parse.")
        parsed.setdefault("macro_risk", "Could not parse.")
        parsed.setdefault("conviction", "MEDIUM")
        parsed.setdefault("horizon", "6-18 months")
        parsed.setdefault("verdict", text[:300] if text else "No response.")
        return parsed

    except Exception as e:
        return {"error": str(e)}
