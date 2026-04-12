"""
local_analyst.py — Rule-based stock analysis with no API key required.

Uses the existing quant_analyst, valuation_engine, tactical_metrics, and
feature_engine modules to generate all the reports that TradingAgentSystem
normally produces via LLM calls.

Usage
-----
    from local_analyst import run_local_analysis
    result = run_local_analysis(ticker, price_df, info, news_items, insider_df)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def run_local_analysis(
    ticker: str,
    price_df: pd.DataFrame,
    info: Dict[str, Any],
    news_items: Optional[List[dict]] = None,
    insider_df: Optional[pd.DataFrame] = None,
    valuation_text: str = "",
) -> dict:
    """
    Run a full multi-perspective analysis using only local computation.
    Returns a dict matching AgentAnalysisResult fields.
    """
    from trading_agents import AgentAnalysisResult
    result = AgentAnalysisResult(ticker=ticker)

    news_items = news_items or []
    current_price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"), 0)
    name = info.get("shortName") or info.get("longName") or ticker

    # ── Compute all signals ──────────────────────────────────
    technicals = _compute_technicals(price_df)
    valuation = _run_valuation(ticker, info)
    tactical = _compute_tactical(price_df)
    insider_signals = _compute_insider(insider_df)
    news_summary = _summarize_news(news_items)

    # ── Market Report ────────────────────────────────────────
    result.market_report = _build_market_report(ticker, name, current_price, technicals, tactical)

    # ── News Report ──────────────────────────────────────────
    result.news_report = _build_news_report(ticker, news_items, news_summary)

    # ── Fundamentals Report ──────────────────────────────────
    result.fundamentals_report = _build_fundamentals_report(ticker, info, valuation, valuation_text)

    # ── Social Report (from insider data) ────────────────────
    result.social_report = _build_insider_report(ticker, insider_signals, insider_df)

    # ── Bull / Bear Arguments ────────────────────────────────
    bull_points, bear_points = _build_bull_bear(
        technicals, valuation, tactical, insider_signals, news_summary, info
    )
    result.bull_argument = "BULL CASE:\n" + "\n".join(f"• {p}" for p in bull_points)
    result.bear_argument = "BEAR CASE:\n" + "\n".join(f"• {p}" for p in bear_points)

    # ── Composite Score & Rating ─────────────────────────────
    score, rating, recommendation = _compute_composite(
        technicals, valuation, tactical, insider_signals, news_summary, bull_points, bear_points
    )
    result.research_recommendation = recommendation
    result.trader_recommendation = (
        f"Composite score: {score:+.1f}/100\n"
        f"Rating: {rating}\n"
        f"Based on technical ({technicals['trend']}), fundamental "
        f"({'undervalued' if valuation and valuation.get('premium', 0) < 0 else 'overvalued/fair'}), "
        f"and sentiment signals."
    )

    # ── Risk Assessment ──────────────────────────────────────
    result.risk_debate = {
        "aggressive": _aggressive_view(score, technicals, tactical),
        "conservative": _conservative_view(score, technicals, valuation),
        "neutral": _neutral_view(score, technicals, valuation, tactical),
    }

    # ── Final Decision ───────────────────────────────────────
    result.final_decision = (
        f"FINAL ANALYSIS — {ticker} ({name})\n"
        f"{'=' * 50}\n\n"
        f"Rating: {rating}\n"
        f"Composite Score: {score:+.1f}/100\n\n"
        f"SUMMARY:\n{recommendation}\n\n"
        f"BULL CASE:\n" + "\n".join(f"  • {p}" for p in bull_points[:3]) + "\n\n"
        f"BEAR CASE:\n" + "\n".join(f"  • {p}" for p in bear_points[:3]) + "\n\n"
        f"RISK NOTES:\n{result.risk_debate['neutral']}\n\n"
        f"[Local analysis — no LLM required. Educational only, not financial advice.]"
    )
    result.final_rating = rating
    result.executive_summary = f"{rating} — {recommendation.split(chr(10))[0]}"

    return result


# ── Helper: safe float ───────────────────────────────────────────────────

def _safe_float(val, default=0.0):
    try:
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


# ── Technical Analysis ───────────────────────────────────────────────────

def _compute_technicals(price_df: pd.DataFrame) -> dict:
    if price_df is None or price_df.empty or len(price_df) < 20:
        return {"trend": "unknown", "rsi": 50, "sma20_dist": 0, "sma50_dist": 0, "momentum": 0}

    close = price_df["Close"]
    current = close.iloc[-1]

    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1] if len(close) >= 50 else sma20
    sma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else sma50

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain.iloc[-1] / (loss.iloc[-1] + 1e-10)
    rsi = 100 - (100 / (1 + rs))

    # Trend
    if current > sma20 > sma50:
        trend = "bullish"
    elif current < sma20 < sma50:
        trend = "bearish"
    else:
        trend = "mixed"

    # Momentum (20-day return)
    ret_20d = (current / close.iloc[-20] - 1) * 100 if len(close) >= 20 else 0

    return {
        "trend": trend,
        "rsi": round(rsi, 1),
        "sma20_dist": round((current / sma20 - 1) * 100, 2),
        "sma50_dist": round((current / sma50 - 1) * 100, 2),
        "sma200_dist": round((current / sma200 - 1) * 100, 2) if len(close) >= 200 else None,
        "momentum": round(ret_20d, 2),
        "current_price": round(current, 2),
        "volatility_20d": round(close.pct_change().tail(20).std() * (252 ** 0.5) * 100, 1),
    }


# ── Valuation ────────────────────────────────────────────────────────────

def _run_valuation(ticker: str, info: dict) -> Optional[dict]:
    try:
        from valuation_engine import run_valuation, generate_valuation_report
        val = run_valuation(ticker, info)
        if val is None:
            return None
        return {
            "fair_value": getattr(val, "composite_fair_value", None),
            "premium": getattr(val, "composite_premium_pct", None),
            "confidence": getattr(val, "composite_confidence", "LOW"),
            "verdict": getattr(val, "composite_verdict", ""),
            "methods_used": getattr(val, "methods_used", 0),
        }
    except Exception as exc:
        logger.warning("Valuation failed for %s: %s", ticker, exc)
        return None


# ── Tactical Metrics ─────────────────────────────────────────────────────

def _compute_tactical(price_df: pd.DataFrame) -> dict:
    try:
        from tactical_metrics import compute_tactical_metrics
        return compute_tactical_metrics(price_df) or {}
    except Exception:
        return {}


# ── Insider Signals ──────────────────────────────────────────────────────

def _compute_insider(insider_df) -> dict:
    if insider_df is None or (hasattr(insider_df, 'empty') and insider_df.empty):
        return {"net_sentiment": "neutral", "buy_count": 0, "sell_count": 0, "notable": []}

    try:
        buys = len(insider_df[insider_df.get("type", insider_df.columns[0]).str.contains("Buy|Purchase", case=False, na=False)]) if "type" in insider_df.columns else 0
        sells = len(insider_df[insider_df.get("type", insider_df.columns[0]).str.contains("Sale|Sell", case=False, na=False)]) if "type" in insider_df.columns else 0
    except Exception:
        buys, sells = 0, 0

    if buys > sells * 2:
        sentiment = "bullish"
    elif sells > buys * 2:
        sentiment = "bearish"
    else:
        sentiment = "neutral"

    return {"net_sentiment": sentiment, "buy_count": buys, "sell_count": sells, "notable": []}


# ── News Summary ─────────────────────────────────────────────────────────

def _summarize_news(news_items: List[dict]) -> dict:
    if not news_items:
        return {"count": 0, "stance": "neutral", "headlines": []}

    positive_kw = {"beat", "surge", "rally", "upgrade", "bullish", "record", "growth", "profit", "buy"}
    negative_kw = {"miss", "drop", "fall", "downgrade", "bearish", "loss", "cut", "warning", "sell", "decline", "lawsuit"}

    pos, neg = 0, 0
    headlines = []
    for item in news_items[:10]:
        title = (item.get("title") or "").lower()
        headlines.append(item.get("title", ""))
        if any(k in title for k in positive_kw):
            pos += 1
        if any(k in title for k in negative_kw):
            neg += 1

    if pos > neg + 1:
        stance = "positive"
    elif neg > pos + 1:
        stance = "negative"
    else:
        stance = "neutral"

    return {"count": len(news_items), "stance": stance, "headlines": headlines[:5]}


# ── Report Builders ──────────────────────────────────────────────────────

def _build_market_report(ticker, name, price, tech, tac) -> str:
    lines = [
        f"MARKET ANALYSIS — {ticker} ({name})",
        f"Current Price: ${price:.2f}",
        "",
        f"Trend: {tech['trend'].upper()}",
        f"RSI(14): {tech['rsi']} {'(overbought)' if tech['rsi'] > 70 else '(oversold)' if tech['rsi'] < 30 else '(neutral)'}",
        f"Distance from SMA20: {tech['sma20_dist']:+.2f}%",
        f"Distance from SMA50: {tech['sma50_dist']:+.2f}%",
    ]
    if tech.get("sma200_dist") is not None:
        lines.append(f"Distance from SMA200: {tech['sma200_dist']:+.2f}%")
    lines += [
        f"20-day Momentum: {tech['momentum']:+.2f}%",
        f"Annualized Volatility: {tech.get('volatility_20d', 0):.1f}%",
    ]
    if tac:
        lines += [
            "",
            f"Tactical Score: {tac.get('tactical_score', 'N/A')}",
            f"RVOL: {tac.get('rvol', 'N/A')}",
            f"ATR%: {tac.get('atr_pct', 'N/A')}",
        ]
    return "\n".join(lines)


def _build_news_report(ticker, news_items, news_summary) -> str:
    lines = [
        f"NEWS ANALYSIS — {ticker}",
        f"Total Headlines: {news_summary['count']}",
        f"Overall Sentiment: {news_summary['stance'].upper()}",
        "",
    ]
    for h in news_summary["headlines"][:5]:
        lines.append(f"  • {h}")
    if not news_summary["headlines"]:
        lines.append("  (No recent news found)")
    return "\n".join(lines)


def _build_fundamentals_report(ticker, info, valuation, valuation_text) -> str:
    pe = _safe_float(info.get("trailingPE"))
    fwd_pe = _safe_float(info.get("forwardPE"))
    pb = _safe_float(info.get("priceToBook"))
    div_yield = _safe_float(info.get("dividendYield")) * 100
    market_cap = _safe_float(info.get("marketCap"))
    cap_str = f"${market_cap / 1e9:.1f}B" if market_cap > 1e9 else f"${market_cap / 1e6:.0f}M"

    lines = [
        f"FUNDAMENTALS — {ticker}",
        f"Market Cap: {cap_str}",
        f"Trailing P/E: {pe:.1f}" if pe else "Trailing P/E: N/A",
        f"Forward P/E: {fwd_pe:.1f}" if fwd_pe else "Forward P/E: N/A",
        f"P/B: {pb:.2f}" if pb else "P/B: N/A",
        f"Dividend Yield: {div_yield:.2f}%" if div_yield else "Dividend Yield: N/A",
    ]

    if valuation:
        lines += [
            "",
            "VALUATION MODEL:",
            f"  Fair Value: ${valuation['fair_value']:.2f}" if valuation.get("fair_value") else "  Fair Value: N/A",
            f"  Premium/Discount: {valuation['premium']:+.1f}%" if valuation.get("premium") is not None else "  Premium: N/A",
            f"  Confidence: {valuation['confidence']}",
            f"  Verdict: {valuation['verdict']}",
            f"  Methods Used: {valuation['methods_used']}",
        ]
    elif valuation_text:
        lines += ["", valuation_text]

    return "\n".join(lines)


def _build_insider_report(ticker, insider_signals, insider_df) -> str:
    lines = [
        f"INSIDER ACTIVITY — {ticker}",
        f"Net Sentiment: {insider_signals['net_sentiment'].upper()}",
        f"Buys: {insider_signals['buy_count']}  |  Sells: {insider_signals['sell_count']}",
    ]
    if insider_df is not None and hasattr(insider_df, '__len__') and len(insider_df) > 0:
        lines.append(f"Total Transactions: {len(insider_df)}")
    else:
        lines.append("(No insider transaction data available)")
    return "\n".join(lines)


# ── Bull / Bear Arguments ────────────────────────────────────────────────

def _build_bull_bear(tech, val, tac, insider, news, info) -> tuple:
    bull, bear = [], []

    # Technical
    if tech["trend"] == "bullish":
        bull.append(f"Price in bullish trend (above SMA20 & SMA50)")
    elif tech["trend"] == "bearish":
        bear.append(f"Price in bearish trend (below SMA20 & SMA50)")

    if tech["rsi"] < 35:
        bull.append(f"RSI oversold at {tech['rsi']} — potential bounce")
    elif tech["rsi"] > 70:
        bear.append(f"RSI overbought at {tech['rsi']} — potential pullback")

    if tech["momentum"] > 5:
        bull.append(f"Strong 20-day momentum: {tech['momentum']:+.1f}%")
    elif tech["momentum"] < -5:
        bear.append(f"Weak 20-day momentum: {tech['momentum']:+.1f}%")

    # Valuation
    if val and val.get("premium") is not None:
        if val["premium"] < -15:
            bull.append(f"Significantly undervalued ({val['premium']:+.1f}% vs fair value)")
        elif val["premium"] < -5:
            bull.append(f"Modestly undervalued ({val['premium']:+.1f}% vs fair value)")
        elif val["premium"] > 20:
            bear.append(f"Significantly overvalued ({val['premium']:+.1f}% vs fair value)")
        elif val["premium"] > 5:
            bear.append(f"Modestly overvalued ({val['premium']:+.1f}% vs fair value)")

    # Insider
    if insider["net_sentiment"] == "bullish":
        bull.append(f"Insiders buying ({insider['buy_count']} buys vs {insider['sell_count']} sells)")
    elif insider["net_sentiment"] == "bearish":
        bear.append(f"Insiders selling ({insider['sell_count']} sells vs {insider['buy_count']} buys)")

    # News
    if news["stance"] == "positive":
        bull.append(f"Positive news sentiment ({news['count']} articles)")
    elif news["stance"] == "negative":
        bear.append(f"Negative news sentiment ({news['count']} articles)")

    # Fundamentals
    pe = _safe_float(info.get("trailingPE"))
    if pe and pe < 15:
        bull.append(f"Low P/E ratio ({pe:.1f})")
    elif pe and pe > 35:
        bear.append(f"High P/E ratio ({pe:.1f})")

    div = _safe_float(info.get("dividendYield")) * 100
    if div > 2:
        bull.append(f"Attractive dividend yield ({div:.1f}%)")

    # Ensure at least one point each
    if not bull:
        bull.append("No strong bullish signals identified")
    if not bear:
        bear.append("No strong bearish signals identified")

    return bull, bear


# ── Composite Score ──────────────────────────────────────────────────────

def _compute_composite(tech, val, tac, insider, news, bull_points, bear_points) -> tuple:
    score = 0.0

    # Technical trend: -20 to +20
    if tech["trend"] == "bullish":
        score += 15
    elif tech["trend"] == "bearish":
        score -= 15

    # RSI: -15 to +15
    if tech["rsi"] < 30:
        score += 12
    elif tech["rsi"] < 40:
        score += 5
    elif tech["rsi"] > 70:
        score -= 12
    elif tech["rsi"] > 60:
        score -= 5

    # Momentum: -15 to +15
    score += max(-15, min(15, tech["momentum"] * 1.5))

    # Valuation: -25 to +25
    if val and val.get("premium") is not None:
        score += max(-25, min(25, -val["premium"] * 0.8))

    # Insider: -10 to +10
    if insider["net_sentiment"] == "bullish":
        score += 8
    elif insider["net_sentiment"] == "bearish":
        score -= 8

    # News: -10 to +10
    if news["stance"] == "positive":
        score += 7
    elif news["stance"] == "negative":
        score -= 7

    # Tactical
    tac_score = _safe_float(tac.get("tactical_score"))
    if tac_score:
        score += max(-5, min(5, (tac_score - 50) * 0.1))

    score = max(-100, min(100, score))

    # Rating
    if score >= 40:
        rating = "BUY"
    elif score >= 15:
        rating = "OVERWEIGHT"
    elif score >= -15:
        rating = "HOLD"
    elif score >= -40:
        rating = "UNDERWEIGHT"
    else:
        rating = "SELL"

    recommendation = (
        f"Composite score {score:+.1f}/100 → {rating}.\n"
        f"Bull factors ({len(bull_points)}): {'; '.join(bull_points[:3])}\n"
        f"Bear factors ({len(bear_points)}): {'; '.join(bear_points[:3])}"
    )

    return round(score, 1), rating, recommendation


# ── Risk Views ───────────────────────────────────────────────────────────

def _aggressive_view(score, tech, tac) -> str:
    if score > 20:
        return f"Score {score:+.1f} is solidly positive. Trend is {tech['trend']}. Consider a full position with stop-loss below SMA50."
    elif score > 0:
        return f"Mildly positive at {score:+.1f}. Could scale in with 50% position, add on confirmation."
    else:
        return f"Score is negative ({score:+.1f}). Aggressive traders might wait for reversal signal or short on further weakness."


def _conservative_view(score, tech, val) -> str:
    if val and val.get("premium") is not None and val["premium"] < -10 and score > 0:
        return f"Undervalued with positive score. Conservative entry with tight risk management."
    elif score > 30:
        return f"Strong composite signal. Position size should still reflect {tech.get('volatility_20d', 'N/A')}% volatility."
    else:
        return f"Score {score:+.1f} doesn't meet conservative threshold. Prefer to wait for clearer signals or wider margin of safety."


def _neutral_view(score, tech, val, tac) -> str:
    parts = [f"Composite score: {score:+.1f}."]
    parts.append(f"Trend: {tech['trend']}, RSI: {tech['rsi']}, Momentum: {tech['momentum']:+.1f}%.")
    if val and val.get("premium") is not None:
        parts.append(f"Valuation: {val['premium']:+.1f}% vs fair value ({val['confidence']} confidence).")
    vol = tech.get("volatility_20d", 0)
    if vol > 40:
        parts.append(f"High volatility ({vol:.0f}% annualized) — size positions accordingly.")
    parts.append("Educational analysis only — not financial advice.")
    return " ".join(parts)
