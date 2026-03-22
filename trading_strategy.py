"""
1–2 week horizon, batch-style labels for screening and dashboard (educational only).

Wording is conservative: no “day trade” or mandatory short-sell language; bearish cases
use “avoid new longs / trim bias” unless intraday and compliance context exist.
"""

from __future__ import annotations

from typing import Any


def _norm_val(verdict: str) -> str:
    v = (verdict or "").strip().lower()
    if "under" in v or v == "undervalued":
        return "Undervalued"
    if "over" in v or v == "overvalued":
        return "Overvalued"
    if "fair" in v or v == "fair":
        return "Fair"
    return "N/A"


def batch_strategy_1_2w(
    *,
    signal: str = "NEUTRAL",
    valuation_verdict: str = "N/A",
    tactical_score: float = 0.0,
    rvol: float = 1.0,
    ml_bullish_pct: float = 50.0,
    short_term_verdict: str = "",
) -> str:
    """
    Short label for ~1–2 week positioning style (not a trade recommendation).
    """
    sig = (signal or "").strip().upper()
    val = _norm_val(valuation_verdict)
    tac = float(tactical_score or 0.0)
    rv = float(rvol or 1.0)
    ml = float(ml_bullish_pct or 50.0)
    st = (short_term_verdict or "").strip().lower()

    st_below = "below" in st
    st_above = "above" in st

    buy_side = sig in ("STRONG BUY", "BUY")
    sell_side = sig in ("SELL", "STRONG SELL")

    if buy_side and val == "Undervalued" and tac >= 55 and rv >= 1.1:
        return "Swing long — value + flow (~1–2w)"
    if buy_side and tac >= 56 and rv >= 1.15 and ml >= 52:
        return "Momentum swing — long bias (~1–2w)"
    if buy_side and val == "Undervalued":
        return "Accumulation bias — confirm thesis (~1–2w)"
    if buy_side and st_below and tac >= 50:
        return "Pullback long — watch 10d mean (~1–2w)"
    if buy_side:
        return "Cautious long — size to risk (~1–2w)"

    if sell_side and tac >= 52 and rv >= 1.05:
        return "Bearish bias — avoid new longs (~1–2w)"
    if sell_side:
        return "Defensive — trim / hedge wording (~1–2w)"

    if val == "Undervalued" and not sell_side:
        return "Value watch — patience (~1–2w)"
    if val == "Overvalued" and not buy_side:
        return "Rich vs model — caution (~1–2w)"
    if tac >= 58 and rv >= 1.12:
        return "Tactical — elevated range/liquidity (~1–2w)"
    if st_above and ml < 48:
        return "Extended vs 10d — wait for setup (~1–2w)"
    return "Mixed — no clear 1–2w edge"


def batch_strategy_for_screener_row(r: Any) -> str:
    """Convenience: build label from a ScreenerResult-like object."""
    return batch_strategy_1_2w(
        signal=getattr(r, "signal", "") or "NEUTRAL",
        valuation_verdict=getattr(r, "valuation_verdict", "") or "N/A",
        tactical_score=float(getattr(r, "tactical_score", 0) or 0),
        rvol=float(getattr(r, "rvol", 1.0) or 1.0),
        ml_bullish_pct=float(getattr(r, "ml_bullish_pct", 50) or 50),
        short_term_verdict=getattr(r, "short_term_verdict", "") or "",
    )


def _map_analyst_to_signal_bucket(av: str) -> str:
    a = (av or "").strip().upper()
    if not a:
        return "NEUTRAL"
    if "STRONG SELL" in a:
        return "SELL"
    if "STRONG BUY" in a:
        return "BUY"
    if "SELL" in a and "BUY" not in a:
        return "SELL"
    if "BUY" in a:
        return "BUY"
    return "NEUTRAL"


def batch_strategy_from_dashboard(
    *,
    analyst_consensus: str = "",
    valuation_undervalued: bool = False,
    valuation_overvalued: bool = False,
    tactical_score: float = 0.0,
    rvol: float = 1.0,
    ml_direction: int = 0,
    ml_confidence: float = 0.5,
    short_term_verdict: str = "",
) -> str:
    """
    Same 1–2w heuristic using dashboard fields (analyst + ML + valuation flags).
    """
    sig = _map_analyst_to_signal_bucket(analyst_consensus)
    if sig == "BUY":
        mapped = "STRONG BUY" if "STRONG" in (analyst_consensus or "").upper() else "BUY"
    elif sig == "SELL":
        mapped = "STRONG SELL" if "STRONG" in (analyst_consensus or "").upper() else "SELL"
    else:
        mapped = "NEUTRAL"

    if valuation_undervalued:
        val = "Undervalued"
    elif valuation_overvalued:
        val = "Overvalued"
    else:
        val = "Fair"

    # Map ML direction + confidence to 0–100 "bullish" scale for the heuristic
    conf = float(ml_confidence or 0.0)
    if ml_direction == 1:
        ml_pct = 50.0 + min(50.0, conf * 50.0)
    else:
        ml_pct = 50.0 - min(50.0, conf * 50.0)

    return batch_strategy_1_2w(
        signal=mapped,
        valuation_verdict=val,
        tactical_score=tactical_score,
        rvol=rvol,
        ml_bullish_pct=ml_pct,
        short_term_verdict=short_term_verdict,
    )
