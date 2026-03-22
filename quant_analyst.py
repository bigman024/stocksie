"""
Quantitative analyst layer: synthesizes valuation, insider activity, ML direction,
tactical tape metrics, and news into horizon-specific views and a single stance.

Educational / analytical only — not investment advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class QuantAnalystVerdict:
    """Unified quant-style output for dashboard and summaries."""

    headline: str
    long_term: str
    short_term: str
    stance: str
    confidence_tier: str
    bullets: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    news_materiality_line: str = ""
    methodology_short: str = ""


METHODOLOGY_FULL = """
QUANTITATIVE ANALYST — METHODOLOGY (EDUCATIONAL)

This module combines multiple independent signals. None guarantee future returns.

1) LONG-TERM (FUNDAMENTAL) VIEW
   • Composite fair value vs price (when data allows): margin of safety or premium.
   • Valuation confidence (# of methods, engine confidence band): down-weights thin data.
   • Insider cluster / net activity (research-weighted score): alignment with management.
   • News stance (bullish/bearish/neutral): sentiment of recent headlines.

2) SHORT-TERM (TACTICAL) VIEW
   • ML classifier direction & probability: pattern in historical features (time-split).
   • Tactical score (RVOL, ATR%, dollar liquidity, range): tradeability vs chop.
   • Price vs 10-day average: mean-reversion context.
   • Same news stance at reduced weight (noise is high intraday).

3) STANCE (AGGREGATE)
   Maps blended scores to ACCUMULATE / HOLD / TRIM / AVOID / SPECULATIVE / REASSESS.
   Conflicts (e.g. cheap stock but terrible tape, or rich valuation + strong insiders)
   are surfaced explicitly.

4) NEWS MATERIALITY
   Headlines are tagged heuristically (earnings, legal, M&A, macro, etc.) — not NLP-grade.

5) LIMITS
   No transaction costs, slippage, or tax. Models can overfit. Regimes change.
   For education only — not financial advice.
"""


def summarize_news_materiality(news_items: Optional[List[dict]], max_items: int = 12) -> str:
    """One-line summary of potentially market-moving headline categories."""
    if not news_items:
        return "No headlines — materiality not assessed."
    counts: Dict[str, int] = {}
    high_impact = 0
    for n in news_items[:max_items]:
        title = (n.get("title") or "") + " " + (n.get("summary") or "")
        t = title.lower()
        tags = []
        if any(w in t for w in ("earnings", "eps", "revenue", "quarter", "q1 ", "q2 ", "guidance")):
            tags.append("earnings/guidance")
        if any(w in t for w in ("lawsuit", "sec", "investigation", "fine", "settlement", "litigation")):
            tags.append("legal/regulatory")
        if any(w in t for w in ("acquisition", "merger", "buyout", "takeover", "deal")):
            tags.append("M&A")
        if any(w in t for w in ("upgrade", "downgrade", "price target", "analyst")):
            tags.append("analyst")
        if any(w in t for w in ("fed", "interest rate", "inflation", "recession", "tariff")):
            tags.append("macro")
        if any(w in t for w in ("ceo", "cfo", "resign", "board", "executive")):
            tags.append("management")
        for g in tags:
            counts[g] = counts.get(g, 0) + 1
        if tags:
            high_impact += 1
    if not counts:
        return f"Scanned {len(news_items)} headlines — no high-impact keywords detected (still check sentiment)."
    top = sorted(counts.items(), key=lambda x: -x[1])[:4]
    parts = [f"{k} ({v})" for k, v in top]
    return (
        f"Materiality scan: {', '.join(parts)}. "
        f"{high_impact}/{min(len(news_items), max_items)} items tagged with catalyst keywords."
    )


def _val_data_limited(valuation: Any) -> bool:
    if valuation is None:
        return True
    cv = getattr(valuation, "composite_verdict", "") or ""
    return "LIMITED" in cv.upper() or "INSUFFICIENT" in cv.upper()


def compute_quant_verdict(
    *,
    ticker: str,
    valuation: Any,
    tac_d: Dict[str, Any],
    short_term: Dict[str, Any],
    ml_direction: int,
    ml_confidence: float,
    insider: Dict[str, Any],
    news_stance: str,
    news_items: Optional[List[dict]],
    insider_alert_count: int,
    analyst_consensus: str = "",
) -> QuantAnalystVerdict:
    """
    Produce unified quant-style verdict from existing app signals.
    """
    bullets: List[str] = []
    conflicts: List[str] = []

    ins_score = float(insider.get("insider_score") or 0.0)
    net_ins = int(insider.get("net_insider") or 0)
    t_score = float(tac_d.get("tactical_score") or 0.0)
    tier = str(tac_d.get("tactical_tier") or "—")
    rvol = float(tac_d.get("rvol") or 1.0)
    atrp = float(tac_d.get("atr_pct") or 0.0)
    adv_m = float(tac_d.get("dollar_adv_millions") or 0.0)

    # --- Long-term fundamental score (-100..100) ---
    lt = 0.0
    prem = None
    methods_used = 0
    conf = "LOW"
    if valuation is not None:
        prem = getattr(valuation, "composite_premium_pct", None)
        methods_used = int(getattr(valuation, "methods_used", 0) or 0)
        conf = (getattr(valuation, "composite_confidence", None) or "LOW").upper()
        if prem is not None:
            # Negative premium = undervalued vs model
            lt += max(-35.0, min(35.0, -float(prem) * 1.2))
        if "HIGH" in conf:
            lt += 12.0
        elif "MEDIUM" in conf:
            lt += 4.0
        else:
            lt -= 6.0
        lt += min(12.0, methods_used * 2.5)

    if _val_data_limited(valuation):
        lt -= 22.0
        bullets.append("Fundamental view down-weighted: fair value data limited or incomplete.")

    # Insider tilt (long-horizon alignment)
    lt += max(-18.0, min(18.0, (ins_score - 50.0) * 0.45))
    if net_ins > 2 and ins_score >= 55:
        bullets.append(f"Insider activity supportive (net buying skew, score {ins_score:.0f}/100).")
    elif net_ins < -2 and ins_score < 45:
        bullets.append(f"Insider activity cautious (net selling skew, score {ins_score:.0f}/100).")

    if news_stance == "BULLISH":
        lt += 10.0
    elif news_stance == "BEARISH":
        lt -= 12.0

    if insider_alert_count >= 3:
        lt -= 5.0
        bullets.append(f"{insider_alert_count} insider alert patterns flagged — review Form 4 detail.")

    # --- Short-term tactical score (-100..100) ---
    st = 0.0
    st += (1 if ml_direction == 1 else -1) * max(0.0, min(1.0, ml_confidence)) * 42.0
    st += max(-25.0, min(25.0, (t_score - 50.0) * 0.55))
    if rvol >= 1.2:
        st += 6.0
    if atrp >= 1.5:
        st += 4.0
    elif atrp < 0.4 and t_score < 45:
        st -= 6.0
    if adv_m < 0.5:
        st -= 8.0
        bullets.append("Low dollar liquidity — size and slippage risk elevated.")

    if short_term.get("ok"):
        pp = float(short_term.get("premium_pct") or 0.0)
        if pp < -2:
            st += 7.0  # below 10d — bounce potential
        elif pp > 3:
            st -= 5.0

    if news_stance == "BEARISH":
        st -= 8.0
    elif news_stance == "BULLISH":
        st += 6.0

    # --- Conflicts ---
    if prem is not None and prem < -5 and t_score < 42 and ml_direction != 1:
        conflicts.append(
            "Fundamentals suggest discount vs model, but tape is weak (low tactical) and ML bearish — time horizon may not align."
        )
    if prem is not None and prem > 8 and ins_score >= 60:
        conflicts.append(
            "Price rich vs composite FV despite insider buying — possible growth pricing or model gap; reconcile thesis."
        )
    if news_stance == "BEARISH" and ml_direction == 1 and ml_confidence > 0.55:
        conflicts.append("ML short-term bullish vs bearish news flow — fade or confirm with catalyst timing.")

    # --- Labels ---
    def _band(x: float) -> str:
        if x >= 22:
            return "Constructive"
        if x >= 8:
            return "Moderately constructive"
        if x > -8:
            return "Neutral / mixed"
        if x > -22:
            return "Cautious"
        return "Defensive"

    lt_label = _band(lt)
    st_label = _band(st)

    # --- Stance ---
    stance = "HOLD"
    if _val_data_limited(valuation) and abs(st) > abs(lt):
        stance = "REASSESS — data incomplete"
    elif lt >= 15 and st >= 12:
        stance = "ACCUMULATE (long bias; tactical supportive)"
    elif lt >= 15 and st < -5:
        stance = "LONG-TERM BIAS — wait for better entry (tape/ML weak)"
    elif lt <= -15 and st <= -8:
        stance = "TRIM / AVOID (fundamental + tactical pressure)"
    elif lt <= -12 and st >= 10:
        stance = "SPECULATIVE / TRADING SETUP (expensive vs FV; only for tactical traders)"
    elif st >= 18 and lt >= -5:
        stance = "SHORT-TERM OPPORTUNITY (confirm catalysts)"
    elif abs(lt) < 10 and abs(st) < 10:
        stance = "HOLD / RESEARCH (no strong edge in either horizon)"
    else:
        stance = "HOLD (mixed — see conflicts)"

    # Confidence tier
    data_ok = not _val_data_limited(valuation) and methods_used >= 2
    if data_ok and tac_d.get("tactical_tier") in ("A", "B") and ml_confidence >= 0.52:
        tier_conf = "HIGH"
    elif data_ok or t_score >= 50:
        tier_conf = "MEDIUM"
    else:
        tier_conf = "LOW"

    headline = (
        f"{ticker}: {stance}  |  Confidence: {tier_conf}"
    )

    if analyst_consensus and analyst_consensus not in ("", "No analyst rating"):
        bullets.append(f"Street consensus (Yahoo): {analyst_consensus} — compare to model synthesis.")

    mat = summarize_news_materiality(news_items or [])

    ml_side = "Bullish" if ml_direction == 1 else "Bearish"
    more_bullets = [
        f"Long-term lens ({lt_label}): valuation + insiders + news, confidence {conf}, methods {methods_used}/5.",
        f"Short-term lens ({st_label}): ML {ml_side} @ {ml_confidence*100:.0f}%, "
        f"tactical {tier} ({t_score:.0f}/100), RVOL {rvol:.2f}, ATR {atrp:.1f}%.",
    ]
    bullets = more_bullets + bullets
    bullets = bullets[:10]

    return QuantAnalystVerdict(
        headline=headline,
        long_term=f"{lt_label} (score {lt:+.0f}) — fair value, insider activity, and headline flow.",
        short_term=f"{st_label} (score {st:+.0f}) — ML direction vs tactical tape (RVOL/ATR/liquidity).",
        stance=stance,
        confidence_tier=tier_conf,
        bullets=bullets[:10],
        conflicts=conflicts[:4],
        news_materiality_line=mat,
        methodology_short="Multi-signal blend; see Methodology for limits.",
    )


def format_verdict_for_summary(v: QuantAnalystVerdict) -> str:
    """Plain text block for Analysis Summary."""
    lines = [
        "=" * 70,
        "  QUANTITATIVE ANALYST (EDUCATIONAL — NOT ADVICE)",
        f"  {v.headline}",
        f"  Long-term:  {v.long_term}",
        f"  Short-term: {v.short_term}",
        f"  Stance:     {v.stance}",
        f"  {v.news_materiality_line}",
        "",
    ]
    for b in v.bullets[:8]:
        lines.append(f"    • {b}")
    if v.conflicts:
        lines.append("  Trade-offs / conflicts:")
        for c in v.conflicts:
            lines.append(f"    ⚠ {c}")
    lines.append("=" * 70)
    return "\n".join(lines)
