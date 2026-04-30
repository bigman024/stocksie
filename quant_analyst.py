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
    plain_command: str = ""
    data_trust_line: str = ""


def plain_command_for_stance(stance: str) -> str:
    """One-line buy/sell/hold style wording (education only — not advice)."""
    u = (stance or "").upper()
    if "REASSESS" in u or "INCOMPLETE" in u:
        return "WAIT — not enough reliable data to lean hard on this read."
    if "ACCUMULATE" in u:
        return "BUY bias — long-term and near-term both look supportive to the model."
    if "LONG-TERM BIAS" in u or "WAIT FOR BETTER ENTRY" in u:
        return "HOLD off on buying — longer view is OK-ish, but near-term setup is weak."
    if "TRIM" in u or "AVOID" in u:
        return "SELL or stop adding — long-term and near-term both look weak."
    if "SPECULATIVE" in u:
        return "RISKY — only for active traders; looks pricey vs fair value."
    if "SHORT-TERM OPPORTUNITY" in u:
        return "SHORT-TERM BUY idea — check your own catalysts; not a blanket long-term call."
    if "HOLD / RESEARCH" in u:
        return "HOLD — do more homework; no strong edge either way."
    if "HOLD (MIXED" in u:
        return "HOLD — mixed signals; read the notes below."
    return "HOLD — see details below."


def data_trust_line_for_tier(tier: str) -> str:
    """Explain tier as data/tape quality, not profit odds."""
    t = (tier or "LOW").strip().upper()
    if t == "HIGH":
        return (
            "How much to trust this block: HIGH — inputs are fairly complete and the stock looks "
            "normally tradeable. That is not your chance of making money."
        )
    if t == "MEDIUM":
        return (
            "How much to trust this block: MEDIUM — some data is thin or trading conditions are only OK. "
            "Not your chance of making money."
        )
    return (
        "How much to trust this block: LOW — missing data or a messy tape; take this lightly. "
        "Not your chance of making money."
    )


METHODOLOGY_FULL = """
QUANTITATIVE ANALYST — METHODOLOGY (EDUCATIONAL)
Based on Victor Harlow framework — Harvard '76, Goldman Sachs, 22yr hedge fund ($4.2B AUM)

This module combines multiple independent signals. None guarantee future returns.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VALUATION ENGINE — 7-METHOD COMPOSITE (hedge-fund grade)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • P/E Ratio          (15%)  — earnings yield vs sector benchmark
  • DCF Analysis       (25%)  — discounted cash flow intrinsic value
  • EV/EBITDA          (20%)  — institutional primary metric; sector-adjusted
  • PEG Ratio          (12%)  — P/E normalised for growth rate
  • Price/FCF          (10%)  — Buffett-style free cash flow valuation
  • Price/Book         (10%)  — asset backing; useful for financials
  • Graham Number       (8%)  — Benjamin Graham intrinsic value formula

QUALITY SIGNALS
  • Piotroski F-Score (0–8)  — 8-signal fundamental quality test (Piotroski 2000)
      ≥7 = High quality (strong buy filter)   ≤3 = Deteriorating fundamentals
  • Altman Z-Score           — Bankruptcy risk indicator (Altman 1968)
      >2.99 Safe | 1.81–2.99 Grey | <1.81 Distress
  • Gross Profitability      — Novy-Marx (2013): gross profit / total assets
      Higher = durable competitive advantage (moat signal)
  • Sloan Accruals Ratio     — (Net income − Operating CF) / Revenue
      High accruals = earnings quality warning; low = cash-backed profits

ML FEATURE MATRIX (72 features per bar)
  • Technical: RSI, MACD, Bollinger Bands, ATR, SMA crossovers, volume signals
  • Fundamental quality: Piotroski score, gross profitability, accruals, ROA/ROE,
      leverage inversion, current ratio signal (broadcast as time-series constants)
  • Insider: net buy/sell counts, dollar-weighted activity, clustering signals
  • Ensemble: Random Forest (w=1), Gradient Boosting (w=2), Logistic Regression (w=1),
      XGBoost (w=3), LightGBM (w=3) — soft-voting with time-series cross-validation

1) LONG-TERM (FUNDAMENTAL) VIEW
   • 7-method composite fair value vs price: margin of safety or premium.
   • Piotroski F-Score: ±10 pts on long-term score at thresholds 7/5/3/2.
   • Altman Z: hard AVOID in Distress zone; -6 Grey / -18 Distress adjustment.
   • Valuation confidence (# of methods, engine confidence band): down-weights thin data.
   • Insider cluster / net activity (research-weighted score): alignment with management.
   • News stance (bullish/bearish/neutral): sentiment of recent headlines.

2) SHORT-TERM (TACTICAL) VIEW
   • ML classifier direction & probability: pattern in historical features (time-split).
   • Tactical score (RVOL, ATR%, dollar liquidity, range): tradeability vs chop.
   • Price vs 10-day average: mean-reversion CONTEXT only — not a fair value measure.
     A stock above its 10d SMA may simply be trending, not overvalued.
   • Same news stance at reduced weight (noise is high intraday).

3) STANCE (AGGREGATE)
   Maps blended scores to ACCUMULATE / HOLD / TRIM / AVOID / SPECULATIVE / REASSESS.
   Conflicts (e.g. cheap stock but terrible tape, or rich valuation + strong insiders)
   are surfaced explicitly.

4) NEWS MATERIALITY
   Headlines are tagged heuristically (earnings, legal, M&A, macro, etc.) — not NLP-grade.

5) ACADEMIC BASIS
   • Piotroski (2000): "Value Investing: The Use of Historical Financial Statement Information"
   • Novy-Marx (2013): "The Other Side of Value: The Gross Profitability Premium"
   • Altman (1968): "Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy"
   • Jegadeesh & Titman (1993): 12-1 momentum strategy
   • López de Prado (2018): "Advances in Financial Machine Learning" — 25-day embargo, walk-forward CV
   • Fama & French (2015): 5-factor model basis for factor weighting

6) LIMITS
   No transaction costs, slippage, or tax. Models can overfit. Regimes change.
   Altman Z-Score is not reliable for banks/financials (high leverage by design).
   For education only — not financial advice.
"""


def summarize_news_materiality(news_items: Optional[List[dict]], max_items: int = 12) -> str:
    """One-line summary of potentially market-moving headline categories."""
    if not news_items:
        return "No headlines loaded — we couldn’t scan for story-type words."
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
        return (
            f"Scanned {len(news_items)} headlines — no strong “event” words "
            f"(earnings shock, lawsuit, merger, etc.). Still read overall tone yourself."
        )
    top = sorted(counts.items(), key=lambda x: -x[1])[:4]
    parts = [f"{k} ({v})" for k, v in top]
    return (
        f"Saw catalyst-style words in {high_impact} of {min(len(news_items), max_items)} headlines: "
        f"{', '.join(parts)}."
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

    # Pull new quality/risk signals from ValuationResult
    piotroski = getattr(valuation, "piotroski_score", None)
    piotroski_label = getattr(valuation, "piotroski_label", "") or ""
    altman_z = getattr(valuation, "altman_z_score", None)
    altman_zone = getattr(valuation, "altman_zone", "") or ""
    ev_ebitda = getattr(valuation, "ev_ebitda", None)
    pfcf = getattr(valuation, "pfcf", None)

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
        # More methods now available (7 vs 5); scale contribution accordingly
        lt += min(14.0, methods_used * 2.0)

    if _val_data_limited(valuation):
        lt -= 22.0
        bullets.append("Fundamental view down-weighted: fair value data limited or incomplete.")

    # ── Piotroski F-Score quality adjustment ────────────────────────────
    # Academic research shows Piotroski (2000) generates ~7.5% annual alpha
    # in the cross-section; integrate it directly into the LT score.
    if piotroski is not None:
        if piotroski >= 7:
            lt += 10.0
            bullets.append(f"Piotroski quality score: {piotroski_label} — strong fundamentals across 8 criteria.")
        elif piotroski >= 5:
            lt += 4.0
            bullets.append(f"Piotroski quality score: {piotroski_label}.")
        elif piotroski <= 2:
            lt -= 12.0
            bullets.append(f"Piotroski quality score: {piotroski_label} — significant fundamental weakness.")
        elif piotroski <= 3:
            lt -= 5.0

    # ── Altman Z-Score bankruptcy risk ──────────────────────────────────
    if altman_z is not None:
        if altman_zone == "Distress":
            lt -= 18.0
            conflicts.append(
                f"Altman Z-Score = {altman_z:.2f} (DISTRESS zone <1.81). "
                "Elevated bankruptcy risk — verify balance sheet and debt covenants."
            )
        elif altman_zone == "Grey":
            lt -= 6.0
            bullets.append(f"Altman Z-Score = {altman_z:.2f} (Grey zone — moderate balance sheet caution).")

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
    # Altman Distress is a hard override — flag regardless of other signals
    altman_distress = (altman_zone == "Distress") if altman_zone else False

    stance = "HOLD"
    if altman_distress:
        stance = "AVOID / REASSESS — Altman Z distress signal; verify balance sheet urgently"
    elif _val_data_limited(valuation) and abs(st) > abs(lt):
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
    # HIGH requires ml_confidence >= 0.60: sklearn predict_proba is uncalibrated
    # softmax — 0.52 is barely above random and must not be labeled "HIGH".
    # 0.60 is a minimal bar; a calibrated Brier score would be more rigorous.
    data_ok = not _val_data_limited(valuation) and methods_used >= 2
    if data_ok and tac_d.get("tactical_tier") in ("A", "B") and ml_confidence >= 0.60:
        tier_conf = "HIGH"
    elif data_ok or t_score >= 50:
        tier_conf = "MEDIUM"
    else:
        tier_conf = "LOW"

    plain_command = plain_command_for_stance(stance)
    data_trust = data_trust_line_for_tier(tier_conf)
    headline = f"{ticker}: {plain_command}"

    scoring_notes = list(bullets)
    if analyst_consensus and analyst_consensus not in ("", "No analyst rating"):
        scoring_notes.append(f"Wall Street label (Yahoo): {analyst_consensus}.")

    mat = summarize_news_materiality(news_items or [])

    ml_side = "bullish" if ml_direction == 1 else "bearish"
    if news_stance == "BULLISH":
        news_plain = "headlines leaned positive"
    elif news_stance == "BEARISH":
        news_plain = "headlines leaned negative"
    else:
        news_plain = "headlines were mostly neutral"

    # Build long-term label with richer signal attribution
    qual_note = ""
    if piotroski is not None:
        qual_note = f"; Piotroski quality {piotroski}/8"
    altman_note = ""
    if altman_z is not None and altman_zone in ("Grey", "Distress"):
        altman_note = f"; Altman Z={altman_z:.2f} ({altman_zone})"
    ev_note = ""
    if ev_ebitda is not None:
        ev_note = f"; EV/EBITDA {ev_ebitda:.1f}x"

    long_term = (
        f"{lt_label} — blends (1) 7-method fair value (DCF, EV/EBITDA, P/FCF, PE, PEG, PB, Graham), "
        f"(2) insider buys/sells, and (3) news ({news_plain})"
        f"{qual_note}{altman_note}{ev_note}."
    )

    if rvol < 0.85:
        vol_words = "Volume is below its recent norm"
    elif rvol > 1.15:
        vol_words = "Volume is above its recent norm"
    else:
        vol_words = "Volume is near its recent norm"
    short_term = (
        f"{st_label} — near-term model leans {ml_side} (about {ml_confidence * 100:.0f}% sure of that call). "
        f"{vol_words}; day-to-day price swings near {atrp:.1f}% of price; "
        f"trading ease grade {tier}."
    )

    summary_bullets: List[str] = []
    if conflicts:
        summary_bullets.append("Heads-up: " + conflicts[0])
    for note in scoring_notes:
        if len(summary_bullets) >= 4:
            break
        summary_bullets.append(note)

    return QuantAnalystVerdict(
        headline=headline,
        long_term=long_term,
        short_term=short_term,
        stance=stance,
        confidence_tier=tier_conf,
        bullets=summary_bullets[:4],
        conflicts=conflicts[:4],
        news_materiality_line=mat,
        methodology_short="Blends several signals; see Methodology for limits.",
        plain_command=plain_command,
        data_trust_line=data_trust,
    )


def format_verdict_for_summary(v: QuantAnalystVerdict) -> str:
    """Plain text block for Analysis Summary."""
    pc = v.plain_command or plain_command_for_stance(v.stance)
    dt = v.data_trust_line or data_trust_line_for_tier(v.confidence_tier)
    lines = [
        "=" * 70,
        "  SIMPLE QUANT READ (education only — not advice)",
        f"  {v.headline}",
        f"  {dt}",
        "",
        f"  Long-term:  {v.long_term}",
        f"  Short-term: {v.short_term}",
        f"  What to do: {pc}",
        f"  News: {v.news_materiality_line}",
        "",
    ]
    for b in v.bullets[:4]:
        lines.append(f"    • {b}")
    if len(v.conflicts) > 1:
        lines.append("  More to reconcile:")
        for c in v.conflicts[1:4]:
            lines.append(f"    • {c}")
    lines.append("=" * 70)
    return "\n".join(lines)
