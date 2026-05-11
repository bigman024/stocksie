"""
verdict.py — Per-pattern and ensemble verdicts for Phase 1.

Per-pattern verdict:
  (a) TRADEABLE    — positive expectancy, ≥2 of 3 regimes positive, p<0.05, n≥30
  (b) MARGINAL     — positive expectancy but fails ≥1 condition
  (c) NOT TRADEABLE — negative expectancy or only 1 regime works

Ensemble verdict:
  ≥2 TRADEABLE → PROCEED TO PHASE 2
  0-1 TRADEABLE → PHASE 1 COMPLETE: No edge found.
"""

from __future__ import annotations

from typing import List, Tuple

from src.backtest.pattern_backtest import PatternMetrics

MIN_SIGNALS = 30
P_VALUE_THRESHOLD = 0.05


def per_pattern_verdict(m: PatternMetrics) -> Tuple[str, str]:
    """Returns (verdict_label, reason_string)."""
    if m.n_trades < MIN_SIGNALS:
        return "NOT TRADEABLE", f"too few signals ({m.n_trades} < {MIN_SIGNALS} required)"

    if m.expectancy <= 0:
        return "NOT TRADEABLE", f"negative expectancy ({m.expectancy:.3%})"

    positive_regimes = sum(1 for wr in m.regime_win_rates.values() if wr > 0.50)
    total_regimes = len(m.regime_win_rates)

    regime_ok = positive_regimes >= min(2, total_regimes)
    sig_ok = m.p_value < P_VALUE_THRESHOLD

    if regime_ok and sig_ok:
        return "TRADEABLE", (
            f"expectancy={m.expectancy:.3%}, win_rate={m.win_rate:.1%}, "
            f"p={m.p_value:.4f}, positive in {positive_regimes}/{total_regimes} regimes"
        )
    elif m.expectancy > 0:
        reasons = []
        if not regime_ok:
            reasons.append(f"only {positive_regimes}/{total_regimes} positive regimes")
        if not sig_ok:
            reasons.append(f"p={m.p_value:.4f} not significant")
        return "MARGINAL", f"expectancy={m.expectancy:.3%} but: {', '.join(reasons)}"
    else:
        return "NOT TRADEABLE", f"expectancy={m.expectancy:.3%}"


def print_pattern_report(m: PatternMetrics) -> str:
    verdict, reason = per_pattern_verdict(m)
    info_tag = " [INFORMATIONAL ONLY]" if m.informational_only else ""
    lines = [
        f"\n  ── {m.pattern_name}{info_tag} ──",
        f"  Signals: {m.n_signals}  |  Trades simulated: {m.n_trades}",
        f"  Win rate: {m.win_rate:.1%}  |  Avg winner: {m.avg_winner_pct:.2%}  |  Avg loser: {m.avg_loser_pct:.2%}",
        f"  Expectancy: {m.expectancy:.3%}  |  Max consec losses: {m.max_consecutive_losses}",
        f"  p-value (binomial vs 50%): {m.p_value:.4f}",
    ]
    if m.regime_win_rates:
        lines.append("  Regime win rates:")
        for regime, wr in sorted(m.regime_win_rates.items()):
            lines.append(f"    {regime:<20} {wr:.1%}")
    lines.append(f"\n  VERDICT: *** {verdict} *** — {reason}")
    report = "\n".join(lines)
    print(report)
    return verdict


def ensemble_verdict(verdicts: List[Tuple[str, str]]) -> None:
    tradeable = [name for name, v in verdicts if v == "TRADEABLE"]
    marginal = [name for name, v in verdicts if v == "MARGINAL"]
    not_tradeable = [name for name, v in verdicts if v == "NOT TRADEABLE"]

    print("\n" + "═" * 60)
    print("  PHASE 1 ENSEMBLE VERDICT")
    print("═" * 60)
    print(f"  TRADEABLE:     {tradeable or 'none'}")
    print(f"  MARGINAL:      {marginal or 'none'}")
    print(f"  NOT TRADEABLE: {not_tradeable or 'none'}")
    print()

    if len(tradeable) >= 2:
        print(f"  *** PROCEED TO PHASE 2 ***")
        print(f"  Build live scanner for: {', '.join(tradeable)}")
    elif len(tradeable) == 1:
        print(f"  *** INCONCLUSIVE ***")
        print(f"  Only 1 tradeable pattern ({tradeable[0]}). Need ≥2 to proceed.")
        print(f"  Options: (1) Widen universe and re-run. (2) Accept no edge — stop here.")
    else:
        print(f"  *** PHASE 1 COMPLETE: NO EDGE FOUND ***")
        print(f"  0 patterns passed all criteria on this universe.")
        print(f"  Retail short-term pattern trading does not work for this trader")
        print(f"  on this universe with these patterns. Project complete.")
    print("═" * 60 + "\n")
