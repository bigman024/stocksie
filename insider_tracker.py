"""
insider_tracker.py — Suspicious insider-trade detection & scoring.

Flags abnormal trading patterns by corporate officers, directors, and
politically-exposed persons (PEPs).  Heuristics are intentionally simple
so the code stays readable — real quant funds layer much deeper analysis.

Suspicious-trade heuristics
---------------------------
1. **Cluster trades**  — multiple insiders trading within a short window.
2. **Outsized trades** — transaction value far above the insider's average.
3. **Pre-event trades** — trades shortly before large price moves.
4. **Contrarian trades** — insiders buying while the market sells (or v/v).
5. **Title-weighted**  — C-suite / board trades receive higher weight.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Title importance weights ─────────────────────────────────────────
TITLE_WEIGHTS = {
    "ceo":       1.0,  "chief executive":   1.0,
    "cfo":       0.95, "chief financial":   0.95,
    "coo":       0.90, "chief operating":   0.90,
    "cto":       0.85, "chief technology":  0.85,
    "president": 0.85,
    "director":  0.80, "board":             0.80,
    "vp":        0.70, "vice president":    0.70,
    "svp":       0.70, "senior vice":       0.70,
    "evp":       0.70, "executive vice":    0.70,
    "officer":   0.65,
    "secretary": 0.55, "treasurer":         0.55,
    "general counsel": 0.75,
    "senator":   1.0,  "representative":    1.0,
    "congress":  1.0,  "governor":          0.95,
    "speaker":   1.0,  "committee chair":   0.95,
}


@dataclass
class SuspiciousFlag:
    """One suspicious-trade alert."""
    date: str
    insider_name: str
    title: str
    reason: str
    severity: str          # LOW / MEDIUM / HIGH / CRITICAL
    score: float           # 0-100
    details: str


def _title_weight(title: str) -> float:
    """Score an insider's title — higher = more market-moving."""
    if not title or pd.isna(title):
        return 0.5
    t = str(title).lower()
    best = 0.5
    for keyword, weight in TITLE_WEIGHTS.items():
        if keyword in t:
            best = max(best, weight)
    return best


def _severity_label(score: float) -> str:
    if score >= 80:
        return "CRITICAL"
    if score >= 60:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


# =====================================================================
#  Core analysis
# =====================================================================

def analyze_insider_activity(
    insider_df: pd.DataFrame,
    price_df: pd.DataFrame,
) -> List[SuspiciousFlag]:
    """
    Run all heuristics and return a list of SuspiciousFlag objects
    sorted by severity (highest first).
    """
    flags: List[SuspiciousFlag] = []

    if insider_df is None or insider_df.empty:
        return flags

    insider_df = insider_df.copy()
    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.dropna(subset=["date"], inplace=True)

    flags += _detect_cluster_trades(insider_df)
    flags += _detect_outsized_trades(insider_df)
    flags += _detect_pre_move_trades(insider_df, price_df)
    flags += _detect_contrarian_trades(insider_df, price_df)

    # Sort by score descending
    flags.sort(key=lambda f: f.score, reverse=True)
    logger.info("Insider analysis found %d suspicious flags", len(flags))
    return flags


# ── 1. Cluster trades ────────────────────────────────────────────────

def _detect_cluster_trades(
    insider_df: pd.DataFrame,
    window_days: int = 7,
    min_cluster: int = 3,
) -> List[SuspiciousFlag]:
    """Flag dates where ≥ min_cluster distinct insiders traded within a window.

    Uses a greedy non-overlapping selection to avoid raising duplicate alerts
    for the same cluster: once a date range is flagged, subsequent dates that
    fall within the already-flagged window are skipped.
    """
    flags = []
    if "insider_name" not in insider_df.columns:
        return flags

    df = insider_df.sort_values("date")
    dates = df["date"].dt.date.unique()

    # Collect all qualifying windows first, then deduplicate
    candidates = []
    for d in dates:
        window_start = pd.Timestamp(d) - pd.Timedelta(days=window_days)
        window_end = pd.Timestamp(d) + pd.Timedelta(days=1)
        mask = (df["date"] >= window_start) & (df["date"] < window_end)
        window_trades = df[mask]

        names = window_trades["insider_name"].dropna().unique()
        if len(names) >= min_cluster:
            max_w = max(
                _title_weight(row.get("title"))
                for _, row in window_trades.iterrows()
            )
            score = min(100, 40 + len(names) * 8 + max_w * 20)
            candidates.append((d, names, score, window_days))

    # Greedy dedup: keep highest-scoring flag; skip any date already covered
    # by a previously selected window.
    candidates.sort(key=lambda x: -x[2])
    covered_ranges: List[tuple] = []

    for d, names, score, win in candidates:
        d_ts = pd.Timestamp(d)
        already_covered = any(
            abs((d_ts - pd.Timestamp(prev_d)).days) <= win
            for prev_d in covered_ranges
        )
        if already_covered:
            continue
        covered_ranges.append(d)
        flags.append(SuspiciousFlag(
            date=str(d),
            insider_name=", ".join(list(names)[:5]),
            title="Multiple Insiders",
            reason="CLUSTER TRADE",
            severity=_severity_label(score),
            score=round(score, 1),
            details=(
                f"{len(names)} insiders traded within {win}-day window "
                f"around {d}."
            ),
        ))
    return flags


# ── 2. Outsized trades ──────────────────────────────────────────────

def _detect_outsized_trades(
    insider_df: pd.DataFrame,
    z_threshold: float = 2.0,
) -> List[SuspiciousFlag]:
    """Flag trades whose dollar value is > z_threshold σ above that insider's mean."""
    flags = []
    if "value" not in insider_df.columns:
        return flags

    df = insider_df.copy()
    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df.dropna(subset=["value_num"], inplace=True)

    if df.empty:
        return flags

    for name, grp in df.groupby("insider_name"):
        if len(grp) < 3 or pd.isna(name):
            continue
        mean_v = grp["value_num"].mean()
        std_v  = grp["value_num"].std()
        if std_v < 1:
            continue
        for _, row in grp.iterrows():
            z = (row["value_num"] - mean_v) / std_v
            if z >= z_threshold:
                tw = _title_weight(row.get("title"))
                score = min(100, 35 + z * 12 + tw * 25)
                flags.append(SuspiciousFlag(
                    date=str(row["date"].date()) if hasattr(row["date"], "date") else str(row["date"]),
                    insider_name=str(name),
                    title=str(row.get("title", "")),
                    reason="OUTSIZED TRADE",
                    severity=_severity_label(score),
                    score=round(score, 1),
                    details=(
                        f"Trade value ${row['value_num']:,.0f} is {z:.1f}σ above "
                        f"{name}'s average of ${mean_v:,.0f}."
                    ),
                ))
    return flags


# ── 3. Pre-event trades ─────────────────────────────────────────────

def _detect_pre_move_trades(
    insider_df: pd.DataFrame,
    price_df: pd.DataFrame,
    look_ahead: int = 10,
    move_threshold: float = 0.05,
) -> List[SuspiciousFlag]:
    """Flag trades made ≤ look_ahead days before a ≥ move_threshold price swing."""
    flags = []
    if price_df is None or price_df.empty:
        return flags

    df = insider_df.copy()
    closes = price_df["Close"]

    for _, row in df.iterrows():
        trade_date = row["date"]
        if pd.isna(trade_date):
            continue
        # 10b5-1 pre-scheduled trades have no predictive information
        if _is_10b5_plan(row):
            continue

        # Find future price window
        future = closes[closes.index >= trade_date]
        if len(future) < look_ahead + 1:
            continue

        start_price = future.iloc[0]
        end_price = future.iloc[min(look_ahead, len(future) - 1)]
        pct_move = (end_price - start_price) / start_price

        is_buy = _is_buy(row)
        if abs(pct_move) >= move_threshold:
            # Profitable if buy before up-move, or sell before down-move
            profitable = (is_buy and pct_move > 0) or (not is_buy and pct_move < 0)
            if profitable:
                tw = _title_weight(row.get("title"))
                score = min(100, 50 + abs(pct_move) * 200 + tw * 20)
                direction = "rose" if pct_move > 0 else "fell"
                flags.append(SuspiciousFlag(
                    date=str(trade_date.date()) if hasattr(trade_date, "date") else str(trade_date),
                    insider_name=str(row.get("insider_name", "Unknown")),
                    title=str(row.get("title", "")),
                    reason="PRE-MOVE TRADE",
                    severity=_severity_label(score),
                    score=round(score, 1),
                    details=(
                        f"{'Bought' if is_buy else 'Sold'} before price "
                        f"{direction} {abs(pct_move)*100:.1f}% within {look_ahead} days."
                    ),
                ))
    return flags


# ── 4. Contrarian trades ────────────────────────────────────────────

def _detect_contrarian_trades(
    insider_df: pd.DataFrame,
    price_df: pd.DataFrame,
    lookback: int = 20,
    trend_threshold: float = -0.05,
) -> List[SuspiciousFlag]:
    """Flag insiders who buy heavily during a market down-trend (contrarian signal)."""
    flags = []
    if price_df is None or price_df.empty:
        return flags

    closes = price_df["Close"]
    df = insider_df.copy()

    for _, row in df.iterrows():
        if not _is_buy(row):
            continue
        trade_date = row["date"]
        if pd.isna(trade_date):
            continue
        # 10b5-1 pre-scheduled buys carry no contrarian signal
        if _is_10b5_plan(row):
            continue

        past = closes[closes.index <= trade_date]
        if len(past) < lookback:
            continue

        recent_return = (past.iloc[-1] / past.iloc[-lookback]) - 1
        if recent_return <= trend_threshold:
            tw = _title_weight(row.get("title"))
            score = min(100, 40 + abs(recent_return) * 150 + tw * 25)
            flags.append(SuspiciousFlag(
                date=str(trade_date.date()) if hasattr(trade_date, "date") else str(trade_date),
                insider_name=str(row.get("insider_name", "Unknown")),
                title=str(row.get("title", "")),
                reason="CONTRARIAN BUY",
                severity=_severity_label(score),
                score=round(score, 1),
                details=(
                    f"Bought while stock was down {recent_return*100:.1f}% over "
                    f"prior {lookback} days — possible informed contrarian bet."
                ),
            ))
    return flags


# =====================================================================
#  Summary report
# =====================================================================

def generate_insider_report(flags: List[SuspiciousFlag]) -> str:
    """Pretty-print all suspicious flags into a text report."""
    if not flags:
        return "✅ No suspicious insider-trading patterns detected."

    lines = [
        "═" * 65,
        "  INSIDER TRADING ANALYSIS — SUSPICIOUS ACTIVITY REPORT",
        "═" * 65,
        "",
        f"  Total alerts: {len(flags)}",
        f"  CRITICAL: {sum(1 for f in flags if f.severity == 'CRITICAL')}",
        f"  HIGH:     {sum(1 for f in flags if f.severity == 'HIGH')}",
        f"  MEDIUM:   {sum(1 for f in flags if f.severity == 'MEDIUM')}",
        f"  LOW:      {sum(1 for f in flags if f.severity == 'LOW')}",
        "",
        "─" * 65,
    ]

    for i, f in enumerate(flags, 1):
        sev_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}.get(f.severity, "⚪")
        lines += [
            f"  {sev_icon} Alert #{i}  [{f.severity}]  Score: {f.score}/100",
            f"  Date:    {f.date}",
            f"  Insider: {f.insider_name}  ({f.title})",
            f"  Reason:  {f.reason}",
            f"  Detail:  {f.details}",
            "─" * 65,
        ]

    lines += [
        "",
        "  ⚠  This is an automated heuristic analysis for educational purposes.",
        "     It does NOT constitute evidence of illegal activity.",
        "═" * 65,
    ]
    return "\n".join(lines)


# ── helpers ──────────────────────────────────────────────────────────

def _is_buy(row) -> bool:
    """True only for discretionary open-market purchases.

    Awards, grants, and option exercises are mandatory/scheduled disclosures
    with no information content for future price direction and must not be
    counted as bullish signals.
    """
    txt = str(row.get("transaction_type", "")).lower()
    # Exclude non-discretionary transactions first
    if any(k in txt for k in ("award", "grant", "exercise", "conv")):
        return False
    return any(k in txt for k in ("purchase", "buy", "acqui"))


def _is_10b5_plan(row) -> bool:
    """True if the transaction appears to be part of a pre-scheduled 10b5-1 plan.

    10b5-1 plan trades are pre-scheduled months in advance and carry no
    information about the insider's current view of the stock.  They should
    be down-weighted or excluded from directional signals.
    SEC Form 4 footnotes often reference '10b5-1' or 'Rule 10b5-1'.
    """
    for field in ("transaction_type", "footnotes", "notes", "plan_type"):
        txt = str(row.get(field, "") or "").lower()
        if "10b5" in txt or "10b-5" in txt or "rule 10b5" in txt:
            return True
    return False
