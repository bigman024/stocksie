#!/usr/bin/env python3
"""
apply_valuation_patch.py
========================
Run this script once from the stock_predictor directory to inject
the valuation feature into main.py.

Usage:
    python3 apply_valuation_patch.py

Creates a backup at main.py.bak before patching.
"""

import os
import re
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_PY = os.path.join(SCRIPT_DIR, "main.py")
BACKUP   = os.path.join(SCRIPT_DIR, "main.py.bak")

if not os.path.exists(MAIN_PY):
    print("ERROR: main.py not found in", SCRIPT_DIR)
    sys.exit(1)

# ── Read original ─────────────────────────────────────────────────────
with open(MAIN_PY, "r", encoding="utf-8") as f:
    src = f.read()

# ── Back up ───────────────────────────────────────────────────────────
shutil.copy2(MAIN_PY, BACKUP)
print(f"Backed up main.py → {BACKUP}")

# Track changes made
changes = 0

# ─────────────────────────────────────────────────────────────────────
# CHANGE 1: Import valuation_engine after sklearn imports
# ─────────────────────────────────────────────────────────────────────
IMPORT_MARKER = "from sklearn.preprocessing import StandardScaler"
IMPORT_ADDITION = """
# ── Valuation Engine ─────────────────────────────────────────────────
from valuation_engine import (
    run_valuation,
    generate_valuation_report,
    ValuationResult,
)"""

if IMPORT_MARKER in src and "from valuation_engine import" not in src:
    src = src.replace(
        IMPORT_MARKER,
        IMPORT_MARKER + IMPORT_ADDITION,
        1
    )
    print("✓ Change 1: Added valuation_engine import")
    changes += 1
else:
    print("⚠ Change 1: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 2: Add _valuation_result to __init__ state
# ─────────────────────────────────────────────────────────────────────
INIT_MARKER = "        self._live_results = []"
INIT_ADDITION = "\n        self._valuation_result = None   # latest ValuationResult"

if INIT_MARKER in src and "_valuation_result" not in src:
    src = src.replace(
        INIT_MARKER,
        INIT_MARKER + INIT_ADDITION,
        1
    )
    print("✓ Change 2: Added _valuation_result to __init__")
    changes += 1
else:
    print("⚠ Change 2: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 3a: Register the tab in the notebook
# ─────────────────────────────────────────────────────────────────────
TAB_MARKER = '        self._nb.add(self._tab_models,  text="  Model Results  ")'
TAB_ADDITION = """
        self._tab_valuation = tk.Frame(self._nb, bg=BG)
        self._nb.add(self._tab_valuation, text="  Valuation  ")"""

if TAB_MARKER in src and '_tab_valuation' not in src:
    src = src.replace(
        TAB_MARKER,
        TAB_MARKER + TAB_ADDITION,
        1
    )
    print("✓ Change 3a: Added Valuation tab to notebook")
    changes += 1
else:
    print("⚠ Change 3a: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 3b: Call _build_valuation() after _build_models()
# ─────────────────────────────────────────────────────────────────────
BUILD_MARKER = "        self._build_models()"
BUILD_ADDITION = "\n        self._build_valuation()"

if BUILD_MARKER in src and "_build_valuation()" not in src:
    src = src.replace(
        BUILD_MARKER,
        BUILD_MARKER + BUILD_ADDITION,
        1
    )
    print("✓ Change 3b: Added _build_valuation() call")
    changes += 1
else:
    print("⚠ Change 3b: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 4: Add valuation call in _worker() after news fetch
# ─────────────────────────────────────────────────────────────────────
WORKER_MARKER = "            self._news_items = news_items"
WORKER_ADDITION = """

            # ── Valuation Analysis ───────────────────────────────────
            self._set_status(f"Running valuation analysis for {ticker}...")
            try:
                valuation = run_valuation(ticker, info)
            except Exception as exc:
                logger.warning("Valuation analysis failed: %s", exc)
                valuation = None"""

if WORKER_MARKER in src and "run_valuation(ticker" not in src:
    src = src.replace(
        WORKER_MARKER,
        WORKER_MARKER + WORKER_ADDITION,
        1
    )
    print("✓ Change 4: Added valuation call in _worker()")
    changes += 1
else:
    print("⚠ Change 4: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 5a: Pass valuation to _update_ui() call in _worker()
# ─────────────────────────────────────────────────────────────────────
# Find the self.after(0, lambda: self._update_ui(...)) call and add valuation
UI_CALL_OLD = "            self.after(0, lambda: self._update_ui(\n                ticker, info, price_df, insider_df, feature_df,\n                results, flags, best_name, direction, confidence, horizon,\n                news_items, multi_horizon_preds))"
UI_CALL_NEW = "            self.after(0, lambda: self._update_ui(\n                ticker, info, price_df, insider_df, feature_df,\n                results, flags, best_name, direction, confidence, horizon,\n                news_items, multi_horizon_preds, valuation))"

if UI_CALL_OLD in src:
    src = src.replace(UI_CALL_OLD, UI_CALL_NEW, 1)
    print("✓ Change 5a: Updated _update_ui() call to include valuation")
    changes += 1
else:
    print("⚠ Change 5a: Skipped (marker not found — may need manual adjustment)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 5b: Update _update_ui() signature to accept valuation param
# ─────────────────────────────────────────────────────────────────────
UI_SIG_OLD = "    def _update_ui(self, ticker, info, price_df, insider_df, feature_df,\n                   results, flags, best_name, direction, confidence, horizon,\n                   news_items=None, multi_horizon_preds=None):"
UI_SIG_NEW = "    def _update_ui(self, ticker, info, price_df, insider_df, feature_df,\n                   results, flags, best_name, direction, confidence, horizon,\n                   news_items=None, multi_horizon_preds=None, valuation=None):"

if UI_SIG_OLD in src:
    src = src.replace(UI_SIG_OLD, UI_SIG_NEW, 1)
    print("✓ Change 5b: Updated _update_ui() signature")
    changes += 1
else:
    print("⚠ Change 5b: Skipped (signature not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 5c: Call _draw_valuation() inside _update_ui()
# ─────────────────────────────────────────────────────────────────────
DRAW_MARKER = "        self._draw_feature_importance(results)"
DRAW_ADDITION = """

        # Valuation tab
        self._valuation_result = valuation
        self._draw_valuation(valuation)"""

if DRAW_MARKER in src and "_draw_valuation(valuation)" not in src:
    src = src.replace(
        DRAW_MARKER,
        DRAW_MARKER + DRAW_ADDITION,
        1
    )
    print("✓ Change 5c: Added _draw_valuation() call in _update_ui()")
    changes += 1
else:
    print("⚠ Change 5c: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 6: Add ScreenerResult valuation fields + display in screener
# ─────────────────────────────────────────────────────────────────────
# Add valuation_verdict to screener table column list
SCR_COL_OLD = '        scr_cols = ("Rank", "Signal", "Ticker", "Company", "Sector", "Price",\n                    "Day %", "Score", "Insider", "ML %", "Buys", "Sells", "Net",\n                    "Key Insiders", "Last Trade", "Since Buy %", "Alerts")'
SCR_COL_NEW = '        scr_cols = ("Rank", "Signal", "Ticker", "Company", "Sector", "Price",\n                    "Day %", "Score", "Insider", "ML %", "Buys", "Sells", "Net",\n                    "Key Insiders", "Last Trade", "Since Buy %", "Valuation", "Alerts")'

if SCR_COL_OLD in src and '"Valuation"' not in src:
    src = src.replace(SCR_COL_OLD, SCR_COL_NEW, 1)
    print("✓ Change 6a: Added Valuation column to screener")
    changes += 1
else:
    print("⚠ Change 6a: Skipped")

# Add Valuation to col_widths dict
COL_WIDTH_OLD = '            "Since Buy %": 80, "Alerts": 45,'
COL_WIDTH_NEW = '            "Since Buy %": 80, "Valuation": 130, "Alerts": 45,'

if COL_WIDTH_OLD in src and '"Valuation": 130' not in src:
    src = src.replace(COL_WIDTH_OLD, COL_WIDTH_NEW, 1)
    print("✓ Change 6b: Added Valuation column width")
    changes += 1
else:
    print("⚠ Change 6b: Skipped")

# ─────────────────────────────────────────────────────────────────────
# CHANGE 7: Add _build_valuation() and _draw_valuation() methods
# ─────────────────────────────────────────────────────────────────────
# Insert the big method block just before _draw_feature_importance
METHODS_MARKER = "    def _draw_feature_importance(self, results):"

VALUATION_METHODS = '''    # ── Valuation Tab ────────────────────────────────────────────────
    def _build_valuation(self):
        """Build the Valuation tab UI."""
        f = self._tab_valuation

        _, hdr_card = _make_card(f, title=None,
                                  border_color="#7c3aed",
                                  bg="#120d1f",
                                  padx=16, pady=10,
                                  margin_y=(8, 4))
        hdr_inner = tk.Frame(hdr_card, bg="#120d1f")
        hdr_inner.pack(fill="x")
        self._val_title_label = tk.Label(
            hdr_inner,
            text="Stock Valuation — Is This Stock Overpriced or Underpriced?",
            font=FONT_H2, bg="#120d1f", fg="#a78bfa")
        self._val_title_label.pack(side="left")

        self._val_refresh_btn = tk.Button(
            hdr_inner, text="Refresh Valuation", font=FONT_SM,
            bg="#7c3aed", fg="#fff", activebackground="#6d28d9",
            relief="flat", padx=10, cursor="hand2",
            command=self._refresh_valuation)
        self._val_refresh_btn.pack(side="right")

        # Verdict banner
        self._val_banner_border = tk.Frame(f, bg="#2d1f4a", bd=0)
        self._val_banner_border.pack(fill="x", padx=12, pady=(2, 4))
        self._val_banner_inner = tk.Frame(self._val_banner_border,
                                           bg="#1a1030", padx=24, pady=14)
        self._val_banner_inner.pack(fill="x", padx=1, pady=1)

        self._val_verdict_label = tk.Label(
            self._val_banner_inner,
            text="Select a stock from the Screener to see valuation",
            font=("Segoe UI", 20, "bold"), bg="#1a1030", fg="#555")
        self._val_verdict_label.pack(anchor="w")

        self._val_price_label = tk.Label(
            self._val_banner_inner, text="",
            font=("Consolas", 13), bg="#1a1030", fg=FG)
        self._val_price_label.pack(anchor="w", pady=(6, 0))

        # Quick stats row
        _, stats_card = _make_card(f, title="Composite Valuation Stats",
                                    padx=12, pady=10,
                                    border_color="#2d1f4a",
                                    margin_x=12, margin_y=(2, 4))
        self._val_stats_frame = tk.Frame(stats_card, bg=BG_CARD)
        self._val_stats_frame.pack(fill="x")

        # Five-method breakdown
        _, methods_card = _make_card(
            f, title="Five-Method Breakdown",
            title_fg="#a78bfa", border_color="#2d1f4a",
            padx=12, pady=10, margin_x=12, margin_y=(2, 4))
        self._val_methods_frame = tk.Frame(methods_card, bg=BG_CARD)
        self._val_methods_frame.pack(fill="x")

        # Full report
        _, report_card = _make_card(f, title="Full Valuation Report",
                                     title_fg="#a78bfa", border_color="#2d1f4a",
                                     padx=8, pady=8, fill="both", expand=True,
                                     margin_x=12, margin_y=(2, 8))
        self._val_text = scrolledtext.ScrolledText(
            report_card, font=FONT_MONO, bg="#0d0a1a", fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=16,
            highlightthickness=1, highlightbackground="#2d1f4a",
            highlightcolor="#7c3aed")
        self._val_text.pack(fill="both", expand=True)
        self._val_text.tag_configure("over",  foreground=RED_C)
        self._val_text.tag_configure("under", foreground=GREEN_C)
        self._val_text.tag_configure("fair",  foreground=ACCENT)
        self._val_text.tag_configure("hdr",   foreground="#a78bfa",
                                      font=("Consolas", 11, "bold"))
        self._val_text.insert("1.0",
            "\\n\\n    Select a stock from the Screener and double-click to analyze.\\n\\n"
            "    The Valuation tab will show whether the stock is:\\n"
            "      • OVERPRICED    — trading above estimated fair value\\n"
            "      • FAIRLY VALUED — near estimated fair value\\n"
            "      • UNDERPRICED   — trading below estimated fair value\\n\\n"
            "    Five valuation methods combined:\\n"
            "      1. P/E Ratio Analysis   (25% weight)\\n"
            "      2. DCF Fair Value        (25% weight)\\n"
            "      3. PEG Ratio Analysis   (20% weight)\\n"
            "      4. Price/Book Ratio     (15% weight)\\n"
            "      5. Graham Number        (15% weight)\\n")

    def _draw_valuation(self, result):
        """Populate the Valuation tab with analysis results."""
        if result is None:
            self._val_verdict_label.config(
                text="Valuation data unavailable (insufficient fundamental data)",
                fg="#555")
            self._val_price_label.config(text="")
            return

        v = result
        prem = v.composite_premium_pct

        # Color based on premium
        if prem is None:
            verdict_color = "#888"
        elif prem > 15:
            verdict_color = RED_C
        elif prem > 5:
            verdict_color = ORANGE_C
        elif prem >= -5:
            verdict_color = ACCENT
        elif prem >= -15:
            verdict_color = "#7bed9f"
        else:
            verdict_color = GREEN_C

        # Verdict banner
        self._val_verdict_label.config(
            text=f"{v.ticker}  ->  {v.composite_verdict}", fg=verdict_color)

        if prem is not None and v.composite_fair_value:
            updown = v.upside_downside()
            ud_sign = "+" if (updown or 0) >= 0 else ""
            prem_sign = "+" if prem >= 0 else ""
            self._val_price_label.config(
                text=(
                    f"Current: ${v.current_price:,.2f}   "
                    f"Fair Value: ${v.composite_fair_value:,.2f}   "
                    f"Premium: {prem_sign}{prem:.1f}%   "
                    f"Upside/downside: {ud_sign}{updown:.1f}%   "
                    f"Confidence: {v.composite_confidence}  ({v.methods_used}/5 methods)"
                ), fg=FG)
        else:
            self._val_price_label.config(
                text=f"Current: ${v.current_price:,.2f}   Confidence: {v.composite_confidence}",
                fg=FG)

        # Quick stats
        for w in self._val_stats_frame.winfo_children():
            w.destroy()
        stat_items = []
        if prem is not None:
            s = "+" if prem >= 0 else ""
            stat_items.append((f"{s}{prem:.1f}%", "Premium to Fair Value", verdict_color))
        if v.composite_fair_value:
            stat_items.append((f"${v.composite_fair_value:,.2f}", "Composite Fair Value", "#a78bfa"))
        if v.pe_ratio:
            stat_items.append((f"{v.pe_ratio:.1f}x", "P/E Ratio", FG))
        if v.peg_ratio:
            stat_items.append((f"{v.peg_ratio:.2f}x", "PEG Ratio", FG))
        if v.pb_ratio:
            stat_items.append((f"{v.pb_ratio:.1f}x", "Price/Book", FG))
        if v.eps:
            stat_items.append((f"${v.eps:.2f}", "EPS (TTM)", FG))
        for val, label, clr in stat_items[:6]:
            _make_stat_box(self._val_stats_frame, val, label, color=clr,
                           bg=BG_CARD_ALT, border_color="#2d1f4a")

        # Five-method breakdown
        for w in self._val_methods_frame.winfo_children():
            w.destroy()
        methods = [
            ("P/E (25%)",    v.pe_analysis),
            ("DCF (25%)",    v.dcf_analysis),
            ("PEG (20%)",    v.peg_analysis),
            ("P/B (15%)",    v.pb_analysis),
            ("Graham (15%)", v.graham_analysis),
        ]
        for label, m in methods:
            mb_outer = tk.Frame(self._val_methods_frame, bg="#2d1f4a")
            mb_outer.pack(side="left", fill="both", expand=True, padx=3, pady=2)
            mb_inner = tk.Frame(mb_outer, bg="#120d1f", padx=10, pady=8)
            mb_inner.pack(fill="both", expand=True, padx=1, pady=1)
            tk.Label(mb_inner, text=label, font=("Segoe UI", 8, "bold"),
                     bg="#120d1f", fg="#a78bfa").pack(anchor="w")
            if m is None or m.premium_pct is None:
                tk.Label(mb_inner, text="N/A", font=FONT_SM, bg="#120d1f", fg="#555").pack(anchor="w", pady=2)
                tk.Label(mb_inner, text="Insufficient data", font=FONT_XS, bg="#120d1f", fg="#444").pack(anchor="w")
                continue
            mp = m.premium_pct
            if mp > 15:    mc = RED_C
            elif mp > 5:   mc = ORANGE_C
            elif mp >= -5: mc = ACCENT
            elif mp >= -15:mc = "#7bed9f"
            else:          mc = GREEN_C
            ms = "+" if mp >= 0 else ""
            tk.Label(mb_inner, text=f"{ms}{mp:.1f}%", font=("Segoe UI", 14, "bold"),
                     bg="#120d1f", fg=mc).pack(anchor="w", pady=(4, 0))
            tk.Label(mb_inner, text=m.verdict.replace("SIGNIFICANTLY ", "SIG. "),
                     font=FONT_XS, bg="#120d1f", fg=mc).pack(anchor="w")
            if m.fair_value:
                tk.Label(mb_inner, text=f"FV: ${m.fair_value:,.2f}",
                         font=("Consolas", 9), bg="#120d1f", fg=DIM).pack(anchor="w", pady=(4, 0))

        # Full report text
        self._val_text.delete("1.0", "end")
        report = generate_valuation_report(v)
        self._val_text.insert("1.0", report)
        # Color tags
        lines_list = self._val_text.get("1.0", "end").split("\\n")
        for i, line in enumerate(lines_list, 1):
            start, end = f"{i}.0", f"{i}.end"
            if any(w in line for w in ["SIGNIFICANTLY OVERVALUED", "OVERVALUED"]):
                self._val_text.tag_add("over", start, end)
            elif any(w in line for w in ["SIGNIFICANTLY UNDERVALUED", "UNDERVALUED"]):
                self._val_text.tag_add("under", start, end)
            elif "FAIRLY VALUED" in line:
                self._val_text.tag_add("fair", start, end)
            elif line.startswith("  VERDICT") or "===" in line:
                self._val_text.tag_add("hdr", start, end)
        self._val_title_label.config(
            text=f"{v.ticker} — {v.composite_verdict}  "
                 f"({v.composite_confidence} confidence, {v.methods_used}/5 methods)",
            fg=verdict_color)

    def _refresh_valuation(self):
        """Re-run valuation for the current ticker."""
        if not self._ticker:
            return
        self._val_title_label.config(
            text=f"Running valuation for {self._ticker}...", fg=ORANGE_C)
        threading.Thread(target=self._refresh_valuation_worker, daemon=True).start()

    def _refresh_valuation_worker(self):
        """Background worker for valuation refresh."""
        try:
            result = run_valuation(self._ticker)
            self._valuation_result = result
            self.after(0, lambda r=result: self._draw_valuation(r))
        except Exception as exc:
            logger.warning("Valuation refresh failed: %s", exc)
            self.after(0, lambda: self._val_title_label.config(
                text=f"Valuation failed: {str(exc)[:60]}", fg=RED_C))

'''

if "_build_valuation" not in src and METHODS_MARKER in src:
    src = src.replace(METHODS_MARKER, VALUATION_METHODS + "\n    " + METHODS_MARKER, 1)
    print("✓ Change 7: Inserted _build_valuation() and _draw_valuation() methods")
    changes += 1
else:
    print("⚠ Change 7: Skipped (already applied or marker not found)")

# ─────────────────────────────────────────────────────────────────────
# Write patched file
# ─────────────────────────────────────────────────────────────────────
with open(MAIN_PY, "w", encoding="utf-8") as f:
    f.write(src)

print(f"\n{'='*50}")
print(f"Patching complete: {changes} changes applied.")
print(f"Original backed up to: {BACKUP}")
print(f"\nTo run the app: python3 main.py")
print(f"\nIf something looks wrong, restore with:")
print(f"    cp {BACKUP} {MAIN_PY}")
