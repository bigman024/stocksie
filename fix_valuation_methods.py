#!/usr/bin/env python3
"""
fix_valuation_methods.py
========================
Directly inserts _build_valuation() and _draw_valuation() into main.py.
Run this ONCE from the stock_predictor directory:

    python fix_valuation_methods.py
"""

import os, sys, shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_PY = os.path.join(SCRIPT_DIR, "main.py")

if not os.path.exists(MAIN_PY):
    print("ERROR: main.py not found"); sys.exit(1)

with open(MAIN_PY, "r", encoding="utf-8") as f:
    src = f.read()

if "_build_valuation" in src and "def _build_valuation" in src:
    print("✓ _build_valuation already present — nothing to do.")
    sys.exit(0)

# Find the insertion point — just before _draw_feature_importance
MARKER = "def _draw_feature_importance(self, results):"
if MARKER not in src:
    print("ERROR: Could not find insertion point in main.py")
    print("Looking for:", MARKER)
    sys.exit(1)

METHODS = '''
    # ================================================================
    #  VALUATION TAB
    # ================================================================
    def _build_valuation(self):
        """Build the Valuation tab UI."""
        f = self._tab_valuation

        _, hdr_card = _make_card(f, title=None,
                                  border_color="#7c3aed", bg="#120d1f",
                                  padx=16, pady=10, margin_y=(8, 4))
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
        self._val_banner_inner = tk.Frame(
            self._val_banner_border, bg="#1a1030", padx=24, pady=14)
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
        _, stats_card = _make_card(
            f, title="Composite Valuation Stats", padx=12, pady=10,
            border_color="#2d1f4a", margin_x=12, margin_y=(2, 4))
        self._val_stats_frame = tk.Frame(stats_card, bg=BG_CARD)
        self._val_stats_frame.pack(fill="x")

        # Five-method breakdown
        _, methods_card = _make_card(
            f, title="Five-Method Breakdown", title_fg="#a78bfa",
            border_color="#2d1f4a", padx=12, pady=10,
            margin_x=12, margin_y=(2, 4))
        self._val_methods_frame = tk.Frame(methods_card, bg=BG_CARD)
        self._val_methods_frame.pack(fill="x")

        # Full report text
        _, report_card = _make_card(
            f, title="Full Valuation Report", title_fg="#a78bfa",
            border_color="#2d1f4a", padx=8, pady=8,
            fill="both", expand=True, margin_x=12, margin_y=(2, 8))
        self._val_text = scrolledtext.ScrolledText(
            report_card, font=FONT_MONO, bg="#0d0a1a", fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=16,
            highlightthickness=1, highlightbackground="#2d1f4a",
            highlightcolor="#7c3aed")
        self._val_text.pack(fill="both", expand=True)
        self._val_text.tag_configure("over",  foreground=RED_C)
        self._val_text.tag_configure("under", foreground=GREEN_C)
        self._val_text.tag_configure("fair",  foreground=ACCENT)
        self._val_text.tag_configure(
            "hdr", foreground="#a78bfa",
            font=("Consolas", 11, "bold"))
        self._val_text.insert("1.0",
            "\\n\\n    Select a stock from the Screener and double-click"
            " to analyze.\\n\\n"
            "    The Valuation tab shows whether the stock is:\\n"
            "      OVERPRICED    — trading above estimated fair value\\n"
            "      FAIRLY VALUED — near estimated fair value\\n"
            "      UNDERPRICED   — trading below estimated fair value\\n\\n"
            "    Five methods combined:\\n"
            "      1. P/E Ratio Analysis   (25% weight)\\n"
            "      2. DCF Fair Value        (25% weight)\\n"
            "      3. PEG Ratio Analysis   (20% weight)\\n"
            "      4. Price/Book Ratio     (15% weight)\\n"
            "      5. Graham Number        (15% weight)\\n")

    def _draw_valuation(self, result):
        """Populate the Valuation tab with results."""
        if result is None:
            self._val_verdict_label.config(
                text="Valuation unavailable (insufficient fundamental data)",
                fg="#555")
            self._val_price_label.config(text="")
            return

        v = result
        prem = v.composite_premium_pct

        if prem is None:        verdict_color = "#888"
        elif prem > 15:         verdict_color = RED_C
        elif prem > 5:          verdict_color = ORANGE_C
        elif prem >= -5:        verdict_color = ACCENT
        elif prem >= -15:       verdict_color = "#7bed9f"
        else:                   verdict_color = GREEN_C

        self._val_verdict_label.config(
            text=f"{v.ticker}  ->  {v.composite_verdict}",
            fg=verdict_color)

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
                    f"Confidence: {v.composite_confidence}"
                    f"  ({v.methods_used}/5 methods)"
                ), fg=FG)
        else:
            self._val_price_label.config(
                text=f"Current: ${v.current_price:,.2f}   "
                     f"Confidence: {v.composite_confidence}", fg=FG)

        # Quick stats
        for w in self._val_stats_frame.winfo_children():
            w.destroy()
        stat_items = []
        if prem is not None:
            s = "+" if prem >= 0 else ""
            stat_items.append(
                (f"{s}{prem:.1f}%", "Premium to Fair Value", verdict_color))
        if v.composite_fair_value:
            stat_items.append(
                (f"${v.composite_fair_value:,.2f}", "Composite Fair Value", "#a78bfa"))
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

        # Five-method breakdown cards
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
            mb_outer.pack(side="left", fill="both", expand=True,
                          padx=3, pady=2)
            mb_inner = tk.Frame(mb_outer, bg="#120d1f", padx=10, pady=8)
            mb_inner.pack(fill="both", expand=True, padx=1, pady=1)
            tk.Label(mb_inner, text=label,
                     font=("Segoe UI", 8, "bold"),
                     bg="#120d1f", fg="#a78bfa").pack(anchor="w")
            if m is None or m.premium_pct is None:
                tk.Label(mb_inner, text="N/A", font=FONT_SM,
                         bg="#120d1f", fg="#555").pack(anchor="w", pady=2)
                tk.Label(mb_inner, text="Insufficient data",
                         font=FONT_XS, bg="#120d1f",
                         fg="#444").pack(anchor="w")
                continue
            mp = m.premium_pct
            if mp > 15:     mc = RED_C
            elif mp > 5:    mc = ORANGE_C
            elif mp >= -5:  mc = ACCENT
            elif mp >= -15: mc = "#7bed9f"
            else:           mc = GREEN_C
            ms = "+" if mp >= 0 else ""
            tk.Label(mb_inner, text=f"{ms}{mp:.1f}%",
                     font=("Segoe UI", 14, "bold"),
                     bg="#120d1f", fg=mc).pack(anchor="w", pady=(4, 0))
            tk.Label(mb_inner,
                     text=m.verdict.replace("SIGNIFICANTLY ", "SIG. "),
                     font=FONT_XS, bg="#120d1f",
                     fg=mc).pack(anchor="w")
            if m.fair_value:
                tk.Label(mb_inner, text=f"FV: ${m.fair_value:,.2f}",
                         font=("Consolas", 9), bg="#120d1f",
                         fg=DIM).pack(anchor="w", pady=(4, 0))

        # Full report
        self._val_text.delete("1.0", "end")
        report = generate_valuation_report(v)
        self._val_text.insert("1.0", report)
        lines_list = self._val_text.get("1.0", "end").split("\\n")
        for i, line in enumerate(lines_list, 1):
            start, end = f"{i}.0", f"{i}.end"
            if any(w in line for w in
                   ["SIGNIFICANTLY OVERVALUED", "OVERVALUED"]):
                self._val_text.tag_add("over", start, end)
            elif any(w in line for w in
                     ["SIGNIFICANTLY UNDERVALUED", "UNDERVALUED"]):
                self._val_text.tag_add("under", start, end)
            elif "FAIRLY VALUED" in line:
                self._val_text.tag_add("fair", start, end)
            elif line.startswith("  VERDICT") or "===" in line:
                self._val_text.tag_add("hdr", start, end)
        self._val_title_label.config(
            text=f"{v.ticker} — {v.composite_verdict}  "
                 f"({v.composite_confidence} confidence,"
                 f" {v.methods_used}/5 methods)",
            fg=verdict_color)

    def _refresh_valuation(self):
        """Re-run valuation for the current ticker."""
        if not self._ticker:
            return
        self._val_title_label.config(
            text=f"Running valuation for {self._ticker}...",
            fg=ORANGE_C)
        threading.Thread(
            target=self._refresh_valuation_worker, daemon=True).start()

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

# Insert just before _draw_feature_importance
src = src.replace(
    "    " + MARKER,
    METHODS + "    " + MARKER,
    1
)

shutil.copy2(MAIN_PY, MAIN_PY + ".bak2")
with open(MAIN_PY, "w", encoding="utf-8") as f:
    f.write(src)

print("✓ Successfully inserted _build_valuation() and _draw_valuation()")
print("✓ Backup saved as main.py.bak2")
print("")
print("Now run:  python main.py")
