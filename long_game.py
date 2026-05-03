"""
Long Game Tab — growth stocks, dividend stocks, and ETF screeners for long-term investors.
Completely standalone: no imports from or modifications to any existing module.
"""

import threading
import tkinter as tk
from tkinter import ttk
import logging

logger = logging.getLogger(__name__)

# ── Theme constants (mirrored from main.py — not imported to stay standalone) ──
BG          = "#0f1117"
BG_CARD     = "#1a1d27"
BG_CARD_BORDER = "#2d3040"
BG_SECTION  = "#141720"
BG_CARD_ALT = "#1e2231"
FG          = "#e6e6e6"
DIM         = "#8892b0"
GREEN_C     = "#00d4aa"
RED_C       = "#ff4757"
ORANGE_C    = "#ffa502"
ACCENT      = "#00d4aa"

FONT        = ("Segoe UI", 10)
FONT_H1     = ("Segoe UI", 18, "bold")
FONT_H2     = ("Segoe UI", 13, "bold")
FONT_H3     = ("Segoe UI", 11, "bold")
FONT_SM     = ("Segoe UI", 9)
FONT_XS     = ("Segoe UI", 8)

# ── Stock universes ────────────────────────────────────────────────────────────
GROWTH_UNIVERSE = [
    "NVDA","MSFT","AAPL","GOOGL","META","AMZN","CRM","NOW","ADBE","PANW",
    "CRWD","NET","DDOG","SNOW","MDB","SHOP","MELI","SE","BABA","TSM",
    "ASML","AMAT","LRCX","KLAC","AVGO","QCOM","AMD","MRVL","ARM","PLTR",
    "UBER","ABNB","DASH","COIN","MSTR","RBLX","U","TTD","DUOL","CELH",
    "DECK","LULU","NVO","LLY","ISRG","DXCM","AXON","TMDX","RELY","IOT",
    "GTLB","BILL","HUBS","ZS","OKTA","VEEV","WDAY","COUP","SMAR","ASAN",
    "BASE","CFLT","HOOD","SOFI","NU","AFRM","UPST","SQ","PYPL","V",
    "MA","SPGI","MCO","ICE","CME","CBOE","MSCI",
]

DIVIDEND_UNIVERSE = [
    "JNJ","PG","KO","PEP","MCD","WMT","COST","TGT","HD","LOW",
    "CVX","XOM","COP","EPD","MMP","ET","WPC","O","MAIN","ARCC",
    "STAG","VICI","AMT","CCI","SBAC","DLR","PSA","EQR","AVB","VTR",
    "WELL","UNH","CVS","ABT","MDT","BDX","TMO","DHR","SYK","ZBH",
    "BAC","JPM","WFC","USB","PNC","TFC","SCHW","BLK","AMP","AFL",
    "MET","PRU","ALL","CB","MMC","AON","TRV","AIG","GE","HON",
    "MMM","EMR","ITW","ROK","PH","DOV","GWW","FAST","CINF","SYY",
    "GIS","CPB","HSY","CL","CLX","KMB","MO","PM","BTI","T","VZ","TMUS",
]

ETF_CATEGORIES = {
    "BROAD MARKET":    ["SPY","VOO","IVV","VTI","ITOT","SCHB"],
    "GROWTH":          ["QQQ","QQQM","VUG","SCHG","IWF","MGK"],
    "DIVIDEND":        ["VYM","SCHD","DVY","HDV","NOBL","SDY"],
    "INTERNATIONAL":   ["VEA","VXUS","EFA","IEFA","VWO","EEM"],
    "SECTOR - TECH":   ["XLK","VGT","SOXX","SMH"],
    "SECTOR - HEALTH": ["XLV","VHT","IBB","XBI"],
    "SECTOR - ENERGY": ["XLE","VDE","AMLP"],
    "SECTOR - FINANCIALS": ["XLF","VFH","KRE"],
    "BONDS":           ["BND","AGG","TLT","IEF","HYG","LQD"],
    "ALTERNATIVES":    ["GLD","IAU","SLV","PDBC","VNQ","SCHH"],
}


# ── Shared card builder (standalone copy so we don't import from main.py) ──────
def _card(parent, title=None, border_color=BG_CARD_BORDER,
          padx=16, pady=12, margin_x=12, margin_y=4,
          fill="x", expand=False):
    outer = tk.Frame(parent, bg=border_color)
    outer.pack(fill=fill, expand=expand, padx=margin_x, pady=margin_y)
    inner = tk.Frame(outer, bg=BG_CARD, padx=padx, pady=pady)
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    if title:
        hdr = tk.Frame(inner, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=title, font=FONT_H3, bg=BG_CARD, fg=ACCENT).pack(side="left")
        tk.Frame(inner, bg=border_color, height=1).pack(fill="x", pady=(0, 8))
    return outer, inner


def _tree_style(name, rowheight=22):
    s = ttk.Style()
    s.configure(f"{name}.Treeview",
                background=BG_SECTION, foreground=FG,
                fieldbackground=BG_SECTION, rowheight=rowheight, font=FONT_SM)
    s.configure(f"{name}.Treeview.Heading",
                background=BG_CARD_ALT, foreground=ACCENT,
                font=("Segoe UI", 8, "bold"))
    s.map(f"{name}.Treeview", background=[("selected", "#2a3050")])


def _scrolled_tree(parent, columns, headings, widths, style_name, height=10):
    frame = tk.Frame(parent, bg=BG_CARD)
    frame.pack(fill="both", expand=True)
    _tree_style(style_name)
    tree = ttk.Treeview(frame, columns=columns, show="headings",
                        height=height, selectmode="browse",
                        style=f"{style_name}.Treeview")
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    for col, head, w in zip(columns, headings, widths):
        tree.heading(col, text=head)
        tree.column(col, width=w, stretch=False, anchor="w")
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")
    tree.tag_configure("green",  foreground=GREEN_C)
    tree.tag_configure("orange", foreground=ORANGE_C)
    tree.tag_configure("red",    foreground=RED_C)
    tree.tag_configure("dim",    foreground=DIM)
    tree.tag_configure("header", foreground=ACCENT, font=("Segoe UI", 9, "bold"))
    return tree


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA FETCHERS
# ═══════════════════════════════════════════════════════════════════════════════

def _fetch_growth(ticker: str) -> dict | None:
    """Return growth fundamentals dict or None if data insufficient."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.fast_info
        full = t.info or {}

        name = full.get("longName") or full.get("shortName") or ticker

        # Revenue growth (trailing)
        rev_growth = full.get("revenueGrowth")
        if rev_growth is None:
            rev_growth = full.get("quarterlyRevenueGrowth")

        # EPS growth
        eps_growth = full.get("earningsGrowth")
        if eps_growth is None:
            eps_growth = full.get("earningsQuarterlyGrowth")

        # Gross margin
        gross_margin = full.get("grossMargins")

        # PEG ratio
        peg = full.get("pegRatio") or full.get("trailingPegRatio")

        # Market cap
        mkt_cap = full.get("marketCap") or getattr(info, "market_cap", None)

        # Net income (positive = profitable)
        net_income = full.get("netIncomeToCommon") or full.get("netIncome")

        # Require core data
        if any(v is None for v in [rev_growth, gross_margin, mkt_cap]):
            return None
        if mkt_cap < 1e9:
            return None
        if net_income is not None and net_income <= 0:
            return None

        rev_pct    = rev_growth * 100
        eps_pct    = (eps_growth or 0) * 100
        margin_pct = gross_margin * 100

        # Score criteria
        criteria = [
            rev_pct > 15,
            eps_pct > 10,
            margin_pct > 40,
            peg is not None and 0 < peg < 2.0,
            mkt_cap >= 1e9 and (net_income is None or net_income > 0),
        ]
        score = sum(criteria)
        if score < 3:
            return None

        verdict = "Strong Growth" if score >= 4 else "Moderate Growth"

        return {
            "ticker":     ticker,
            "name":       name[:35],
            "rev_growth": rev_pct,
            "eps_growth": eps_pct,
            "margin":     margin_pct,
            "peg":        peg,
            "verdict":    verdict,
            "score":      score,
        }
    except Exception as exc:
        logger.debug("Growth fetch %s: %s", ticker, exc)
        return None


def _fetch_dividend(ticker: str) -> dict | None:
    """Return dividend fundamentals dict or None if data insufficient."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        full = t.info or {}

        name = full.get("longName") or full.get("shortName") or ticker

        div_yield     = full.get("dividendYield") or 0
        payout_ratio  = full.get("payoutRatio")
        debt_equity   = full.get("debtToEquity")
        mkt_cap       = full.get("marketCap") or 0
        fcf           = full.get("freeCashflow")

        if div_yield <= 0:
            return None
        if mkt_cap < 2e9:
            return None

        yield_pct  = div_yield * 100
        # Yield-trap guard
        if yield_pct > 8:
            return None

        # Count consecutive years of dividend growth via history
        years_growing = 0
        try:
            hist = t.dividends
            if hist is not None and len(hist) >= 8:
                import pandas as pd
                ann = hist.resample("YE").sum()
                ann = ann[ann > 0]
                if len(ann) >= 2:
                    diffs = ann.diff().dropna()
                    streak = 0
                    for d in reversed(diffs.values):
                        if d >= 0:
                            streak += 1
                        else:
                            break
                    years_growing = streak
        except Exception:
            pass

        payout_pct = (payout_ratio or 1.0) * 100
        de = debt_equity or 999
        fcf_positive = fcf is not None and fcf > 0

        # Score criteria
        criteria = [
            2 <= yield_pct <= 8,
            payout_pct < 75,
            years_growing > 5,
            de < 2.0,
            fcf_positive,
        ]
        score = sum(criteria)
        if score < 3:
            return None

        if yield_pct <= 6 and payout_pct < 60 and years_growing >= 10:
            verdict = "Reliable Dividend"
        else:
            verdict = "Decent Dividend"

        return {
            "ticker":        ticker,
            "name":          name[:35],
            "yield_pct":     yield_pct,
            "payout_pct":    payout_pct,
            "years_growing": years_growing,
            "fcf_positive":  fcf_positive,
            "verdict":       verdict,
            "score":         score,
        }
    except Exception as exc:
        logger.debug("Dividend fetch %s: %s", ticker, exc)
        return None


def _fetch_etf(ticker: str, category: str) -> dict:
    """Return ETF info dict — always returns something (uses N/A on missing data)."""
    result = {
        "ticker":    ticker,
        "name":      ticker,
        "price":     None,
        "ret_1y":    None,
        "expense":   None,
        "aum":       None,
        "category":  category,
    }
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info or {}

        result["name"]    = (info.get("longName") or info.get("shortName") or ticker)[:40]
        result["expense"] = info.get("annualReportExpenseRatio") or info.get("totalExpenseRatio")
        result["aum"]     = info.get("totalAssets")

        hist = t.history(period="1y")
        if hist is not None and len(hist) >= 2:
            result["price"]  = float(hist["Close"].iloc[-1])
            result["ret_1y"] = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
    except Exception as exc:
        logger.debug("ETF fetch %s: %s", ticker, exc)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_long_game_tab(app, frame: tk.Frame):
    """Build the Long Game tab inside `frame`. `app` is the StockPredictorApp instance."""

    # Scrollable canvas
    canvas = tk.Canvas(frame, bg=BG, highlightthickness=0)
    sb = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=BG)
    inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=inner, anchor="nw", tags="inner")
    canvas.configure(yscrollcommand=sb.set)
    canvas.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    canvas.bind("<Configure>", lambda e: canvas.itemconfig("inner", width=e.width))
    canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

    f = inner

    # State for LONG GAME PICKS summary
    _state = {
        "growth_results":   [],
        "dividend_results": [],
        "etf_results":      [],
        "scans_done":       0,
    }

    # ─────────────────────────────────────────────────────────────────
    # SECTION 1 — GROWTH STOCKS
    # ─────────────────────────────────────────────────────────────────
    _, gs_card = _card(f, title="GROWTH STOCKS  —  Strong long-term growth potential",
                       border_color=GREEN_C, margin_y=(12, 4))

    gs_desc = tk.Label(
        gs_card,
        text="Screens for: Revenue growth >15%  |  EPS growth >10%  |  Gross margin >40%"
             "  |  PEG <2.0  |  Market cap $1B+  |  Profitable",
        font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=1000, justify="left")
    gs_desc.pack(anchor="w", pady=(0, 8))

    gs_ctrl = tk.Frame(gs_card, bg=BG_CARD)
    gs_ctrl.pack(fill="x", pady=(0, 8))
    gs_status = tk.Label(gs_ctrl, text="Click 'Run Scan' to screen growth stocks.",
                         font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
    gs_status.pack(side="left", fill="x", expand=True)
    gs_btn = tk.Button(gs_ctrl, text="  Run Scan", font=("Segoe UI", 9, "bold"),
                       bg=GREEN_C, fg="#000", activebackground="#00b894",
                       relief="flat", padx=12, pady=3, cursor="hand2")
    gs_btn.pack(side="right")

    gs_tree = _scrolled_tree(
        gs_card,
        columns=("ticker","name","rev","eps","margin","peg","verdict"),
        headings=("Ticker","Company","Revenue Growth","EPS Growth","Gross Margin","PEG","Verdict"),
        widths=(70, 220, 120, 100, 110, 70, 130),
        style_name="LGGrowth",
        height=12,
    )

    def _run_growth_scan():
        gs_btn.config(state="disabled", text="Scanning…")
        for row in gs_tree.get_children():
            gs_tree.delete(row)
        app.after(0, lambda: gs_status.config(
            text=f"Scanning {len(GROWTH_UNIVERSE)} stocks…", fg=DIM))

        def _worker():
            results = []
            done = 0
            for tk_sym in GROWTH_UNIVERSE:
                r = _fetch_growth(tk_sym)
                done += 1
                _sym = tk_sym
                _d = done
                app.after(0, lambda s=_sym, d=_d: gs_status.config(
                    text=f"Scanning… {d}/{len(GROWTH_UNIVERSE)}  (last: {s})", fg=DIM))
                if r:
                    results.append(r)

            results.sort(key=lambda x: x["score"], reverse=True)
            _state["growth_results"] = results

            def _paint():
                for row in gs_tree.get_children():
                    gs_tree.delete(row)
                for r in results:
                    tag = "green" if r["verdict"] == "Strong Growth" else "orange"
                    peg_str = f"{r['peg']:.2f}" if r["peg"] else "N/A"
                    gs_tree.insert("", "end", tags=(tag,), values=(
                        r["ticker"], r["name"],
                        f"{r['rev_growth']:+.1f}%",
                        f"{r['eps_growth']:+.1f}%",
                        f"{r['margin']:.1f}%",
                        peg_str,
                        r["verdict"],
                    ))
                gs_status.config(
                    text=f"Found {len(results)} qualifying growth stocks.", fg=GREEN_C)
                gs_btn.config(state="normal", text="  Run Scan")
                _state["scans_done"] += 1
                _maybe_update_picks()

            app.after(0, _paint)

        threading.Thread(target=_worker, daemon=True).start()

    gs_btn.config(command=_run_growth_scan)

    # ─────────────────────────────────────────────────────────────────
    # SECTION 2 — DIVIDEND STOCKS
    # ─────────────────────────────────────────────────────────────────
    _, ds_card = _card(f, title="DIVIDEND STOCKS  —  Reliable income for long-term holders",
                       border_color=ORANGE_C, margin_y=(4, 4))

    ds_desc = tk.Label(
        ds_card,
        text="Screens for: Yield 2-8%  |  Payout ratio <75%  |  5+ consecutive years of dividend growth"
             "  |  Debt/equity <2.0  |  Positive free cash flow  |  Market cap $2B+",
        font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=1000, justify="left")
    ds_desc.pack(anchor="w", pady=(0, 8))

    ds_ctrl = tk.Frame(ds_card, bg=BG_CARD)
    ds_ctrl.pack(fill="x", pady=(0, 8))
    ds_status = tk.Label(ds_ctrl, text="Click 'Run Scan' to screen dividend stocks.",
                         font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
    ds_status.pack(side="left", fill="x", expand=True)
    ds_btn = tk.Button(ds_ctrl, text="  Run Scan", font=("Segoe UI", 9, "bold"),
                       bg=ORANGE_C, fg="#000", activebackground="#e59400",
                       relief="flat", padx=12, pady=3, cursor="hand2")
    ds_btn.pack(side="right")

    ds_tree = _scrolled_tree(
        ds_card,
        columns=("ticker","name","yield","payout","years","fcf","verdict"),
        headings=("Ticker","Company","Yield","Payout Ratio","Years Growing","FCF+","Verdict"),
        widths=(70, 220, 80, 100, 110, 60, 140),
        style_name="LGDiv",
        height=12,
    )

    def _run_dividend_scan():
        ds_btn.config(state="disabled", text="Scanning…")
        for row in ds_tree.get_children():
            ds_tree.delete(row)
        app.after(0, lambda: ds_status.config(
            text=f"Scanning {len(DIVIDEND_UNIVERSE)} stocks…", fg=DIM))

        def _worker():
            results = []
            done = 0
            for tk_sym in DIVIDEND_UNIVERSE:
                r = _fetch_dividend(tk_sym)
                done += 1
                _sym = tk_sym
                _d = done
                app.after(0, lambda s=_sym, d=_d: ds_status.config(
                    text=f"Scanning… {d}/{len(DIVIDEND_UNIVERSE)}  (last: {s})", fg=DIM))
                if r:
                    results.append(r)

            results.sort(key=lambda x: x["score"], reverse=True)
            _state["dividend_results"] = results

            def _paint():
                for row in ds_tree.get_children():
                    ds_tree.delete(row)
                for r in results:
                    tag = "green" if r["verdict"] == "Reliable Dividend" else "orange"
                    ds_tree.insert("", "end", tags=(tag,), values=(
                        r["ticker"], r["name"],
                        f"{r['yield_pct']:.2f}%",
                        f"{r['payout_pct']:.1f}%",
                        str(r["years_growing"]),
                        "Yes" if r["fcf_positive"] else "No",
                        r["verdict"],
                    ))
                ds_status.config(
                    text=f"Found {len(results)} qualifying dividend stocks.", fg=ORANGE_C)
                ds_btn.config(state="normal", text="  Run Scan")
                _state["scans_done"] += 1
                _maybe_update_picks()

            app.after(0, _paint)

        threading.Thread(target=_worker, daemon=True).start()

    ds_btn.config(command=_run_dividend_scan)

    # ─────────────────────────────────────────────────────────────────
    # SECTION 3 — ETFs
    # ─────────────────────────────────────────────────────────────────
    _, etf_card = _card(f, title="ETFs  —  Long-term diversified exposure by category",
                        border_color=ACCENT, margin_y=(4, 4))

    etf_desc = tk.Label(
        etf_card,
        text="Curated ETF list organized by category. Pulls current price, 1-year return, "
             "expense ratio, and AUM from Yahoo Finance.",
        font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=1000, justify="left")
    etf_desc.pack(anchor="w", pady=(0, 8))

    etf_ctrl = tk.Frame(etf_card, bg=BG_CARD)
    etf_ctrl.pack(fill="x", pady=(0, 8))
    etf_status = tk.Label(etf_ctrl, text="Click 'Run Scan' to load ETF data.",
                          font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
    etf_status.pack(side="left", fill="x", expand=True)
    etf_btn = tk.Button(etf_ctrl, text="  Load ETFs", font=("Segoe UI", 9, "bold"),
                        bg=ACCENT, fg="#000", activebackground="#00b894",
                        relief="flat", padx=12, pady=3, cursor="hand2")
    etf_btn.pack(side="right")

    total_etfs = sum(len(v) for v in ETF_CATEGORIES.values())
    etf_tree = _scrolled_tree(
        etf_card,
        columns=("etf","name","price","ret1y","expense","aum","category"),
        headings=("ETF","Name","Price","1Y Return","Expense Ratio","AUM","Category"),
        widths=(65, 250, 80, 90, 110, 110, 160),
        style_name="LGEtf",
        height=20,
    )

    def _run_etf_scan():
        etf_btn.config(state="disabled", text="Loading…")
        for row in etf_tree.get_children():
            etf_tree.delete(row)
        app.after(0, lambda: etf_status.config(
            text=f"Loading {total_etfs} ETFs…", fg=DIM))

        def _worker():
            all_results = []
            done = 0
            for cat, tickers in ETF_CATEGORIES.items():
                for sym in tickers:
                    r = _fetch_etf(sym, cat)
                    done += 1
                    _sym = sym
                    _d = done
                    app.after(0, lambda s=_sym, d=_d: etf_status.config(
                        text=f"Loading… {d}/{total_etfs}  (last: {s})", fg=DIM))
                    all_results.append(r)

            _state["etf_results"] = all_results

            def _paint():
                for row in etf_tree.get_children():
                    etf_tree.delete(row)
                for cat, tickers in ETF_CATEGORIES.items():
                    # Category header row
                    etf_tree.insert("", "end", tags=("header",), values=(
                        "", f"── {cat} ──", "", "", "", "", ""))
                    cat_rows = [r for r in all_results if r["category"] == cat]
                    for r in cat_rows:
                        price_str   = f"${r['price']:.2f}" if r["price"] else "N/A"
                        ret_str     = (f"{r['ret_1y']:+.1f}%" if r["ret_1y"] is not None else "N/A")
                        exp_str     = (f"{r['expense']*100:.2f}%" if r["expense"] else "N/A")
                        aum_b       = r["aum"] / 1e9 if r["aum"] else None
                        aum_str     = (f"${aum_b:.1f}B" if aum_b else "N/A")
                        ret_tag = ("green" if (r["ret_1y"] or 0) >= 0 else "red") if r["ret_1y"] is not None else "dim"
                        etf_tree.insert("", "end", tags=(ret_tag,), values=(
                            r["ticker"], r["name"], price_str,
                            ret_str, exp_str, aum_str, r["category"]))

                etf_status.config(
                    text=f"Loaded {total_etfs} ETFs across {len(ETF_CATEGORIES)} categories.",
                    fg=ACCENT)
                etf_btn.config(state="normal", text="  Load ETFs")
                _state["scans_done"] += 1
                _maybe_update_picks()

            app.after(0, _paint)

        threading.Thread(target=_worker, daemon=True).start()

    etf_btn.config(command=_run_etf_scan)

    # ─────────────────────────────────────────────────────────────────
    # LONG GAME PICKS SUMMARY
    # ─────────────────────────────────────────────────────────────────
    _, picks_card = _card(f, title="LONG GAME PICKS THIS WEEK",
                          border_color=BG_CARD_BORDER, margin_y=(4, 16))

    picks_placeholder = tk.Label(
        picks_card,
        text="Run all three scans above to auto-populate this week's best long-game picks.",
        font=FONT_SM, bg=BG_CARD, fg=DIM)
    picks_placeholder.pack(anchor="w")

    picks_text_frame = tk.Frame(picks_card, bg=BG_CARD)

    def _maybe_update_picks():
        gs = _state["growth_results"]
        ds = _state["dividend_results"]
        es = _state["etf_results"]

        if not gs and not ds and not es:
            return

        picks_placeholder.pack_forget()
        for w in picks_text_frame.winfo_children():
            w.destroy()
        picks_text_frame.pack(fill="x")

        def _section(title, color):
            tk.Label(picks_text_frame, text=title,
                     font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=color).pack(
                          anchor="w", pady=(8, 2))

        # Top 3 growth stocks
        _section("TOP GROWTH STOCKS", GREEN_C)
        top_growth = sorted(gs, key=lambda x: (x["score"], x["rev_growth"]), reverse=True)[:3]
        if top_growth:
            for r in top_growth:
                peg_str = f"PEG {r['peg']:.2f}" if r["peg"] else ""
                tk.Label(picks_text_frame,
                         text=f"  {r['ticker']}  {r['name']}  —  "
                              f"Rev +{r['rev_growth']:.1f}%  Margin {r['margin']:.1f}%  {peg_str}",
                         font=FONT_SM, bg=BG_CARD, fg=FG).pack(anchor="w")
        else:
            tk.Label(picks_text_frame, text="  No qualifying growth stocks found.",
                     font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

        # Top 3 dividend stocks by yield + sustainability
        _section("TOP DIVIDEND STOCKS", ORANGE_C)
        top_div = sorted(
            ds, key=lambda x: (x["score"], x["yield_pct"], x["years_growing"]), reverse=True)[:3]
        if top_div:
            for r in top_div:
                tk.Label(picks_text_frame,
                         text=f"  {r['ticker']}  {r['name']}  —  "
                              f"Yield {r['yield_pct']:.2f}%  Payout {r['payout_pct']:.1f}%  "
                              f"{r['years_growing']}yr streak",
                         font=FONT_SM, bg=BG_CARD, fg=FG).pack(anchor="w")
        else:
            tk.Label(picks_text_frame, text="  No qualifying dividend stocks found.",
                     font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

        # Top 2 ETFs by 1Y return from BROAD MARKET and GROWTH categories
        _section("TOP ETFs  (Broad Market + Growth)", ACCENT)
        target_cats = {"BROAD MARKET", "GROWTH"}
        top_etfs = sorted(
            [r for r in es if r["category"] in target_cats and r["ret_1y"] is not None],
            key=lambda x: x["ret_1y"], reverse=True)[:2]
        if top_etfs:
            for r in top_etfs:
                exp_str = f"  ER {r['expense']*100:.2f}%" if r["expense"] else ""
                aum_str = f"  AUM ${r['aum']/1e9:.1f}B" if r["aum"] else ""
                tk.Label(picks_text_frame,
                         text=f"  {r['ticker']}  {r['name']}  —  "
                              f"1Y {r['ret_1y']:+.1f}%{exp_str}{aum_str}",
                         font=FONT_SM, bg=BG_CARD, fg=FG).pack(anchor="w")
        else:
            tk.Label(picks_text_frame, text="  No ETF data available yet.",
                     font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

    # Wire up the picks update to be called when any scan finishes
    # (already called from each scan's _paint via _maybe_update_picks)
