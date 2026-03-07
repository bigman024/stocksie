"""
gui.py — Tkinter-based graphical interface for the Stock Prediction App.

Tabs
----
1. Dashboard    — enter ticker, run prediction, see quick summary
2. Charts       — price + indicator plots, insider overlay
3. Insider Intel— suspicious-trade report & table
4. Models       — accuracy comparison, feature importances
"""

import logging
import threading
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from typing import Dict, Optional

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from app.data_fetcher import fetch_stock_data, fetch_all_insider_data, fetch_company_info
from app.feature_engine import build_feature_matrix, add_technical_indicators
from app.models import prepare_data, train_and_evaluate, predict_next, ModelResult
from app.insider_tracker import analyze_insider_activity, generate_insider_report

logger = logging.getLogger(__name__)

# ── Color palette ────────────────────────────────────────────────────
BG       = "#0f1117"
BG_CARD  = "#1a1d27"
BG_CARD_ALT = "#1e2231"
BG_CARD_BORDER = "#2d3040"
BG_SECTION = "#141720"
FG       = "#e6e6e6"
ACCENT   = "#00d4aa"
RED      = "#ff4757"
ORANGE   = "#ffa502"
YELLOW   = "#ffd43b"
GREEN    = "#00d4aa"
BLUE     = "#3742fa"
DIM      = "#8892b0"
FONT     = ("Segoe UI", 10)
FONT_H1  = ("Segoe UI", 18, "bold")
FONT_H2  = ("Segoe UI", 13, "bold")
FONT_H3  = ("Segoe UI", 11, "bold")
FONT_SM  = ("Segoe UI", 9)
FONT_XS  = ("Segoe UI", 8)
FONT_MONO = ("Consolas", 10)
FONT_MONO_SM = ("Consolas", 9)


def _make_card(parent, title=None, title_fg=None, padx=16, pady=12,
               border_color=BG_CARD_BORDER, bg=BG_CARD, fill="x",
               expand=False, margin_x=12, margin_y=4, side="top"):
    """Create a bordered card frame with optional title header."""
    outer = tk.Frame(parent, bg=border_color, bd=0)
    outer.pack(fill=fill, expand=expand, padx=margin_x, pady=margin_y, side=side)
    inner = tk.Frame(outer, bg=bg, padx=padx, pady=pady)
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    if title:
        hdr = tk.Frame(inner, bg=bg)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=title, font=FONT_H3,
                 bg=bg, fg=title_fg or ACCENT).pack(side="left")
        sep = tk.Frame(inner, bg=border_color, height=1)
        sep.pack(fill="x", pady=(0, 8))
    return outer, inner


def _make_stat_box(parent, value, label, color=FG, bg=BG_CARD,
                   border_color=BG_CARD_BORDER):
    """Create an individual stat box with border."""
    outer = tk.Frame(parent, bg=border_color)
    outer.pack(side="left", fill="both", expand=True, padx=3, pady=2)
    inner = tk.Frame(outer, bg=bg, padx=14, pady=10)
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    val_lbl = tk.Label(inner, text=value, font=FONT_H2, bg=bg, fg=color)
    val_lbl.pack()
    lbl = tk.Label(inner, text=label, font=FONT_XS, bg=bg, fg=DIM)
    lbl.pack(pady=(2, 0))
    return outer, val_lbl, lbl


class StockPredictorApp(tk.Tk):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.title("📈 Stock Market Prediction App — ML + Insider Intelligence")
        self.geometry("1280x820")
        self.configure(bg=BG)
        self.minsize(1024, 700)

        # State
        self._price_df: Optional[pd.DataFrame] = None
        self._insider_df: Optional[pd.DataFrame] = None
        self._feature_df: Optional[pd.DataFrame] = None
        self._model_results: Optional[Dict[str, ModelResult]] = None
        self._flags = []
        self._ticker = ""

        self._build_ui()

    # =================================================================
    #  UI construction
    # =================================================================
    def _build_ui(self):
        # Top bar with border
        top_border = tk.Frame(self, bg=BG_CARD_BORDER)
        top_border.pack(fill="x")
        top = tk.Frame(top_border, bg=BG_CARD, pady=10, padx=16)
        top.pack(fill="x", padx=0, pady=(0, 1))

        tk.Label(top, text="📈 Stock Predictor", font=FONT_H1,
                 bg=BG_CARD, fg=ACCENT).pack(side="left")

        # Ticker entry row
        entry_frame = tk.Frame(top, bg=BG_CARD)
        entry_frame.pack(side="right")

        tk.Label(entry_frame, text="Ticker:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left", padx=(0, 4))
        self._ticker_var = tk.StringVar(value="AAPL")
        self._ticker_entry = tk.Entry(
            entry_frame, textvariable=self._ticker_var,
            font=("Consolas", 13, "bold"), width=8,
            bg=BG_SECTION, fg=ACCENT, insertbackground=ACCENT,
            relief="flat", bd=0, highlightthickness=1,
            highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER,
        )
        self._ticker_entry.pack(side="left", padx=4, ipady=4)
        self._ticker_entry.bind("<Return>", lambda e: self._run_analysis())

        self._period_var = tk.StringVar(value="2y")
        period_cb = ttk.Combobox(
            entry_frame, textvariable=self._period_var,
            values=["6mo", "1y", "2y", "5y", "10y", "max"],
            width=5, state="readonly",
        )
        period_cb.pack(side="left", padx=4)

        self._horizon_var = tk.IntVar(value=5)
        tk.Label(entry_frame, text="Horizon:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(12, 2))
        horizon_spin = tk.Spinbox(
            entry_frame, from_=1, to=60, textvariable=self._horizon_var,
            width=4, font=FONT, bg=BG_SECTION, fg=FG,
            buttonbackground=BG_CARD, relief="flat",
        )
        horizon_spin.pack(side="left")
        tk.Label(entry_frame, text="days", font=FONT_XS, bg=BG_CARD, fg=DIM).pack(side="left", padx=(2, 8))

        self._run_btn = tk.Button(
            entry_frame, text="▶  Analyze & Predict", font=("Segoe UI", 11, "bold"),
            bg=ACCENT, fg="#000", activebackground="#00b894",
            relief="flat", padx=16, pady=4, cursor="hand2",
            command=self._run_analysis,
        )
        self._run_btn.pack(side="left", padx=(8, 0))

        # Status bar with border
        status_border = tk.Frame(self, bg=BG_CARD_BORDER)
        status_border.pack(fill="x", side="bottom")
        self._status_var = tk.StringVar(value="Enter a ticker symbol and click Analyze.")
        status = tk.Label(status_border, textvariable=self._status_var, font=FONT_SM,
                          bg="#161922", fg=DIM, anchor="w", padx=12, pady=4)
        status.pack(fill="x", pady=(1, 0))

        # Progress bar
        self._progress = ttk.Progressbar(self, mode="indeterminate", length=200)
        self._progress.pack(fill="x", side="bottom")

        # Tab notebook with improved styling
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_CARD, foreground=FG,
                        padding=[20, 8], font=FONT_H3)
        style.map("TNotebook.Tab",
                   background=[("selected", ACCENT)],
                   foreground=[("selected", "#000")])

        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill="both", expand=True, padx=8, pady=(4, 0))

        self._tab_dash    = tk.Frame(self._notebook, bg=BG)
        self._tab_charts  = tk.Frame(self._notebook, bg=BG)
        self._tab_insider = tk.Frame(self._notebook, bg=BG)
        self._tab_models  = tk.Frame(self._notebook, bg=BG)

        self._notebook.add(self._tab_dash,    text="  Dashboard  ")
        self._notebook.add(self._tab_charts,  text="  Charts  ")
        self._notebook.add(self._tab_insider, text="  Insider Intel  ")
        self._notebook.add(self._tab_models,  text="  Model Results  ")

        self._build_dashboard_tab()
        self._build_charts_tab()
        self._build_insider_tab()
        self._build_models_tab()

    # ── Dashboard tab ────────────────────────────────────────────────
    def _build_dashboard_tab(self):
        f = self._tab_dash

        # Prediction card with accent border
        _, pred_card = _make_card(f, title=None, border_color=ACCENT,
                                   padx=24, pady=16, margin_x=16, margin_y=(12, 4))
        self._pred_label = tk.Label(pred_card, text="Prediction will appear here",
                                     font=FONT_H1, bg=BG_CARD, fg=DIM)
        self._pred_label.pack(anchor="w")

        # Company info card
        _, info_card = _make_card(f, title=None, padx=20, pady=10,
                                   margin_x=16, margin_y=(2, 4))
        self._pred_detail = tk.Label(info_card, text="", font=FONT, bg=BG_CARD, fg=FG,
                                      wraplength=900, justify="left")
        self._pred_detail.pack(anchor="w")

        # Quick stats card
        _, stats_card = _make_card(f, title="Quick Stats", padx=12, pady=10,
                                    margin_x=16, margin_y=(2, 4))
        self._stats_frame = tk.Frame(stats_card, bg=BG_CARD)
        self._stats_frame.pack(fill="x")

        # Return Predictions card (1W / 2W / 1M)
        _, pred_row_card = _make_card(f, title="Return Predictions", padx=12, pady=10,
                                       margin_x=16, margin_y=(2, 4))
        self._pred_row_frame = tk.Frame(pred_row_card, bg=BG_CARD)
        self._pred_row_frame.pack(fill="x")
        self._pred_row_placeholder = tk.Label(
            self._pred_row_frame,
            text="Run an analysis to see 1-Week, 2-Week, and 1-Month return predictions",
            font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._pred_row_placeholder.pack(pady=8)

        # Summary card
        _, summary_card = _make_card(f, title="Analysis Summary",
                                      padx=12, pady=10, fill="both",
                                      expand=True, margin_x=16, margin_y=(2, 12))
        self._summary_text = scrolledtext.ScrolledText(
            summary_card, font=FONT_MONO, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=18,
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._summary_text.pack(fill="both", expand=True)

    # ── Charts tab ───────────────────────────────────────────────────
    def _build_charts_tab(self):
        _, chart_card = _make_card(self._tab_charts, title="Price & Technical Analysis",
                                    padx=4, pady=4, fill="both", expand=True,
                                    margin_x=12, margin_y=(8, 4))
        self._chart_fig = Figure(figsize=(12, 7), facecolor=BG, dpi=100)
        self._chart_canvas = FigureCanvasTkAgg(self._chart_fig, master=chart_card)

        _, toolbar_card = _make_card(self._tab_charts, title=None,
                                      padx=4, pady=2, margin_x=12, margin_y=(2, 8))
        toolbar = NavigationToolbar2Tk(self._chart_canvas, toolbar_card)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")

        self._chart_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ── Insider tab ──────────────────────────────────────────────────
    def _build_insider_tab(self):
        _, hdr_card = _make_card(self._tab_insider, title="Insider Intelligence",
                                  title_fg=ORANGE, border_color=ORANGE,
                                  padx=16, pady=10, margin_y=(8, 4))
        tk.Label(hdr_card, text="SEC EDGAR Form 4 filings + Yahoo Finance insider data  |  "
                 "Detects cluster trades, outsized trades, pre-move trades, contrarian buys",
                 font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=900,
                 justify="left").pack(anchor="w")

        _, text_card = _make_card(self._tab_insider, title=None,
                                   padx=8, pady=8, fill="both", expand=True,
                                   margin_y=(2, 8))
        self._insider_text = scrolledtext.ScrolledText(
            text_card, font=FONT_MONO, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word",
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._insider_text.pack(fill="both", expand=True)

    # ── Models tab ───────────────────────────────────────────────────
    def _build_models_tab(self):
        _, table_card = _make_card(self._tab_models, title="Model Performance Comparison",
                                    title_fg=ACCENT, padx=12, pady=10,
                                    margin_x=12, margin_y=(8, 4))

        style = ttk.Style()
        style.configure("Models.Treeview",
                         background=BG_SECTION, foreground=FG,
                         fieldbackground=BG_SECTION, rowheight=28, font=FONT_SM)
        style.configure("Models.Treeview.Heading",
                         background=BG_CARD_ALT, foreground=ACCENT,
                         font=("Segoe UI", 9, "bold"))
        style.map("Models.Treeview", background=[("selected", "#2a3050")])

        cols = ("Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "CV Mean")
        self._model_tree = ttk.Treeview(table_card, columns=cols, show="headings",
                                          height=5, style="Models.Treeview")
        for c in cols:
            self._model_tree.heading(c, text=c)
            self._model_tree.column(c, width=130, anchor="center")
        self._model_tree.column("Model", width=200, anchor="w")
        self._model_tree.pack(fill="x", pady=(4, 0))

        # Feature importance chart card
        _, fi_card = _make_card(self._tab_models, title="Feature Importance",
                                 title_fg=ACCENT, padx=8, pady=8,
                                 fill="both", expand=True,
                                 margin_x=12, margin_y=(4, 8))
        self._fi_fig = Figure(figsize=(12, 4.5), facecolor=BG, dpi=100)
        self._fi_canvas = FigureCanvasTkAgg(self._fi_fig, master=fi_card)
        self._fi_canvas.get_tk_widget().pack(fill="both", expand=True)

    # =================================================================
    #  Analysis pipeline  (runs in a background thread)
    # =================================================================
    def _run_analysis(self):
        ticker = self._ticker_var.get().strip().upper()
        if not ticker:
            messagebox.showwarning("Input required", "Please enter a ticker symbol.")
            return

        self._ticker = ticker
        self._run_btn.config(state="disabled", text="⏳ Running…")
        self._progress.start(12)
        self._status_var.set(f"Fetching data for {ticker}…")

        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        """Background worker — fetches data, builds features, trains models."""
        try:
            ticker = self._ticker
            period = self._period_var.get()
            horizon = self._horizon_var.get()

            # 1. Fetch price data
            self._set_status(f"Downloading {ticker} price history ({period})…")
            price_df = fetch_stock_data(ticker, period=period)
            self._price_df = price_df

            # 2. Fetch company info
            self._set_status(f"Fetching company info for {ticker}…")
            try:
                info = fetch_company_info(ticker)
            except Exception:
                info = {"name": ticker, "sector": "N/A", "industry": "N/A"}

            # 3. Fetch insider data
            self._set_status(f"Scanning insider trades for {ticker}…")
            insider_df = fetch_all_insider_data(ticker)
            self._insider_df = insider_df

            # 4. Insider analysis
            self._set_status("Analyzing insider trading patterns…")
            flags = analyze_insider_activity(insider_df, price_df)
            self._flags = flags

            # 5. Feature engineering
            self._set_status("Engineering features (technical + insider signals)…")
            feature_df = build_feature_matrix(price_df, insider_df, target_horizon=horizon)
            self._feature_df = feature_df

            # 6. Train models
            self._set_status("Training ML models (RF, GBM, LR, Ensemble)…")
            X_train, X_test, y_train, y_test, feat_names = prepare_data(feature_df)
            results = train_and_evaluate(X_train, X_test, y_train, y_test, feat_names)
            self._model_results = results

            # 7. Prediction
            best_name = max(results, key=lambda k: results[k].f1)
            best = results[best_name]

            # Re-fit on all data for final prediction
            from app.models import build_ensemble
            meta = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}
            feat_cols = [c for c in feature_df.columns if c not in meta]
            full_model = build_ensemble()
            full_model.fit(feature_df[feat_cols], feature_df["Target"])
            direction, confidence = predict_next(full_model, feature_df[feat_cols])

            # ── Multi-horizon predictions (1W / 2W / 1M) ───────────
            self._set_status("Training multi-horizon models (1W, 2W, 1M)...")
            multi_horizon_preds = {}
            for h_label, h_days in [("1W", 5), ("2W", 10), ("1M", 21)]:
                try:
                    h_feat = build_feature_matrix(price_df, insider_df, target_horizon=h_days)
                    h_meta = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}
                    h_cols = [c for c in h_feat.columns if c not in h_meta]
                    h_model = build_ensemble()
                    h_model.fit(h_feat[h_cols], h_feat["Target"])
                    h_dir, h_conf = predict_next(h_model, h_feat[h_cols])
                    recent_rets = h_feat["Target_Return"].tail(60)
                    avg_up = recent_rets[recent_rets > 0].mean() if (recent_rets > 0).any() else 0.02
                    avg_dn = recent_rets[recent_rets <= 0].mean() if (recent_rets <= 0).any() else -0.02
                    est_return = (avg_up * h_conf) if h_dir == 1 else (avg_dn * h_conf)
                    multi_horizon_preds[h_label] = {
                        "direction": h_dir, "confidence": h_conf,
                        "est_return": est_return, "days": h_days,
                    }
                except Exception as exc:
                    logger.warning("Multi-horizon %s failed: %s", h_label, exc)
                    multi_horizon_preds[h_label] = None

            # 8. Update UI on main thread
            self.after(0, lambda: self._update_ui(
                ticker, info, price_df, insider_df, feature_df,
                results, flags, best_name, direction, confidence, horizon,
                multi_horizon_preds,
            ))

        except Exception as exc:
            logger.exception("Analysis failed")
            self.after(0, lambda: self._on_error(str(exc)))

    # =================================================================
    #  UI updates (must run on main thread)
    # =================================================================
    def _update_ui(self, ticker, info, price_df, insider_df, feature_df,
                   results, flags, best_name, direction, confidence, horizon,
                   multi_horizon_preds=None):
        self._progress.stop()
        self._run_btn.config(state="normal", text="▶  Analyze & Predict")

        # ── Dashboard ────────────────────────────────────────────────
        arrow = "▲ BULLISH" if direction == 1 else "▼ BEARISH"
        color = GREEN if direction == 1 else RED
        self._pred_label.config(
            text=f"{ticker}  →  {arrow}   ({confidence*100:.1f}% confidence)",
            fg=color,
        )
        last_price = price_df["Close"].iloc[-1]
        self._pred_detail.config(text=(
            f"Company: {info.get('name', ticker)}  |  Sector: {info.get('sector','N/A')}  |  "
            f"Industry: {info.get('industry','N/A')}\n"
            f"Last Close: ${last_price:,.2f}  |  Prediction Horizon: {horizon} trading days  |  "
            f"Best Model: {best_name} (F1={results[best_name].f1:.3f})\n"
            f"Insider Alerts: {len(flags)} suspicious patterns detected  |  "
            f"Data: {len(price_df)} trading days  |  Features: {feature_df.shape[1]}"
        ))

        # Quick stat cards
        for w in self._stats_frame.winfo_children():
            w.destroy()
        stats = [
            (f"${last_price:,.2f}", "Last Close", FG),
            (f"{price_df['Return_1d'].iloc[-1]*100 if 'Return_1d' in price_df.columns else (price_df['Close'].pct_change().iloc[-1]*100):.2f}%",
             "1-Day Return", GREEN if price_df["Close"].iloc[-1] >= price_df["Close"].iloc[-2] else RED),
            (f"{results[best_name].accuracy*100:.1f}%", f"Best Accuracy", ACCENT),
            (f"{results[best_name].roc_auc:.3f}", "ROC AUC", ACCENT),
            (f"{len(flags)}", "Insider Alerts", ORANGE if flags else GREEN),
        ]
        for val, label, clr in stats:
            _make_stat_box(self._stats_frame, val, label, color=clr)

        # ── Populate Return Predictions row ─────────────────────────
        for w in self._pred_row_frame.winfo_children():
            w.destroy()

        if multi_horizon_preds:
            last_price = price_df["Close"].iloc[-1]
            for h_label, h_name in [("1W", "1-Week"), ("2W", "2-Week"), ("1M", "1-Month")]:
                pred = multi_horizon_preds.get(h_label)
                h_border = tk.Frame(self._pred_row_frame, bg=BG_CARD_BORDER)
                h_border.pack(side="left", fill="both", expand=True, padx=4, pady=2)
                h_inner = tk.Frame(h_border, bg=BG_CARD_ALT, padx=14, pady=10)
                h_inner.pack(fill="both", expand=True, padx=1, pady=1)

                if pred is None:
                    tk.Label(h_inner, text=h_name, font=FONT_SM, bg=BG_CARD_ALT, fg=DIM).pack()
                    tk.Label(h_inner, text="Insufficient data", font=FONT_SM, bg=BG_CARD_ALT, fg=DIM).pack()
                    continue

                h_dir = pred["direction"]
                h_conf = pred["confidence"]
                h_ret = pred["est_return"]
                h_days = pred["days"]
                h_color = GREEN if h_dir == 1 else RED
                h_arrow = "▲" if h_dir == 1 else "▼"
                h_word = "BULLISH" if h_dir == 1 else "BEARISH"
                target_price = last_price * (1 + h_ret)

                tk.Label(h_inner, text=h_name, font=("Segoe UI", 10, "bold"),
                         bg=BG_CARD_ALT, fg=FG).pack(anchor="w")
                dir_frame = tk.Frame(h_inner, bg=BG_CARD_ALT)
                dir_frame.pack(anchor="w", pady=(4, 0))
                tk.Label(dir_frame, text=f"{h_arrow} {h_word}",
                         font=("Segoe UI", 14, "bold"), bg=BG_CARD_ALT, fg=h_color).pack(side="left")
                tk.Label(dir_frame, text=f"  {h_conf*100:.0f}%",
                         font=("Segoe UI", 11), bg=BG_CARD_ALT, fg=DIM).pack(side="left")
                tk.Label(h_inner, text=f"Est. Return: {h_ret*100:+.1f}%",
                         font=("Consolas", 12, "bold"), bg=BG_CARD_ALT, fg=h_color).pack(anchor="w", pady=(4, 0))
                tk.Label(h_inner, text=f"Target: ${target_price:,.2f}  ({h_days}d)",
                         font=("Consolas", 10), bg=BG_CARD_ALT, fg=DIM).pack(anchor="w", pady=(2, 0))
        else:
            tk.Label(self._pred_row_frame,
                     text="Run an analysis to see return predictions",
                     font=FONT_SM, bg=BG_CARD, fg=DIM).pack(pady=8)

        # Summary
        self._summary_text.delete("1.0", "end")
        lines = [
            f"{'='*60}",
            f"  ANALYSIS SUMMARY — {ticker}",
            f"{'='*60}",
            f"",
            f"  Data range : {price_df.index[0].strftime('%Y-%m-%d')} → {price_df.index[-1].strftime('%Y-%m-%d')}",
            f"  Rows       : {len(price_df):,}",
            f"  Features   : {feature_df.shape[1]}",
            f"",
            f"  ── MODEL COMPARISON ──",
        ]
        for name, r in results.items():
            lines.append(
                f"  {name:<25s}  Acc={r.accuracy:.3f}  F1={r.f1:.3f}  AUC={r.roc_auc:.3f}  "
                f"CV={r.cv_scores.mean():.3f}±{r.cv_scores.std():.3f}"
            )
        lines += [
            f"",
            f"  ── PREDICTION ──",
            f"  Direction  : {'BULLISH ▲' if direction else 'BEARISH ▼'}",
            f"  Confidence : {confidence*100:.1f}%",
            f"  Horizon    : {horizon} trading days",
            f"",
            f"  ── INSIDER ACTIVITY ──",
            f"  Form-4 filings found : {len(insider_df) if insider_df is not None else 0}",
            f"  Suspicious flags     : {len(flags)}",
        ]
        if flags:
            lines.append(f"  Highest severity     : {flags[0].severity} (score {flags[0].score}/100)")
        lines += [
            f"",
            f"  ⚠  Predictions are for educational purposes only.",
            f"     Past performance does not guarantee future results.",
            f"{'='*60}",
        ]
        self._summary_text.insert("1.0", "\n".join(lines))

        # ── Charts ───────────────────────────────────────────────────
        self._draw_charts(price_df, insider_df, feature_df)

        # ── Insider report ───────────────────────────────────────────
        self._insider_text.delete("1.0", "end")
        report = generate_insider_report(flags)
        self._insider_text.insert("1.0", report)

        # ── Model results table ──────────────────────────────────────
        for row in self._model_tree.get_children():
            self._model_tree.delete(row)
        for name, r in results.items():
            self._model_tree.insert("", "end", values=(
                name,
                f"{r.accuracy:.4f}",
                f"{r.precision:.4f}",
                f"{r.recall:.4f}",
                f"{r.f1:.4f}",
                f"{r.roc_auc:.4f}",
                f"{r.cv_scores.mean():.4f}",
            ))
        self._draw_feature_importance(results)

        self._set_status(f"✅ Analysis complete for {ticker}.")

    def _on_error(self, msg):
        self._progress.stop()
        self._run_btn.config(state="normal", text="▶  Analyze & Predict")
        self._set_status(f"❌ Error: {msg}")
        messagebox.showerror("Analysis Error", f"Something went wrong:\n\n{msg}")

    def _set_status(self, text):
        self._status_var.set(text)
        self.update_idletasks()

    # =================================================================
    #  Chart drawing
    # =================================================================
    def _draw_charts(self, price_df, insider_df, feature_df):
        fig = self._chart_fig
        fig.clear()
        fig.set_facecolor(BG)

        # 3-row layout: price + MAs, RSI, Volume
        ax1 = fig.add_subplot(3, 1, 1)
        ax2 = fig.add_subplot(3, 1, 2, sharex=ax1)
        ax3 = fig.add_subplot(3, 1, 3, sharex=ax1)

        for ax in (ax1, ax2, ax3):
            ax.set_facecolor(BG_CARD)
            ax.tick_params(colors=DIM, labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#2d3040")
            ax.spines["left"].set_color("#2d3040")

        dates = price_df.index

        # ── Price + moving averages ──────────────────────────────────
        ax1.plot(dates, price_df["Close"], color=ACCENT, linewidth=1.2, label="Close")
        tech = add_technical_indicators(price_df)
        if "SMA_20" in tech.columns:
            ax1.plot(dates, tech["SMA_20"], color=ORANGE, linewidth=0.8, alpha=0.7, label="SMA 20")
        if "SMA_50" in tech.columns:
            ax1.plot(dates, tech["SMA_50"], color="#e056fd", linewidth=0.8, alpha=0.7, label="SMA 50")
        if "BB_upper" in tech.columns:
            ax1.fill_between(dates, tech["BB_upper"], tech["BB_lower"],
                             color=ACCENT, alpha=0.06, label="Bollinger Bands")

        # Insider trade markers
        if insider_df is not None and not insider_df.empty:
            for _, row in insider_df.iterrows():
                d = pd.to_datetime(row.get("date"))
                if d is pd.NaT:
                    continue
                # Find nearest price
                nearest = price_df.index[price_df.index.searchsorted(d, side="right") - 1] \
                    if d <= price_df.index[-1] else None
                if nearest is None:
                    continue
                p = price_df.loc[nearest, "Close"]
                txt = str(row.get("transaction_type", "")).lower()
                is_buy = any(k in txt for k in ("purchase", "buy", "acqui"))
                marker_color = GREEN if is_buy else RED
                ax1.scatter(nearest, p, color=marker_color, s=30, zorder=5,
                            marker="^" if is_buy else "v", alpha=0.7)

        ax1.set_title(f"{self._ticker} — Price & Indicators", color=FG, fontsize=11, pad=8)
        ax1.legend(loc="upper left", fontsize=7, facecolor=BG_CARD, edgecolor="#2d3040",
                   labelcolor=FG)
        ax1.set_ylabel("Price ($)", color=DIM, fontsize=9)

        # ── RSI ──────────────────────────────────────────────────────
        if "RSI_14" in tech.columns:
            ax2.plot(dates, tech["RSI_14"], color="#74b9ff", linewidth=0.9)
            ax2.axhline(70, color=RED, linewidth=0.6, linestyle="--", alpha=0.5)
            ax2.axhline(30, color=GREEN, linewidth=0.6, linestyle="--", alpha=0.5)
            ax2.fill_between(dates, 30, 70, color="#2d3040", alpha=0.3)
        ax2.set_ylabel("RSI (14)", color=DIM, fontsize=9)
        ax2.set_ylim(0, 100)

        # ── Volume ───────────────────────────────────────────────────
        colors = [GREEN if price_df["Close"].iloc[i] >= price_df["Close"].iloc[max(i-1,0)]
                  else RED for i in range(len(price_df))]
        ax3.bar(dates, price_df["Volume"], color=colors, alpha=0.6, width=0.8)
        ax3.set_ylabel("Volume", color=DIM, fontsize=9)

        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout(pad=1.5)
        self._chart_canvas.draw()

    def _draw_feature_importance(self, results: Dict[str, ModelResult]):
        fig = self._fi_fig
        fig.clear()
        fig.set_facecolor(BG)

        # Use ensemble importances, fallback to best model
        fi = None
        for name in ("Ensemble (Voting)", "Random Forest", "Gradient Boosting"):
            if name in results and results[name].feature_importances is not None:
                fi = results[name].feature_importances
                src = name
                break

        if fi is None:
            return

        top = fi.head(20)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=DIM, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#2d3040")
        ax.spines["left"].set_color("#2d3040")

        # Color insider features differently
        colors = [ORANGE if "insider" in f.lower() else ACCENT for f in top.index]
        ax.barh(range(len(top)), top.values[::-1], color=colors[::-1], height=0.7)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index[::-1], fontsize=8, color=FG)
        ax.set_xlabel("Importance", color=DIM, fontsize=9)
        ax.set_title(f"Top 20 Features ({src})", color=FG, fontsize=11, pad=8)

        fig.tight_layout(pad=1.5)
        self._fi_canvas.draw()