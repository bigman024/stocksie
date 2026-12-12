#!/usr/bin/env python3
"""
Stock Market Prediction App — ML + Insider Trading Intelligence
================================================================

HOW TO RUN
----------
1.  pip install -r requirements.txt   (one-time setup)
2.  python main.py                    (or press the green Run button in PyCharm)

Main window: **Overview** (one stock — search, fair value, insiders, valuation) and **Screener**
(multi-ticker scan). Market news and ML model tables open in separate windows from the top bar.

Everything is in this single file — no package imports needed.
"""

# =====================================================================
#  IMPORTS
# =====================================================================
import concurrent.futures
import datetime as dt
from io import StringIO
import json
import logging
import os
import pickle
import random
import sys
import webbrowser
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urlparse

try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except Exception:
    pass

try:
    from gov_contracts import get_contract_alerts, ContractAlert
    _GOV_CONTRACTS_AVAILABLE = True
except ImportError:
    _GOV_CONTRACTS_AVAILABLE = False

# Headless (e.g. Render): no tkinter so API can import this module. Prefer try/except
# so we work even when RENDER env is not set (e.g. Render may not set it at import time).
try:
    import tkinter as tk
    from tkinter import ttk, messagebox, scrolledtext
    _HEADLESS = False
except (ModuleNotFoundError, ImportError):
    _HEADLESS = True
    class _TkStub:
        pass
    class _AttrStub:
        """Returns a dummy class for any attribute access (type hints in headless mode)."""
        def __getattr__(self, name):
            return type(name, (), {"__init__": lambda self, *a, **kw: None})
    tk = _AttrStub()
    tk.Tk = _TkStub
    ttk = _AttrStub()
    messagebox = _AttrStub()
    scrolledtext = _AttrStub()

import matplotlib
if not _HEADLESS:
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
if _HEADLESS:
    FigureCanvasTkAgg = None
    NavigationToolbar2Tk = None
else:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

import joblib
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
# ── Valuation Engine ─────────────────────────────────────────────────
from valuation_engine import (
    run_valuation,
    generate_valuation_report,
    ValuationResult,
    normalize_dividend_yield_pct,
)
from tactical_metrics import compute_tactical_metrics
from quant_analyst import (
    compute_quant_verdict,
    format_verdict_for_summary,
    METHODOLOGY_FULL,
)
try:
    from quant_brain import (
        run_quant_brain, run_institutional_analysis, run_sykes_scan,
        run_macro_framework, load_account_size, save_account_size,
    )
    _QUANT_BRAIN_AVAILABLE = True
except ImportError:
    _QUANT_BRAIN_AVAILABLE = False
    def run_quant_brain(*a, **kw): return {}
    def run_institutional_analysis(*a, **kw): return {}
    def run_sykes_scan(*a, **kw): return None
    def run_macro_framework(*a, **kw): return {}
    def load_account_size(): return 5000.0
    def save_account_size(s): pass
from trading_strategy import (
    batch_strategy_for_screener_row,
    batch_strategy_from_dashboard,
)
# ── Market-moving news feed (Market news window) ───────────────────
import market_news
# ── Buy & Sell Targets (technical levels) ─────────────────────────────
import buy_sell_targets
# ── Investor Portfolio Tracker ─────────────────────────────────────────
import investor_tracker

# ── Logging ──────────────────────────────────────────────────────────
# INFO+ → stock_predictor.log (next to this file); console shows WARNING+ only (less spam).
_LOG_FMT = logging.Formatter(
    "%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_predictor.log")
_root_log = logging.getLogger()
_root_log.setLevel(logging.INFO)
for _h in list(_root_log.handlers):
    _root_log.removeHandler(_h)
_log_file_handler = logging.FileHandler(_LOG_PATH, encoding="utf-8")
_log_file_handler.setLevel(logging.INFO)
_log_file_handler.setFormatter(_LOG_FMT)
_log_console_handler = logging.StreamHandler(sys.stdout)
_log_console_handler.setLevel(logging.WARNING)
_log_console_handler.setFormatter(_LOG_FMT)
_root_log.addHandler(_log_file_handler)
_root_log.addHandler(_log_console_handler)
logger = logging.getLogger("stock_predictor")


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — DATA FETCHER                                        ║
# ║  Downloads stock prices (Yahoo Finance) and insider filings (SEC) ║
# ╚════════════════════════════════════════════════════════════════════╝

SEC_COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_HEADERS = {
    "User-Agent": "StockPredictorApp/1.0 (educational-project@example.com)",
    "Accept-Encoding": "gzip, deflate",
}


# ═══════════════════════════════════════════════════════════════════
#  OOP: DataFetcher — centralizes all market/insider/news I/O + cache
# ═══════════════════════════════════════════════════════════════════
def _app_cache_dir() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".stock_predictor_cache")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


_GOOGLE_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _extract_description_from_ld_json(html: str) -> str:
    """Best-effort: pull longest description from JSON-LD blocks (Google Finance / search)."""
    best = ""
    for m in re.finditer(r'<script type="application/ld\+json"[^>]*>([\s\S]*?)</script>', html, re.IGNORECASE):
        raw = m.group(1).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        candidates: List[dict] = []

        def _collect(obj: Any) -> None:
            if isinstance(obj, dict):
                candidates.append(obj)
                g = obj.get("@graph")
                if isinstance(g, list):
                    for x in g:
                        if isinstance(x, dict):
                            candidates.append(x)
            elif isinstance(obj, list):
                for x in obj:
                    if isinstance(x, dict):
                        candidates.append(x)

        _collect(data)
        for d in candidates:
            desc = d.get("description")
            if isinstance(desc, str) and len(desc) > len(best):
                best = desc
    return best.strip()


def _try_google_finance_about(ticker: str, exchange: str) -> str:
    """Fetch Google Finance quote page and extract company description from embedded JSON-LD."""
    t = (ticker or "").strip().upper()
    ex = (exchange or "NASDAQ").strip().upper().replace(" ", "")
    if not t:
        return ""
    headers = {"User-Agent": _GOOGLE_UA, "Accept-Language": "en-US,en;q=0.9"}
    for ex_try in (ex, "NASDAQ", "NYSE", "NYSEARCA", "OTCMKTS"):
        url = f"https://www.google.com/finance/quote/{quote_plus(t)}:{quote_plus(ex_try)}"
        try:
            r = requests.get(url, timeout=14, headers=headers)
            if r.status_code != 200:
                continue
            text = _extract_description_from_ld_json(r.text)
            if len(text) >= 60:
                return text[:4000]
            # Some GF pages embed summary in inline JSON
            m = re.search(
                r'"about"\s*:\s*\{[^}]{0,800}?"summary"\s*:\s*"((?:[^"\\]|\\.){40,})"',
                r.text,
            )
            if m:
                frag = m.group(1).replace("\\n", " ").replace('\\"', '"')
                frag = html_mod.unescape(frag)
                if len(frag) >= 40:
                    return frag[:4000]
        except Exception as exc:
            logger.debug("Google Finance page fetch failed %s %s: %s", t, ex_try, exc)
    return ""


def _try_google_search_company_blurb(display_name: str, ticker: str) -> str:
    """Fallback: take a snippet from Google web results (no Custom Search API)."""
    t = (ticker or "").strip().upper()
    name = (display_name or t or "").strip()
    if not name and not t:
        return ""
    q = quote_plus(f"{name} {t} company".strip())
    url = f"https://www.google.com/search?q={q}&hl=en&num=5"
    headers = {"User-Agent": _GOOGLE_UA, "Accept-Language": "en-US,en;q=0.9"}
    try:
        r = requests.get(url, timeout=14, headers=headers)
        if r.status_code != 200:
            return ""
        html = r.text
        # Common snippet containers (class names change; keep a few patterns)
        snippets = re.findall(
            r'<div[^>]*class="[^"]*(?:VwiC3b|MUxGbd[^"]*|yXK7lf)[^"]*"[^>]*>([^<]+)</div>',
            html,
        )
        for raw in snippets:
            s = html_mod.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
            s = re.sub(r"\s+", " ", s)
            if len(s) < 90:
                continue
            if t and (t in s.upper() or name.split()[0].lower() in s.lower()):
                return s[:2000]
        for raw in snippets:
            s = html_mod.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
            s = re.sub(r"\s+", " ", s)
            if len(s) >= 120:
                return s[:2000]
    except Exception as exc:
        logger.debug("Google web snippet failed for %s: %s", t, exc)
    return ""


def _try_google_business_summary(ticker: str, display_name: str, exchange: str) -> str:
    """
    When Yahoo omits longBusinessSummary, try Google Finance (JSON-LD) then Google web snippet.
    Returns empty string if nothing usable.
    """
    g = _try_google_finance_about(ticker, exchange)
    if len(g) >= 50:
        return g
    g2 = _try_google_search_company_blurb(display_name, ticker)
    if len(g2) >= 50:
        return g2
    return g if len(g) >= 50 else ""


def _try_sec_description(ticker: str, quote_type: str = "") -> str:
    """
    Fetch a business description from SEC EDGAR when Yahoo/Google return nothing.
    For ETFs/funds: parses N-1A registration statement objective.
    For stocks: fetches 10-K Item 1 (Business) opener via EDGAR full-text search.
    Returns empty string on failure.
    """
    _headers = {"User-Agent": "StockPredictorApp/1.0 (educational-project@example.com)",
                "Accept-Encoding": "gzip, deflate"}
    t = ticker.strip().upper()

    try:
        # Step 1: resolve CIK from SEC company tickers list
        r = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=_headers, timeout=10)
        if not r.ok:
            return ""
        tickers_map = r.json()  # {idx: {cik_str, ticker, title}}
        cik = None
        for entry in tickers_map.values():
            if entry.get("ticker", "").upper() == t:
                cik = str(entry["cik_str"]).zfill(10)
                break
        if not cik:
            return ""

        # Step 2: get filing list from submissions API
        subs = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            headers=_headers, timeout=10)
        if not subs.ok:
            return ""
        subs_data = subs.json()
        company_name = subs_data.get("name", ticker)

        # Pick form type: N-1A for ETF/fund, 10-K for everything else
        is_fund = (quote_type or "").upper() in ("ETF", "MUTUALFUND")
        target_form = "N-1A" if is_fund else "10-K"
        filings = subs_data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        accessions = filings.get("accessionNumber", [])
        dates = filings.get("filingDate", [])

        acc = None
        for form, acn, dt in zip(forms, accessions, dates):
            if form.startswith(target_form):
                acc = acn
                break
        # Fallback: try 10-K if N-1A not found
        if not acc and is_fund:
            for form, acn, dt in zip(forms, accessions, dates):
                if form.startswith("10-K"):
                    acc = acn
                    break
        if not acc:
            return ""

        # Step 3: fetch the filing directory to find the primary document
        acc_path = acc.replace("-", "")
        dir_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_path}/"
        dir_r = requests.get(dir_url, headers=_headers, timeout=10)
        if not dir_r.ok:
            return ""
        # Parse links from directory listing HTML
        all_links = re.findall(r'href="(/Archives/[^"]+\.htm)"', dir_r.text, re.I)
        # Prefer the main filing document (largest .htm, not index/consent/exhibit)
        primary_doc = None
        for link in all_links:
            fname = link.split("/")[-1].lower()
            if any(skip in fname for skip in ("index", "consent", "exhibit", "ex-", "ex9", "ex1", "xbrl")):
                continue
            primary_doc = link  # full path e.g. /Archives/edgar/data/.../nvda-xxx.htm
            break
        if not primary_doc and all_links:
            primary_doc = all_links[0]
        if not primary_doc:
            return ""
        primary_doc_url = f"https://www.sec.gov{primary_doc}"

        # Step 4: fetch and parse the document — extract Item 1 / Business / Objective
        doc_r = requests.get(primary_doc_url, headers=_headers, timeout=15)
        if not doc_r.ok:
            return ""
        text = re.sub(r"<[^>]+>", " ", doc_r.text)
        text = html_mod.unescape(text)
        text = re.sub(r"\s+", " ", text)

        # Find "Item 1 Business" — skip first occurrence (table of contents), use second
        item1_pat = re.compile(r"(?i)item\s+1[\.\s]+business")
        all_matches = list(item1_pat.finditer(text))
        # Use second match (body), or first if only one exists
        start_pos = all_matches[1].start() if len(all_matches) > 1 else (all_matches[0].start() if all_matches else -1)
        if start_pos >= 0:
            body = text[start_pos:]
            # Cut off at Item 1A or Item 2
            cut = re.search(r"(?i)item\s+1a|item\s+2[\.\s]", body)
            if cut:
                body = body[:cut.start()]
            snippet = body.strip()[:1500]
            if len(snippet) >= 80:
                return f"{snippet}\n\n(Source: SEC EDGAR {target_form} filing for {company_name})"

        # Fallback patterns for ETF/fund filings
        for pat in [
            r"(?i)investment\s+objective[s]?\s{0,10}(.{100,2000}?)(?=investment\s+strateg|principal\s+invest|principal\s+risk|\Z)",
            r"(?i)principal\s+investment\s+strateg[yi][es]?\s{0,10}(.{100,2000}?)(?=principal\s+risk|\Z)",
        ]:
            m = re.search(pat, text)
            if m:
                snippet = m.group(1).strip()[:1200]
                if len(snippet) >= 80:
                    return f"{snippet}\n\n(Source: SEC EDGAR {target_form} filing for {company_name})"
    except Exception:
        pass
    return ""


def _chat_web_search(query: str, ticker: str = "") -> str:
    """
    Fetch web snippets for a chat query. Used only when the user explicitly asks
    for outside/web information. Tries DuckDuckGo instant answer then Google snippets.
    Returns a plain-text block to inject as context, or "" on failure.
    """
    results: list[str] = []
    q_enc = quote_plus(f"{ticker} {query}".strip() if ticker else query)

    # 1) DuckDuckGo instant answer (no API key needed)
    try:
        ddg_url = f"https://api.duckduckgo.com/?q={q_enc}&format=json&no_html=1&skip_disambig=1"
        r = requests.get(ddg_url, timeout=8, headers={"User-Agent": _GOOGLE_UA})
        if r.ok:
            data = r.json()
            abstract = (data.get("AbstractText") or "").strip()
            if len(abstract) > 60:
                src = data.get("AbstractSource") or "DuckDuckGo"
                results.append(f"[{src}] {abstract[:1200]}")
            for topic in (data.get("RelatedTopics") or [])[:4]:
                text = (topic.get("Text") or "").strip() if isinstance(topic, dict) else ""
                if len(text) > 40:
                    results.append(f"- {text[:300]}")
    except Exception:
        pass

    # 2) Google web snippets
    try:
        g_url = f"https://www.google.com/search?q={q_enc}&hl=en&num=6"
        r = requests.get(g_url, timeout=10, headers={"User-Agent": _GOOGLE_UA, "Accept-Language": "en-US,en;q=0.9"})
        if r.ok:
            snippets = re.findall(
                r'<div[^>]*class="[^"]*(?:VwiC3b|MUxGbd[^"]*|yXK7lf)[^"]*"[^>]*>([^<]+)</div>',
                r.text,
            )
            seen: set[str] = set()
            for raw in snippets[:8]:
                s = html_mod.unescape(re.sub(r"<[^>]+>", "", raw)).strip()
                s = re.sub(r"\s+", " ", s)
                if len(s) >= 60 and s not in seen:
                    seen.add(s)
                    results.append(f"- {s[:400]}")
                    if len(results) >= 6:
                        break
    except Exception:
        pass

    return "\n".join(results)


def _try_google_news_rss_snippet_for_title(headline: str) -> str:
    """Use Google News RSS search by headline to get a short description when Yahoo left summary blank."""
    h = (headline or "").strip()
    if len(h) < 12:
        return ""
    q = quote_plus(h[:120])
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    try:
        resp = requests.get(url, timeout=7, headers={"User-Agent": _GOOGLE_UA})
        if resp.status_code != 200:
            return ""
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:4]:
            desc = item.findtext("description", "") or ""
            desc_clean = re.sub(r"<[^>]+>", "", str(desc))
            desc_clean = html_mod.unescape(desc_clean).strip()
            if len(desc_clean) >= 40:
                return desc_clean[:600]
    except Exception as exc:
        logger.debug("Google News RSS headline lookup failed: %s", exc)
    return ""


def _fill_empty_news_summaries_from_google(news_items: List[dict], max_lookups: int = 4) -> None:
    """Attach snippet text from Google News RSS when a story had no summary (often Yahoo)."""
    n_done = 0
    for n in news_items:
        if n_done >= max_lookups:
            break
        if (n.get("summary") or "").strip():
            continue
        title = (n.get("title") or "").strip()
        if not title:
            continue
        sn = _try_google_news_rss_snippet_for_title(title)
        if sn:
            n["summary"] = sn
            n_done += 1


# ── Overview: Prediction Summary + Niche Summary (Google News RSS + optional DDG) ────────────────
_TRUSTED_INTEL_HOST_FRAGMENTS = (
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "barrons.com",
    "marketwatch.com",
    "morningstar.com",
    "fool.com",
    "seekingalpha.com",
    "investopedia.com",
    "benzinga.com",
    "tipranks.com",
    "nasdaq.com",
    "ft.com",
    "economist.com",
    "forbes.com",
    "cnbc.com",
    "fortune.com",
    "zacks.com",
)


def _intel_trust_rank(link: str) -> int:
    h = (link or "").lower()
    for i, frag in enumerate(_TRUSTED_INTEL_HOST_FRAGMENTS):
        if frag in h:
            return 100 - i
    return 0


def _parse_google_news_rss_intel(url: str, max_items: int = 8) -> List[dict]:
    """Parse Google News RSS into the same news-item dict shape as fetch_news_impl."""
    out: List[dict] = []
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": _GOOGLE_UA})
        if resp.status_code != 200:
            return out
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:max_items]:
            title = item.findtext("title", "") or ""
            source = item.findtext("source", "Google News") or "Google News"
            link = item.findtext("link", "") or ""
            pub = item.findtext("pubDate", "") or ""
            desc = item.findtext("description", "") or ""
            desc_clean = re.sub(r"<[^>]+>", "", str(desc))
            desc_clean = html_mod.unescape(desc_clean).strip()
            if not title:
                continue
            out.append({
                "title": html_mod.unescape(title),
                "source": html_mod.unescape(source) if source else "Google News",
                "link": link,
                "published": pub,
                "summary": desc_clean[:600] if desc_clean else "",
            })
    except Exception as exc:
        logger.debug("RSS intel parse failed %s: %s", url[:80], exc)
    return out


def _sort_intel_by_trust(items: List[dict]) -> List[dict]:
    return sorted(items, key=lambda x: _intel_trust_rank(x.get("link", "")), reverse=True)


def _try_ddg_text(query: str, max_results: int = 4) -> List[dict]:
    """Optional DuckDuckGo text results (pip install duckduckgo-search)."""
    try:
        from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        return []
    try:
        with DDGS() as ddgs:
            rows = list(ddgs.text(query, max_results=max_results))
        out: List[dict] = []
        for r in rows:
            t = (r.get("title") or "").strip()
            b = (r.get("body") or "").strip()
            u = (r.get("href") or "").strip()
            if not t and not b:
                continue
            host = ""
            if u:
                try:
                    host = urlparse(u).netloc.lower()
                except Exception:
                    pass
            out.append({
                "title": t,
                "source": host or "Web",
                "link": u,
                "published": "",
                "summary": b[:500],
            })
        return out
    except Exception as exc:
        logger.debug("DDG intel failed: %s", exc)
        return []


def fetch_overview_intel_rss(ticker: str, company_name: str = "") -> Dict[str, List[dict]]:
    """
    Headline intel for Overview 'Prediction Summary' and 'Niche Summary'.
    Primary: Google News RSS search (aligned with the app's news pipeline).
    Supplement: optional DuckDuckGo text results when RSS is thin (pip install duckduckgo-search).
    """
    t = (ticker or "").strip().upper()
    nm = (company_name or t).strip()
    short_nm = " ".join(nm.replace(",", "").split()[:4]) if nm else t

    pred_queries = [
        f"{t} stock analyst outlook forecast price target",
        f"{short_nm} stock earnings guidance outlook",
    ]
    niche_queries = [
        f"{short_nm} competitive advantage moat differentiation",
        f"{short_nm} vs competitors strengths weaknesses market share",
    ]

    pred_items: List[dict] = []
    niche_items: List[dict] = []
    seen_p: set = set()
    seen_n: set = set()

    for q in pred_queries:
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
        for it in _parse_google_news_rss_intel(url, max_items=6):
            k = (it.get("title") or "").lower().strip()
            if not k or k in seen_p:
                continue
            seen_p.add(k)
            pred_items.append(it)
        if len(pred_items) >= 10:
            break

    for q in niche_queries:
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
        for it in _parse_google_news_rss_intel(url, max_items=6):
            k = (it.get("title") or "").lower().strip()
            if not k or k in seen_n:
                continue
            seen_n.add(k)
            niche_items.append(it)
        if len(niche_items) >= 10:
            break

    pred_items = _sort_intel_by_trust(pred_items)[:12]
    niche_items = _sort_intel_by_trust(niche_items)[:12]

    if len(pred_items) < 4:
        for it in _try_ddg_text(f"{t} {short_nm} stock analyst rating outlook", max_results=4):
            k = (it.get("title") or "").lower().strip()
            if k and k not in seen_p:
                seen_p.add(k)
                pred_items.append(it)
        pred_items = _sort_intel_by_trust(pred_items)[:12]

    if len(niche_items) < 4:
        for it in _try_ddg_text(
            f"{short_nm} business model competitive advantage reviews", max_results=4
        ):
            k = (it.get("title") or "").lower().strip()
            if k and k not in seen_n:
                seen_n.add(k)
                niche_items.append(it)
        niche_items = _sort_intel_by_trust(niche_items)[:12]

    return {"prediction": pred_items, "niche": niche_items}


def _negative_niche_signal(text: str) -> bool:
    """Heuristic: text suggests problems or failure rather than differentiation."""
    low = (text or "").lower()
    bad = (
        "lawsuit", "lawsuits", "probe", "investigation", "downgrade", "layoff",
        "layoffs", "decline", "loss ", "losses", "warning", "risk", "concern",
        "fail", "weak", "weakness", "underperform", "scandal", "fraud", "bankruptcy",
        "recall", "lay off",
    )
    return any(b in low for b in bad)


def compose_niche_summary_text(
    *,
    ticker: str,
    display_name: str,
    info: Dict[str, Any],
    intel_items: List[dict],
    news_items: Optional[List[dict]] = None,
) -> str:
    """
    In-depth narrative: differentiation, moat, competition, and where the story breaks down
    (Yahoo + Google News RSS / optional DDG + main news feed samples).
    """
    lines: List[str] = []
    news_items = list(news_items or [])
    sec = (info.get("sector") or "N/A").strip()
    ind = (info.get("industry") or "N/A").strip()
    web = (info.get("website") or "").strip()
    ex = (info.get("exchange") or "").strip()

    lines.append("══════════════════════════════════════════════════════════════")
    lines.append("  NICHE SUMMARY — differentiation, moat & competition")
    lines.append(f"  {display_name} ({ticker})")
    lines.append(
        "  This section answers: What does the company claim it does, what do outsiders say about its edge "
        "or lack of edge vs peers, and where might the narrative fail?"
    )
    lines.append("══════════════════════════════════════════════════════════════")
    lines.append("")
    lines.append("── Executive read ──")
    lines.append(
        f"{display_name} operates in {sec} / {ind}. The blocks below stack (1) Yahoo’s own description, "
        f"(2) structural facts from profile fields, (3) a wide scan of headlines about moat, competitors, "
        f"and risks, and (4) a sample of your main news feed for overlap. None of this replaces reading "
        f"10-K/10-Q, earnings calls, or primary research."
    )
    lines.append("")

    lines.append("── 1. Official story — what the company says it does (Yahoo) ──")
    lines.append(f"Sector: {sec}  ·  Industry: {ind}")
    if web:
        lines.append(f"Investor / corporate site (field): {web}")
    if ex:
        lines.append(f"Exchange (field): {ex}")
    y = (info.get("long_business_summary") or "").strip()
    if y:
        lines.append("")
        lines.append("Long business summary (Yahoo, excerpt — full text may be longer on their site):")
        cap = 2200
        lines.append(y[:cap] + ("…" if len(y) > cap else ""))
    else:
        lines.append("")
        lines.append(
            f"No long business summary on file for {ticker}. For the official narrative, use SEC filings "
            f"(10-K business description), the annual report PDF, and the issuer’s IR site."
        )
    lines.append("")

    lines.append("── 1b. Holdings & investments (Yahoo / yfinance) ──")
    lines.append(
        "For funds/ETFs: top positions and sector weights when Yahoo exposes them. "
        "For operating companies: balance-sheet lines that look like investments / marketable securities, "
        "plus a few aggregate info fields. Data may be incomplete — always verify on issuer filings."
    )
    lines.extend(_format_holdings_snapshot_lines(info.get("holdings_snapshot")))
    lines.append("")

    lines.append("── 1c. Employee equity (grants / stock-based comp — Yahoo statements) ──")
    lines.append(
        "Scans income and cash-flow statements for lines like stock-based compensation. "
        "That usually means equity-style pay to employees (RSUs, options, etc.); it does **not** alone prove "
        "an ESPP or that the company **sold** shares to staff — confirm in 10-K / proxy."
    )
    lines.extend(_format_employee_equity_lines(info.get("employee_equity_snapshot"), info))
    lines.append("")

    lines.append("── 2. How to read “niche” and “moat” here ──")
    lines.append(
        "• Niche = what product, customer, or geography the business is trying to own vs generic peers.\n"
        "• Economic moat = durable advantage (brand, scale, switching costs, regulation, network effects) "
        "that shows up in margins or share over years — headlines rarely “prove” it; fundamentals do.\n"
        "• When headlines are negative, they may reflect legal, cyclical, or execution issues that erode "
        "perceived differentiation — or may be noise."
    )
    lines.append("")

    lines.append("── 3. Market context (selected Yahoo fields) ──")
    b = info.get("beta")
    try:
        if b is not None and str(b).strip() != "":
            lines.append(f"Beta (field): {float(b):.2f} — sensitivity vs the broad market; not a quality score.")
    except (TypeError, ValueError):
        pass
    pm = info.get("profitMargins")
    om = info.get("operatingMargins")
    try:
        if pm is not None:
            pfv = float(pm)
            if 0 < abs(pfv) < 1:
                pfv *= 100
            lines.append(f"Profit margin (field): {pfv:.1f}%")
    except (TypeError, ValueError):
        pass
    try:
        if om is not None:
            ofv = float(om)
            if 0 < abs(ofv) < 1:
                ofv *= 100
            lines.append(f"Operating margin (field): {ofv:.1f}%")
    except (TypeError, ValueError):
        pass
    lines.append("Margins vs peers matter for whether an “edge” shows up economically — compare to industry medians.")

    lines.append("")
    lines.append(
        "── 4. Outsider scan — Google News & web (moat, competitors, differentiation, risks) ──"
    )
    lines.append(
        "Queries favor: competitive advantage, moat, peers, market share, business model. "
        "Trusted domains are listed first when the RSS link includes them."
    )
    lines.append("")

    neg_hits: List[Tuple[str, str, str]] = []
    pos_hits: List[Tuple[str, str, str]] = []
    if not intel_items:
        lines.append(
            "  • No niche / differentiation headlines were returned. Try again later, check your connection, "
            "or open Glassdoor / SEC / Google News links under Company overview."
        )
    else:
        for it in intel_items[:16]:
            title = (it.get("title") or "").strip()
            src = (it.get("source") or "").strip() or "source"
            sn = (it.get("summary") or "").strip()
            blob = f"{title} {sn}"
            if _negative_niche_signal(blob):
                neg_hits.append((title, src, sn))
            else:
                pos_hits.append((title, src, sn))
            line = f"  • {title}"
            if sn:
                line += f"\n    {sn[:420]}{'…' if len(sn) > 420 else ''}"
            line += f"\n    — {src}"
            lines.append(line)
            lines.append("")

        lines.append("── Headline balance (rough heuristic) ──")
        lines.append(
            f"Items flagged as more “risk / failure” flavored by keyword scan: {len(neg_hits)}. "
            f"Other items: {len(pos_hits)}."
        )
        if neg_hits and len(neg_hits) >= len(pos_hits):
            lines.append(
                "Read: many items lean negative (legal, competition, execution). That does not prove the "
                "company has no niche — verify against filings and segment revenue."
            )
        elif neg_hits:
            lines.append(
                "Read: mix of positive differentiation language and some cautionary items; weigh both."
            )
        else:
            lines.append(
                "Read: few obvious “negative” keyword hits in this batch — still verify fundamentals independently."
            )

    lines.append("")
    lines.append("── 5. Cross-check — sample from the main app news feed (not niche-only search) ──")
    if news_items:
        lines.append(
            "These headlines come from the same aggregated feed as News Sentiment (Yahoo + Google News RSS + Finviz). "
            "They may mention macro, earnings, or legal stories — useful to see if the “niche” story matches the tape."
        )
        lines.append("")
        for n in news_items[:10]:
            t = (n.get("title") or "").strip()
            if not t:
                continue
            src = (n.get("source") or "").strip() or "?"
            sent = _simple_sentiment(t + " " + (n.get("summary") or ""))
            icon = "▲" if sent == "POSITIVE" else "▼" if sent == "NEGATIVE" else "●"
            conf = n.get("sentiment_confidence", "LOW")
            lines.append(f"  {icon} [{src}] [{conf} confidence] {t[:200]}{'…' if len(t) > 200 else ''}")
    else:
        lines.append("No news items in this run — run analysis again or check connectivity.")

    lines.append("")
    lines.append("── 6. Where to go deeper (not automated here) ──")
    lines.append(
        "  • SEC EDGAR: 10-K business, risk factors, MD&A — best source for stated niche and risks.\n"
        "  • Competitor 10-Ks and industry reports — for real peer comparison.\n"
        "  • Glassdoor / Indeed / BBB — employee and customer angles (links under Company overview).\n"
        "  • Earnings call transcripts — management’s own wording on strategy and competition."
    )
    lines.append("")
    lines.append("Educational synthesis only — not investment advice.")
    return "\n".join(lines).strip()


_PREDICTION_VERB_PLAIN = {
    "BUY": "Bullish vs the app’s blended rules (ML + valuation + context). Think: accumulate / long bias.",
    "HOLD": "No strong edge — mixed signals, low ML conviction, or data limits. Think: wait or keep size small.",
    "SELL": "Bearish vs the model when price looks rich. Think: trim, take profit, or exit longs.",
    "SHORT": "Bearish directional call from the blend. Think: downside bet / hedge — not a broker instruction.",
}


def compose_prediction_summary_text(
    *,
    ticker: str,
    display_name: str,
    info: Dict[str, Any],
    insider_dict: dict,
    flags: list,
    news_stance: str,
    ml_direction: int,
    ml_confidence: float,
    analyst_signal: Optional[str],
    analyst_detail: str,
    app_verb: str,
    app_why: str,
    intel_items: List[dict],
    ml_ready: bool = True,
    news_items: Optional[List[dict]] = None,
    valuation: Any = None,
    last_price: Optional[float] = None,
    prediction_horizon_days: int = 5,
    recommendation_confidence: Optional["RecommendationConfidence"] = None,
    quant_conflicts: Optional[List[str]] = None,
) -> str:
    """
    In-depth narrative: what insiders vs outsiders imply about forward conditions,
    and whether the blended view is BUY / HOLD / SELL / SHORT (educational only).
    """
    lines: List[str] = []
    news_items = list(news_items or [])
    _, stance_summary = _news_stance_and_summary(news_items)

    av = (app_verb or "HOLD").strip().upper()
    if av not in _PREDICTION_VERB_PLAIN:
        av = "HOLD"
    plain = _PREDICTION_VERB_PLAIN.get(av, _PREDICTION_VERB_PLAIN["HOLD"])
    asig = analyst_signal or "No consensus"

    try:
        ph = max(1, int(prediction_horizon_days or 5))
    except (TypeError, ValueError):
        ph = 5

    lines.append("══════════════════════════════════════════════════════════════")
    lines.append(f"  APP SUGGESTION:  {av}")
    lines.append(
        f"  Timeframe for this suggestion: SHORT- TO MEDIUM-TERM (app model) "
        f"— ML is trained on a {ph}-trading-day forward window, combined with composite fair value & context. "
        f"Think roughly weeks to a few quarters for how this label is meant to be read, not a multi-year plan."
    )
    lines.append(f"  {plain}")
    lines.append(f"  Why (one line): {app_why}")
    lines.append("")
    lines.append(
        f"  Wall Street (Yahoo analysts; typically LONGER-TERM): {asig} — {analyst_detail}"
    )
    lines.append(
        "  Sell-side ratings and price targets usually embed ~12-month (or similar) fundamentals & target prices — "
        "they can disagree with the app’s short/medium-term label without either being “wrong.”"
    )
    lines.append(
        "  If APP SUGGESTION and analysts diverge, compare horizons: short-term momentum vs Street’s forward year."
    )
    lines.append("══════════════════════════════════════════════════════════════")
    lines.append("")
    lines.append("── Executive read (what this section is for) ──")
    lines.append(
        f"This block compares (1) people inside the company (officers/directors via SEC Form 4), "
        f"(2) outsiders — sell‑side analysts and the news tape — and (3) this app’s quantitative blend "
        f"(ML + fair‑value context) into a single directional label: {av}. "
        f"It is meant to answer: “Given insiders, Street opinion, and headlines, what future conditions "
        f"are people pricing in, and how does that line up with buy / hold / sell / short framing?” "
        f"Nothing here is a recommendation to trade."
    )
    lines.append("")
    lines.append("── How to read the two “confidence” ideas in this app ──")
    lines.append(
        "• Investment confidence (Overview headline after analysis): blends ML certainty with whether news, "
        "valuation, and insider flow agree with the model — higher = fewer internal contradictions, "
        "not a promise of profit."
    )
    lines.append(
        "• ML model certainty: probability the price/insider classifier assigned to its chosen bull vs bear class "
        "only; it can be high and still be wrong (regimes, overfit, thin data)."
    )
    lines.append(
        "• Tactical (TAC) on the dashboard: liquidity + volatility + unusual volume — measures how ‘tradeable’ "
        "the tape is, not whether price should rise or fall."
    )
    if recommendation_confidence is not None:
        rc = recommendation_confidence
        lines.append(
            f"• This run: investment confidence ≈ {rc.pct:.0f}% ({rc.tier})  |  "
            f"ML model certainty ≈ {rc.ml_certainty_pct:.0f}%."
        )
        lines.append(f"  ({rc.summary_line})")
    lines.append("")

    # ── Insiders (depth) ─────────────────────────────────────────────
    lines.append("── 1. Insiders — confidence, timing, and forward implications ──")
    ins = insider_dict or {}
    score = ins.get("insider_score", 0.0)
    tb = ins.get("total_buys", 0)
    ts = ins.get("total_sells", 0)
    net = ins.get("net_insider", 0)
    notable = (ins.get("notable_insiders") or "").strip() or "—"
    recent = ins.get("most_recent_trade", "N/A")
    n_flags = len(flags or [])
    pch = ins.get("price_change_since", 0.0)
    lines.append(
        f"Insider data (SEC Form 4 + Yahoo, scored 0–100): composite score {score}/100. "
        f"In the app’s lookback window: {tb} buy clusters vs {ts} sell-side dispositions, "
        f"net {net:+d}. Most recent reported activity: {recent}."
    )
    if net > 0 and score >= 55:
        lines.append(
            "Interpretation: insiders skew toward accumulation — often read as internal confidence in "
            "value or outlook, but can also reflect compensation, pre-planned sales, or one-off events. "
            "Always read the actual Form 4 footnotes on EDGAR."
        )
    elif net < 0 and score >= 55:
        lines.append(
            "Interpretation: more insider selling than buying — can reflect diversification, tax planning, "
            "or concern; large coordinated sales sometimes warrant extra scrutiny."
        )
    else:
        lines.append(
            "Interpretation: insider flow is mixed or neutral — no clean “insiders know something” story "
            "from volume alone; pair with fundamentals and news."
        )
    if notable and notable != "—":
        lines.append(f"Notable names appearing in filings: {notable}.")
    if n_flags:
        lines.append(
            f"The app flagged {n_flags} insider pattern alert(s) (e.g. clusters, size vs history). "
            f"Scroll to Insider Intelligence below for detail — do not treat alerts as proof of wrongdoing."
        )
    else:
        lines.append("No insider pattern alerts in this run — either quiet filings or nothing crossing thresholds.")
    try:
        if pch and float(pch) != 0:
            lines.append(
                f"Price change since the most recent buy cluster (context only): {float(pch):+.1f}%."
            )
    except (TypeError, ValueError):
        pass
    lines.append("")

    # ── Analysts & targets ───────────────────────────────────────────
    lines.append("── 2. Outsiders — sell-side analysts & implied future price levels ──")
    lines.append(f"Consensus label (Yahoo): {asig}. Detail: {analyst_detail}")
    n_ao = info.get("numberOfAnalystOpinions")
    if n_ao is not None:
        try:
            lines.append(f"Analyst opinions counted (field): {int(n_ao)}.")
        except (TypeError, ValueError):
            pass
    rm = info.get("targetMeanPrice") or info.get("targetMedianPrice")
    rh = info.get("targetHighPrice")
    rl = info.get("targetLowPrice")
    try:
        lp = float(last_price) if last_price is not None else None
        for label, v in (
            ("Mean / consensus-style target", rm),
            ("High target", rh),
            ("Low target", rl),
        ):
            if v is None:
                continue
            fv = float(v)
            lines.append(f"{label} (Yahoo field): ${fv:,.2f}.")
            if lp and lp > 0:
                gap = (fv / lp - 1) * 100
                lines.append(
                    f"  vs last price ~${lp:,.2f}: implied gap {gap:+.1f}% (analysts’ horizon may be 12+ months; not a timing tool)."
                )
    except (TypeError, ValueError):
        pass
    rec_mean = info.get("recommendationMean")
    if rec_mean is not None:
        try:
            lines.append(f"Recommendation mean (Yahoo 1–5 scale, lower is more bullish): {float(rec_mean):.2f}.")
        except (TypeError, ValueError):
            pass
    lines.append(
        "How to read this: analysts publish forward EPS, price targets, and ratings that embed expectations "
        "for growth, margins, and risk. They can lag fast-moving news and differ from short-term price action."
    )
    lines.append("")

    # ── News tape ────────────────────────────────────────────────────
    lines.append("── 3. News & media — what the headline tape says about near-term sentiment ──")
    lines.append(f"Stance tag (keyword scan of headlines in this app): {news_stance}.")
    lines.append(f"Narrative: {stance_summary}")
    if news_items:
        lines.append("Sample headlines (most recent in feed; ▲/▼/● = rough sentiment tag; HIGH/MED/LOW = signal confidence):")
        for n in news_items[:10]:
            t = (n.get("title") or "").strip()
            if not t:
                continue
            blob = t + " " + (n.get("summary") or "")
            sent = _simple_sentiment(blob)
            icon = "▲" if sent == "POSITIVE" else "▼" if sent == "NEGATIVE" else "●"
            src = (n.get("source") or "").strip() or "?"
            conf = n.get("sentiment_confidence", "LOW")
            lines.append(f"  {icon} [{src}] [{conf}] {t[:195]}{'…' if len(t) > 195 else ''}")
    else:
        lines.append("No headlines were available for this run.")
    lines.append("")

    # ── ML & valuation ─────────────────────────────────────────────
    lines.append("── 4. App model — short-horizon ML and fair-value context ──")
    if ml_ready:
        ml_w = "BULLISH" if int(ml_direction) == 1 else "BEARISH"
        lines.append(
            f"ML direction (educational classifier): {ml_w}; "
            f"ML model certainty {float(ml_confidence)*100:.1f}% (probability on the chosen bull/bear class — "
            f"not the same as investment confidence above). "
            f"Horizon: features target ~{ph} trading days ahead. "
            f"Statistical pattern on historical features — not a guarantee."
        )
    else:
        lines.append("ML: still training in this view.")
    if valuation is not None:
        vv = str(getattr(valuation, "composite_verdict", "") or "")
        cfv = getattr(valuation, "composite_fair_value", None)
        prem = getattr(valuation, "composite_premium_pct", None)
        curp = getattr(valuation, "current_price", None)
        try:
            if cfv and float(cfv) > 0:
                lines.append(
                    f"Composite fair value (app model): ${float(cfv):,.2f} "
                    f"(verdict: {vv or 'n/a'})."
                )
            if prem is not None and str(vv).upper() not in ("DATA LIMITED", "INSUFFICIENT"):
                lines.append(
                    f"Price vs composite: ~{float(prem):+.1f}% premium/discount vs model — "
                    f"used in BUY/HOLD/SELL/SHORT rules together with ML confidence."
                )
            if curp:
                lines.append(f"Current price used in valuation block: ${float(curp):,.2f}.")
        except (TypeError, ValueError):
            lines.append("Fair value: partial data — see Fair Value Tracker below.")
    else:
        lines.append("No valuation object in this run — see Fair Value Tracker when available.")
    lines.append("")
    if quant_conflicts:
        lines.append("── Cross-signal trade-offs (same signals as Quantitative Analyst) ──")
        for c in quant_conflicts[:5]:
            lines.append(f"  ⚠ {c}")
        lines.append("")

    # ── Short interest ───────────────────────────────────────────────
    lines.append("── 5. Short interest & positioning (outsiders betting against the stock) ──")
    spf = info.get("shortPercentOfFloat")
    try:
        spfv = float(spf) if spf is not None else None
        if spfv is not None and 0 < spfv < 1:
            spfv = spfv * 100
        if spfv is not None and spfv > 0:
            lines.append(
                f"Short % of float (Yahoo): {spfv:.2f}%. High short interest can mean crowded skepticism, "
                f"hedging by long holders, or controversy — it is not by itself a bull or bear case."
            )
        else:
            lines.append("Short % of float: not available or zero in Yahoo fields.")
    except (TypeError, ValueError):
        lines.append("Short % of float: could not parse.")
    lines.append("")

    # ── Google News intel (extended) ───────────────────────────────
    lines.append(
        "── 6. Extended corroboration — Google News & web (outlook, targets, guidance) ──"
    )
    lines.append(
        "These items are from the same Google News RSS search used for the Prediction Summary "
        "(plus optional DuckDuckGo when RSS is thin). Longer excerpts below."
    )
    lines.append("")
    if not intel_items:
        lines.append("  (No extra items returned — check connectivity or try again later.)")
    else:
        for it in intel_items[:14]:
            title = (it.get("title") or "").strip()
            src = (it.get("source") or "").strip() or "source"
            sn = (it.get("summary") or "").strip()
            line = f"  • {title}"
            if sn:
                line += f"\n    {sn[:420]}{'…' if len(sn) > 420 else ''}"
            line += f"\n    — {src}"
            lines.append(line)
            lines.append("")

    # ── Tensions ─────────────────────────────────────────────────────
    lines.append("── 7. Where signals disagree (sanity check) ──")
    tensions: List[str] = []
    bull_a = analyst_signal in ("STRONG BUY", "BUY")
    bear_a = analyst_signal in ("STRONG SELL", "SELL")
    if bull_a and av in ("SELL", "SHORT"):
        tensions.append("Analysts lean buy-side but the app’s blended label is bearish — reconcile time horizon and model inputs.")
    if bear_a and av == "BUY":
        tensions.append("Analysts lean cautious/sell-side but the app’s label is bullish — verify catalysts and valuation.")
    if news_stance == "BULLISH" and int(ml_direction) != 1:
        tensions.append("Headlines skew positive but the ML model is bearish — tape can be backward-looking.")
    if news_stance == "BEARISH" and int(ml_direction) == 1:
        tensions.append("Headlines skew negative but the ML model is bullish — price may have already reflected bad news.")
    if net > 2 and news_stance == "BEARISH":
        tensions.append("Insiders net buyers while news is negative — possible divergence worth reading filings for.")
    if net < -2 and news_stance == "BULLISH":
        tensions.append("Insiders net sellers while news is positive — often benign (planned sales) but worth noting.")
    if not tensions:
        lines.append("No major cross-signal conflicts flagged by these simple rules — still verify the full thesis.")
    else:
        for t in tensions:
            lines.append(f"  • {t}")
    lines.append("")

    lines.append(
        f"Reminder: APP SUGGESTION ({av}) matches the Analyst Recommendation card for this run. "
        f"Educational synthesis only — not investment advice."
    )
    return "\n".join(lines).strip()


def fetch_holdings_and_investments(ticker: str) -> Dict[str, Any]:
    """
    Best-effort snapshot of what the ticker holds or invests in (Yahoo via yfinance).
    ETFs/mutuals: top holdings + sector weights when get_funds_data() works.
    Operating companies: balance-sheet lines whose names suggest investments / securities.
    """
    t = (ticker or "").strip().upper()
    out: Dict[str, Any] = {
        "ticker": t,
        "etf_top_holdings": [],
        "sector_weights": {},
        "bond_holdings_rows": 0,
        "balance_sheet_lines": [],
        "info_financial_snippets": {},
        "notes": [],
    }

    stock = yf.Ticker(t)
    try:
        raw_info = getattr(stock, "info", None)
        if callable(raw_info):
            raw_info = raw_info() or {}
        elif raw_info is None:
            raw_info = {}
        for k in (
            "totalCash",
            "totalDebt",
            "enterpriseValue",
            "quoteType",
            "shortName",
        ):
            if raw_info.get(k) is not None:
                out["info_financial_snippets"][k] = raw_info.get(k)
    except Exception as exc:
        out["notes"].append(f"info: {exc}")

    try:
        gfd = getattr(stock, "get_funds_data", None)
        if callable(gfd):
            fd = gfd()
            if fd is not None:
                th = getattr(fd, "top_holdings", None)
                if th is not None and hasattr(th, "empty") and not th.empty:
                    df = th.head(25)
                    for idx, row in df.iterrows():
                        rec: Dict[str, Any] = {"name_or_index": str(idx)}
                        for c in df.columns:
                            v = row[c]
                            try:
                                if pd.isna(v):
                                    rec[str(c)] = None
                                elif isinstance(v, (int, float, np.integer, np.floating)):
                                    rec[str(c)] = float(v)
                                else:
                                    rec[str(c)] = str(v)
                            except Exception:
                                rec[str(c)] = str(v)
                        out["etf_top_holdings"].append(rec)
                sw = getattr(fd, "sector_weightings", None)
                if isinstance(sw, dict):
                    for k, v in sw.items():
                        try:
                            out["sector_weights"][str(k)] = float(v)
                        except (TypeError, ValueError):
                            out["sector_weights"][str(k)] = v
                bh = getattr(fd, "bond_holdings", None)
                if bh is not None and hasattr(bh, "__len__"):
                    try:
                        out["bond_holdings_rows"] = int(len(bh))
                    except Exception:
                        pass
    except Exception as exc:
        out["notes"].append(f"funds_data: {exc}")

    _inv_fragments = (
        "investment",
        "marketable",
        "securit",
        "equity method",
        "associated",
        "interests in",
        "accounted for using",
    )
    try:
        for attr in ("balance_sheet", "quarterly_balance_sheet"):
            bal = getattr(stock, attr, None)
            if bal is None or (hasattr(bal, "empty") and bal.empty):
                continue
            for idx in bal.index:
                s = str(idx).lower()
                if not any(frag in s for frag in _inv_fragments):
                    continue
                if "debt" in s and "invest" not in s and "marketable" not in s:
                    continue
                ser = bal.loc[idx]
                if hasattr(ser, "dropna"):
                    ser = ser.dropna()
                if len(ser) == 0:
                    continue
                try:
                    val = float(ser.iloc[0])
                except (TypeError, ValueError):
                    val = None
                out["balance_sheet_lines"].append({
                    "statement": attr,
                    "line": str(idx),
                    "latest_value": val,
                })
    except Exception as exc:
        out["notes"].append(f"balance_sheet: {exc}")

    if (
        not out["etf_top_holdings"]
        and not out["balance_sheet_lines"]
        and not out["sector_weights"]
        and not out["notes"]
    ):
        out["notes"].append(
            "No ETF holdings or investment line items returned — common for many tickers or API limits."
        )
    return out


def _format_holdings_snapshot_lines(h: Any) -> List[str]:
    """Turn fetch_holdings_and_investments() output into plain lines for Niche Summary."""
    lines: List[str] = []
    if not isinstance(h, dict):
        lines.append("Holdings / investments: not available.")
        return lines
    etf = h.get("etf_top_holdings") or []
    sw = h.get("sector_weights") or {}
    bal = h.get("balance_sheet_lines") or []
    notes = h.get("notes") or []
    fin = h.get("info_financial_snippets") or {}
    br = h.get("bond_holdings_rows", 0)

    if etf:
        lines.append("Fund / ETF — top reported holdings (Yahoo / yfinance; columns vary by fund):")
        for i, row in enumerate(etf[:20], 1):
            if not isinstance(row, dict):
                continue
            bits = [f"{k}={v}" for k, v in row.items() if v is not None and str(v).strip() != ""]
            lines.append(f"  {i}. " + "  |  ".join(bits[:8]))
    if sw:
        lines.append("Sector weightings (when provided):")
        for k, v in list(sw.items())[:16]:
            try:
                lines.append(f"  • {k}: {float(v):.2f}%")
            except (TypeError, ValueError):
                lines.append(f"  • {k}: {v}")
    if br and int(br) > 0:
        lines.append(f"Bond holdings table: {br} row(s) reported (see issuer factsheet for detail).")

    if bal:
        lines.append("Balance sheet — lines suggesting corporate investments / securities (latest column):")
        for b in bal[:12]:
            if not isinstance(b, dict):
                continue
            ln = b.get("line", "")
            v = b.get("latest_value")
            st = b.get("statement", "")
            if v is not None:
                lines.append(f"  • [{st}] {ln}: {v:,.0f}")
            else:
                lines.append(f"  • [{st}] {ln}")

    if fin and not etf:
        lines.append("Financial snapshot (Yahoo info — aggregate; not a full stock-by-stock list):")
        for k, v in fin.items():
            lines.append(f"  • {k}: {v}")

    if notes:
        lines.append("Notes:")
        for n in notes[:5]:
            lines.append(f"  — {n}")

    if not etf and not bal and not sw:
        lines.append(
            "No detailed holdings table from Yahoo for this symbol. For ETFs, use the issuer’s holdings page; "
            "for operating companies, see 10-K investments & fair value footnotes."
        )
    return lines


_EMPLOYEE_EQUITY_ROW_FRAGMENTS = (
    "stock based compensation",
    "share based compensation",
    "share-based compensation",
    "stock-based compensation",
    "stock compensation",
    "equity compensation",
    "employee stock",
    "restricted stock",
    "stock option",
    "espp",
)


def fetch_employee_equity_signals(ticker: str) -> Dict[str, Any]:
    """
    Best-effort signals that the company uses equity for employees (options, RSUs, SBC expense, etc.).
    Uses Yahoo financial statement rows via yfinance — not a legal determination of ESPP or share *sales*.
    """
    t = (ticker or "").strip().upper()
    out: Dict[str, Any] = {
        "ticker": t,
        "statement_hits": [],
        "notes": [],
        "interpretation": "",
    }
    seen: set = set()

    def _row_label(idx: Any) -> str:
        if isinstance(idx, tuple):
            return str(idx[0]) if idx else ""
        return str(idx)

    def scan_df(df: Any, stmt_name: str) -> None:
        if df is None or (hasattr(df, "empty") and df.empty):
            return
        try:
            for idx in df.index:
                raw_lbl = _row_label(idx)
                s = raw_lbl.lower()
                if "comprehensive" in s and "compensation" not in s:
                    continue
                if not any(frag in s for frag in _EMPLOYEE_EQUITY_ROW_FRAGMENTS):
                    continue
                key = (stmt_name, raw_lbl)
                if key in seen:
                    continue
                seen.add(key)
                ser = df.loc[idx]
                if hasattr(ser, "dropna"):
                    ser = ser.dropna()
                if len(ser) == 0:
                    continue
                try:
                    val = float(ser.iloc[0])
                except (TypeError, ValueError):
                    val = None
                out["statement_hits"].append({
                    "statement": stmt_name,
                    "line": raw_lbl,
                    "latest_period_value": val,
                })
        except Exception as exc:
            out["notes"].append(f"{stmt_name}: {exc}")

    stock = yf.Ticker(t)
    for attr, lab in (
        ("income_stmt", "income_statement_annual"),
        ("quarterly_income_stmt", "income_statement_quarterly"),
        ("cashflow", "cashflow_annual"),
        ("quarterly_cashflow", "cashflow_quarterly"),
    ):
        try:
            df = getattr(stock, attr, None)
            if callable(df):
                df = df()
            scan_df(df, lab)
        except Exception as exc:
            out["notes"].append(f"{attr}: {exc}")

    hits = out["statement_hits"]
    if hits:
        has_sbc = any(
            "compensation" in (h.get("line") or "").lower()
            for h in hits
        )
        if has_sbc:
            out["interpretation"] = (
                "Financial statements include stock- or share-based compensation lines (expense/non-cash "
                "adjustment). That usually means the company grants equity-style awards (e.g. RSUs, options) "
                "to employees and recognizes cost — it does **not** by itself prove an ESPP or that the company "
                "**sold** shares to employees; read the 10-K equity & employee benefit footnotes for plans."
            )
        else:
            out["interpretation"] = (
                "Statement lines matched keywords related to employee / restricted stock or options — "
                "confirm details in SEC filings (10-K, proxy)."
            )
    else:
        out["interpretation"] = (
            "No matching stock-compensation lines were found in the statements Yahoo returned (labels vary, "
            "or data missing). Many public companies still run equity plans — check the 10-K **Stock-based "
            "compensation** and **Employee benefit plans** sections if you need a definitive answer."
        )
    return out


def _format_employee_equity_lines(h: Any, info: Optional[Dict[str, Any]] = None) -> List[str]:
    """Format fetch_employee_equity_signals for Niche Summary and company overview."""
    lines: List[str] = []
    if info is not None:
        emp = info.get("fullTimeEmployees")
        if emp is not None:
            try:
                lines.append(f"Employee count (Yahoo fullTimeEmployees): {int(emp):,}")
            except (TypeError, ValueError):
                lines.append(f"Employee count (Yahoo fullTimeEmployees): {emp}")
        else:
            lines.append("Employee count (Yahoo fullTimeEmployees): not in profile for this symbol.")
    if not isinstance(h, dict):
        lines.append("Employee equity signals: not available.")
        return lines
    interp = (h.get("interpretation") or "").strip()
    if interp:
        lines.append(interp)
    hits = h.get("statement_hits") or []
    if hits:
        lines.append("Matching statement lines (latest column shown when numeric):")
        for row in hits[:14]:
            if not isinstance(row, dict):
                continue
            ln = row.get("line", "")
            st = row.get("statement", "")
            v = row.get("latest_period_value")
            if v is not None:
                lines.append(f"  • [{st}] {ln}: {v:,.0f}")
            else:
                lines.append(f"  • [{st}] {ln}")
    notes = h.get("notes") or []
    for n in notes[:4]:
        lines.append(f"  — {n}")
    return lines


class DataFetcher:
    """Single entry point for stock data, company info (cached), insider data, and news. Reuse one instance for shared cache."""
    def __init__(
        self,
        company_info_ttl: float = 3600.0,
        data_cache_ttl: float = 300.0,
        news_cache_ttl: float = 90.0,
        disk_price_ttl: float = 3600.0,
        disk_info_ttl: float = 604800.0,
    ):
        self._company_info_cache: Dict[str, Tuple[dict, float]] = {}
        self._company_info_ttl = company_info_ttl
        self._price_cache: Dict[Tuple[str, str], Tuple[pd.DataFrame, float]] = {}
        self._insider_cache: Dict[str, Tuple[pd.DataFrame, float]] = {}
        self._data_cache_ttl = data_cache_ttl
        self._news_cache: Dict[Tuple[str, str], Tuple[List[dict], float]] = {}
        self._news_cache_ttl = news_cache_ttl
        self._disk_price_ttl = disk_price_ttl
        self._disk_info_ttl = disk_info_ttl
        self._disk_dir = _app_cache_dir()

    def _price_disk_path(self, ticker_u: str, period: str) -> str:
        safe = f"{ticker_u}_{period}".replace(os.sep, "_").replace("/", "_")
        return os.path.join(self._disk_dir, f"price_{safe}.pkl")

    def _try_load_price_disk(self, ticker_u: str, period: str) -> Optional[pd.DataFrame]:
        path = self._price_disk_path(ticker_u, period)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            if not isinstance(payload, (list, tuple)) or len(payload) != 2:
                return None
            ts, df = payload[0], payload[1]
            if time.time() - float(ts) > self._disk_price_ttl:
                return None
            if not isinstance(df, pd.DataFrame) or df.empty:
                return None
            return df.copy()
        except Exception as exc:
            logger.debug("Disk price cache read failed %s: %s", path, exc)
            return None

    def _save_price_disk(self, ticker_u: str, period: str, df: pd.DataFrame) -> None:
        path = self._price_disk_path(ticker_u, period)
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump((time.time(), df), f, protocol=4)
            os.replace(tmp, path)
        except OSError as exc:
            logger.debug("Disk price cache write failed %s: %s", path, exc)

    def _info_disk_path(self, ticker_u: str) -> str:
        return os.path.join(self._disk_dir, f"info_{ticker_u}.pkl")

    def _try_load_info_disk(self, ticker_u: str, allow_stale: bool = False) -> Optional[dict]:
        path = self._info_disk_path(ticker_u)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
            if not isinstance(payload, (list, tuple)) or len(payload) != 2:
                return None
            ts, data = payload[0], payload[1]
            if not isinstance(data, dict):
                return None
            expired = time.time() - float(ts) > self._disk_info_ttl
            if expired and not allow_stale:
                return None
            d = dict(data)
            d["_cache_stale"] = expired
            return d
        except Exception as exc:
            logger.debug("Disk info cache read failed %s: %s", path, exc)
            return None

    def _save_info_disk(self, ticker_u: str, data: dict) -> None:
        path = self._info_disk_path(ticker_u)
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump((time.time(), data), f, protocol=4)
            os.replace(tmp, path)
        except OSError as exc:
            logger.debug("Disk info cache write failed %s: %s", path, exc)

    def fetch_stock_data(self, ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        """Return OHLCV DataFrame for ticker from Yahoo Finance. Memory + disk cache per (ticker, period)."""
        now = time.time()
        ticker_u = ticker.strip().upper()
        cache_key = (ticker_u, period)
        entry = self._price_cache.get(cache_key)
        if entry is not None and (now - entry[1]) < self._data_cache_ttl:
            logger.info("Price cache hit for %s period=%s", ticker, period)
            return entry[0].copy()
        disk_df = self._try_load_price_disk(ticker_u, period)
        if disk_df is not None:
            logger.info("Price disk cache hit for %s period=%s", ticker, period)
            self._price_cache[cache_key] = (disk_df.copy(), now)
            return disk_df.copy()
        logger.info("Fetching stock data for %s  period=%s", ticker, period)
        df = pd.DataFrame()
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)
        except Exception:
            pass
        if df.empty:
            # Fallback: try Polygon/SQLite price cache
            try:
                from price_cache import get_cached_price_data
                df = get_cached_price_data(ticker_u, period=period)
            except Exception:
                pass
        if df.empty:
            raise ValueError(f"No price data returned for '{ticker}'. Check the symbol.")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if "Volume" not in df.columns:
            df["Volume"] = 0.0
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.dropna(inplace=True)
        logger.info("Fetched %d rows for %s", len(df), ticker)
        self._price_cache[cache_key] = (df.copy(), now)
        self._save_price_disk(ticker_u, period, df)
        return df

    def fetch_all_insider_data(self, ticker: str) -> pd.DataFrame:
        """Merge SEC + Yahoo insider data. Delegates to module-level fetchers. Cached per ticker with short TTL."""
        now = time.time()
        cache_key = ticker.strip().upper()
        entry = self._insider_cache.get(cache_key)
        if entry is not None and (now - entry[1]) < self._data_cache_ttl:
            logger.info("Insider cache hit for %s", ticker)
            return entry[0].copy()
        result = fetch_all_insider_data_impl(ticker)
        self._insider_cache[cache_key] = (result.copy(), now)
        return result

    def fetch_company_info(self, ticker: str) -> dict:
        """Return company metadata from Yahoo. Memory + disk cache per ticker."""
        now = time.time()
        key = (ticker or "").strip().upper()

        def _info_complete(d: dict) -> bool:
            """True when the cached entry has real sector/industry data worth using."""
            return (d.get("sector") or "N/A") not in ("N/A", "", None) or \
                   len((d.get("long_business_summary") or "").strip()) >= 50

        if key:
            entry = self._company_info_cache.get(key)
            if entry is not None and (now - entry[1]) < self._company_info_ttl:
                out_m = entry[0].copy()
                if _info_complete(out_m):
                    out_m["dividend_yield"] = normalize_dividend_yield_pct(out_m)
                    if len((out_m.get("long_business_summary") or "").strip()) < 50:
                        alt = _try_google_business_summary(
                            key,
                            str(out_m.get("long_name") or out_m.get("name") or key),
                            str(out_m.get("exchange") or "NASDAQ"),
                        )
                        if alt:
                            out_m["long_business_summary"] = alt
                            out_m["business_summary_source"] = "google"
                            self._company_info_cache[key] = (out_m, now)
                            self._save_info_disk(key, out_m)
                    return out_m
            # Try fresh disk cache first, then stale as fallback
            disk_info = self._try_load_info_disk(key, allow_stale=False)
            stale_info = None
            if disk_info is None:
                stale_info = self._try_load_info_disk(key, allow_stale=True)
            usable = disk_info or stale_info
            if usable is not None:
                out_disk = {k: v for k, v in usable.items() if k != "_cache_stale"}
                out_disk["dividend_yield"] = normalize_dividend_yield_pct(out_disk)
                # Always serve from cache (even stale) — enrich summary if missing
                self._company_info_cache[key] = (out_disk, now)
                sm = (out_disk.get("long_business_summary") or "").strip()
                if len(sm) < 50:
                    _alt_src = None
                    alt = _try_google_business_summary(
                        key,
                        str(out_disk.get("long_name") or out_disk.get("name") or key),
                        str(out_disk.get("exchange") or "NASDAQ"),
                    )
                    if alt:
                        _alt_src = "google"
                    else:
                        alt = _try_sec_description(key, quote_type=out_disk.get("quote_type", ""))
                        if alt:
                            _alt_src = "sec_edgar"
                    if alt:
                        out_disk["long_business_summary"] = alt
                        out_disk["business_summary_source"] = _alt_src
                        self._company_info_cache[key] = (out_disk, now)
                        self._save_info_disk(key, out_disk)
                # If stale and has good data, return it; background refresh happens next call
                if stale_info is not None and _info_complete(out_disk):
                    return out_disk
                # Fresh cache → return directly
                if disk_info is not None:
                    return out_disk
                # Stale with incomplete data → fall through to fresh Yahoo fetch
        try:
            stock = yf.Ticker(ticker)
            info = stock.info or {}
        except Exception:
            info = {}
        dy = normalize_dividend_yield_pct(info)
        # Map Yahoo exchange to Google Finance exchange (required for quote URL to load)
        yahoo_ex = (info.get("exchange") or "").strip().upper()
        exchange_map = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NYQ": "NYSE", "NYS": "NYSE", "PCX": "NYSEARCA"}
        exchange = exchange_map.get(yahoo_ex, "NASDAQ")
        summary = (info.get("longBusinessSummary") or info.get("description") or "").strip()
        long_nm = (info.get("longName") or info.get("shortName") or ticker or "").strip()
        summary_source = "yahoo" if len(summary) >= 50 else None
        if len(summary) < 50 and key:
            alt = _try_google_business_summary(key, long_nm, exchange)
            if alt:
                summary = alt
                summary_source = "google"
        if len(summary) < 50 and key:
            alt = _try_sec_description(key, quote_type=(info.get("quoteType") or ""))
            if alt:
                summary = alt
                summary_source = "sec_edgar"
        if summary_source is None:
            summary_source = "yahoo" if len(summary) >= 50 else "none"
        qt = (info.get("quoteType") or "").strip()
        out: Dict[str, Any] = {
            "name": info.get("shortName", ticker),
            "long_name": long_nm,
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "dividend_yield": dy,
            "exchange": exchange,
            "long_business_summary": summary,
            "business_summary_source": summary_source,
            "quote_type": qt,
            "website": (info.get("website") or "").strip(),
            "category": (info.get("category") or "").strip(),
        }
        # Rich profile fields for the extended Company/Asset overview panel
        _profile_keys = (
            "currentPrice", "regularMarketPrice", "previousClose",
            "fullTimeEmployees", "city", "state", "country", "address1", "zip", "phone",
            "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "fiftyDayAverage", "twoHundredDayAverage",
            "52WeekChange", "SandP52WeekChange",
            "targetMeanPrice", "targetHighPrice", "targetLowPrice", "targetMedianPrice",
            "recommendationKey", "recommendationMean", "numberOfAnalystOpinions",
            "trailingEps", "forwardEps", "trailingPE", "forwardPE", "pegRatio",
            "priceToBook", "priceToSalesTrailing12Months",
            "enterpriseValue", "enterpriseToRevenue", "enterpriseToEbitda",
            "profitMargins", "operatingMargins", "ebitdaMargins", "grossProfits", "totalRevenue",
            "revenueGrowth", "earningsGrowth", "earningsQuarterlyGrowth",
            "returnOnEquity", "returnOnAssets", "debtToEquity", "totalDebt", "totalCash",
            "operatingCashflow", "freeCashflow", "payoutRatio", "dividendRate",
            "ebitda", "heldPercentInsiders", "heldPercentInstitutions",
            "sharesOutstanding", "floatShares", "shortPercentOfFloat", "sharesShort",
            "nextFiscalYearEnd", "mostRecentQuarter", "impliedSharesOutstanding",
            "bookValue", "currency", "financialCurrency",
        )
        for pk in _profile_keys:
            v = info.get(pk)
            if v is not None and v != "":
                out[pk] = v
        co = info.get("companyOfficers")
        if isinstance(co, list) and co:
            out["company_officers"] = co[:8]
        esg = info.get("esgScores")
        if isinstance(esg, dict) and esg:
            out["esg_scores"] = esg
        if key:
            self._company_info_cache[key] = (out, now)
            self._save_info_disk(key, out)
        return out

    def fetch_news(self, ticker: str, company_name: str = "") -> List[dict]:
        """Fetch news for ticker (cached briefly to speed repeat analyses)."""
        now = time.time()
        t = (ticker or "").strip().upper()
        cn = (company_name or "").strip()[:48]
        key = (t, cn)
        entry = self._news_cache.get(key)
        if entry is not None and (now - entry[1]) < self._news_cache_ttl:
            return [dict(x) for x in entry[0]]
        out = fetch_news_impl(ticker, company_name)
        self._news_cache[key] = (out, now)
        return out

    def fetch_analyst_signal(self, ticker: str) -> Tuple[Optional[str], str]:
        """
        Fetch real analyst consensus from Yahoo Finance (experts' buy/sell/hold).
        Returns (signal, detail): signal is STRONG BUY|BUY|NEUTRAL|SELL|STRONG SELL or None;
        detail is e.g. '12 Strong Buy, 8 Buy, 5 Hold' or 'No analyst rating'.
        No app opinion — data from Yahoo/analysts only.
        """
        return fetch_analyst_consensus_impl(ticker)


# Global shared fetcher so screener and dashboard share the same company-info cache
_default_data_fetcher: Optional["DataFetcher"] = None


def _get_data_fetcher() -> "DataFetcher":
    global _default_data_fetcher
    if _default_data_fetcher is None:
        _default_data_fetcher = DataFetcher(company_info_ttl=3600.0)
    return _default_data_fetcher


def _flatten_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance 1.2+ MultiIndex columns (e.g. ('Close','AAPL') → 'Close')."""
    if df is not None and isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]
    return df


def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Return OHLCV DataFrame for *ticker*. Uses shared DataFetcher (cache)."""
    return _get_data_fetcher().fetch_stock_data(ticker, period, interval)


def fetch_company_info(ticker: str) -> dict:
    """Return company metadata from Yahoo. Cached 5 min per ticker via DataFetcher."""
    return _get_data_fetcher().fetch_company_info(ticker)


def fetch_relationships(ticker: str) -> dict:
    """
    Fetch related companies, competitors, suppliers, and customers for a ticker.
    Uses yfinance industry peers, Yahoo Finance recommendations, and SEC EDGAR
    10-K full-text search. Returns dict with keys: suppliers, customers, peers, partners.
    """
    _YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; StockAnalyzer/1.0)"}
    _EDGAR_HEADERS = {"User-Agent": "stock-predictor-app contact@example.com"}

    def _yf_key(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

    def _fetch_price_card(sym: str, name: str = "", industry: str = "",
                          rel_type: str = "") -> dict:
        resolved_name = name if name and name != sym else ""
        resolved_industry = industry
        try:
            t_obj = yf.Ticker(sym)
            hist = t_obj.history(period="5d")
            if not resolved_name or not resolved_industry:
                try:
                    inf = t_obj.info or {}
                    if not resolved_name:
                        resolved_name = inf.get("longName") or inf.get("shortName") or sym
                    if not resolved_industry:
                        resolved_industry = inf.get("industry", "")
                except Exception:
                    pass
            if hist is not None and not hist.empty:
                price = round(float(hist["Close"].iloc[-1]), 2)
                chg = None
                if len(hist) >= 2:
                    prev = float(hist["Close"].iloc[-2])
                    if prev > 0:
                        chg = round((price - prev) / prev * 100, 2)
                return {"ticker": sym, "name": resolved_name or sym,
                        "price": price, "change_pct": chg,
                        "industry": resolved_industry, "rel_type": rel_type}
        except Exception:
            pass
        return {"ticker": sym, "name": resolved_name or sym,
                "price": None, "change_pct": None,
                "industry": resolved_industry, "rel_type": rel_type}

    def _edgar_search(query: str, limit: int = 30) -> list:
        try:
            resp = requests.get(
                "https://efts.sec.gov/LATEST/search-index",
                params={"q": query, "forms": "10-K", "dateRange": "custom", "startdt": "2022-01-01"},
                headers=_EDGAR_HEADERS, timeout=12,
            )
            if not resp.ok:
                return []
            hits = resp.json().get("hits", {}).get("hits", [])
            out, seen = [], set()
            for h in sorted(hits, key=lambda x: x.get("_source", {}).get("file_date", ""), reverse=True):
                src = h.get("_source", {})
                for n in src.get("display_names", []):
                    m = re.search(r"^(.+?)\s{2,}\(([A-Z]{1,5})\)\s+\(CIK", n)
                    if m:
                        t_sym, t_name = m.group(2), m.group(1).strip()
                        if t_sym not in seen and t_sym != ticker:
                            seen.add(t_sym)
                            out.append({"ticker": t_sym, "name": t_name})
                if len(out) >= limit:
                    break
            return out
        except Exception:
            return []

    # Company info
    info: dict = {}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        pass
    company_name = info.get("longName") or info.get("shortName") or ticker
    industry = info.get("industry", "")

    # Industry peers
    peer_meta: dict = {}
    if industry:
        try:
            df = yf.Industry(_yf_key(industry)).top_companies
            if df is not None and not df.empty:
                name_col = next((c for c in ["name", "longName", "shortName", "displayName"]
                                 if c in df.columns), None)
                for sym in df.index.tolist()[:12]:
                    if sym == ticker:
                        continue
                    nm = str(df.loc[sym, name_col]) if name_col else sym
                    peer_meta[sym] = {"name": nm, "industry": industry}
        except Exception:
            pass

    # Yahoo Finance related/recommended stocks
    related_meta: dict = {}
    try:
        resp = requests.get(
            f"https://query2.finance.yahoo.com/v6/finance/recommendationsbysymbol/{ticker}",
            headers=_YF_HEADERS, timeout=10)
        if resp.ok:
            result = resp.json().get("finance", {}).get("result", [])
            if result:
                for item in result[0].get("recommendedSymbols", [])[:12]:
                    sym = item.get("symbol", "")
                    if sym and sym != ticker and "." not in sym and sym not in peer_meta:
                        related_meta[sym] = {"name": sym, "industry": ""}
    except Exception:
        pass
    # Yahoo recommendationsbysymbol uses co-viewing behavior, not business relationships,
    # so it produces unrelated results (e.g. gaming stocks for an automaker). Cleared here.
    related_meta = {}

    # SEC EDGAR: suppliers (companies that list us as their customer)
    _clean_name = re.sub(
        r",?\s+(Inc\.?|Corp\.?|LLC\.?|Ltd\.?|Co\.?|PLC\.?|N\.V\.?|S\.A\.?)$",
        "", company_name, flags=re.IGNORECASE).strip()
    supplier_meta: dict = {}
    for q in [f'"{_clean_name}" "accounted for" "of our" "revenue"',
               f'"{_clean_name}" "largest customer"',
               f'"{_clean_name}" "significant customer"']:
        for row in _edgar_search(q):
            sym = row["ticker"]
            if sym not in supplier_meta and sym not in peer_meta and sym not in related_meta:
                supplier_meta[sym] = {"name": row["name"], "industry": ""}
        if len(supplier_meta) >= 12:
            break

    # SEC EDGAR: customers (companies that list us as their supplier)
    customer_meta: dict = {}
    for q in [f'"{_clean_name}" "our supplier"',
               f'"{_clean_name}" "key supplier"',
               f'"{_clean_name}" "primary supplier"',
               f'"{_clean_name}" "sole supplier"']:
        for row in _edgar_search(q):
            sym = row["ticker"]
            if sym not in customer_meta and sym not in supplier_meta \
                    and sym not in peer_meta and sym not in related_meta:
                customer_meta[sym] = {"name": row["name"], "industry": ""}

    # Fetch live prices concurrently
    all_candidates = (
        [(s, m["name"], m["industry"], "supplier") for s, m in supplier_meta.items()] +
        [(s, m["name"], m["industry"], "customer") for s, m in customer_meta.items()] +
        [(s, m["name"], m["industry"], "competitor") for s, m in peer_meta.items()] +
        [(s, m["name"], m["industry"], "related") for s, m in related_meta.items()]
    )
    cards: list = []
    if all_candidates:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(16, len(all_candidates))) as ex:
            cards = list(ex.map(lambda t4: _fetch_price_card(*t4), all_candidates))

    return {
        "suppliers":  [c for c in cards if c["rel_type"] == "supplier"][:12],
        "customers":  [c for c in cards if c["rel_type"] == "customer"][:10],
        "peers":      [c for c in cards if c["rel_type"] == "competitor"][:12],
        "partners":   [c for c in cards if c["rel_type"] == "related"][:10],
    }


def fetch_analyst_consensus_impl(ticker: str) -> Tuple[Optional[str], str]:
    """
    Get real analyst recommendation from Yahoo Finance (experts only; no app opinion).
    Uses get_recommendations() (strongBuy, buy, hold, sell, strongSell counts) and/or
    info.recommendationKey. Returns (signal, detail) or (None, "No analyst rating").
    """
    try:
        stock = yf.Ticker(ticker)
        # 1) Analyst recommendation counts (current period)
        rec_df = getattr(stock, "get_recommendations", None)
        if rec_df is not None:
            df = rec_df()
            if df is not None and not df.empty:
                row = df.iloc[0]
                sb = int(row.get("strongBuy", 0) or 0)
                b = int(row.get("buy", 0) or 0)
                h = int(row.get("hold", 0) or 0)
                s = int(row.get("sell", 0) or 0)
                ss = int(row.get("strongSell", 0) or 0)
                parts = []
                if sb > 0:
                    parts.append(f"{sb} Strong Buy")
                if b > 0:
                    parts.append(f"{b} Buy")
                if h > 0:
                    parts.append(f"{h} Hold")
                if s > 0:
                    parts.append(f"{s} Sell")
                if ss > 0:
                    parts.append(f"{ss} Strong Sell")
                detail = ", ".join(parts) if parts else "No ratings"
                total = sb + b + h + s + ss
                if total == 0:
                    return None, "No analyst rating"
                # Consensus: weighted by strength
                bull = sb * 2 + b
                bear = ss * 2 + s
                if bull > bear and bull > h:
                    signal = "STRONG BUY" if sb >= b and sb > 0 else "BUY"
                elif bear > bull and bear > h:
                    signal = "STRONG SELL" if ss >= s and ss > 0 else "SELL"
                else:
                    signal = "NEUTRAL"
                return signal, detail
        # 2) Fallback: recommendationKey from quote/info (e.g. "strongBuy", "buy", "hold")
        info = getattr(stock, "info", None) or {}
        if callable(info):
            info = info() or {}
        key = (info.get("recommendationKey") or info.get("recommendation") or "").strip().lower()
        if key in ("strong_buy", "strongbuy"):
            return "STRONG BUY", "Analyst consensus: Strong Buy"
        if key in ("buy",):
            return "BUY", "Analyst consensus: Buy"
        if key in ("hold", "neutral"):
            return "NEUTRAL", "Analyst consensus: Hold"
        if key in ("sell",):
            return "SELL", "Analyst consensus: Sell"
        if key in ("strong_sell", "strongsell"):
            return "STRONG SELL", "Analyst consensus: Strong Sell"
    except Exception as exc:
        logger.debug("Analyst consensus fetch failed for %s: %s", ticker, exc)
    return None, "No analyst rating"


# ── Market & sector sentiment ────────────────────────────────────────
MARKET_INDEX = "SPY"
BOND_MARKET_INDEX = "AGG"
# Options for stock vs bond comparison (label, ticker)
STOCK_MARKET_OPTIONS = [
    ("S&P 500", "SPY"), ("NASDAQ 100", "QQQ"), ("Dow Jones", "DIA"), ("Russell 2000", "IWM"),
]
BOND_MARKET_OPTIONS = [
    ("Aggregate Bonds", "AGG"), ("Long-Term Treasury", "TLT"), ("Intermediate Treasury", "IEF"),
    ("Short-Term Treasury", "SHY"), ("Investment Grade Corp", "LQD"), ("High Yield", "HYG"),
]
SECTOR_ETFS = [
    ("Technology", "XLK"), ("Financials", "XLF"), ("Healthcare", "XLV"),
    ("Energy", "XLE"), ("Industrials", "XLI"), ("Consumer Staples", "XLP"),
    ("Consumer Discretionary", "XLY"), ("Materials", "XLB"),
    ("Real Estate", "XLRE"), ("Communication Services", "XLC"), ("Utilities", "XLU"),
]


def _safe_pct_change(hist) -> Optional[float]:
    """Return 1-day % change from a price history DataFrame, or None if data is missing/NaN."""
    try:
        close = hist["Close"].dropna()
        if len(close) < 2:
            return None
        prev, last = float(close.iloc[-2]), float(close.iloc[-1])
        if prev <= 0 or last != last or prev != prev:  # NaN check
            return None
        return round((last / prev - 1) * 100, 2)
    except Exception:
        return None


def fetch_market_sentiment(ticker: Optional[str] = None) -> Tuple[str, float]:
    """Stock market sentiment for given ticker. Returns (sentiment, pct_change). Default SPY."""
    sym = ticker or MARKET_INDEX
    try:
        t = yf.Ticker(sym)
        hist = t.history(period="5d")
        if hist is None or len(hist) < 2:
            return "—", 0.0
        hist.index = pd.to_datetime(hist.index).tz_localize(None)
        pct = _safe_pct_change(hist)
        if pct is None:
            return "—", 0.0
        return ("Bullish" if pct >= 0 else "Bearish"), pct
    except Exception:
        return "—", 0.0


def fetch_bond_market_sentiment(ticker: Optional[str] = None) -> Tuple[str, float]:
    """Bond market sentiment for given ticker. Returns (sentiment, pct_change). Default AGG."""
    sym = ticker or BOND_MARKET_INDEX
    try:
        t = yf.Ticker(sym)
        hist = t.history(period="5d")
        if hist is None or len(hist) < 2:
            return "—", 0.0
        hist.index = pd.to_datetime(hist.index).tz_localize(None)
        pct = _safe_pct_change(hist)
        if pct is None:
            return "—", 0.0
        return ("Bullish" if pct >= 0 else "Bearish"), pct
    except Exception:
        return "—", 0.0


# ── Alerts: market/sector/industry trends and suggested actions ─────────
ALERT_MOVE_THRESHOLD_PCT = 1.5   # Min % move to generate price-based alert
CATALYST_BULLISH = (
    "fda approval", "approval", "breakthrough", "upgrade", "beat", "surpass",
    "partnership", "deal", "acquisition", "buyback", "dividend", "growth",
    "rally", "surge", "record high", "outperform", "bullish", "raised",
)
CATALYST_BEARISH = (
    "layoff", "layoffs", "recall", "investigation", "probe", "lawsuit",
    "miss", "downgrade", "warning", "cut", "slump", "decline", "bearish",
    "bankruptcy", "default", "sec ", "fraud", "scandal", "restructur",
)


@dataclass
class Alert:
    """Single alert: market/sector/industry trend or catalyst with suggested action."""
    level: str           # "ALERT" | "WARNING" | "INFO"
    title: str           # short summary for table (may end with "...")
    body: str
    scope: str           # "Market" | "Sector" | "Industry"
    scope_name: str      # e.g. "Technology", "S&P 500"
    suggested_action: str  # "BUY" | "SHORT" | "WATCH"
    reason: str
    timestamp: str
    full_summary: str = ""  # full summary sentence (no truncation), for popup
    article_url: str = ""   # link to source article (when alert is from news)


def generate_market_alerts() -> Tuple[List[Alert], List[Tuple[str, str, float, str]]]:
    """
    Generate alerts from sector/market price moves and news catalysts.
    Returns list of Alert (trending moves + news-driven suggestions). Uses parallel fetches.
    """
    alerts: List[Alert] = []
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    def _short_alert_summary(one_line: str, action: str, max_len: int = 55) -> str:
        """One-line summary ending with ', so it's a BUY/SHORT' (truncated for table)."""
        s = (one_line or "").strip()
        if len(s) > max_len:
            s = s[: max_len - 3].rstrip() + "..."
        return f"{s}, so it's a {action}" if s else f"So it's a {action}"

    def _full_alert_summary(one_line: str, action: str) -> str:
        """Full summary sentence ending with ', so it's a BUY/SHORT' (no truncation)."""
        s = (one_line or "").strip()
        return f"{s}, so it's a {action}" if s else f"So it's a {action}"

    def _scan_news_for_alerts(ticker: str, scope: str, scope_name: str) -> None:
        try:
            items = fetch_news(ticker, scope_name)
            for n in items[:20]:
                title = (n.get("title") or "")
                summary = (n.get("summary") or "")
                text = (title + " " + summary).lower()
                one_line = title or summary
                article_link = (n.get("link") or "").strip()
                for phrase in CATALYST_BULLISH:
                    if phrase in text:
                        short = _short_alert_summary(one_line, "BUY")
                        full = _full_alert_summary(one_line, "BUY")
                        alerts.append(Alert(
                            level="ALERT",
                            title=short,
                            body=summary[:300] if summary else title,
                            scope=scope,
                            scope_name=scope_name,
                            suggested_action="BUY",
                            reason=f"News catalyst: {phrase}",
                            timestamp=ts,
                            full_summary=full,
                            article_url=article_link,
                        ))
                        break
                for phrase in CATALYST_BEARISH:
                    if phrase in text:
                        short = _short_alert_summary(one_line, "SHORT")
                        full = _full_alert_summary(one_line, "SHORT")
                        alerts.append(Alert(
                            level="ALERT",
                            title=short,
                            body=summary[:300] if summary else title,
                            scope=scope,
                            scope_name=scope_name,
                            suggested_action="SHORT",
                            reason=f"News catalyst: {phrase}",
                            timestamp=ts,
                            full_summary=full,
                            article_url=article_link,
                        ))
                        break
        except Exception as exc:
            logger.debug("Alert news scan failed for %s: %s", ticker, exc)

    # ── Price-based + sector in parallel; then news scans in parallel ──
    sectors: List[Tuple[str, str, float, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fut_market = ex.submit(fetch_market_sentiment)
        fut_sectors = ex.submit(fetch_sector_sentiment)
        stock_sent, stock_pct = "—", 0.0
        try:
            stock_sent, stock_pct = fut_market.result(timeout=15)
        except Exception:
            pass
        if stock_sent != "—" and abs(stock_pct) >= ALERT_MOVE_THRESHOLD_PCT:
            action = "BUY" if stock_sent == "Bullish" else "SHORT"
            one_line = f"Market {stock_sent.lower()} (SPY {stock_pct:+.2f}%)"
            short = _short_alert_summary(one_line, action, max_len=50)
            full = _full_alert_summary(one_line, action)
            alerts.append(Alert(
                level="ALERT",
                title=short,
                body=f"The broad market (S&P 500) is moving {stock_sent.lower()} with a {stock_pct:+.2f}% move. Consider {action} exposure to equities.",
                scope="Market",
                scope_name="S&P 500",
                suggested_action=action,
                reason="Significant price move",
                timestamp=ts,
                full_summary=full,
            ))
        try:
            sectors = fut_sectors.result(timeout=20)
            for name, ticker, pct, sent in sectors:
                if sent == "—" or abs(pct) < ALERT_MOVE_THRESHOLD_PCT:
                    continue
                action = "BUY" if sent == "Bullish" else "SHORT"
                one_line = f"{name} sector {sent.lower()} ({ticker} {pct:+.2f}%)"
                short = _short_alert_summary(one_line, action, max_len=50)
                full = _full_alert_summary(one_line, action)
                alerts.append(Alert(
                    level="WARNING",
                    title=short,
                    body=f"{name} sector is moving {sent.lower()}. News or business operations may be driving the move. Consider {action} sector exposure.",
                    scope="Sector",
                    scope_name=name,
                    suggested_action=action,
                    reason="Sector price move",
                    timestamp=ts,
                    full_summary=full,
                ))
        except Exception:
            sectors = []

        # News scans in parallel
        ex.submit(_scan_news_for_alerts, MARKET_INDEX, "Market", "S&P 500")
        ex.submit(_scan_news_for_alerts, "XLK", "Sector", "Technology")
        ex.submit(_scan_news_for_alerts, "XLV", "Sector", "Healthcare")
        ex.submit(_scan_news_for_alerts, "XLE", "Sector", "Energy")
    # executor context waits for all submitted tasks

    # Deduplicate by (title, scope_name, suggested_action) and sort by level
    seen = set()
    unique = []
    for a in alerts:
        key = (a.title[:60], a.scope_name, a.suggested_action)
        if key not in seen:
            seen.add(key)
            unique.append(a)
    level_order = {"ALERT": 0, "WARNING": 1, "INFO": 2}
    unique.sort(key=lambda x: (level_order.get(x.level, 3), x.timestamp))
    return unique, sectors


def _fetch_one_sector_sentiment(name: str, ticker: str) -> Tuple[str, str, float, str]:
    """Fetch sentiment for one sector (for parallel execution)."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d")
        if hist is None or len(hist) < 2:
            return (name, ticker, 0.0, "—")
        hist.index = pd.to_datetime(hist.index).tz_localize(None)
        pct = (hist["Close"].iloc[-1] / hist["Close"].iloc[-2] - 1) * 100
        return (name, ticker, round(pct, 2), "Bullish" if pct >= 0 else "Bearish")
    except Exception:
        return (name, ticker, 0.0, "—")


def fetch_sector_sentiment() -> List[Tuple[str, str, float, str]]:
    """Sector ETF sentiment. Returns list of (sector_name, ticker, pct_change, sentiment). Parallel fetch."""
    max_workers = min(6, len(SECTOR_ETFS))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        out = list(ex.map(lambda x: _fetch_one_sector_sentiment(x[0], x[1]), SECTOR_ETFS))
    return out


def _resolve_cik(ticker: str) -> Optional[str]:
    """Map a ticker symbol to its zero-padded CIK via SEC."""
    try:
        resp = requests.get(SEC_COMPANY_TICKERS, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
    except Exception as exc:
        logger.warning("CIK lookup failed: %s", exc)
    return None


def _empty_insider_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "date", "insider_name", "title", "transaction_type",
        "shares", "price", "value",
    ])


def fetch_insider_trades_sec(ticker: str, months_back: int = 12) -> pd.DataFrame:
    """Pull Form-4 insider filings from SEC EDGAR."""
    logger.info("Fetching SEC insider trades for %s", ticker)
    cik = _resolve_cik(ticker)
    if cik is None:
        return _empty_insider_df()

    try:
        url = SEC_SUBMISSIONS.format(cik=cik)
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("SEC submission fetch failed: %s", exc)
        return _empty_insider_df()

    filings = data.get("filings", {}).get("recent", {})
    if not filings:
        return _empty_insider_df()

    forms = filings.get("form", [])
    dates = filings.get("filingDate", [])
    accessions = filings.get("accessionNumber", [])
    cutoff = (dt.datetime.now() - dt.timedelta(days=months_back * 30)).strftime("%Y-%m-%d")

    rows = []
    for form, date_str, acc in zip(forms, dates, accessions):
        if form not in ("4", "4/A"):
            continue
        if date_str < cutoff:
            continue
        rows.append({
            "date": pd.to_datetime(date_str),
            "insider_name": "Officer/Director",
            "title": "Insider",
            "transaction_type": "Form-4 Filing",
            "shares": np.nan, "price": np.nan, "value": np.nan,
            "accession": acc,
        })

    if not rows:
        return _empty_insider_df()

    df = pd.DataFrame(rows)
    df.sort_values("date", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info("Found %d Form-4 filings for %s", len(df), ticker)
    return df


def fetch_insider_trades_yf(ticker: str) -> pd.DataFrame:
    """Pull insider transactions from Yahoo Finance as a fallback source."""
    logger.info("Fetching Yahoo Finance insider data for %s", ticker)
    stock = yf.Ticker(ticker)
    try:
        insider_df = stock.insider_transactions
        if insider_df is None or insider_df.empty:
            insider_df = stock.get_insider_transactions()
    except Exception:
        insider_df = None

    if insider_df is None or insider_df.empty:
        return _empty_insider_df()

    rename_map = {}
    for col in insider_df.columns:
        cl = col.lower()
        if "date" in cl or "start" in cl:
            rename_map[col] = "date"
        elif "insider" in cl or "name" in cl:
            rename_map[col] = "insider_name"
        elif "title" in cl or "relation" in cl or "position" in cl:
            rename_map[col] = "title"
        elif "transaction" in cl or "type" in cl or "text" in cl:
            rename_map[col] = "transaction_type"
        elif "share" in cl or "unit" in cl:
            rename_map[col] = "shares"
        elif "value" in cl:
            rename_map[col] = "value"
        elif "price" in cl:
            rename_map[col] = "price"

    insider_df.rename(columns=rename_map, inplace=True)
    # Drop any duplicate columns created by renaming
    insider_df = insider_df.loc[:, ~insider_df.columns.duplicated()]
    for need in ("date", "insider_name", "title", "transaction_type", "shares", "value"):
        if need not in insider_df.columns:
            insider_df[need] = np.nan

    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.sort_values("date", ascending=False, inplace=True)
    insider_df.reset_index(drop=True, inplace=True)
    return insider_df


def fetch_all_insider_data_impl(ticker: str) -> pd.DataFrame:
    """Merge SEC EDGAR + Yahoo Finance insider data (implementation)."""
    sec_df = fetch_insider_trades_sec(ticker)
    yf_df = fetch_insider_trades_yf(ticker)

    # Normalize both frames to the same canonical columns before concat
    canonical = ["date", "insider_name", "title", "transaction_type", "shares", "price", "value"]

    def _normalize(df):
        df = df.copy()
        # Drop any duplicate columns
        df = df.loc[:, ~df.columns.duplicated()]
        # Keep only canonical columns that exist, fill missing ones
        for col in canonical:
            if col not in df.columns:
                df[col] = np.nan
        df = df[canonical].copy()
        df.reset_index(drop=True, inplace=True)
        return df

    sec_df = _normalize(sec_df)
    yf_df = _normalize(yf_df)

    combined = pd.concat([yf_df, sec_df], ignore_index=True)
    if combined.empty:
        return _empty_insider_df()
    combined.sort_values("date", ascending=False, inplace=True)
    combined.drop_duplicates(subset=["date", "insider_name", "shares"], keep="first", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


def fetch_all_insider_data(ticker: str) -> pd.DataFrame:
    """Merge SEC + Yahoo insider data. Uses shared DataFetcher."""
    return _get_data_fetcher().fetch_all_insider_data(ticker)


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — FEATURE ENGINEERING                                  ║
# ║  Technical indicators + insider-trading signal features            ║
# ╚════════════════════════════════════════════════════════════════════╝

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicator columns to an OHLCV DataFrame, adapting to data length."""
    df = df.copy()
    # yfinance 1.2+ returns MultiIndex columns even for single-ticker downloads
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    n_rows = len(df)

    for window in (5, 10, 20, 50, 200):
        if window < n_rows:
            df[f"SMA_{window}"] = df["Close"].rolling(window).mean()
            df[f"EMA_{window}"] = df["Close"].ewm(span=window, adjust=False).mean()

    # Bollinger Bands (only if enough data for 20-day window)
    if n_rows > 20:
        bb_mid = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        df["BB_upper"] = bb_mid + 2 * bb_std
        df["BB_lower"] = bb_mid - 2 * bb_std
        df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / bb_mid
        df["BB_pct"] = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    # RSI
    if n_rows > 14:
        df["RSI_14"] = _rsi(df["Close"], 14)

    # MACD
    if n_rows > 26:
        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # Stochastic
    if n_rows > 14:
        low14 = df["Low"].rolling(14).min()
        high14 = df["High"].rolling(14).max()
        df["Stoch_K"] = 100 * (df["Close"] - low14) / (high14 - low14 + 1e-9)
        df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    # ATR
    if n_rows > 14:
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ], axis=1).max(axis=1)
        df["ATR_14"] = tr.rolling(14).mean()

    # OBV
    direction = np.where(df["Close"] > df["Close"].shift(), 1,
                np.where(df["Close"] < df["Close"].shift(), -1, 0))
    df["OBV"] = (df["Volume"] * direction).cumsum()

    # Returns & volatility
    df["Return_1d"] = df["Close"].pct_change()
    df["Return_5d"] = df["Close"].pct_change(5)
    if n_rows > 20:
        df["Return_20d"] = df["Close"].pct_change(20)
        df["Volatility_20d"] = df["Return_1d"].rolling(20).std()

    # Volume features
    if n_rows > 20:
        df["Volume_SMA_20"] = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = df["Volume"] / (df["Volume_SMA_20"] + 1)

    # Momentum
    if n_rows > 10:
        df["Momentum_10"] = df["Close"] - df["Close"].shift(10)
        df["ROC_10"] = df["Close"].pct_change(10) * 100

    # ADX (Average Directional Index) — trend strength; >25 = trending
    if n_rows > 14 and all(c in df.columns for c in ("High", "Low", "Close")):
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"]  - df["Close"].shift()).abs(),
        ], axis=1).max(axis=1)
        dm_p = (df["High"] - df["High"].shift()).clip(lower=0)
        dm_m = (df["Low"].shift() - df["Low"]).clip(lower=0)
        dm_p[dm_p < dm_m] = 0.0
        dm_m[dm_m < dm_p] = 0.0
        _atr = tr.ewm(alpha=1/14, adjust=False).mean()
        di_p = 100 * dm_p.ewm(alpha=1/14, adjust=False).mean() / (_atr + 1e-9)
        di_m = 100 * dm_m.ewm(alpha=1/14, adjust=False).mean() / (_atr + 1e-9)
        dx   = 100 * (di_p - di_m).abs() / (di_p + di_m + 1e-9)
        df["ADX_14"]  = dx.ewm(alpha=1/14, adjust=False).mean()
        df["DI_plus"] = di_p
        df["DI_minus"] = di_m

    # Williams %R — short-term momentum; >-20 overbought, <-80 oversold
    if n_rows > 14:
        h14 = df["High"].rolling(14).max()
        l14 = df["Low"].rolling(14).min()
        df["Williams_R"] = -100 * (h14 - df["Close"]) / (h14 - l14 + 1e-9)

    # CCI — Commodity Channel Index; >+100 strong momentum, <-100 strong downside
    if n_rows > 20:
        tp = (df["High"] + df["Low"] + df["Close"]) / 3
        sma_tp = tp.rolling(20).mean()
        mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        df["CCI_20"] = (tp - sma_tp) / (0.015 * mad + 1e-9)

    return df


def add_insider_signals(price_df: pd.DataFrame, insider_df: pd.DataFrame) -> pd.DataFrame:
    """Create rolling insider-activity features and merge onto the price frame."""
    price_df = price_df.copy()

    if insider_df is None or insider_df.empty:
        for win in (7, 30, 90):
            for col in (f"insider_buy_count_{win}d", f"insider_sell_count_{win}d",
                        f"insider_net_{win}d", f"insider_buy_value_{win}d",
                        f"insider_sell_value_{win}d", f"insider_sentiment_{win}d",
                        f"insider_filing_count_{win}d"):
                price_df[col] = 0.0
        return price_df

    insider_df = insider_df.copy()
    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.dropna(subset=["date"], inplace=True)

    def _classify(row):
        txt = str(row.get("transaction_type", "")).lower()
        if any(k in txt for k in ("purchase", "buy", "acquisition", "award")):
            return "BUY"
        elif any(k in txt for k in ("sale", "sell", "dispos")):
            return "SELL"
        return "OTHER"

    insider_df["side"] = insider_df.apply(_classify, axis=1)

    daily = pd.DataFrame(index=price_df.index)
    for side, label in [("BUY", "buy"), ("SELL", "sell")]:
        sub = insider_df[insider_df["side"] == side].copy()
        sub.set_index("date", inplace=True)
        sub = sub[~sub.index.duplicated(keep="first")]
        counts = sub.groupby(sub.index).size().reindex(daily.index, fill_value=0)
        values = pd.to_numeric(sub.get("value", pd.Series(dtype=float)), errors="coerce")
        values = values.groupby(values.index).sum().reindex(daily.index, fill_value=0)
        daily[f"{label}_count"] = counts
        daily[f"{label}_value"] = values

    insider_copy = insider_df.set_index("date")
    filing_counts = insider_copy.groupby(insider_copy.index).size().reindex(daily.index, fill_value=0)
    daily["filing_count"] = filing_counts

    for win in (7, 30, 90):
        bc = daily["buy_count"].rolling(win, min_periods=1).sum()
        sc = daily["sell_count"].rolling(win, min_periods=1).sum()
        bv = daily["buy_value"].rolling(win, min_periods=1).sum()
        sv = daily["sell_value"].rolling(win, min_periods=1).sum()
        fc = daily["filing_count"].rolling(win, min_periods=1).sum()
        price_df[f"insider_buy_count_{win}d"] = bc.values
        price_df[f"insider_sell_count_{win}d"] = sc.values
        price_df[f"insider_net_{win}d"] = (bc - sc).values
        price_df[f"insider_buy_value_{win}d"] = bv.values
        price_df[f"insider_sell_value_{win}d"] = sv.values
        total = bc + sc + 1e-9
        price_df[f"insider_sentiment_{win}d"] = ((bc - sc) / total).values
        price_df[f"insider_filing_count_{win}d"] = fc.values

    return price_df


def build_feature_matrix(price_df, insider_df=None, target_horizon=5):
    """Full pipeline: tech indicators -> insider signals -> macro features -> binary target."""
    if isinstance(price_df.columns, pd.MultiIndex):
        price_df = price_df.copy()
        price_df.columns = [col[0] for col in price_df.columns]
    df = add_technical_indicators(price_df)
    df = add_insider_signals(df, insider_df)

    # Macro time-series features: FRED, CoinGecko, Frankfurter, BLS
    try:
        from api_integrations import build_macro_time_series
        from feature_engine import add_macro_time_series_features
        start = price_df.index.min().strftime("%Y-%m-%d")
        end = price_df.index.max().strftime("%Y-%m-%d")
        macro_df = build_macro_time_series(start, end)
        df = add_macro_time_series_features(df, macro_df)
    except Exception as _macro_exc:
        logger.debug("Macro features skipped: %s", _macro_exc)
        try:
            from feature_engine import add_macro_time_series_features
            df = add_macro_time_series_features(df, None)
        except Exception:
            pass

    future_return = df["Close"].shift(-target_horizon) / df["Close"] - 1
    df["Target"] = (future_return > 0).astype(int)
    df["Target_Return"] = future_return
    df.dropna(inplace=True)
    if len(df) < 30:
        raise ValueError(
            f"Only {len(df)} usable rows after feature engineering — need at least 30. "
            f"Try a longer time period (1y or more) or a shorter prediction horizon."
        )
    logger.info("Feature matrix: %d rows x %d cols", *df.shape)
    return df


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — ML MODELS                                            ║
# ║  Random Forest, Gradient Boosting, Logistic Regression, Ensemble   ║
# ╚════════════════════════════════════════════════════════════════════╝

_META_COLS = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    predictions: np.ndarray
    probabilities: np.ndarray
    feature_importances: Optional[pd.Series] = None
    cv_scores: Optional[np.ndarray] = None


def prepare_data(df, test_ratio=0.2):
    """Time-aware train/test split (no future leakage)."""
    feature_cols = [c for c in df.columns if c not in _META_COLS]
    X = df[feature_cols]
    y = df["Target"]
    split_idx = int(len(df) * (1 - test_ratio))
    # Ensure both splits have at least 10 rows
    split_idx = max(10, min(split_idx, len(df) - 10))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    if len(X_train) < 10 or len(X_test) < 5:
        raise ValueError(
            f"Not enough data to train: {len(X_train)} train / {len(X_test)} test rows. "
            f"Try a longer time period (1y or more)."
        )
    logger.info("Train %d | Test %d | %d features", len(X_train), len(X_test), len(feature_cols))
    return X_train, X_test, y_train, y_test, feature_cols


def _build_random_forest(*, fast: bool = False):
    n_est = 120 if fast else 300
    depth = 10 if fast else 12
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_est, max_depth=depth, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1)),
    ])


def _build_gradient_boosting(*, fast: bool = False):
    n_est = 100 if fast else 250
    depth = 4 if fast else 5
    lr = 0.08 if fast else 0.05
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=n_est, max_depth=depth, learning_rate=lr,
            subsample=0.8, min_samples_leaf=15, random_state=42)),
    ])


def _build_logistic(*, fast: bool = False):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1, max_iter=600 if fast else 1000, class_weight="balanced", random_state=42)),
    ])


def build_ensemble(*, fast: bool = False):
    return VotingClassifier(
        estimators=[
            ("rf", _build_random_forest(fast=fast)),
            ("gb", _build_gradient_boosting(fast=fast)),
            ("lr", _build_logistic(fast=fast)),
        ],
        voting="soft", n_jobs=-1,
    )


def _extract_importances(model, feature_names):
    try:
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf")
        elif hasattr(model, "estimators_"):
            imps = []
            for _, est in model.estimators:
                inner = est.named_steps.get("clf") if hasattr(est, "named_steps") else est
                if hasattr(inner, "feature_importances_"):
                    imps.append(inner.feature_importances_)
            if imps:
                return pd.Series(np.mean(imps, axis=0), index=feature_names).sort_values(ascending=False)
            return None
        else:
            clf = model
        if hasattr(clf, "feature_importances_"):
            return pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
        elif hasattr(clf, "coef_"):
            return pd.Series(np.abs(clf.coef_[0]), index=feature_names).sort_values(ascending=False)
    except Exception:
        pass
    return None


def _train_single_model(name, model, X_train, X_test, y_train, y_test, feature_names, *, fast: bool = False):
    """Train one model, evaluate it, and return (name, ModelResult)."""
    logger.info("Training %s ...", name)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    fi = _extract_importances(model, feature_names)
    # Fewer splits + n_jobs=1 avoids 4 parallel models each spawning many CV workers (faster wall time).
    chunk = 45 if fast else 20
    max_sp = 3 if fast else 5
    n_splits = min(max_sp, max(2, len(X_train) // chunk))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy", n_jobs=1)
    result = ModelResult(
        name=name,
        accuracy=accuracy_score(y_test, preds),
        precision=precision_score(y_test, preds, zero_division=0),
        recall=recall_score(y_test, preds, zero_division=0),
        f1=f1_score(y_test, preds, zero_division=0),
        roc_auc=roc_auc_score(y_test, probs) if len(set(y_test)) > 1 else 0.0,
        predictions=preds, probabilities=probs,
        feature_importances=fi, cv_scores=cv,
    )
    logger.info("  %s -- Acc %.3f  F1 %.3f  AUC %.3f", name,
                result.accuracy, result.f1, result.roc_auc)
    return name, result


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names, *, fast: bool = False):
    """Train all models + ensemble in parallel, return results dict."""
    model_specs = [
        ("Random Forest", _build_random_forest(fast=fast)),
        ("Gradient Boosting", _build_gradient_boosting(fast=fast)),
        ("Logistic Regression", _build_logistic(fast=fast)),
        ("Ensemble (Voting)", build_ensemble(fast=fast)),
    ]
    results = {}
    # Fast mode: slightly fewer parallel trainers to pair with lighter models + serial CV folds.
    workers = 3 if fast else 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(model_specs))) as ex:
        futures = [
            ex.submit(
                _train_single_model, name, model,
                X_train, X_test, y_train, y_test, feature_names, fast=fast,
            )
            for name, model in model_specs
        ]
        for fut in futures:
            name, result = fut.result()
            results[name] = result
    return results


def predict_next(model, latest_features):
    row = latest_features.iloc[[-1]]
    direction = int(model.predict(row)[0])
    prob = model.predict_proba(row)[0]
    return direction, prob[direction]


# ═══════════════════════════════════════════════════════════════════
#  OOP: MLPipeline — feature building, training, prediction in one place
# ═══════════════════════════════════════════════════════════════════
class MLPipeline:
    """Single entry point for feature engineering, model training, and prediction. Reuse for consistent ML flow."""
    _META_COLS = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}

    def build_features(self, price_df: pd.DataFrame, insider_df: pd.DataFrame, target_horizon: int = 5) -> pd.DataFrame:
        """Build feature matrix for the given horizon."""
        return build_feature_matrix(price_df, insider_df, target_horizon=target_horizon)

    def train_and_predict(
        self, feature_df: pd.DataFrame, *, fast: bool = False,
    ) -> Tuple[dict, str, int, float]:
        """Prepare data, train models, fit ensemble, predict. Returns (results, best_name, direction, confidence)."""
        X_train, X_test, y_train, y_test, feat_names = prepare_data(feature_df)
        results = train_and_evaluate(X_train, X_test, y_train, y_test, feat_names, fast=fast)
        best_name = max(results, key=lambda k: results[k].f1)
        feat_cols = [c for c in feature_df.columns if c not in self._META_COLS]
        full_model = build_ensemble(fast=fast)
        full_model.fit(feature_df[feat_cols], feature_df["Target"])
        direction, confidence = predict_next(full_model, feature_df[feat_cols])
        return results, best_name, direction, float(confidence)

    def multi_horizon_predict(
        self,
        price_df: pd.DataFrame,
        insider_df: pd.DataFrame,
        prebuilt_feature_df: Optional[pd.DataFrame] = None,
        prebuilt_horizon: Optional[int] = None,
        *,
        fast: bool = False,
    ) -> dict:
        """Return dict of 1W, 2W, 1M horizon predictions: {label: {direction, confidence, est_return, days}}."""
        multi = {}
        for h_label, h_days in [("1W", 5), ("2W", 10), ("1M", 21)]:
            try:
                if prebuilt_feature_df is not None and prebuilt_horizon == h_days:
                    h_feat = prebuilt_feature_df
                else:
                    h_feat = self.build_features(price_df, insider_df, target_horizon=h_days)
                h_cols = [c for c in h_feat.columns if c not in self._META_COLS]
                h_model = build_ensemble(fast=fast)
                h_model.fit(h_feat[h_cols], h_feat["Target"])
                h_dir, h_conf = predict_next(h_model, h_feat[h_cols])
                recent_rets = h_feat["Target_Return"].tail(60)
                avg_up = recent_rets[recent_rets > 0].mean() if (recent_rets > 0).any() else 0.02
                avg_dn = recent_rets[recent_rets <= 0].mean() if (recent_rets <= 0).any() else -0.02
                est_return = (avg_up * h_conf) if h_dir == 1 else (avg_dn * h_conf)
                multi[h_label] = {"direction": h_dir, "confidence": h_conf, "est_return": est_return, "days": h_days}
            except Exception as exc:
                logger.warning("Multi-horizon %s failed: %s", h_label, exc)
                multi[h_label] = None
        return multi


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — INSIDER TRADING ANALYZER                             ║
# ║  Detects suspicious patterns from executives / officials           ║
# ╚════════════════════════════════════════════════════════════════════╝

TITLE_WEIGHTS = {
    "ceo": 1.0, "chief executive": 1.0,
    "cfo": 0.95, "chief financial": 0.95,
    "coo": 0.90, "chief operating": 0.90,
    "cto": 0.85, "president": 0.85,
    "director": 0.80, "board": 0.80,
    "vp": 0.70, "vice president": 0.70,
    "officer": 0.65,
    "general counsel": 0.75,
    "senator": 1.0, "representative": 1.0,
    "congress": 1.0, "governor": 0.95,
    "speaker": 1.0, "committee chair": 0.95,
}


@dataclass
class SuspiciousFlag:
    date: str
    insider_name: str
    title: str
    reason: str
    severity: str
    score: float
    details: str


def _title_weight(title):
    if not title or pd.isna(title):
        return 0.5
    t = str(title).lower()
    best = 0.5
    for kw, w in TITLE_WEIGHTS.items():
        if kw in t:
            best = max(best, w)
    return best


def _severity_label(score):
    if score >= 80: return "CRITICAL"
    if score >= 60: return "HIGH"
    if score >= 40: return "MEDIUM"
    return "LOW"


def _is_buy(row):
    txt = str(row.get("transaction_type", "")).lower()
    return any(k in txt for k in ("purchase", "buy", "acqui", "award"))


def _is_open_market_buy(row):
    """True only for discretionary open-market purchases — excludes awards, exercises, grants."""
    txt = str(row.get("transaction_type", "")).lower()
    # Exclude automatic/non-discretionary transactions
    if any(k in txt for k in ("10b5", "exercise", "option", "grant", "award",
                               "tax", "withhold", "gift", "inherit", "planned")):
        return False
    return any(k in txt for k in ("purchase", "buy", "open market"))


def _is_open_market_sell(row):
    """True only for discretionary open-market sales — excludes option exercises, 10b5-1, tax withholding."""
    txt = str(row.get("transaction_type", "")).lower()
    if any(k in txt for k in ("10b5", "exercise", "option", "tax", "withhold",
                               "grant", "planned", "automatic")):
        return False
    return any(k in txt for k in ("sale", "sell", "dispos", "open market"))


def _classify_trade_type(row) -> str:
    """Return a human-readable label for the trade type."""
    txt = str(row.get("transaction_type", "")).lower()
    if "10b5" in txt or "planned" in txt or "automatic" in txt:
        return "10b5-1 Plan (auto)"
    if "exercise" in txt or "option" in txt:
        return "Option Exercise"
    if "grant" in txt or "award" in txt:
        return "Grant/Award"
    if "tax" in txt or "withhold" in txt:
        return "Tax Withholding"
    if "gift" in txt or "inherit" in txt:
        return "Gift/Inheritance"
    if any(k in txt for k in ("purchase", "buy", "open market buy")):
        return "Open-Market Buy"
    if any(k in txt for k in ("sale", "sell", "dispos")):
        return "Open-Market Sell"
    return str(row.get("transaction_type", "Unknown")).strip()[:30]


def _detect_cluster_trades(insider_df, window_days=7, min_cluster=3):
    flags = []
    if "insider_name" not in insider_df.columns:
        return flags
    df = insider_df.sort_values("date")
    dates = df["date"].dt.date.unique()
    for d in dates:
        ws = pd.Timestamp(d) - pd.Timedelta(days=window_days)
        we = pd.Timestamp(d) + pd.Timedelta(days=1)
        window_trades = df[(df["date"] >= ws) & (df["date"] < we)]
        names = window_trades["insider_name"].dropna().unique()
        if len(names) >= min_cluster:
            max_w = max(_title_weight(row.get("title")) for _, row in window_trades.iterrows())
            score = min(100, 40 + len(names) * 8 + max_w * 20)
            flags.append(SuspiciousFlag(
                date=str(d), insider_name=", ".join(names[:5]),
                title="Multiple Insiders", reason="CLUSTER TRADE",
                severity=_severity_label(score), score=round(score, 1),
                details=f"{len(names)} insiders traded within {window_days}-day window around {d}.",
            ))
    return flags


def _detect_outsized_trades(insider_df, z_threshold=2.0):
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
        mean_v, std_v = grp["value_num"].mean(), grp["value_num"].std()
        if std_v < 1:
            continue
        for _, row in grp.iterrows():
            z = (row["value_num"] - mean_v) / std_v
            if z >= z_threshold:
                tw = _title_weight(row.get("title"))
                score = min(100, 35 + z * 12 + tw * 25)
                flags.append(SuspiciousFlag(
                    date=str(row["date"].date()) if hasattr(row["date"], "date") else str(row["date"]),
                    insider_name=str(name), title=str(row.get("title", "")),
                    reason="OUTSIZED TRADE", severity=_severity_label(score), score=round(score, 1),
                    details=f"Trade value ${row['value_num']:,.0f} is {z:.1f} sigma above average ${mean_v:,.0f}.",
                ))
    return flags


def _detect_pre_move_trades(insider_df, price_df, look_ahead=10, move_threshold=0.05):
    flags = []
    if price_df is None or price_df.empty:
        return flags
    closes = price_df["Close"]
    for _, row in insider_df.iterrows():
        td = row["date"]
        if pd.isna(td):
            continue
        future = closes[closes.index >= td]
        if len(future) < look_ahead + 1:
            continue
        sp = future.iloc[0]
        ep = future.iloc[min(look_ahead, len(future) - 1)]
        pct = (ep - sp) / sp
        is_b = _is_buy(row)
        if abs(pct) >= move_threshold:
            profitable = (is_b and pct > 0) or (not is_b and pct < 0)
            if profitable:
                tw = _title_weight(row.get("title"))
                score = min(100, 50 + abs(pct) * 200 + tw * 20)
                d = "rose" if pct > 0 else "fell"
                flags.append(SuspiciousFlag(
                    date=str(td.date()) if hasattr(td, "date") else str(td),
                    insider_name=str(row.get("insider_name", "Unknown")),
                    title=str(row.get("title", "")), reason="PRE-MOVE TRADE",
                    severity=_severity_label(score), score=round(score, 1),
                    details=f"{'Bought' if is_b else 'Sold'} before price {d} {abs(pct)*100:.1f}% in {look_ahead} days.",
                ))
    return flags


def _detect_contrarian_trades(insider_df, price_df, lookback=20, threshold=-0.05):
    flags = []
    if price_df is None or price_df.empty:
        return flags
    closes = price_df["Close"]
    for _, row in insider_df.iterrows():
        if not _is_buy(row):
            continue
        td = row["date"]
        if pd.isna(td):
            continue
        past = closes[closes.index <= td]
        if len(past) < lookback:
            continue
        ret = (past.iloc[-1] / past.iloc[-lookback]) - 1
        if ret <= threshold:
            tw = _title_weight(row.get("title"))
            score = min(100, 40 + abs(ret) * 150 + tw * 25)
            flags.append(SuspiciousFlag(
                date=str(td.date()) if hasattr(td, "date") else str(td),
                insider_name=str(row.get("insider_name", "Unknown")),
                title=str(row.get("title", "")), reason="CONTRARIAN BUY",
                severity=_severity_label(score), score=round(score, 1),
                details=f"Bought while stock was down {ret*100:.1f}% over prior {lookback} days.",
            ))
    return flags


def analyze_insider_activity(insider_df, price_df):
    flags = []
    if insider_df is None or insider_df.empty:
        return flags
    insider_df = insider_df.copy()
    insider_df["date"] = pd.to_datetime(insider_df["date"], errors="coerce")
    insider_df.dropna(subset=["date"], inplace=True)
    flags += _detect_cluster_trades(insider_df)
    flags += _detect_outsized_trades(insider_df)
    flags += _detect_pre_move_trades(insider_df, price_df)
    flags += _detect_contrarian_trades(insider_df, price_df)
    flags.sort(key=lambda f: f.score, reverse=True)
    logger.info("Insider analysis: %d suspicious flags", len(flags))
    return flags


def generate_insider_report(flags):
    if not flags:
        return "No suspicious insider-trading patterns detected."
    lines = [
        "=" * 65, "  INSIDER TRADING ANALYSIS — SUSPICIOUS ACTIVITY REPORT",
        "=" * 65, "",
        f"  Total alerts: {len(flags)}",
        f"  CRITICAL: {sum(1 for f in flags if f.severity == 'CRITICAL')}",
        f"  HIGH:     {sum(1 for f in flags if f.severity == 'HIGH')}",
        f"  MEDIUM:   {sum(1 for f in flags if f.severity == 'MEDIUM')}",
        f"  LOW:      {sum(1 for f in flags if f.severity == 'LOW')}",
        "", "-" * 65,
    ]
    for i, f in enumerate(flags, 1):
        icon = {"CRITICAL": "[!!!!]", "HIGH": "[!!!]", "MEDIUM": "[!!]", "LOW": "[!]"}.get(f.severity, "[?]")
        lines += [
            f"  {icon} Alert #{i}  [{f.severity}]  Score: {f.score}/100",
            f"  Date:    {f.date}", f"  Insider: {f.insider_name}  ({f.title})",
            f"  Reason:  {f.reason}", f"  Detail:  {f.details}", "-" * 65,
        ]
    lines += ["", "  WARNING: Automated heuristic analysis for educational purposes only.",
              "  Does NOT constitute evidence of illegal activity.", "=" * 65]
    return "\n".join(lines)


def compose_insider_takeaway_plain_english(
    insider_df: Optional[pd.DataFrame],
    price_df: Optional[pd.DataFrame],
    flags: list,
    insider_dict: Optional[dict] = None,
) -> Tuple[str, str, str]:
    """
    One-glance headline + body for Overview (same pattern logic as _explain_insider_pattern).
    Returns (headline, body, fg_key) where fg_key is GREEN_C, RED_C, ORANGE_C, ACCENT, or DIM.
    """
    insider_dict = insider_dict or {}
    n_flags = len(flags or [])
    if insider_df is None or insider_df.empty:
        return (
            "HOLD — no insider rows for this run (not enough data to say buy or sell from insiders).",
            "Try a liquid US stock, or wait for filings to populate. Verify anything important on SEC EDGAR. "
            "Education only — not advice.",
            "DIM",
        )

    patterns = _explain_insider_pattern(insider_df, price_df)
    score = 0
    for p in patterns:
        sig = str(p.get("signal", ""))
        if sig == "STRONG_BULLISH":
            score += 3
        elif sig == "BULLISH":
            score += 1
        elif sig == "STRONG_BEARISH":
            score -= 3
        elif sig == "BEARISH":
            score -= 1

    net = int(insider_dict.get("net_insider") or 0)
    ins_sc = float(insider_dict.get("insider_score") or 50.0)
    tb = int(insider_dict.get("total_buys") or 0)
    ts = int(insider_dict.get("total_sells") or 0)
    if tb + ts > 0:
        if net >= 2 and score >= -1:
            score += 1
        if net <= -2 and score <= 1:
            score -= 1
        if ins_sc >= 58 and net > 0:
            score += 1
        if ins_sc <= 42 and net < 0:
            score -= 1

    if score >= 5:
        headline = "BUY (insiders) — strong insider buying skew vs selling in this window."
        fg = "GREEN_C"
    elif score >= 2:
        headline = "LEAN BUY (insiders) — more buying than selling; still verify filings."
        fg = "GREEN_C"
    elif score <= -5:
        headline = "SELL / avoid adding (insiders) — heavy selling skew; don’t ignore it."
        fg = "RED_C"
    elif score <= -2:
        headline = "LEAN SELL (insiders) — tilt toward selling (many sells are routine—check Form 4s)."
        fg = "RED_C"
    elif not patterns and net > 0:
        headline = "HOLD / mild BUY tilt — net buying but no big pattern flags."
        fg = "ACCENT"
    elif not patterns and net < 0:
        headline = "HOLD / mild caution — net selling; often taxes or planned sales."
        fg = "ORANGE_C"
    else:
        headline = "HOLD — mixed or light insider activity; no clear crowd signal."
        fg = "ORANGE_C"

    body_parts: List[str] = [
        f"Counts in this window: {tb} buy clusters vs {ts} sells, net {net:+d}. "
        f"Insider score {ins_sc:.0f}/100 (app’s 0–100 read).",
    ]
    if patterns:
        p0 = patterns[0]
        title = str(p0.get("title", "")).strip()
        det = str(p0.get("detail", "")).strip()
        if len(det) > 220:
            det = det[:217] + "…"
        body_parts.append(f"Top pattern: {title} — {det}")
    if n_flags:
        body_parts.append(
            f"{n_flags} heuristic alert(s) below — “look closer,” not proof of wrongdoing."
        )
    body_parts.append("Confirm every line on SEC EDGAR. Education only — not advice.")
    return headline, " ".join(body_parts), fg


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4B — INSIDER SCREENER ENGINE                              ║
# ║  Scans a universe of stocks for insider activity & ML signals       ║
# ║                                                                     ║
# ║  Research basis (optimal lookback = 90 days):                       ║
# ║  - Jeng/Metrick/Zeckhauser (Wharton): 50% of abnormal returns      ║
# ║    accrue within 1 month of insider purchase, rest over 6 months    ║
# ║  - Huang/Lin/Zheng (2022): opportunistic insider trading predicts   ║
# ║    market returns for up to 4 months                                ║
# ║  - Lakonishok & Lee: purchases far more informative than sales;     ║
# ║    C-suite / officer-directors are most predictive                  ║
# ║  - Seyhun (1986): aggregate insider net purchases predict 60% of    ║
# ║    variation in next-year returns                                   ║
# ║  Conclusion: 90-day window captures the "sweet spot" — recent       ║
# ║  enough to be actionable, wide enough to catch cluster patterns.    ║
# ╚════════════════════════════════════════════════════════════════════╝

# Dow Jones Industrial Average (30 components) — tracked alongside S&P 500 and NASDAQ
DOW_JONES_30 = [
    "AMGN", "AXP", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO", "DIS", "DOW",
    "GS", "HD", "HON", "IBM", "JNJ", "JPM", "MCD", "MMM", "MRK", "MSFT",
    "NKE", "PG", "CRM", "SHW", "TRV", "UNH", "V", "VZ", "WBA", "WMT",
]

# NASDAQ 100 key constituents (non-financial, large-cap NASDAQ) — tracked with S&P 500 and Dow
NASDAQ_100 = [
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "AVGO", "COST", "PEP",
    "ADBE", "CSCO", "NFLX", "AMD", "INTC", "QCOM", "TMUS", "INTU", "AMGN", "AMAT",
    "SBUX", "ISRG", "GILD", "VRTX", "REGN", "LRCX", "PANW", "BKNG", "ADP", "MDLZ",
    "MU", "KLAC", "SNPS", "CDNS", "MAR", "ORLY", "CTAS", "DXCM", "MELI", "ABNB",
    "FTNT", "MNST", "KDP", "KHC", "EXC", "AEP", "CHTR", "MCHP", "MRVL", "PCAR",
    "PAYX", "CTSH", "XEL", "ODFL", "WDAY", "FAST", "CPRT", "ROST", "IDXX", "EA",
    "VRSK", "DLTR", "ZS", "ANSS", "CDW", "CRWD", "BKR", "DDOG", "FANG", "TEAM",
    "NXPI", "ASML", "WBD", "MDB", "ARM", "SMCI",
]

# Crypto (Yahoo Finance: XXX-USD)
CRYPTO_SEED = [
    "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "SOL-USD", "ADA-USD", "DOGE-USD",
    "AVAX-USD", "DOT-USD", "MATIC-USD", "LTC-USD", "LINK-USD", "UNI7083-USD",
    "ATOM-USD", "XLM-USD", "ETC-USD", "XMR-USD", "ALGO-USD", "VET-USD", "FIL-USD",
    "TRX-USD", "APT-USD", "ARB-USD", "OP-USD", "INJ-USD", "NEAR-USD", "RUNE-USD",
]

# Forex major pairs (Yahoo: XXXYYY=X)
FOREX_SEED = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X",
    "EURJPY=X", "GBPJPY=X", "EURGBP=X", "AUDJPY=X", "EURAUD=X", "CADJPY=X", "CHFJPY=X",
]

# Commodities (Yahoo: GC=F, CL=F, etc.)
COMMODITIES_SEED = [
    "GC=F", "SI=F", "CL=F", "NG=F", "ZG=F", "PL=F", "HG=F", "PA=F",
    "BZ=F", "HO=F", "RB=F", "KC=F", "CC=F", "CT=F", "SB=F", "C=F", "W=F",
]

# ETFs (broad market, sector, thematic)
ETF_SEED = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "VEA", "VWO", "EFA", "EEM",
    "XLK", "XLF", "XLV", "XLE", "XLI", "XLP", "XLY", "XLB", "XLRE", "XLC", "XLU",
    "ARKK", "SOXL", "TQQQ", "SQQQ", "UPRO", "SDS", "QLD", "PSQ", "GLD", "SLV",
    "USO", "UNG", "DBA", "DBC", "PDBC", "IAU", "GDX", "GDXJ",
]

# Bonds / fixed income (bond ETFs, treasury proxies)
BONDS_SEED = [
    "AGG", "BND", "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "BNDX", "VCIT", "VCSH",
    "VGIT", "VGLT", "MUB", "TFI", "PFF", "PIMIX", "BIL", "VGSH", "VTIP", "SCHP",
]

# CDs / cash-like (short-term treasury, money market proxies)
CD_SEED = [
    "BIL", "VMFXX", "SGOV", "SHV", "USFR", "TFLO", "FLOT",
]

# Default seed universe: S&P 500–style large caps + always included as baseline
SCREENER_SEED = [
    # Mega-cap tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
    # Semiconductors
    "AMD", "INTC", "QCOM", "MU", "MRVL",
    # Finance
    "JPM", "BAC", "GS", "MS", "V", "MA", "BRK-B", "C",
    # Healthcare / pharma
    "UNH", "JNJ", "PFE", "ABBV", "LLY", "MRK", "BMY",
    # Energy
    "XOM", "CVX", "COP", "SLB",
    # Consumer / retail
    "WMT", "COST", "HD", "NKE", "MCD", "SBUX", "DIS",
    # Industrial / defense
    "BA", "LMT", "CAT", "GE", "RTX",
    # Other notable
    "NFLX", "PYPL", "UBER", "SQ", "COIN", "PLTR", "SOFI",
]

# S&P 500 representative constituents (subset for index filter; built after SCREENER_SEED/NASDAQ_100)
SP_500_TICKERS = (
    set(SCREENER_SEED) | set(DOW_JONES_30) | set(NASDAQ_100) | {
        "ABT", "ACN", "AIG", "ALL", "APD", "APH", "AVB", "AVY", "BBY", "BDX", "BIIB", "BK", "BKNG", "BR",
        "C", "CAG", "CAH", "CB", "CCI", "CL", "CMCSA", "CME", "COF", "CVS", "DD", "DE", "DHI", "DHR", "DOV",
        "DRE", "DUK", "ECL", "ED", "EMR", "EOG", "EQIX", "EQR", "EQT", "ESS", "ETN", "ETR", "EVRG", "EW",
        "EXC", "EXPD", "EXPE", "F", "FAST", "FCX", "FDS", "FDX", "FE", "FFIV", "FIS", "FITB", "FLT", "FMC",
        "FOX", "FOXA", "FRT", "FTNT", "GD", "GE", "GIS", "GLW", "GM", "GNRC", "GPC", "GPN", "GRMN", "HAS",
        "HBAN", "HCA", "HES", "HIG", "HOLX", "HPQ", "HRL", "HSIC", "HST", "HSY", "HUM", "ICE", "IDXX", "IFF",
        "ILMN", "INCY", "INFO", "IP", "IPG", "IQV", "IR", "IRM", "IT", "ITW", "IVZ", "J", "JBHT", "JCI", "JKHY",
        "JNPR", "K", "KEY", "KEYS", "KIM", "KMB", "KMI", "KMX", "KR", "KVUE", "L", "LDOS", "LEN", "LH", "LIN",
        "LKQ", "LNT", "LUMN", "LUV", "LW", "LYB", "LYV", "MAA", "MAR", "MAS", "MCK", "MCO", "MDT", "MET", "MGM",
        "MHK", "MKC", "MKTX", "MLM", "MMC", "MOH", "MOS", "MPC", "MPWR", "MRO", "MSCI", "MSI", "MTB", "MTD",
        "NCLH", "NDAQ", "NEM", "NI", "NOC", "NOV", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVR", "NWSA", "O",
        "ODFL", "OKE", "OMC", "ORLY", "OTIS", "OXY", "PAYC", "PCAR", "PCG", "PEAK", "PEG", "PFG", "PGR", "PH",
        "PHM", "PKG", "PLD", "PNC", "PNR", "PNW", "PODD", "PPG", "PPL", "PRU", "PSA", "PSX", "PTC", "PWR",
        "QRVO", "RCL", "REG", "RF", "RJF", "RL", "RMD", "ROK", "ROL", "ROP", "RSG", "RVTY", "SBAC", "SJM",
        "SNA", "SO", "STE", "STT", "STX", "STZ", "SW", "SWK", "SWKS", "SYF", "SYK", "T", "TAP", "TDG", "TDY",
        "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TPR", "TRGP", "TRMB", "TROW", "TSCO", "TSN",
        "TT", "TTWO", "TXT", "TYL", "UAL", "UDR", "UHS", "ULTA", "UNP", "UPS", "URI", "VFC", "VLO", "VMC",
        "VRSK", "VRSN", "VTR", "VTRS", "WAB", "WAT", "WDC", "WELL", "WM", "WRB", "WRK", "WST", "WY", "WYNN",
        "XEL", "XLNX", "XYL", "YUM", "ZBH", "ZBRA", "ZTS",
    }
)

SCREENER_LOOKBACK_DAYS = 90  # Research-backed: 90-day window


def _load_index_universe() -> List[str]:
    """
    Curated ~150-ticker universe covering all major sectors.
    Designed for fast scans (2-3 min) while giving broad market coverage.
    """
    universe = sorted(set([
        # ── Mega-cap tech & AI ──────────────────────────────────────
        "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "META", "AMZN", "TSLA",
        "AMD", "INTC", "QCOM", "AVGO", "MU", "AMAT", "ORCL", "CRM", "NOW",
        "SNOW", "PLTR", "DDOG", "NET", "PANW", "CRWD", "ZS", "OKTA",
        # ── Semiconductors ──────────────────────────────────────────
        "TSM", "ASML", "LRCX", "KLAC", "TXN", "MRVL", "NXPI", "ON",
        # ── Defense & Aerospace ─────────────────────────────────────
        "LMT", "RTX", "NOC", "GD", "BA", "HEI", "TDG", "KTOS", "AXON",
        "LDOS", "CACI", "AVAV", "L3H",
        # ── Energy & Oil & Gas ──────────────────────────────────────
        "XOM", "CVX", "COP", "EOG", "OXY", "SLB", "HAL", "MPC", "PSX",
        "VLO", "DVN", "FANG", "BKR", "WMB", "KMI",
        # ── Nuclear & Utilities ─────────────────────────────────────
        "CEG", "VST", "ETR", "NEE", "DUK", "SO", "AEP", "PCG",
        # ── Uranium ─────────────────────────────────────────────────
        "CCJ", "UEC",
        # ── Financials & Banks ──────────────────────────────────────
        "JPM", "BAC", "GS", "MS", "WFC", "C", "BLK", "SCHW", "AXP",
        "V", "MA", "PYPL", "COF",
        # ── Healthcare & Pharma ─────────────────────────────────────
        "JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY", "TMO", "ABT",
        "MDT", "ISRG", "CVS", "HCA", "AMGN", "GILD", "BIIB", "MRNA",
        # ── Consumer & Retail ───────────────────────────────────────
        "WMT", "COST", "HD", "TGT", "NKE", "SBUX", "MCD", "YUM",
        "AMZN", "BABA", "SHOP",
        # ── Industrials & Manufacturing ─────────────────────────────
        "GE", "CAT", "HON", "MMM", "DE", "EMR", "ROK", "ETN", "PH",
        # ── Transportation & Logistics ──────────────────────────────
        "UPS", "FDX", "DAL", "UAL", "AAL", "LUV",
        # ── Commodities & Materials ─────────────────────────────────
        "FCX", "NEM", "GOLD", "AA", "CLF",
        # ── Real Estate ─────────────────────────────────────────────
        "AMT", "PLD", "EQIX", "CCI", "SPG", "O",
        # ── Media & Telecom ─────────────────────────────────────────
        "NFLX", "DIS", "GOOGL", "T", "VZ", "TMUS", "CMCSA",
        # ── EV & Clean Energy ───────────────────────────────────────
        "TSLA", "RIVN", "NIO", "ENPH", "FSLR", "PLUG",
        # ── Crypto & Fintech ────────────────────────────────────────
        "COIN", "MSTR", "RIOT", "MARA", "SQ", "HOOD", "SOFI",
        # ── Biotech ─────────────────────────────────────────────────
        "VRTX", "REGN", "CRSP", "BEAM", "RXRX",
        # ── Space & Satellites ──────────────────────────────────────
        "RKLB", "ASTS", "LUNR",
    ]))
    logger.info("Index universe loaded: %d tickers (curated fast-scan list)", len(universe))
    return universe


# ── EDGAR EFTS: free full-text search for Form 4 filings ────────────
EDGAR_EFTS_URL = "https://efts.sec.gov/LATEST/search-index"


def discover_insider_tickers(lookback_days: int = SCREENER_LOOKBACK_DAYS,
                             progress_cb=None) -> List[str]:
    """
    Dynamically discover ALL stocks with recent Form 4 insider filings
    by querying SEC EDGAR full-text search. Returns unique ticker list.
    Paginates until all filings are collected — NO CAP.

    Uses three discovery methods:
      1. EDGAR EFTS full-text search for recent Form 4 filings
      2. EDGAR company_tickers.json for CIK → ticker mapping
      3. Seed universe (S&P 500–style) + Dow Jones 30 + NASDAQ 100 as baseline
    """
    tickers = (
        set(SCREENER_SEED) | set(DOW_JONES_30) | set(NASDAQ_100)
        | set(CRYPTO_SEED) | set(FOREX_SEED) | set(COMMODITIES_SEED)
        | set(ETF_SEED) | set(BONDS_SEED) | set(CD_SEED)
    )
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=lookback_days)

    # ── Load full CIK → ticker mapping (8000+ companies) ────────────
    cik_to_ticker: dict = {}
    try:
        if progress_cb:
            progress_cb("Loading SEC ticker directory (8000+ companies)...")
        resp = requests.get(SEC_COMPANY_TICKERS, headers=SEC_HEADERS, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        for entry in data.values():
            t = entry.get("ticker", "").upper().strip()
            cik = str(entry.get("cik_str", ""))
            if t and cik:
                cik_to_ticker[cik] = t
                cik_to_ticker[cik.zfill(10)] = t
        logger.info("Loaded %d CIK-to-ticker mappings", len(cik_to_ticker))
    except Exception as exc:
        logger.warning("Could not load company_tickers.json: %s", exc)

    # ── Method 1: EDGAR EFTS full-text search for Form 4 filings ─────
    efts_url = EDGAR_EFTS_URL
    pages_fetched = 0
    offset = 0
    consecutive_empty = 0

    while True:  # No page cap — run until we exhaust all results
        try:
            params = {
                "q": '"4"',
                "forms": "4,4/A",
                "dateRange": "custom",
                "startdt": start_date.strftime("%Y-%m-%d"),
                "enddt": end_date.strftime("%Y-%m-%d"),
                "from": str(offset),
                "size": "100",
            }
            if progress_cb:
                progress_cb(
                    f"Discovering insiders from SEC EDGAR... "
                    f"(page {pages_fetched + 1}, {len(tickers)} tickers so far)")

            resp = requests.get(efts_url, params=params,
                                headers=SEC_HEADERS, timeout=25)
            resp.raise_for_status()
            result = resp.json()

            # Parse response (handle multiple possible formats)
            hits = result.get("hits", result.get("filings", []))
            total_count = 0
            if isinstance(hits, dict):
                hit_list = hits.get("hits", [])
                total_raw = hits.get("total", 0)
                total_count = (total_raw.get("value", total_raw)
                               if isinstance(total_raw, dict) else int(total_raw or 0))
            elif isinstance(hits, list):
                hit_list = hits
                total_raw = result.get("total", {})
                total_count = (total_raw.get("value", len(hits))
                               if isinstance(total_raw, dict)
                               else int(total_raw or len(hits)))
            else:
                break

            if not hit_list:
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    break
                offset += 100
                pages_fetched += 1
                time.sleep(0.15)
                continue

            consecutive_empty = 0
            for hit in hit_list:
                source = hit.get("_source", hit)
                for field in ("tickers", "ticker", "display_names",
                              "entity_name"):
                    val = source.get(field, "")
                    if not val:
                        continue
                    items = val if isinstance(val, list) else val.split(",")
                    for t in items:
                        tc = str(t).upper().strip().replace(".", "-")
                        if (1 <= len(tc) <= 7
                                and all(c.isalnum() or c == "-" for c in tc)):
                            tickers.add(tc)

                # Map CIK to ticker
                for cik_field in ("entity_id", "cik"):
                    cik = str(source.get(cik_field, "")).strip()
                    mapped = (cik_to_ticker.get(cik) or
                              cik_to_ticker.get(cik.zfill(10)))
                    if mapped:
                        tickers.add(mapped)

            pages_fetched += 1
            offset += 100
            if total_count > 0 and offset >= total_count:
                break
            time.sleep(0.12)

        except Exception as exc:
            logger.warning("EFTS page %d error: %s", pages_fetched, exc)
            break

    logger.info("EFTS: %d tickers from %d pages", len(tickers), pages_fetched)

    # ── Method 2: EDGAR quarterly form index (comprehensive backup) ───
    try:
        if progress_cb:
            progress_cb(f"Scanning EDGAR quarterly index... ({len(tickers)} tickers so far)")
        now = dt.date.today()
        qtr = f"QTR{(now.month - 1) // 3 + 1}"
        idx_url = (f"https://www.sec.gov/Archives/edgar/full-index/"
                   f"{now.year}/{qtr}/form.idx")
        resp = requests.get(idx_url, headers=SEC_HEADERS, timeout=45)
        if resp.status_code == 200:
            idx_found = 0
            for line in resp.text.splitlines():
                stripped = line.strip()
                if not (stripped.startswith("4 ") or stripped.startswith("4/A ")):
                    continue
                for part in stripped.split():
                    if "/edgar/data/" in part:
                        try:
                            cik = part.split("/edgar/data/")[1].split("/")[0]
                            mapped = (cik_to_ticker.get(cik) or
                                      cik_to_ticker.get(cik.zfill(10)))
                            if mapped:
                                tickers.add(mapped)
                                idx_found += 1
                        except (IndexError, KeyError):
                            pass
            logger.info("Index: +%d mappings, total now %d", idx_found, len(tickers))

        # Also check previous quarter for completeness
        if now.month in (1, 4, 7, 10):
            prev_year = now.year if now.month > 1 else now.year - 1
            prev_q = ((now.month - 1) // 3) or 4
            prev_url = (f"https://www.sec.gov/Archives/edgar/full-index/"
                        f"{prev_year}/QTR{prev_q}/form.idx")
            try:
                resp2 = requests.get(prev_url, headers=SEC_HEADERS, timeout=45)
                if resp2.status_code == 200:
                    for line in resp2.text.splitlines():
                        stripped = line.strip()
                        if not (stripped.startswith("4 ") or
                                stripped.startswith("4/A ")):
                            continue
                        for part in stripped.split():
                            if "/edgar/data/" in part:
                                try:
                                    cik = part.split("/edgar/data/")[1].split("/")[0]
                                    mapped = (cik_to_ticker.get(cik) or
                                              cik_to_ticker.get(cik.zfill(10)))
                                    if mapped:
                                        tickers.add(mapped)
                                except (IndexError, KeyError):
                                    pass
            except Exception:
                pass

    except Exception as exc:
        logger.debug("Index fetch failed (non-critical): %s", exc)

    if progress_cb:
        progress_cb(f"Discovery complete: {len(tickers)} stocks with insider activity")

    final = sorted(tickers)
    logger.info("Total screener universe: %d tickers (stocks, crypto, forex, commodities, ETFs, bonds, CDs + EDGAR)", len(final))
    return final


def _compute_trade_frequency(price_df: pd.DataFrame) -> dict:
    """
    Compute trade frequency (volume) metrics from OHLCV data.
    Returns dict with: adv (avg daily volume), adv_display (e.g. "12.5M"),
    trend ("Up"/"Down"/"Flat"), level ("High"/"Medium"/"Low").
    """
    out = {"adv": 0.0, "adv_display": "—", "trend": "—", "level": "—"}
    if price_df is None or price_df.empty or "Volume" not in price_df.columns:
        return out
    vol = price_df["Volume"].replace(0, np.nan).dropna()
    if vol.empty:
        return out
    adv = float(vol.mean())
    out["adv"] = adv
    if adv >= 1_000_000:
        out["adv_display"] = f"{adv / 1_000_000:.1f}M"
    elif adv >= 1_000:
        out["adv_display"] = f"{adv / 1_000:.1f}K"
    else:
        out["adv_display"] = f"{adv:.0f}"
    # Level: High > 10M, Medium > 2M, else Low
    if adv >= 10_000_000:
        out["level"] = "High"
    elif adv >= 2_000_000:
        out["level"] = "Medium"
    else:
        out["level"] = "Low"
    # Trend: last 5 days avg vs prior 20 days avg
    if len(price_df) >= 25:
        recent = price_df["Volume"].iloc[-5:].replace(0, np.nan).mean()
        older = price_df["Volume"].iloc[-25:-5].replace(0, np.nan).mean()
        if pd.notna(recent) and pd.notna(older) and older > 0:
            ratio = recent / older
            if ratio >= 1.15:
                out["trend"] = "Up"
            elif ratio <= 0.85:
                out["trend"] = "Down"
            else:
                out["trend"] = "Flat"
    return out


def _short_term_fair_value(price_df: pd.DataFrame, window: int = 10) -> dict:
    """
    Short-term fair value = N-day simple moving average of close.
    Returns dict: short_term_fv, premium_pct, verdict, ok (bool).
    Verdict: >+3% Above short-term average, -3% to +3% Near, <-3% Below.
    """
    out = {"short_term_fv": None, "premium_pct": None, "verdict": "", "ok": False}
    if price_df is None or price_df.empty or "Close" not in price_df.columns:
        return out
    closes = price_df["Close"].dropna()
    if len(closes) < window:
        out["verdict"] = f"Need at least {window} days of data (have {len(closes)})"
        return out
    sma = float(closes.tail(window).mean())
    current = float(closes.iloc[-1])
    premium_pct = (current / sma - 1) * 100
    if premium_pct > 3:
        verdict = "Above short-term average"
    elif premium_pct >= -3:
        verdict = "Near short-term average"
    else:
        verdict = "Below short-term average"
    out["short_term_fv"] = round(sma, 2)
    out["premium_pct"] = round(premium_pct, 1)
    out["verdict"] = verdict
    out["ok"] = True
    return out


def _get_asset_type(ticker: str) -> str:
    """Return asset type: stock, crypto, forex, commodity, etf, bond, cd."""
    t = (ticker or "").upper().strip()
    if not t:
        return "stock"
    if t in frozenset(CRYPTO_SEED) or (t.endswith("-USD") and len(t) > 4):
        return "crypto"
    if t in frozenset(FOREX_SEED) or (t.endswith("=X") and len(t) >= 6):
        return "forex"
    if t in frozenset(COMMODITIES_SEED) or (t.endswith("=F") and len(t) >= 3):
        return "commodity"
    if t in frozenset(BONDS_SEED):
        return "bond"
    if t in frozenset(CD_SEED):
        return "cd"
    if t in frozenset(ETF_SEED):
        return "etf"
    return "stock"


@dataclass
class ScreenerResult:
    """Result for a single asset in the screener (stock, crypto, forex, commodity, ETF, bond, CD)."""
    ticker: str
    company_name: str
    sector: str
    last_price: float
    insider_score: float       # 0-100, weighted insider signal strength (0 for non-equity)
    ml_bullish_pct: float     # 0-100, ML model confidence of upward move
    combined_score: float     # 0-100, blended ranking score (ML-only for non-equity)
    total_buys: int
    total_sells: int
    net_insider: int          # buys - sells
    notable_insiders: str     # names of key insiders
    most_recent_trade: str    # date of most recent insider trade
    price_change_since: float # % price change since most recent insider buy cluster
    signal: str               # "STRONG BUY" / "BUY" / "NEUTRAL" / "SELL" / "STRONG SELL"
    flags: int                # number of suspicious flags
    # Trade frequency (volume)
    industry: str = "N/A"
    trade_frequency_adv: float = 0.0       # average daily volume
    trade_frequency_label: str = "—"       # "High" / "Medium" / "Low"
    volume_trend: str = "—"                 # "Up" / "Down" / "Flat"
    # Valuation (from run_valuation; N/A for non-equity)
    fair_value: Optional[float] = None     # composite fair value per share
    valuation_verdict: str = "N/A"         # "Undervalued" / "Fair" / "Overvalued" / "N/A"
    # Short-term fair value = 10-day SMA of close (for screener column + filter)
    short_term_fv: Optional[float] = None
    short_term_verdict: str = "N/A"        # "Above short-term average" / "Near short-term average" / "Below short-term average"
    dividend_yield: float = 0.0            # percent points from normalize_dividend_yield_pct()
    asset_type: str = "stock"              # stock | crypto | forex | commodity | etf | bond | cd
    # Price returns % for performance filter (today = 1d, week = 5d, month = 21d, year = 252d)
    return_1d_pct: Optional[float] = None
    return_1w_pct: Optional[float] = None
    return_1m_pct: Optional[float] = None
    return_1y_pct: Optional[float] = None
    # Tactical (short-term tradeability: RVOL, ATR%, liquidity, range)
    tactical_score: float = 0.0           # 0–100
    tactical_tier: str = "—"              # A / B / C / D
    atr_pct: float = 0.0                  # ATR(14) as % of price
    rvol: float = 1.0                   # last vol / 20d avg
    dollar_adv_millions: float = 0.0    # avg dollar volume (millions/day)
    # Quality signals from valuation engine (populated when val_result is available)
    piotroski_score: Optional[int] = None   # 0–8 quality score
    altman_zone: str = "N/A"                # "Safe" / "Grey" / "Distress" / "N/A"
    ev_ebitda: Optional[float] = None       # EV/EBITDA ratio


def _score_insider_activity(insider_df: pd.DataFrame, price_df: pd.DataFrame) -> dict:
    """
    Score a stock's insider activity on a 0-100 scale.

    Scoring weights (research-backed):
    - Net purchases (buys - sells) weighted 35%  [purchases >> sales in predictive power]
    - C-suite / director involvement weighted 25% [Seyhun: officer-directors most predictive]
    - Cluster activity (multiple insiders) weighted 20%  [strongest signal per Lakonishok & Lee]
    - Recency of trades weighted 20%  [Jeng et al: 25% of returns in first 5 days]
    """
    result = {
        "insider_score": 0.0,
        "total_buys": 0,
        "total_sells": 0,
        "net_insider": 0,
        "notable_insiders": "",
        "most_recent_trade": "N/A",
        "price_change_since": 0.0,
    }

    if insider_df is None or insider_df.empty:
        return result

    df = insider_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)

    # Filter to lookback window
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=SCREENER_LOOKBACK_DAYS)
    df = df[df["date"] >= cutoff]
    if df.empty:
        return result

    # Classify buys/sells
    buys = df[df.apply(lambda r: _is_buy(r), axis=1)]
    sells = df[df.apply(lambda r: not _is_buy(r) and
               any(k in str(r.get("transaction_type", "")).lower() for k in ("sale", "sell", "dispos")), axis=1)]

    n_buys = len(buys)
    n_sells = len(sells)
    net = n_buys - n_sells
    result["total_buys"] = n_buys
    result["total_sells"] = n_sells
    result["net_insider"] = net

    # 1. Net purchase score (35%) — sigmoid-scaled
    net_raw = np.clip(net / max(n_buys + n_sells, 1), -1, 1)
    net_score = (net_raw + 1) / 2 * 100  # 0-100, 50 = neutral
    if n_buys > 0 and n_sells == 0:
        net_score = min(100, net_score + 15)  # Pure buying bonus

    # 2. Title importance score (25%) — weight by highest-ranking insider
    all_titles = df["title"].dropna().tolist() + df["insider_name"].dropna().tolist()
    max_title_w = max((_title_weight(t) for t in all_titles), default=0.5)
    title_score = max_title_w * 100

    # Collect notable insider names
    notable = []
    for _, row in df.iterrows():
        name = str(row.get("insider_name", ""))
        title = str(row.get("title", ""))
        tw = _title_weight(title) if title else _title_weight(name)
        if tw >= 0.7 and name and name != "nan" and name != "Officer/Director":
            tag = f"{name}"
            if tag not in notable:
                notable.append(tag)
    result["notable_insiders"] = ", ".join(notable[:4]) if notable else "Various insiders"

    # 3. Cluster score (20%) — unique insiders trading within the window
    unique_insiders = df["insider_name"].dropna().nunique()
    cluster_score = min(100, unique_insiders * 18)  # 6+ insiders = max

    # 4. Recency score (20%) — exponential decay from most recent trade
    most_recent = df["date"].max()
    result["most_recent_trade"] = most_recent.strftime("%Y-%m-%d") if pd.notna(most_recent) else "N/A"
    days_ago = (pd.Timestamp.now() - most_recent).days if pd.notna(most_recent) else 90
    recency_score = max(0, 100 * np.exp(-days_ago / 30))  # Half-life ~30 days

    # Price change since most recent buy cluster
    if price_df is not None and not price_df.empty and not buys.empty:
        recent_buy_date = buys["date"].max()
        future_prices = price_df[price_df.index >= recent_buy_date]
        if len(future_prices) >= 2:
            pct = (future_prices["Close"].iloc[-1] / future_prices["Close"].iloc[0] - 1) * 100
            result["price_change_since"] = round(pct, 2)

    # Combine: 35% net + 25% title + 20% cluster + 20% recency
    combined = (net_score * 0.35 + title_score * 0.25 +
                cluster_score * 0.20 + recency_score * 0.20)
    result["insider_score"] = round(np.clip(combined, 0, 100), 1)

    return result


def _quick_ml_prediction(price_df: pd.DataFrame, insider_df: pd.DataFrame) -> float:
    """
    Run a lightweight ML prediction and return bullish probability (0-100).
    Uses only Gradient Boosting for speed (fastest of our models).
    """
    try:
        feature_df = build_feature_matrix(price_df, insider_df, target_horizon=5)
        feature_cols = [c for c in feature_df.columns if c not in _META_COLS]
        X = feature_df[feature_cols]
        y = feature_df["Target"]

        if len(X) < 30:
            return 50.0  # Not enough data, return neutral

        split = max(20, int(len(X) * 0.8))
        X_train, X_latest = X.iloc[:split], X.iloc[[-1]]
        y_train = y.iloc[:split]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.08,
                subsample=0.8, min_samples_leaf=10, random_state=42)),
        ])
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_latest)[0]
        # prob[1] = probability of class 1 (bullish)
        bullish_pct = prob[1] * 100 if len(prob) > 1 else 50.0
        return round(bullish_pct, 1)
    except Exception as exc:
        logger.debug("Quick ML failed for stock: %s", exc)
        return 50.0


def _classify_signal(combined_score: float) -> str:
    """Map a 0-100 composite score to a signal string."""
    if combined_score >= 82:
        return "STRONG BUY"
    elif combined_score >= 68:
        return "BUY"
    elif combined_score >= 40:
        return "NEUTRAL"
    elif combined_score >= 25:
        return "SELL"
    else:
        return "STRONG SELL"


_ANALYST_SIGNAL_SCORE = {
    "STRONG BUY": 90, "BUY": 78,
    "NEUTRAL": 50, "No analyst rating": 50,
    "SELL": 22, "STRONG SELL": 10,
}
_VALUATION_SCORE = {"Undervalued": 80, "Fair": 50, "Overvalued": 20}


def _composite_signal(
    combined_score: float,
    valuation_verdict: str,
    expert_signal: Optional[str],
) -> str:
    """Blend analyst consensus, ML+insider combined score, and valuation into one signal.

    Weights adapt to data availability:
      analyst + valuation : 35% analyst, 40% combined, 25% valuation
      analyst only        : 50% analyst, 50% combined
      valuation only      : 55% combined, 45% valuation
      neither             : 100% combined
    """
    have_analyst = expert_signal and expert_signal in _ANALYST_SIGNAL_SCORE
    have_valuation = valuation_verdict in _VALUATION_SCORE

    if have_analyst and have_valuation:
        score = (
            0.35 * _ANALYST_SIGNAL_SCORE[expert_signal]
            + 0.40 * combined_score
            + 0.25 * _VALUATION_SCORE[valuation_verdict]
        )
    elif have_analyst:
        score = 0.50 * _ANALYST_SIGNAL_SCORE[expert_signal] + 0.50 * combined_score
    elif have_valuation:
        score = 0.55 * combined_score + 0.45 * _VALUATION_SCORE[valuation_verdict]
    else:
        score = combined_score

    return _classify_signal(score)


import cache as _cache_mod

_VALUATION_CACHE_TTL = 300.0
# Latest composite_verdict per ticker (watchlist LT "Limited" uses this; DATA LIMITED is not cached)
_valuation_verdict_snapshot: Dict[str, str] = {}


class _ValuationCacheShim:
    """Back-compat shim so existing `_valuation_cache[key] = (val, ts)` writes
    land in the shared SQLite cache. Reads return (value, ts) tuples or None.
    TTL is enforced by the cache module itself; ts returned is 'now' since
    cache.get only returns non-expired entries."""

    def get(self, key):
        v = _cache_mod.get("valuation", key)
        return (v, time.time()) if v is not None else None

    def __setitem__(self, key, pair):
        val, _ts = pair
        _cache_mod.set("valuation", key, val, _VALUATION_CACHE_TTL)

    def pop(self, key, default=None):
        _cache_mod.delete("valuation", key)
        return default


_valuation_cache = _ValuationCacheShim()


_SCREENER_CACHE_TTL = 15 * 60  # 15min — rows go stale quickly; see cache.py


def screen_single_stock_fast(ticker: str) -> Optional[dict]:
    """Instant chatbot fetch: fast_info + 5-day momentum score. No ML, no SEC, no valuation."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        fi = t.fast_info
        price = getattr(fi, "last_price", None)
        if not price:
            return None
        # Simple momentum score from 5-day closes (no full history download)
        score = 50.0
        signal = "Neutral"
        try:
            hist = t.history(period="5d", interval="1d")
            if len(hist) >= 2:
                pct = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
                score = round(min(max(50 + pct * 5, 0), 100), 1)
                signal = "Bullish" if score >= 55 else "Bearish" if score <= 45 else "Neutral"
        except Exception:
            pass
        info = getattr(fi, "__dict__", {})
        return {
            "ticker": ticker,
            "company_name": getattr(fi, "display_name", None) or ticker,
            "sector": "N/A",
            "current_price": float(price),
            "combined_score": score,
            "ml_signal": signal,
        }
    except Exception:
        return None


def screen_single_stock(ticker: str, progress_callback=None) -> Optional[ScreenerResult]:
    """
    Analyze one asset (stock, crypto, forex, commodity, ETF, bond, CD) for the screener.
    Returns ScreenerResult or None on failure. Non-equity assets use ML-only score and no insider/valuation.
    """
    _screener_key = ticker.strip().upper()
    _cached_row = _cache_mod.get("screener", _screener_key)
    if _cached_row is not None:
        return _cached_row
    try:
        asset_type = _get_asset_type(ticker)

        # Fetch 1 year of price data (enough for ML + indicators)
        price_df = fetch_stock_data(ticker, period="1y")
        if price_df is None or len(price_df) < 30:
            return None

        # Company/instrument info (Yahoo returns name/sector for many symbols)
        try:
            info = fetch_company_info(ticker)
        except Exception:
            info = {"name": ticker, "sector": "N/A", "industry": "N/A"}

        # Insider data (SEC + Yahoo); empty for non-equity
        insider_df = fetch_all_insider_data(ticker) if asset_type == "stock" else _empty_insider_df()

        # Insider score
        scores = _score_insider_activity(insider_df, price_df)

        # ML prediction — fit ensemble + predict only (skip discarded train_and_evaluate).
        # Cache (direction, confidence) per (ticker, latest-bar-date) and short-circuit
        # the expensive build_feature_matrix call entirely on cache hit.
        try:
            _last_bar = price_df.index[-1].strftime("%Y-%m-%d")
            _ml_key = f"{_screener_key}:{_last_bar}"
            _ml_cached = _cache_mod.get("ml_pred", _ml_key)
            if _ml_cached is not None:
                direction, confidence = _ml_cached
            else:
                feature_df = build_feature_matrix(price_df, insider_df, target_horizon=5)
                _META = MLPipeline._META_COLS
                _feat_cols = [c for c in feature_df.columns if c not in _META]
                _model = build_ensemble(fast=True)
                _model.fit(feature_df[_feat_cols], feature_df["Target"])
                direction, confidence = predict_next(_model, feature_df[_feat_cols])
                _cache_mod.set("ml_pred", _ml_key, (int(direction), float(confidence)), 12 * 3600)
            ml_pct = round(confidence * 100 if direction == 1 else (1.0 - confidence) * 100, 1)
        except Exception:
            ml_pct = 50.0

        # Suspicious flags (equity only)
        flags = analyze_insider_activity(insider_df, price_df) if asset_type == "stock" else []

        # Combined score: identical formula to Overview
        combined = round(np.clip(ml_pct, 0, 100), 1)

        last_price = price_df["Close"].iloc[-1]
        closes = price_df["Close"]
        n = len(closes)

        # Returns % for performance filter (today, week, month, year)
        return_1d_pct: Optional[float] = None
        return_1w_pct: Optional[float] = None
        return_1m_pct: Optional[float] = None
        return_1y_pct: Optional[float] = None
        if n >= 2:
            return_1d_pct = round((float(closes.iloc[-1]) / float(closes.iloc[-2]) - 1) * 100, 2)
        if n >= 6:
            return_1w_pct = round((float(closes.iloc[-1]) / float(closes.iloc[-6]) - 1) * 100, 2)
        if n >= 22:
            return_1m_pct = round((float(closes.iloc[-1]) / float(closes.iloc[-22]) - 1) * 100, 2)
        if n >= 2:
            return_1y_pct = round((float(closes.iloc[-1]) / float(closes.iloc[0]) - 1) * 100, 2)

        # Trade frequency (volume) metrics
        vol_metrics = _compute_trade_frequency(price_df)

        # Valuation (fair value + verdict) for screener row; only for stocks
        fair_value: Optional[float] = None
        valuation_verdict = "N/A"
        if asset_type == "stock":
            cache_key = ticker.strip().upper()
            now_v = time.time()
            cached = _valuation_cache.get(cache_key)
            val_result = None
            if cached and (now_v - cached[1]) < _VALUATION_CACHE_TTL:
                val_result = cached[0]
            if val_result is None:
                try:
                    val_result = run_valuation(
                        ticker, info,
                        current_price_override=float(last_price),
                    )
                    _vver = getattr(val_result, "composite_verdict", "") or ""
                    if val_result is not None and _vver not in (
                        "DATA LIMITED",
                        "INSUFFICIENT DATA",
                    ):
                        _valuation_cache[cache_key] = (val_result, now_v)
                except Exception as val_exc:
                    logger.debug("Screener valuation skip %s: %s", ticker, val_exc)
                    val_result = None
            if val_result is not None:
                _valuation_verdict_snapshot[cache_key] = val_result.composite_verdict
            else:
                _valuation_verdict_snapshot.pop(cache_key, None)
            if val_result and val_result.composite_fair_value is not None:
                fair_value = val_result.composite_fair_value
                curr = val_result.current_price
                fv = val_result.composite_fair_value
                if curr > 0 and fv > 0:
                    if curr < fv * 0.90:
                        valuation_verdict = "Undervalued"
                    elif curr > fv * 1.10:
                        valuation_verdict = "Overvalued"
                    else:
                        valuation_verdict = "Fair"

        # Extract quality signals from val_result for ranking
        piotroski_score: Optional[int] = None
        altman_zone: str = "N/A"
        ev_ebitda_ratio: Optional[float] = None
        if val_result is not None:
            piotroski_score = getattr(val_result, "piotroski_score", None)
            altman_zone = getattr(val_result, "altman_zone", None) or "N/A"
            ev_ebitda_ratio = getattr(val_result, "ev_ebitda", None)

        # Short-term fair value (10-day average) for screener column + filter
        short_term_fv: Optional[float] = None
        short_term_verdict = "N/A"
        st = _short_term_fair_value(price_df, window=10)
        if st.get("ok"):
            short_term_fv = st["short_term_fv"]
            short_term_verdict = st["verdict"]  # Above / Near / Below short-term average
        elif st.get("verdict"):
            short_term_verdict = st["verdict"]  # e.g. "Need at least 10 days of data"

        st_prem = st.get("premium_pct") if st.get("ok") else None
        tac = compute_tactical_metrics(
            price_df,
            float(last_price),
            short_term_premium_pct=st_prem,
            volume_trend=vol_metrics.get("trend", "—"),
            adv=vol_metrics.get("adv", 0.0),
        )

        # Composite signal: blends analyst consensus, ML+insider score, and valuation
        expert_signal: Optional[str] = None
        if asset_type == "stock":
            expert_signal, _ = _get_data_fetcher().fetch_analyst_signal(ticker)
        signal_display = _composite_signal(combined, valuation_verdict, expert_signal)

        _result = ScreenerResult(
            ticker=ticker,
            company_name=info.get("name", ticker),
            sector=info.get("sector", "N/A"),
            industry=info.get("industry", "N/A"),
            last_price=round(last_price, 2),
            insider_score=scores["insider_score"],
            ml_bullish_pct=ml_pct,
            combined_score=combined,
            total_buys=scores["total_buys"],
            total_sells=scores["total_sells"],
            net_insider=scores["net_insider"],
            notable_insiders=scores["notable_insiders"],
            most_recent_trade=scores["most_recent_trade"],
            price_change_since=scores["price_change_since"],
            signal=signal_display,
            flags=len(flags),
            trade_frequency_adv=vol_metrics["adv"],
            trade_frequency_label=vol_metrics["level"],
            volume_trend=vol_metrics["trend"],
            fair_value=fair_value,
            valuation_verdict=valuation_verdict,
            short_term_fv=short_term_fv,
            short_term_verdict=short_term_verdict,
            dividend_yield=float(info.get("dividend_yield") or 0),
            asset_type=asset_type,
            return_1d_pct=return_1d_pct,
            return_1w_pct=return_1w_pct,
            return_1m_pct=return_1m_pct,
            return_1y_pct=return_1y_pct,
            tactical_score=tac.get("tactical_score", 0.0),
            tactical_tier=tac.get("tactical_tier", "—"),
            atr_pct=tac.get("atr_pct", 0.0),
            rvol=tac.get("rvol", 1.0),
            dollar_adv_millions=tac.get("dollar_adv_millions", 0.0),
            piotroski_score=piotroski_score,
            altman_zone=altman_zone,
            ev_ebitda=ev_ebitda_ratio,
        )
        _cache_mod.set("screener", _screener_key, _result, _SCREENER_CACHE_TTL)
        return _result
    except Exception as exc:
        logger.warning("Screener failed for %s: %s", ticker, exc)
        return None



# -- Top Movers: fetch biggest % gainers/losers for today -----------------------
_MOVERS_SP500 = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "UNH",
    "XOM", "V", "LLY", "AVGO", "JNJ", "MA", "PG", "HD", "MRK", "COST",
    "ABBV", "CVX", "CRM", "BAC", "NFLX", "AMD", "PEP", "KO", "TMO", "WMT",
    "DIS", "ADBE", "CSCO", "ACN", "MCD", "ABT", "DHR", "LIN", "INTC", "NEE",
    "WFC", "TXN", "PM", "QCOM", "UNP", "IBM", "CAT", "GE", "RTX", "GS",
]

# Smaller / lower-priced stocks popular for big intraday moves
_MOVERS_EXTENDED = [
    "F", "AAL", "CCL", "SNAP", "SOFI", "RIVN", "LCID", "PLTR", "NIO", "XPEV",
    "SIRI", "NOK", "BB", "PLUG", "FCEL", "VALE", "GOLD", "CLF", "X", "MT",
    "MARA", "RIOT", "CLSK", "HUT", "BITF", "CIFR", "CORZ", "IREN", "BTDR", "WULF",
    "AMC", "GME", "BBBY", "SPCE", "NKLA", "WKHS", "RIDE", "GOEV", "IDEX", "ILUS",
    "DKNG", "PENN", "CZAR", "CHPT", "BLNK", "EVGO", "NEVI", "PTRA", "HYLN", "DFLI",
    "PINS", "RDDT", "HOOD", "OPEN", "OPENDOOR", "UWMC", "RKT", "CLOV", "WISH", "SKLZ",
    "SWN", "RIG", "TELL", "NOG", "CRK", "AR", "SD", "OAS", "WLL", "FANG",
    "SNDL", "TLRY", "CGC", "ACB", "APHA", "OGI", "CRON", "HEXO", "CURLF", "GTBIF",
]


def _fetch_price_jumps(min_chg_pct=15.0, min_price=0.10, max_price=35.0):
    """Fetch all US stocks with a 1-day jump >= min_chg_pct via NASDAQ API.

    Single HTTP request covering 7000+ stocks. Returns (results, error_str).
    Each result: {ticker, company, price, chg_pct, volume, sector}
    """
    try:
        import requests as _req
        resp = _req.get(
            "https://api.nasdaq.com/api/screener/stocks",
            params={"tableonly": "true", "limit": 25, "offset": 0, "download": "true"},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            timeout=15,
        )
        resp.raise_for_status()
        rows = resp.json()["data"]["rows"]
        results = []
        for row in rows:
            try:
                price   = float(row.get("lastsale", "").replace("$", "").strip())
                chg_pct = float(row.get("pctchange", "").replace("%", "").strip())
                vol_str = row.get("volume", "0").replace(",", "").strip()
                volume  = int(vol_str) if vol_str.isdigit() else 0
                if price < min_price or price > max_price:
                    continue
                if chg_pct < min_chg_pct:
                    continue
                results.append({
                    "ticker":  row.get("symbol", ""),
                    "company": row.get("name", ""),
                    "price":   price,
                    "chg_pct": chg_pct,
                    "volume":  volume,
                    "sector":  row.get("sector", ""),
                })
            except (ValueError, TypeError):
                continue
        results.sort(key=lambda x: x["chg_pct"], reverse=True)
        return results, None
    except Exception as exc:
        return [], str(exc)


def _fetch_movers(universe="S&P 500 Large Cap", top_n=10, max_price=None):
    """Fetch today's top gainers and losers.

    Uses yfinance fast_info with 20 parallel threads (~4s for 50 tickers).
    Returns (gainers, losers, error_str).
    """
    import json as _json
    import os as _os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if universe == "Watchlist":
        wl_path = _os.path.join(_os.path.dirname(__file__), "watchlist.json")
        try:
            with open(wl_path) as fh:
                data = _json.load(fh)
            tickers = [item["ticker"] for item in data.get("items", []) if item.get("ticker")]
        except Exception:
            tickers = list(_MOVERS_SP500)
    elif universe == "Small/Mid Cap":
        tickers = list(_MOVERS_EXTENDED)
    else:
        tickers = list(_MOVERS_SP500)

    if not tickers:
        return [], [], "No tickers in universe"

    try:
        import yfinance as yf

        def _fetch_one(t):
            try:
                tk_obj = yf.Ticker(t)
                fi = tk_obj.fast_info
                price = getattr(fi, "last_price", None)
                prev = getattr(fi, "previous_close", None)
                if not price or not prev or prev == 0:
                    return None
                try:
                    sector = tk_obj.info.get("sector", "") or ""
                except Exception:
                    sector = ""
                return {
                    "ticker": t,
                    "company": "",
                    "price": float(price),
                    "chg_pct": (float(price) / float(prev) - 1) * 100,
                    "volume": int(getattr(fi, "three_month_average_volume", 0) or 0),
                    "sector": sector,
                }
            except Exception:
                return None

        results = []
        with ThreadPoolExecutor(max_workers=20) as ex:
            for r in as_completed({ex.submit(_fetch_one, t): t for t in tickers}):
                val = r.result()
                if val:
                    results.append(val)

        if not results:
            return [], [], "No data returned"

        if max_price is not None:
            results = [r for r in results if r["price"] <= max_price]

        results.sort(key=lambda x: x["chg_pct"], reverse=True)
        return results[:top_n], list(reversed(results[-top_n:])), None

    except Exception as exc:
        return [], [], str(exc)


# Screener: auto “top picks” row (subset of index universe — full scan would be too slow)
LAUNCH_REC_POOL_SIZE = 40
LAUNCH_REC_TOP_N = 20
LAUNCH_REC_REFRESH_MS = 600_000  # 10 minutes
# Watchlist: background refresh of fundamentals / tactical snapshot (not live $ — that uses _live_prices)
WATCHLIST_METRICS_REFRESH_MS = 300_000  # 5 minutes
WATCHLIST_METRICS_FIRST_DELAY_MS = 8_000


def _launch_pick_score(r: ScreenerResult) -> float:
    """
    Higher = better for ranking launch recommendations (blended model).

    Scoring components:
      base       — combined ML + insider score (0-100)
      tac        — tactical momentum bonus (0-100, weight 0.12)
      val bonus  — valuation discount/premium adjustment
      sig bonus  — analyst signal adjustment
      ml bonus   — ML bullish probability above/below neutral
      ins bonus  — insider activity above/below neutral
      quality    — Piotroski F-Score adjustment (quality filter)
      safety     — Altman Z-Score penalty (distress filter)
    """
    tac = float(getattr(r, "tactical_score", 0) or 0)
    base = float(r.combined_score or 0)
    bonus = 0.0

    # ── Valuation adjustment ──────────────────────────────────────────────
    val = (r.valuation_verdict or "").strip()
    if val == "Undervalued":
        bonus += 8.0
    elif val == "Fair":
        bonus += 2.0
    elif val == "Overvalued":
        bonus -= 6.0

    # ── Signal adjustment ─────────────────────────────────────────────────
    sig = (r.signal or "").strip()
    if "STRONG BUY" in sig:
        bonus += 6.0
    elif sig == "BUY":
        bonus += 4.0
    elif "STRONG SELL" in sig or sig == "STRONG SELL":
        bonus -= 8.0
    elif "SELL" in sig:
        bonus -= 4.0

    # ── Piotroski quality adjustment (Piotroski 2000) ─────────────────────
    piotroski = getattr(r, "piotroski_score", None)
    if piotroski is not None:
        if piotroski >= 7:
            bonus += 6.0    # high quality — strong signal
        elif piotroski >= 5:
            bonus += 2.0    # decent quality
        elif piotroski <= 2:
            bonus -= 8.0    # poor quality — penalise hard
        elif piotroski <= 3:
            bonus -= 4.0    # below average

    # ── Altman Z-Score distress penalty (Altman 1968) ─────────────────────
    altman = (getattr(r, "altman_zone", None) or "").strip()
    if altman == "Distress":
        bonus -= 15.0   # hard penalty — potential bankruptcy
    elif altman == "Grey":
        bonus -= 5.0    # elevated risk

    ml = float(getattr(r, "ml_bullish_pct", 50) or 50)
    ins = float(getattr(r, "insider_score", 50) or 50)
    return base + tac * 0.12 + bonus + (ml - 50.0) * 0.08 + (ins - 50.0) * 0.06


def _recommended_action_for_pick(r: ScreenerResult) -> str:
    """Short suggested action for launch picks (educational, not advice)."""
    sig = (r.signal or "").strip()
    val = (r.valuation_verdict or "").strip()
    tac = float(getattr(r, "tactical_score", 0) or 0)
    rvol = float(getattr(r, "rvol", 1.0) or 1.0)
    if sig in ("STRONG BUY", "BUY") and val == "Undervalued" and tac >= 55:
        return "Research long — value + setup"
    if sig in ("STRONG BUY", "BUY") and tac >= 56 and rvol >= 1.15:
        return "Tactical long — momentum (Tac = activity, not direction)"
    if sig in ("STRONG BUY", "BUY"):
        return "Cautious long — composite bullish; confirm vs news & horizon"
    if val == "Undervalued" and sig == "NEUTRAL":
        return "Value watchlist"
    if sig in ("SELL", "STRONG SELL") and tac >= 50:
        return "Avoid / fade bounce risk (weak composite but hot tape — not a buy)"
    if sig in ("SELL", "STRONG SELL"):
        return "Avoid / trim bias"
    if tac >= 58:
        return "Tradeable setup — size risk (Tac high = liquid/volatile, not bull/bear)"
    return "Watch / no edge"


def _filter_screener_results_by_action(results: list, action_tab: str) -> list:
    """Filter screener results by action tab (analyst signal only)."""
    if not results or not action_tab or action_tab == "All":
        return list(results)
    if action_tab == "Buy":
        return [r for r in results if r.signal in ("STRONG BUY", "BUY")]
    if action_tab == "Short":
        return [r for r in results if r.signal in ("SELL", "STRONG SELL")]
    if action_tab == "Mixed/Unknown":
        return [r for r in results if r.signal == "NEUTRAL"]
    return list(results)


def _filter_screener_results_by_dashboard_verdict(
    results: list, verdict_tab: str, cache: dict
) -> list:
    """Filter by dashboard action verdict (from full analysis). cache: ticker -> BUY | SHORT | IGNORE. Rows with no cached verdict only pass when verdict_tab is All."""
    if not results or not verdict_tab or verdict_tab == "All":
        return list(results)
    if not cache:
        return list(results)
    verdict_tab = (verdict_tab or "All").strip()
    if verdict_tab == "Buy":
        return [r for r in results if cache.get((r.ticker or "").strip()) == "BUY"]
    if verdict_tab == "Short":
        return [r for r in results if cache.get((r.ticker or "").strip()) == "SHORT"]
    if verdict_tab == "Mixed/Unknown":
        return [r for r in results if cache.get((r.ticker or "").strip()) == "IGNORE"]
    return list(results)


def _filter_screener_results_by_fair_value(results: list, fv_filter: str) -> list:
    """Filter screener results by fair value verdict: No filter / Undervalued only / Overvalued only / Fair value only."""
    if not results or not fv_filter or fv_filter == "No filter":
        return list(results)
    fv_filter = fv_filter.strip()
    if fv_filter == "Undervalued only":
        return [r for r in results if (r.valuation_verdict or "").strip() == "Undervalued"]
    if fv_filter == "Overvalued only":
        return [r for r in results if (r.valuation_verdict or "").strip() == "Overvalued"]
    if fv_filter == "Fair value only":
        return [r for r in results if (r.valuation_verdict or "").strip() == "Fair"]
    return list(results)


def _filter_screener_results_by_tactical_tier(results: list, tac_filter: str) -> list:
    """Filter by tactical tier / score: No filter / A-tier only / B+ only / Movers (60+ score)."""
    if not results or not tac_filter or tac_filter == "No filter":
        return list(results)
    tac_filter = tac_filter.strip()
    if tac_filter == "A-tier only":
        return [r for r in results if getattr(r, "tactical_tier", "") == "A"]
    if tac_filter == "B+ only":
        return [r for r in results if getattr(r, "tactical_tier", "") in ("A", "B")]
    if tac_filter == "Movers (score ≥60)":
        return [r for r in results if getattr(r, "tactical_score", 0) >= 60]
    return list(results)


def _filter_screener_results_by_short_term_fair_value(results: list, st_filter: str) -> list:
    """Filter screener results by short-term (10d avg) verdict: No filter / Below 10d avg only / Near 10d avg only / Above 10d avg only."""
    if not results or not st_filter or st_filter == "No filter":
        return list(results)
    st_filter = st_filter.strip()
    want = {
        "Below 10d avg only": "Below short-term average",
        "Near 10d avg only": "Near short-term average",
        "Above 10d avg only": "Above short-term average",
    }.get(st_filter)
    if want is None:
        return list(results)
    return [r for r in results if (getattr(r, "short_term_verdict", "") or "").strip() == want]


# Neutral band for performance filter: within ±0.3% counts as neutral
_PERFORMANCE_NEUTRAL_THRESHOLD_PCT = 0.3


def _filter_screener_results_by_volume_trend(results: list, trend_filter: str) -> list:
    """Filter screener results by trade frequency trend: No filter / Rising / Falling / No change."""
    if not results or not trend_filter or trend_filter == "No filter":
        return list(results)
    trend_filter = trend_filter.strip()
    # Map UI labels to ScreenerResult.volume_trend values ("Up", "Down", "Flat")
    want = {"Rising": "Up", "Falling": "Down", "No change": "Flat"}.get(trend_filter)
    if want is None:
        return list(results)
    return [r for r in results if (r.volume_trend or "—").strip() == want]


def _filter_screener_results_by_index(
    results: list,
    show_all_three: bool,
    show_dow: bool,
    show_sp500: bool,
    show_nasdaq: bool,
) -> list:
    """Filter screener results by stock index. When Show all three is checked: only stocks in Dow, S&P 500, or Nasdaq. Else: Dow / S&P 500 / Nasdaq (any combination)."""
    if not results:
        return []
    allowed = set()
    if show_all_three:
        # Show only tickers that are in at least one of the three indexes
        allowed |= {t.upper() for t in DOW_JONES_30}
        allowed |= {t.upper() if isinstance(t, str) else t for t in SP_500_TICKERS}
        allowed |= {t.upper() for t in NASDAQ_100}
    else:
        if not show_dow and not show_sp500 and not show_nasdaq:
            return list(results)
        if show_dow:
            allowed |= {t.upper() for t in DOW_JONES_30}
        if show_sp500:
            allowed |= {t.upper() if isinstance(t, str) else t for t in SP_500_TICKERS}
        if show_nasdaq:
            allowed |= {t.upper() for t in NASDAQ_100}
    if not allowed:
        return list(results)
    return [r for r in results if (r.ticker or "").strip().upper() in allowed]


def _filter_screener_results_by_performance(
    results: list, performance: str, timeframe: str
) -> list:
    """Filter by performance (Up / Down / Neutral) over timeframe (Today / Week / Month / Year). No filter when Over is No filter."""
    if not results or not performance or performance == "No filter":
        return list(results)
    if not timeframe or (timeframe or "").strip() == "No filter":
        return list(results)
    performance = performance.strip()
    timeframe = (timeframe or "Today").strip()
    # Map timeframe to attribute
    attr = {"Today": "return_1d_pct", "Week": "return_1w_pct", "Month": "return_1m_pct", "Year": "return_1y_pct"}.get(timeframe, "return_1d_pct")
    lo, hi = -_PERFORMANCE_NEUTRAL_THRESHOLD_PCT, _PERFORMANCE_NEUTRAL_THRESHOLD_PCT
    out = []
    for r in results:
        val = getattr(r, attr, None)
        if val is None:
            continue
        if performance == "Up" and val > hi:
            out.append(r)
        elif performance == "Down" and val < lo:
            out.append(r)
        elif performance == "Neutral" and lo <= val <= hi:
            out.append(r)
    return out


def _filter_screener_results_by_asset_type(results: list, type_tab: str) -> list:
    """Filter screener results by asset type tab: All / Stocks / Crypto / Forex / etc."""
    if not results or not type_tab or type_tab == "All":
        return list(results)
    type_lower = type_tab.lower()
    if type_lower == "stocks":
        return [r for r in results if r.asset_type == "stock"]
    if type_lower == "crypto":
        return [r for r in results if r.asset_type == "crypto"]
    if type_lower == "forex":
        return [r for r in results if r.asset_type == "forex"]
    if type_lower == "commodities":
        return [r for r in results if r.asset_type == "commodity"]
    if type_lower == "etfs":
        return [r for r in results if r.asset_type == "etf"]
    if type_lower == "bonds":
        return [r for r in results if r.asset_type == "bond"]
    if type_lower == "cds":
        return [r for r in results if r.asset_type == "cd"]
    return list(results)


def _filter_screener_results(results: list, filter_name: str) -> list:
    """Filter screener results by strategy: long/short term safe/risky, fast/slow, dividend, short-term momentum, or None."""
    if not results or filter_name == "None" or not filter_name:
        return list(results)
    out = []
    for r in results:
        val = (r.valuation_verdict or "").strip()
        signal = (r.signal or "").strip()
        vol_trend = (r.volume_trend or "—").strip()
        vol_label = (r.trade_frequency_label or "—").strip()
        is_buy = signal in ("STRONG BUY", "BUY")
        is_undervalued = val == "Undervalued"
        is_undervalued_fair = val in ("Undervalued", "Fair")
        is_overvalued = val in ("Overvalued", "N/A") or not is_undervalued_fair
        high_vol = vol_label == "High" or vol_trend == "Up"
        rising_freq = vol_trend == "Up"
        low_vol = vol_label in ("Low", "Medium") or vol_trend in ("Flat", "Down", "—")

        if filter_name == "Long term safe":
            if is_undervalued_fair and is_buy and (vol_trend in ("Flat", "—") or not high_vol):
                out.append(r)
        elif filter_name == "Short term safe":
            if is_undervalued_fair and is_buy and (vol_trend == "Up" or vol_label == "High"):
                out.append(r)
        elif filter_name == "Long term risky":
            if is_overvalued and is_buy:
                out.append(r)
        elif filter_name == "Short term risky":
            if is_buy and vol_trend == "Up" and (is_overvalued or vol_label == "High"):
                out.append(r)
        elif filter_name == "Fast":
            if vol_trend == "Up" and vol_label == "High":
                out.append(r)
        elif filter_name == "Slow":
            if low_vol:
                out.append(r)
        elif filter_name == "Dividend focused":
            dy = float(getattr(r, "dividend_yield", 0) or 0)
            # Percent points (e.g. 1.03) or legacy decimal yield in (0,1)
            if dy >= 1.0 or (0 < dy < 1 and dy >= 0.02):
                out.append(r)
        elif filter_name == "Short-term momentum":
            # Tactical quality + underpriced + participation (not just fair value vs 10d)
            tac = getattr(r, "tactical_score", 0) or 0
            rvol = getattr(r, "rvol", 1.0) or 1.0
            atrp = getattr(r, "atr_pct", 0) or 0
            dadv = getattr(r, "dollar_adv_millions", 0) or 0
            if tac < 52:
                continue
            if rvol < 1.1:
                continue
            if atrp < 0.6:
                continue
            if dadv < 0.5:
                continue
            if not is_undervalued:
                continue
            if not (rising_freq or vol_label == "High"):
                continue
            if not is_buy:
                continue
            ret_1m = getattr(r, "return_1m_pct", None)
            ret_1w = getattr(r, "return_1w_pct", None)
            ml = getattr(r, "ml_bullish_pct", 50) or 50
            net_ins = getattr(r, "net_insider", -1)
            ins_score = getattr(r, "insider_score", 0) or 0
            not_crashed = ret_1m is None or ret_1m >= -20.0
            bullish_tilt = (
                ml >= 48
                or net_ins >= 0
                or ins_score >= 45
                or (ret_1m is not None and ret_1m >= -5.0)
                or (ret_1w is not None and ret_1w >= -8.0)
            )
            if not_crashed and bullish_tilt:
                out.append(r)
        elif filter_name == "Tactical movers":
            # High RVOL + meaningful ATR% + liquidity — assets with room to move and real activity
            tac = getattr(r, "tactical_score", 0) or 0
            rvol = getattr(r, "rvol", 1.0) or 1.0
            atrp = getattr(r, "atr_pct", 0) or 0
            dadv = getattr(r, "dollar_adv_millions", 0) or 0
            if tac < 58:
                continue
            if rvol < 1.15:
                continue
            if atrp < 0.8:
                continue
            if dadv < 1.0:
                continue
            out.append(r)
        elif filter_name == "Momentum penny (Sykes-style)":
            # Low-priced + momentum + tape participation (public themes, not any course).
            if (r.asset_type or "stock") != "stock":
                continue
            lp = float(r.last_price or 0)
            if lp < 0.25 or lp > 12.0:
                continue
            tac = getattr(r, "tactical_score", 0) or 0
            rvol = getattr(r, "rvol", 1.0) or 1.0
            atrp = getattr(r, "atr_pct", 0) or 0
            dadv = getattr(r, "dollar_adv_millions", 0) or 0
            d1 = getattr(r, "return_1d_pct", None)
            w1 = getattr(r, "return_1w_pct", None)
            mom_ok = (d1 is not None and d1 >= 0.7) or (w1 is not None and w1 >= 2.0)
            if not mom_ok:
                continue
            if tac < 50:
                continue
            if rvol < 1.12:
                continue
            if atrp < 0.35:
                continue
            if dadv < 0.25:
                continue
            out.append(r)
        else:
            out.append(r)
    return out


def _sort_sykes_style(results: list) -> list:
    """Sort penny-momentum filter: day % move, then tactical score."""
    def key(r):
        d1 = getattr(r, "return_1d_pct", None)
        w1 = getattr(r, "return_1w_pct", None)
        mom = max(d1 or 0.0, (w1 or 0.0) / 4.0)
        tac = getattr(r, "tactical_score", 0) or 0
        return (-mom, -tac, -getattr(r, "combined_score", 0))
    return sorted(results, key=key)


def _sort_short_term_momentum(results: list) -> list:
    """Sort Short-term momentum: signal, volume, undervalued, tactical score, combined score."""
    _SG = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
    def key(r):
        sg = _SG.get(getattr(r, "signal", "NEUTRAL"), 2)
        rising = 0 if (getattr(r, "volume_trend", "") or "").strip() == "Up" else 1
        und = 0 if (getattr(r, "valuation_verdict", "") or "").strip() == "Undervalued" else 1
        tac = -(getattr(r, "tactical_score", 0) or 0)
        return (sg, rising, und, tac, -getattr(r, "combined_score", 0))
    return sorted(results, key=key)


# ║  Dashboard, Charts, Insider Intel, Model Results                   ║
# ╚════════════════════════════════════════════════════════════════════╝

BG = "#0f1117"
BG_CARD = "#1a1d27"
BG_CARD_ALT = "#1e2231"
BG_CARD_BORDER = "#2d3040"
BG_SECTION = "#141720"
FG = "#e6e6e6"
ACCENT = "#00d4aa"
RED_C = "#ff4757"
ORANGE_C = "#ffa502"
GREEN_C = "#00d4aa"
BLUE_C = "#3d5afe"
PURPLE_C = "#a55eea"
DIM = "#8892b0"
FONT = ("Segoe UI", 10)
FONT_H1 = ("Segoe UI", 18, "bold")
FONT_H2 = ("Segoe UI", 13, "bold")
FONT_H3 = ("Segoe UI", 11, "bold")
FONT_SM = ("Segoe UI", 9)
FONT_XS = ("Segoe UI", 8)
FONT_MONO = ("Consolas", 10)
PRICE_JUMP_THRESHOLD_PCT = 15.0  # % 1-day change that triggers the price-jump alert badge
FONT_MONO_SM = ("Consolas", 9)


class _Tooltip:
    """Dark-themed hover tooltip for any Tkinter widget."""
    def __init__(self, widget, text):
        self._widget = widget
        self._text = text
        self._win = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _show(self, event=None):
        if self._win:
            return
        x = self._widget.winfo_rootx() + 20
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 4
        self._win = tw = tk.Toplevel(self._widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=self._text, font=FONT_XS, bg=BG_CARD, fg=FG,
                 relief="flat", padx=8, pady=5, wraplength=340,
                 justify="left", bd=1, highlightthickness=1,
                 highlightbackground=BG_CARD_BORDER).pack()

    def _hide(self, event=None):
        if self._win:
            self._win.destroy()
            self._win = None


def _tip(widget, text):
    """Attach a hover tooltip to widget. Returns widget for chaining."""
    _Tooltip(widget, text)
    return widget


def _make_card(parent, title=None, title_fg=None, padx=16, pady=12,
               border_color=BG_CARD_BORDER, bg=BG_CARD, fill="x",
               expand=False, margin_x=12, margin_y=4, side="top"):
    """Create a bordered card frame with optional title header.
    Returns (outer_frame, content_frame) — pack widgets into content_frame."""
    outer = tk.Frame(parent, bg=border_color, bd=0)
    outer.pack(fill=fill, expand=expand, padx=margin_x, pady=margin_y, side=side)

    inner = tk.Frame(outer, bg=bg, padx=padx, pady=pady)
    inner.pack(fill="both", expand=True, padx=1, pady=1)

    if title:
        hdr = tk.Frame(inner, bg=bg)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(hdr, text=title, font=FONT_H3,
                 bg=bg, fg=title_fg or ACCENT).pack(side="left")
        # Thin separator line under header
        sep = tk.Frame(inner, bg=border_color, height=1)
        sep.pack(fill="x", pady=(0, 8))

    return outer, inner


def _make_stat_box(parent, value, label, color=FG, bg=BG_CARD,
                   border_color=BG_CARD_BORDER, width=None, value_font=None):
    """Create an individual stat box with border, value, and label."""
    outer = tk.Frame(parent, bg=border_color)
    outer.pack(side="left", fill="both", expand=True, padx=3, pady=2)

    inner = tk.Frame(outer, bg=bg, padx=14, pady=10)
    inner.pack(fill="both", expand=True, padx=1, pady=1)

    font = value_font if value_font is not None else FONT_H2
    val_lbl = tk.Label(inner, text=value, font=font, bg=bg, fg=color)
    val_lbl.pack()
    lbl = tk.Label(inner, text=label, font=FONT_XS, bg=bg, fg=DIM)
    lbl.pack(pady=(2, 0))

    return outer, val_lbl, lbl


# ╔════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4C — NEWS & ANALYSIS ENGINE                              ║
# ║  Fetches current news and generates bull/bear narratives           ║
# ╚════════════════════════════════════════════════════════════════════╝

import xml.etree.ElementTree as ET
import re
import html as html_mod


def fetch_news_impl(ticker: str, company_name: str = "") -> List[dict]:
    """
    Fetch recent news from multiple free sources (implementation).
    Returns list of {title, source, link, published, summary}.
    """
    news_items: List[dict] = []

    # ── Source 1: Yahoo Finance via yfinance ──────────────────────────
    try:
        stock = yf.Ticker(ticker)
        yf_news = stock.news or []
        for item in yf_news[:8]:
            content = item.get("content", item) if isinstance(item, dict) else item
            if isinstance(content, dict):
                title = content.get("title", "")
                pub = content.get("pubDate", content.get("providerPublishTime", ""))
                provider = content.get("provider", {})
                source = provider.get("displayName", "Yahoo Finance") if isinstance(provider, dict) else str(provider)
                link = content.get("canonicalUrl", content.get("link", ""))
                if isinstance(link, dict):
                    link = link.get("url", "")
                summary = content.get("summary", content.get("description", ""))
            else:
                continue

            if isinstance(pub, (int, float)):
                try:
                    pub = dt.datetime.fromtimestamp(pub).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pub = str(pub)

            if title:
                news_items.append({
                    "title": html_mod.unescape(str(title)),
                    "source": source,
                    "link": str(link),
                    "published": str(pub),
                    "summary": html_mod.unescape(str(summary)[:500]) if summary else "",
                })
    except Exception as exc:
        logger.debug("YF news fetch failed for %s: %s", ticker, exc)

    # ── Source 2: Google News RSS ────────────────────────────────────
    search_terms = [ticker]
    if company_name and company_name != ticker:
        # Use short company name (first word or two)
        short_name = " ".join(company_name.replace(",", "").split()[:2])
        search_terms.append(f"{short_name} stock")

    for term in search_terms[:2]:
        if len(news_items) >= 12:
            break
        try:
            rss_url = (f"https://news.google.com/rss/search?"
                       f"q={term}+stock+market&hl=en-US&gl=US&ceid=US:en")
            resp = requests.get(rss_url, timeout=7,
                                headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item")[:6]:
                    title = item.findtext("title", "")
                    source = item.findtext("source", "Google News")
                    link = item.findtext("link", "")
                    pub = item.findtext("pubDate", "")
                    desc = item.findtext("description", "")
                    # Clean HTML from description
                    desc_clean = re.sub(r"<[^>]+>", "", str(desc))[:500]

                    if title and not any(n["title"] == title for n in news_items):
                        news_items.append({
                            "title": html_mod.unescape(title),
                            "source": html_mod.unescape(source) if source else "Google News",
                            "link": link or "",
                            "published": pub or "",
                            "summary": html_mod.unescape(desc_clean),
                        })
        except Exception as exc:
            logger.debug("Google News RSS failed for '%s': %s", term, exc)

    # ── Source 3: Finviz (only if still thin — saves latency when Yahoo+RSS already enough)
    if len(news_items) < 10:
        try:
            finviz_url = f"https://finviz.com/quote.ashx?t={ticker}"
            resp = requests.get(finviz_url, timeout=6,
                                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0)"})
            if resp.status_code == 200:
                rows = re.findall(
                    r'class="tab-link-news"[^>]*>([^<]+)</a>', resp.text)
                dates = re.findall(
                    r'<td[^>]*width="130"[^>]*>([^<]+)</td>', resp.text)
                for i, title in enumerate(rows[:5]):
                    pub = dates[i].strip() if i < len(dates) else ""
                    if title and not any(n["title"] == title for n in news_items):
                        news_items.append({
                            "title": html_mod.unescape(title.strip()),
                            "source": "Finviz",
                            "link": "",
                            "published": pub,
                            "summary": "",
                        })
        except Exception as exc:
            logger.debug("Finviz news fetch failed for %s: %s", ticker, exc)

    _fill_empty_news_summaries_from_google(news_items)

    # Attach sentiment confidence score to each item
    from market_news import _sentiment_confidence as _snc
    for _ni in news_items:
        try:
            _ni["sentiment_confidence"] = _snc(_ni.get("title", ""), _ni.get("summary", ""))
        except Exception:
            _ni["sentiment_confidence"] = "LOW"

    logger.info("Fetched %d news items for %s", len(news_items), ticker)
    return news_items[:20]  # Cap at 20 — enough for sentiment + overview


def fetch_news(ticker: str, company_name: str = "") -> List[dict]:
    """Fetch news for ticker. Uses shared DataFetcher."""
    return _get_data_fetcher().fetch_news(ticker, company_name)


def _investor_stance_for_ticker(ticker: str, pct: float, thesis: str, strategy: str) -> tuple:
    """
    Derive an investor's likely stance on a stock from their portfolio weight and known thesis.
    Returns (stance_label, color).
    """
    combined = (thesis + " " + strategy).lower()
    ticker_l = ticker.lower()

    # Check for explicit short/bearish signals
    short_keywords = ["short", "bearish on", "will be disrupted", "replaced by ai", "declining"]
    for kw in short_keywords:
        if kw in combined and ticker_l in combined:
            return "SHORT SELL — Bearish on this name", RED_C

    # Determine holding conviction from portfolio weight
    if pct >= 10:
        conviction = "HIGH CONVICTION"
        base_color = GREEN_C
    elif pct >= 5:
        conviction = "SIGNIFICANT"
        base_color = GREEN_C
    elif pct >= 1:
        conviction = "MODERATE"
        base_color = ACCENT
    else:
        conviction = "SMALL POSITION"
        base_color = DIM

    # Look for long-term signals in thesis
    long_term_keywords = ["long-term", "long term", "hold", "multi-year", "decade", "infrastructure",
                          "bottleneck", "agi", "superintelligence", "buildout", "years"]
    is_long_term = any(kw in combined for kw in long_term_keywords)

    if is_long_term:
        return f"{conviction} — LONG-TERM HOLD  ({pct:.1f}% of portfolio)", base_color
    else:
        return f"{conviction} — HOLDS LONG  ({pct:.1f}% of portfolio)", base_color


def _simple_sentiment(text: str) -> str:
    """Very basic keyword-based sentiment classification."""
    text_lower = text.lower()
    pos_words = {"upgrade", "beat", "beats", "surpass", "strong", "growth",
                 "rally", "bullish", "gain", "gains", "soar", "soars",
                 "record", "outperform", "buy", "positive", "profit",
                 "revenue growth", "surprise", "upside", "raised",
                 "overweight", "optimistic", "surge", "high", "better",
                 "boost", "expand", "innovation", "breakthrough", "deal",
                 "partnership", "dividend", "buyback", "approve", "fda approval"}
    neg_words = {"downgrade", "miss", "misses", "weak", "decline", "bearish",
                 "drop", "drops", "fall", "falls", "cut", "cuts", "sell",
                 "negative", "loss", "losses", "warning", "risk", "concern",
                 "lawsuit", "investigation", "probe", "recall", "layoff",
                 "layoffs", "restructure", "debt", "default", "bankruptcy",
                 "underperform", "overvalued", "underweight", "lower",
                 "slash", "disappoint", "disappoints", "below", "worst",
                 "crash", "plunge", "scandal", "fraud", "sec probe"}

    pos_count = sum(1 for w in pos_words if w in text_lower)
    neg_count = sum(1 for w in neg_words if w in text_lower)

    if pos_count > neg_count:
        return "POSITIVE"
    elif neg_count > pos_count:
        return "NEGATIVE"
    return "NEUTRAL"


def _news_stance_and_summary(news_items: list) -> tuple:
    """
    Analyze recent news and return (stance, summary).
    stance: "BULLISH" | "BEARISH" | "NEUTRAL"
    summary: One or two sentences describing why (e.g. 'Recent headlines lean positive (earnings beat, upgrades).')
    """
    if not news_items:
        return "NEUTRAL", "No recent headlines to analyze."
    pos_n = sum(1 for n in news_items if _simple_sentiment(
        n["title"] + " " + n.get("summary", "")) == "POSITIVE")
    neg_n = sum(1 for n in news_items if _simple_sentiment(
        n["title"] + " " + n.get("summary", "")) == "NEGATIVE")
    neutral_n = len(news_items) - pos_n - neg_n
    if pos_n > neg_n:
        stance = "BULLISH"
        if pos_n >= len(news_items) * 0.5:
            summary = (
                f"Recent headlines lean positive ({pos_n} bullish vs {neg_n} bearish). "
                "Good news (e.g. earnings beat, upgrades, strong outlook) is outweighing negative items."
            )
        else:
            summary = (
                f"Slightly positive tilt ({pos_n} bullish vs {neg_n} bearish). "
                "News is generally supportive of the stock."
            )
    elif neg_n > pos_n:
        stance = "BEARISH"
        if neg_n >= len(news_items) * 0.5:
            summary = (
                f"Recent headlines lean negative ({neg_n} bearish vs {pos_n} bullish). "
                "Concerns (e.g. misses, downgrades, warnings) are dominating the news."
            )
        else:
            summary = (
                f"Slightly negative tilt ({neg_n} bearish vs {pos_n} bullish). "
                "News is generally cautious or negative on the stock."
            )
    else:
        stance = "NEUTRAL"
        summary = (
            f"Mixed signals ({pos_n} bullish, {neg_n} bearish, {neutral_n} neutral). "
            "No clear news-driven direction; consider other factors."
        )
    return stance, summary


def _suggested_hold_period_from_analyst(analyst_signal: Optional[str]) -> str:
    """Suggested hold period based on analyst rating only (no app opinion)."""
    if not analyst_signal:
        return "Suggested: Reassess in 2–4 weeks (no analyst rating)."
    s = (analyst_signal or "").strip()
    if s in ("STRONG BUY",):
        return "Suggested hold: 6–18 months"
    if s in ("BUY",):
        return "Suggested hold: 3–12 months"
    if s in ("NEUTRAL", "No analyst rating"):
        return "Suggested: Reassess in 2–4 weeks"
    if s in ("SELL",):
        return "Suggested: Reduce exposure; reassess in 2–4 weeks"
    if s in ("STRONG SELL",):
        return "Suggested: Reduce exposure or short duration (weeks)"
    return "Suggested: Reassess in 2–4 weeks"


def _signal_to_action_verdict(signal: str) -> str:
    """Map analyst signal to display: BUY, SHORT, or Mixed/No rating."""
    if not signal:
        return "Mixed signals/Unknown"
    s = (signal or "").strip()
    if s in ("STRONG BUY", "BUY"):
        return "BUY"
    if s in ("SELL", "STRONG SELL"):
        return "SHORT"
    if s == "No analyst rating":
        return "No analyst rating"
    return "Mixed signals/Unknown"


def _holding_period_text(action: str, term: str) -> str:
    """Return recommended time horizon for any verdict: BUY/SHORT holding or short duration, IGNORE reassess. Used for all assets. Every verdict gets a timeline."""
    if action == "IGNORE":
        return "Recommended timeline: Reassess in 2–4 weeks."
    if action not in ("BUY", "SHORT") or not term:
        return ""
    if term == "Long-term":
        if action == "BUY":
            return "Recommended holding period: 6–18 months"
        return "Recommended short duration: 6–18 months (cover within this window)"
    # Short-term
    if action == "BUY":
        return "Recommended holding period: 2 weeks–3 months"
    return "Recommended short duration: 2 weeks–3 months (cover within this window)"


def _action_verdict(
    direction: int,
    confidence: float,
    valuation_undervalued: bool,
    valuation_overvalued: bool,
    news_stance: str,
    conviction: str,
    num_bull_factors: int,
    num_bear_factors: int,
) -> tuple:
    """
    Based on all analysis inputs, return (action, term).
    action: "BUY" | "SHORT" | "IGNORE"
    term: "Long-term" | "Short-term" for BUY/SHORT; "Reassess in 2-4 weeks" for IGNORE.
    Confidence bar is low (0.40) so more stocks get BUY/SHORT; Mixed only when factors are exactly tied.
    """
    strong_conviction = conviction in ("VERY HIGH", "HIGH")
    factor_lead = num_bull_factors - num_bear_factors
    ignore_term = "Reassess in 2-4 weeks"

    # IGNORE only when confidence is very low
    if confidence < 0.40:
        return "IGNORE", ignore_term
    # Strong conflict: ML says buy but news bearish and overvalued (or vice versa for short)
    if direction == 1 and news_stance == "BEARISH" and valuation_overvalued and not strong_conviction:
        return "IGNORE", ignore_term
    if direction == 0 and news_stance == "BULLISH" and valuation_undervalued and not strong_conviction:
        return "IGNORE", ignore_term
    # When bull/bear factors are tied, still follow ML direction (no IGNORE for tie)

    # Base verdict on analysis direction; term on valuation + conviction
    if direction == 1:
        if valuation_undervalued and strong_conviction:
            return "BUY", "Long-term"
        return "BUY", "Short-term"
    else:
        if valuation_overvalued and strong_conviction:
            return "SHORT", "Long-term"
        return "SHORT", "Short-term"


@dataclass(frozen=True)
class RecommendationConfidence:
    """How aligned the app's inputs are with the directional story (not P(profit))."""

    pct: float
    tier: str
    ml_certainty_pct: float
    summary_line: str


def _valuation_data_limited_for_rec(valuation: Any) -> bool:
    if valuation is None:
        return True
    cv = getattr(valuation, "composite_verdict", "") or ""
    return "LIMITED" in cv.upper() or "INSUFFICIENT" in cv.upper()


def compute_recommendation_confidence(
    *,
    ml_direction: int,
    ml_confidence: float,
    news_stance: str,
    valuation_undervalued: bool,
    valuation_overvalued: bool,
    valuation_limited: bool,
    insider_score: float,
    net_insider: int,
    quant_conflicts: Optional[List[str]] = None,
    factor_conviction: str,
) -> RecommendationConfidence:
    """
    Single 0–100% style score for "how confident the program is in its overall read"
    (ML + news + valuation + insiders − conflicts). Distinct from raw ML class probability.
    """
    qc = list(quant_conflicts or [])
    mc = float(np.clip(float(ml_confidence or 0.0), 0.0, 1.0))
    ml_certainty_pct = round(mc * 100.0, 1)

    score = 52.0
    score += (mc - 0.5) * 44.0

    st = (news_stance or "NEUTRAL").strip().upper()
    if st == "NEUTRAL":
        score -= 2.0
    elif (st == "BULLISH" and ml_direction == 1) or (st == "BEARISH" and ml_direction == 0):
        score += 14.0
    elif (st == "BEARISH" and ml_direction == 1) or (st == "BULLISH" and ml_direction == 0):
        score -= 22.0

    if not valuation_limited:
        if ml_direction == 1:
            if valuation_undervalued:
                score += 11.0
            elif valuation_overvalued:
                score -= 12.0
        else:
            if valuation_overvalued:
                score += 11.0
            elif valuation_undervalued:
                score -= 10.0
    else:
        score -= 14.0

    ins = float(insider_score or 0.0)
    net = int(net_insider or 0)
    if ml_direction == 1 and net >= 1 and ins >= 52.0:
        score += 8.0
    elif ml_direction == 0 and net <= -1 and ins <= 48.0:
        score += 8.0
    elif ml_direction == 1 and net <= -2 and ins < 45.0:
        score -= 7.0
    elif ml_direction == 0 and net >= 2 and ins > 58.0:
        score -= 7.0

    n_conf = min(len(qc), 4)
    score -= 11.0 * n_conf

    conv = (factor_conviction or "").upper()
    if "VERY HIGH" in conv:
        score += 6.0
    elif "HIGH" in conv and "VERY" not in conv:
        score += 3.0
    elif "LOW" in conv or "MIXED" in conv:
        score -= 9.0

    pct = float(np.clip(round(score, 1), 6.0, 96.0))
    if pct >= 72.0:
        tier = "HIGH"
    elif pct >= 48.0:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    parts = [
        f"blend of ML certainty ({ml_certainty_pct:.0f}%), news vs model, valuation & insiders",
    ]
    if n_conf:
        parts.append(f"{n_conf} cross-signal warning(s) applied")
    summary_line = " — ".join(parts)
    return RecommendationConfidence(
        pct=pct,
        tier=tier,
        ml_certainty_pct=ml_certainty_pct,
        summary_line=summary_line,
    )


OVERVIEW_SIGNALS_LEGEND = (
    "How to read signals: "
    "Investment confidence = how much ML, news stance, valuation, and insiders agree with each other "
    "(not odds of profit). "
    "ML model certainty = probability the price model put on its chosen bull/bear class only. "
    "Tactical (TAC) = liquidity + volatility + volume activity — tradeability, not up vs down. "
    "News stance = headline scan in this app, separate from Yahoo analyst ratings."
)

SCREENER_SIGNALS_LEGEND = (
    "Recommended picks: Signal = composite (analysts + ML/insider score + simple FV vs price). "
    "Tac = tape quality (RVOL, range, liquidity), not direction. "
    "Suggested action uses Signal + Tac + valuation — not the Overview BUY/SHORT line. "
    "Sort columns with headers (▲/▼)."
)


def _categorize_news(title: str, summary: str = "") -> dict:
    """Categorize a news item by type and estimate its price impact."""
    text = (title + " " + summary).lower()
    categories = []
    impact_weight = 1.0  # 0.5 = low, 1.0 = normal, 2.0 = high

    # --- Earnings / Revenue ---
    if any(w in text for w in ["earnings", "quarterly results", "revenue",
                                "eps", "profit", "income", "q1 ", "q2 ",
                                "q3 ", "q4 ", "fiscal", "quarterly"]):
        categories.append("EARNINGS")
        impact_weight = 2.0
        if any(w in text for w in ["beat", "surpass", "above", "top",
                                    "surprise", "strong"]):
            categories.append("EARNINGS_BEAT")
        elif any(w in text for w in ["miss", "below", "disappoint", "weak",
                                      "short", "decline"]):
            categories.append("EARNINGS_MISS")

    # --- Analyst ratings ---
    if any(w in text for w in ["upgrade", "downgrade", "price target",
                                "rating", "overweight", "underweight",
                                "outperform", "underperform", "analyst",
                                "buy rating", "sell rating", "hold rating"]):
        categories.append("ANALYST")
        impact_weight = max(impact_weight, 1.5)

    # --- Product / Innovation ---
    if any(w in text for w in ["launch", "product", "release", "innovation",
                                "patent", "fda", "approval", "breakthrough",
                                "new model", "ai ", "chip", "technology",
                                "announce", "unveil"]):
        categories.append("PRODUCT")
        impact_weight = max(impact_weight, 1.5)

    # --- M&A / Deals ---
    if any(w in text for w in ["acquire", "acquisition", "merger", "deal",
                                "buyout", "takeover", "partnership",
                                "joint venture", "agreement", "contract"]):
        categories.append("DEAL")
        impact_weight = max(impact_weight, 2.0)

    # --- Legal / Regulatory ---
    if any(w in text for w in ["lawsuit", "sue", "sued", "litigation",
                                "settlement", "investigation", "probe",
                                "sec ", "ftc ", "doj ", "antitrust",
                                "regulatory", "fine", "penalty", "subpoena",
                                "fraud", "scandal", "compliance"]):
        categories.append("LEGAL")
        impact_weight = max(impact_weight, 1.8)

    # --- Macro / Market-wide ---
    if any(w in text for w in ["fed ", "federal reserve", "interest rate",
                                "inflation", "gdp", "recession", "tariff",
                                "trade war", "unemployment", "economic",
                                "treasury", "jobs report", "cpi ", "ppi ",
                                "market crash", "correction", "bear market",
                                "bull market", "stimulus"]):
        categories.append("MACRO")
        impact_weight = max(impact_weight, 1.3)

    # --- Management changes ---
    if any(w in text for w in ["ceo", "cfo", "cto", "executive", "resign",
                                "appoint", "hire", "fired", "leadership",
                                "board", "director", "management change"]):
        categories.append("MANAGEMENT")
        impact_weight = max(impact_weight, 1.6)

    # --- Guidance / Outlook ---
    if any(w in text for w in ["guidance", "outlook", "forecast", "expect",
                                "projection", "raise guidance",
                                "lower guidance", "warn"]):
        categories.append("GUIDANCE")
        impact_weight = max(impact_weight, 1.8)

    # --- Buyback / Dividend ---
    if any(w in text for w in ["buyback", "repurchase", "dividend",
                                "shareholder return", "special dividend"]):
        categories.append("SHAREHOLDER")
        impact_weight = max(impact_weight, 1.4)

    # --- Layoffs / Restructuring ---
    if any(w in text for w in ["layoff", "layoffs", "job cut", "restructure",
                                "restructuring", "downsize", "headcount"]):
        categories.append("RESTRUCTURING")
        impact_weight = max(impact_weight, 1.5)

    if not categories:
        categories.append("GENERAL")

    sentiment = _simple_sentiment(title + " " + summary)

    return {
        "categories": categories,
        "sentiment": sentiment,
        "impact_weight": impact_weight,
    }


def _explain_insider_pattern(insider_df, price_df) -> list:
    """Analyze insider trading patterns and generate human-readable explanations."""
    explanations = []
    if insider_df is None or insider_df.empty:
        return explanations

    now = dt.datetime.now()
    recent = insider_df.copy()
    if "date" in recent.columns:
        recent["date"] = pd.to_datetime(recent["date"], errors="coerce")
        recent = recent.dropna(subset=["date"])
        recent = recent[recent["date"] >= (now - dt.timedelta(days=90))]

    if recent.empty:
        return explanations

    buys = recent[recent.apply(_is_buy, axis=1)]
    sells = recent[~recent.apply(_is_buy, axis=1)]

    buy_val = buys["value"].sum() if "value" in buys.columns and not buys.empty else 0
    sell_val = sells["value"].sum() if "value" in sells.columns and not sells.empty else 0

    # --- Cluster buying detection ---
    if len(buys) >= 3:
        unique_buyers = buys["insider_name"].nunique() if "insider_name" in buys.columns else len(buys)
        if unique_buyers >= 3:
            explanations.append({
                "signal": "STRONG_BULLISH",
                "title": "CLUSTER BUYING DETECTED",
                "detail": (f"{unique_buyers} different insiders purchased shares in the last 90 days. "
                           f"When multiple insiders independently decide to buy, it is the strongest "
                           f"bullish signal in insider trading research. Jeng, Metrick & Zeckhauser found "
                           f"cluster purchases predict average excess returns of +7.5% over 6 months."),
            })

    # --- C-suite buying ---
    csuite_titles = {"ceo", "cfo", "cto", "coo", "president", "chief"}
    if not buys.empty and "title" in buys.columns:
        csuite_buys = buys[buys["title"].str.lower().apply(
            lambda t: any(c in str(t) for c in csuite_titles))]
        if not csuite_buys.empty:
            names = csuite_buys["insider_name"].tolist()[:3]
            val = csuite_buys["value"].sum() if "value" in csuite_buys.columns else 0
            explanations.append({
                "signal": "BULLISH",
                "title": "C-SUITE EXECUTIVE BUYING",
                "detail": (f"{', '.join(str(n) for n in names)} (senior executives) bought "
                           f"${val:,.0f} worth of shares. C-suite purchases are the most "
                           f"informative insider signal (Seyhun 1986). These individuals have "
                           f"the deepest knowledge of the company's health, pipeline, and "
                           f"upcoming catalysts. They would not buy with personal money unless "
                           f"they believed the stock was undervalued."),
            })

    # --- Large single purchase ---
    if not buys.empty and "value" in buys.columns:
        large_buys = buys[buys["value"] >= 500_000]
        if not large_buys.empty:
            biggest = large_buys.loc[large_buys["value"].idxmax()]
            explanations.append({
                "signal": "BULLISH",
                "title": "SIGNIFICANT PURCHASE SIZE",
                "detail": (f"{biggest.get('insider_name', 'An insider')} purchased "
                           f"${biggest['value']:,.0f} in a single transaction. Large dollar "
                           f"purchases carry more conviction — the insider is putting substantial "
                           f"personal capital at risk, suggesting strong confidence in upside."),
            })

    # --- Heavy selling ---
    if len(sells) > len(buys) * 2 and len(sells) >= 3:
        explanations.append({
            "signal": "BEARISH",
            "title": "HEAVY INSIDER SELLING",
            "detail": (f"{len(sells)} insider sales vs only {len(buys)} purchases in the last 90 days "
                       f"(${sell_val:,.0f} sold vs ${buy_val:,.0f} bought). While insiders sell for "
                       f"many routine reasons (tax planning, diversification, options expiration), "
                       f"the ratio here is notably skewed. Lakonishok & Lee found that abnormal "
                       f"selling volume — especially from multiple insiders — can precede "
                       f"underperformance."),
        })

    # --- Selling despite price drop (panic signal) ---
    if not sells.empty and "date" in sells.columns and len(price_df) > 20:
        pct_20d = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-21] - 1) * 100
        if pct_20d < -10 and len(sells) >= 2:
            explanations.append({
                "signal": "STRONG_BEARISH",
                "title": "INSIDERS SELLING INTO WEAKNESS",
                "detail": (f"The stock has dropped {pct_20d:.1f}% over 20 days, yet insiders "
                           f"are still selling ({len(sells)} sales). When insiders sell into "
                           f"declining prices rather than buying the dip, it suggests they expect "
                           f"further downside — they are not treating this as a temporary pullback."),
            })

    # --- Buying after a dip (conviction signal) ---
    if not buys.empty and len(price_df) > 20:
        pct_20d = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-21] - 1) * 100
        if pct_20d < -5 and len(buys) >= 2:
            explanations.append({
                "signal": "STRONG_BULLISH",
                "title": "INSIDERS BUYING THE DIP",
                "detail": (f"Stock is down {pct_20d:.1f}% over 20 days, but {len(buys)} insiders "
                           f"are buying (${buy_val:,.0f} total). This is a classic high-conviction "
                           f"bullish signal: insiders see the sell-off as overdone and are "
                           f"accumulating shares at what they believe are discount prices."),
            })

    # --- Buying near all-time high (conviction or momentum) ---
    if not buys.empty and len(price_df) > 60:
        ath = price_df["Close"].max()
        last = price_df["Close"].iloc[-1]
        if last >= ath * 0.95 and len(buys) >= 1:
            explanations.append({
                "signal": "BULLISH",
                "title": "INSIDERS BUYING NEAR ALL-TIME HIGHS",
                "detail": (f"Stock is within 5% of its all-time high (${ath:,.2f}), yet insiders "
                           f"are still purchasing. This suggests they believe the stock has further "
                           f"room to run — they are not waiting for a pullback to buy."),
            })

    # --- Net buying ratio ---
    if buy_val > 0 and sell_val > 0:
        ratio = buy_val / sell_val
        if ratio > 3:
            explanations.append({
                "signal": "BULLISH",
                "title": "BUY/SELL DOLLAR RATIO HEAVILY FAVORS BUYING",
                "detail": (f"Insider purchases total ${buy_val:,.0f} vs sales of ${sell_val:,.0f} "
                           f"(a {ratio:.1f}:1 buy-to-sell ratio). Research consistently shows "
                           f"purchase-heavy ratios are predictive of future outperformance."),
            })
        elif ratio < 0.3:
            explanations.append({
                "signal": "BEARISH",
                "title": "BUY/SELL DOLLAR RATIO HEAVILY FAVORS SELLING",
                "detail": (f"Insider sales total ${sell_val:,.0f} vs purchases of only "
                           f"${buy_val:,.0f} (a {1/ratio:.1f}:1 sell-to-buy ratio). The dollar "
                           f"flow is strongly toward exits."),
            })

    return explanations


def _connect_news_and_insiders(news_items, insider_df, price_df) -> list:
    """Find connections between news events and insider trading timing."""
    connections = []
    if not news_items or insider_df is None or insider_df.empty:
        return connections

    recent = insider_df.copy()
    if "date" in recent.columns:
        recent["date"] = pd.to_datetime(recent["date"], errors="coerce")
        recent = recent.dropna(subset=["date"])

    buys = recent[recent.apply(_is_buy, axis=1)] if not recent.empty else pd.DataFrame()
    sells = recent[~recent.apply(_is_buy, axis=1)] if not recent.empty else pd.DataFrame()

    # Check for earnings-related news + insider timing
    earnings_news = [n for n in news_items if any(
        w in (n["title"] + " " + n.get("summary", "")).lower()
        for w in ["earnings", "quarterly", "revenue", "eps", "profit",
                  "q1 ", "q2 ", "q3 ", "q4 "])]
    if earnings_news:
        if not buys.empty and len(buys) >= 2:
            connections.append(
                "INSIDER BUYING + EARNINGS: Insiders are accumulating shares while earnings "
                "reports are in the news cycle. If they bought BEFORE the earnings release, "
                "this is especially significant — they may have anticipated strong results. "
                "If buying continued AFTER the report, they believe the market hasn't fully "
                "priced in the positive news.")
        if not sells.empty and len(sells) >= 3:
            connections.append(
                "INSIDER SELLING + EARNINGS: Multiple insiders sold around the earnings period. "
                "Post-earnings selling sometimes reflects options exercises or pre-planned 10b5-1 "
                "sales, but heavy unplanned selling after disappointing results could indicate "
                "insiders expect further weakness.")

    # Check for analyst upgrade/downgrade + insider activity
    analyst_news = [n for n in news_items if any(
        w in (n["title"] + " " + n.get("summary", "")).lower()
        for w in ["upgrade", "downgrade", "price target", "analyst",
                  "rating", "overweight", "underweight"])]
    if analyst_news:
        neg_analyst = [n for n in analyst_news if _simple_sentiment(
            n["title"]) == "NEGATIVE"]
        pos_analyst = [n for n in analyst_news if _simple_sentiment(
            n["title"]) == "POSITIVE"]
        if pos_analyst and not buys.empty:
            connections.append(
                "ANALYST UPGRADES + INSIDER BUYING: Analysts are upgrading the stock while "
                "insiders are also buying. This alignment between Wall Street professionals "
                "and company insiders is a strong bullish convergence signal.")
        if neg_analyst and not buys.empty and len(buys) >= 2:
            connections.append(
                "CONTRARIAN SIGNAL: Analysts are downgrading, but insiders are buying. "
                "Insiders often have better information than external analysts. When insiders "
                "buy against the Wall Street consensus, they may see value that analysts are "
                "missing. Historically, insider buying against negative sentiment has been "
                "a strong contrarian buy signal.")

    # Check for legal/regulatory news + insider activity
    legal_news = [n for n in news_items if any(
        w in (n["title"] + " " + n.get("summary", "")).lower()
        for w in ["lawsuit", "investigation", "probe", "sec ", "fine",
                  "penalty", "fraud", "regulatory"])]
    if legal_news and not sells.empty and len(sells) >= 2:
        connections.append(
            "INSIDER SELLING + LEGAL ISSUES: Insiders are selling while the company faces "
            "legal or regulatory scrutiny. This combination is concerning — if insiders are "
            "exiting during investigations or lawsuits, they may expect material negative "
            "outcomes. Monitor SEC filings closely.")

    # Check for product/innovation news + insider buying
    product_news = [n for n in news_items if any(
        w in (n["title"] + " " + n.get("summary", "")).lower()
        for w in ["launch", "product", "innovation", "patent", "fda",
                  "breakthrough", "new", "ai ", "technology"])]
    if product_news and not buys.empty:
        connections.append(
            "INSIDER BUYING + PRODUCT CATALYSTS: Insiders are buying while the company has "
            "product/innovation news. Insiders often buy ahead of catalysts they know are "
            "coming. Product launches, FDA approvals, and technology breakthroughs can drive "
            "significant upside, and insider purchases suggest confidence in execution.")

    # Check for macro headwinds + insider response
    macro_news = [n for n in news_items if any(
        w in (n["title"] + " " + n.get("summary", "")).lower()
        for w in ["fed", "interest rate", "inflation", "recession",
                  "tariff", "trade war"])]
    if macro_news:
        neg_macro = [n for n in macro_news if _simple_sentiment(n["title"]) == "NEGATIVE"]
        if neg_macro and not buys.empty and len(buys) >= 2:
            connections.append(
                "INSIDER BUYING DESPITE MACRO HEADWINDS: There are negative macroeconomic "
                "signals (rate concerns, inflation, etc.), but insiders are buying anyway. "
                "This suggests they believe their company can outperform even in a tough "
                "macro environment — a strong company-specific conviction signal.")

    return connections


def generate_analysis_narrative(
        ticker: str, info: dict, price_df: pd.DataFrame,
        insider_df: pd.DataFrame, flags: list, news_items: list,
        direction: int, confidence: float, results: dict,
        feature_df: pd.DataFrame, horizon: int,
        recommendation_confidence: Optional[RecommendationConfidence] = None,
) -> str:
    """
    Generate a comprehensive narrative explaining WHY the stock is predicted
    to go up or down, combining insider activity, news, and technicals.
    """
    lines = []
    arrow = "BULLISH (UP)" if direction == 1 else "BEARISH (DOWN)"
    name = info.get("name", ticker)
    sector = info.get("sector", "N/A")
    industry = info.get("industry", "N/A")
    last_price = price_df["Close"].iloc[-1]
    tech = add_technical_indicators(price_df)

    # ═══════════════════════════════════════════════════════════════════
    lines.append("=" * 75)
    lines.append(f"  WHY {ticker} IS PREDICTED {arrow}")
    lines.append(f"  {name}  |  {sector}  |  {industry}")
    lines.append(f"  Current Price: ${last_price:,.2f}")
    if recommendation_confidence is not None:
        rc = recommendation_confidence
        lines.append(
            f"  Investment confidence: {rc.pct:.1f}% ({rc.tier})  |  "
            f"ML model certainty: {rc.ml_certainty_pct:.1f}% (predicted class probability)"
        )
    else:
        lines.append(
            f"  ML model certainty: {confidence * 100:.1f}% (probability on predicted bull/bear class)"
        )
    lines.append(f"  Prediction Horizon: {horizon} trading days")
    lines.append(f"  Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 75)

    # ══════════════════════════════════════════════════════════════════
    # 1. NEWS DEEP DIVE — What's happening and why it matters
    # ══════════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("  ┌─── CURRENT EVENTS & NEWS IMPACT ────────────────────────────┐")
    lines.append("")

    if news_items:
        # Categorize all news
        categorized = []
        for n in news_items:
            cat = _categorize_news(n["title"], n.get("summary", ""))
            categorized.append({**n, **cat})

        # Sort by impact weight (most impactful first)
        categorized.sort(key=lambda x: x["impact_weight"], reverse=True)

        pos_news = [n for n in categorized if n["sentiment"] == "POSITIVE"]
        neg_news = [n for n in categorized if n["sentiment"] == "NEGATIVE"]
        neutral_news = [n for n in categorized if n["sentiment"] == "NEUTRAL"]

        total = len(categorized)
        pos_pct = len(pos_news) / total * 100
        neg_pct = len(neg_news) / total * 100

        overall_sent = ("POSITIVE" if len(pos_news) > len(neg_news)
                        else "NEGATIVE" if len(neg_news) > len(pos_news)
                        else "MIXED")
        lines.append(f"  Scanned {total} recent headlines → "
                     f"Overall sentiment: {overall_sent}")
        lines.append(f"    Positive: {len(pos_news)} ({pos_pct:.0f}%)  |  "
                     f"Negative: {len(neg_news)} ({neg_pct:.0f}%)  |  "
                     f"Neutral: {len(neutral_news)}")
        lines.append("")

        # Group by category for structured analysis
        cat_groups = {}
        for n in categorized:
            for c in n["categories"]:
                cat_groups.setdefault(c, []).append(n)

        cat_labels = {
            "EARNINGS": "Earnings & Revenue",
            "EARNINGS_BEAT": "Earnings Beat",
            "EARNINGS_MISS": "Earnings Miss",
            "ANALYST": "Analyst Ratings & Price Targets",
            "PRODUCT": "Product & Innovation",
            "DEAL": "Mergers, Acquisitions & Deals",
            "LEGAL": "Legal & Regulatory",
            "MACRO": "Macroeconomic & Market",
            "MANAGEMENT": "Executive & Leadership Changes",
            "GUIDANCE": "Company Guidance & Outlook",
            "SHAREHOLDER": "Buybacks & Dividends",
            "RESTRUCTURING": "Layoffs & Restructuring",
        }

        impact_explanations = {
            "EARNINGS_BEAT": (
                "Earnings beats typically drive 3-8% price moves in the days following "
                "the announcement. More importantly, beats often lead to upward analyst "
                "revisions and institutional buying over the next 30-60 days."),
            "EARNINGS_MISS": (
                "Earnings misses usually trigger 5-15% sell-offs, especially if guidance "
                "is also lowered. Institutional investors may reduce positions, creating "
                "sustained selling pressure for weeks."),
            "ANALYST": (
                "Analyst rating changes cause immediate price impact as institutional "
                "investors react. Upgrades from major banks (Goldman, Morgan Stanley, "
                "JPMorgan) carry the most weight and can shift billions in capital flows."),
            "PRODUCT": (
                "Product and innovation news drives price by changing the market's "
                "estimate of future revenue. FDA approvals, major launches, and AI "
                "breakthroughs can expand the addressable market significantly."),
            "DEAL": (
                "M&A and partnership deals can be transformative — acquisitions signal "
                "management confidence and can drive re-rating. The market evaluates "
                "whether the deal price, synergies, and strategic fit justify the cost."),
            "LEGAL": (
                "Legal issues create uncertainty, and markets hate uncertainty. Lawsuits "
                "and investigations cap upside as investors factor in potential fines, "
                "settlements, and management distraction. Resolution often triggers relief rallies."),
            "MACRO": (
                "Macro events affect all stocks but impact sectors differently. Rate hikes "
                "hurt growth stocks (higher discount rates) but help banks. Tariffs hurt "
                "importers but help domestic competitors. Consider sector positioning."),
            "MANAGEMENT": (
                "CEO/CFO changes create uncertainty short-term but can signal strategic shifts. "
                "Departures mid-crisis are negative; planned successions are usually neutral. "
                "New CEOs often trigger re-ratings if they bring a credible turnaround plan."),
            "GUIDANCE": (
                "Guidance changes are often MORE impactful than actual earnings. Raised guidance "
                "signals management confidence in forward quarters. Lowered guidance often "
                "causes steeper drops than earnings misses because it sets expectations lower."),
            "SHAREHOLDER": (
                "Buybacks reduce share count, boosting EPS and signaling management believes "
                "the stock is undervalued. Special dividends return excess cash. Both are "
                "shareholder-friendly and typically bullish."),
            "RESTRUCTURING": (
                "Layoffs and restructuring are double-edged: they cut costs (improving margins) "
                "but signal revenue problems. The market usually reacts positively if cuts are "
                "seen as proactive efficiency, negatively if they confirm a deteriorating business."),
        }

        # Display categorized news with explanations
        for cat_key in ["EARNINGS_BEAT", "EARNINGS_MISS", "EARNINGS", "ANALYST",
                         "PRODUCT", "DEAL", "GUIDANCE", "MANAGEMENT",
                         "LEGAL", "MACRO", "SHAREHOLDER", "RESTRUCTURING"]:
            if cat_key in cat_groups:
                items = cat_groups[cat_key]
                label = cat_labels.get(cat_key, cat_key)
                lines.append(f"  ── {label} ({len(items)} items) ──")
                lines.append("")
                for n in items[:4]:
                    icon = ("▲" if n["sentiment"] == "POSITIVE"
                            else "▼" if n["sentiment"] == "NEGATIVE" else "●")
                    src = n.get("source", "")[:25]
                    lines.append(f"    {icon} [{src}] {n['title'][:85]}")
                    if n.get("summary"):
                        lines.append(f"      {n['summary'][:150]}")
                    if n.get("published"):
                        lines.append(f"      Published: {n['published'][:20]}")
                    lines.append("")

                if cat_key in impact_explanations:
                    lines.append(f"    WHY THIS MATTERS FOR {ticker}:")
                    # Word wrap the explanation
                    expl = impact_explanations[cat_key]
                    words = expl.split()
                    line = "    "
                    for w in words:
                        if len(line) + len(w) + 1 > 72:
                            lines.append(line)
                            line = "    " + w
                        else:
                            line += " " + w if line.strip() else "    " + w
                    if line.strip():
                        lines.append(line)
                    lines.append("")

        # Show remaining general headlines
        general = cat_groups.get("GENERAL", [])
        if general and not any(k in cat_groups for k in cat_labels):
            lines.append("  ── Recent Headlines ──")
            lines.append("")
            for n in general[:8]:
                icon = ("▲" if n["sentiment"] == "POSITIVE"
                        else "▼" if n["sentiment"] == "NEGATIVE" else "●")
                lines.append(f"    {icon} [{n.get('source', '')[:20]}] {n['title'][:85]}")
            lines.append("")

        # Sentiment conclusion
        lines.append("  ── NEWS VERDICT ──")
        lines.append("")
        if len(pos_news) > len(neg_news) * 1.5:
            lines.append(f"    The news flow is DECIDEDLY POSITIVE for {ticker}.")
            lines.append(f"    {len(pos_news)} positive headlines significantly outnumber")
            lines.append(f"    {len(neg_news)} negative ones. This typically supports price")
            lines.append(f"    appreciation as sentiment drives buying interest.")
        elif len(neg_news) > len(pos_news) * 1.5:
            lines.append(f"    The news flow is DECIDEDLY NEGATIVE for {ticker}.")
            lines.append(f"    {len(neg_news)} negative headlines significantly outnumber")
            lines.append(f"    {len(pos_news)} positive ones. Negative sentiment typically")
            lines.append(f"    suppresses buying and encourages selling.")
        else:
            lines.append(f"    News sentiment for {ticker} is MIXED.")
            lines.append(f"    The market is receiving conflicting signals, which often")
            lines.append(f"    means the stock trades sideways until a catalyst clarifies")
            lines.append(f"    the direction.")
        lines.append("")
    else:
        lines.append("  No recent news found for this ticker.")
        lines.append("  Lack of news coverage can mean lower liquidity and wider spreads.")
        lines.append("")

    lines.append("  └──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════════
    # 2. INSIDER TRADING DEEP DIVE — What insiders know that we don't
    # ══════════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("  ┌─── INSIDER TRADING INTELLIGENCE ─────────────────────────────┐")
    lines.append("")
    lines.append("  Why insider trades matter: Corporate insiders (CEO, CFO, directors)")
    lines.append("  have non-public knowledge about revenue pipelines, product launches,")
    lines.append("  pending deals, and company health. When they trade their OWN stock")
    lines.append("  with their OWN money, it's the strongest available legal signal of")
    lines.append("  where they think the stock is headed.")
    lines.append("")

    if insider_df is not None and not insider_df.empty:
        recent_90d = insider_df.copy()
        if "date" in recent_90d.columns:
            recent_90d["date"] = pd.to_datetime(recent_90d["date"], errors="coerce")
            recent_90d = recent_90d[
                recent_90d["date"] >= (dt.datetime.now() - dt.timedelta(days=90))]

        # All activity (for overview counts)
        buys = recent_90d[recent_90d.apply(_is_buy, axis=1)] if not recent_90d.empty else pd.DataFrame()
        sells = recent_90d[~recent_90d.apply(_is_buy, axis=1)] if not recent_90d.empty else pd.DataFrame()

        # Open-market only (for signal calculation)
        om_buys = recent_90d[recent_90d.apply(_is_open_market_buy, axis=1)] if not recent_90d.empty else pd.DataFrame()
        om_sells = recent_90d[recent_90d.apply(_is_open_market_sell, axis=1)] if not recent_90d.empty else pd.DataFrame()

        total_buy_val = buys["value"].sum() if "value" in buys.columns and not buys.empty else 0
        total_sell_val = sells["value"].sum() if "value" in sells.columns and not sells.empty else 0
        om_buy_val = om_buys["value"].sum() if "value" in om_buys.columns and not om_buys.empty else 0
        om_sell_val = om_sells["value"].sum() if "value" in om_sells.columns and not om_sells.empty else 0

        lines.append(f"  ── 90-DAY OVERVIEW ──")
        lines.append(f"    All transactions: {len(buys)} purchases, {len(sells)} sales")
        lines.append(f"    Open-market only (signal-quality): {len(om_buys)} buys (${om_buy_val:,.0f}), "
                     f"{len(om_sells)} sells (${om_sell_val:,.0f})")

        # Signal derived from open-market transactions only
        if om_buys.empty and om_sells.empty:
            lines.append("    Insider signal: No signal — no open-market activity in 90 days")
        elif len(om_buys) > len(om_sells) and om_buy_val > om_sell_val:
            lines.append("    Insider signal: BULLISH (open-market buys dominate)")
        elif len(om_sells) > len(om_buys) and om_sell_val > om_buy_val:
            lines.append("    Insider signal: BEARISH (open-market sells dominate)")
        else:
            lines.append("    Insider signal: NEUTRAL (mixed open-market activity)")
        lines.append("")

        # Detailed trade log with type labels
        if not buys.empty and "insider_name" in buys.columns:
            lines.append("  ── KEY INSIDER PURCHASES ──")
            lines.append("")
            for _, row in buys.head(7).iterrows():
                nm = str(row.get("insider_name", "Unknown"))[:35]
                tl = str(row.get("title", ""))[:28]
                val = row.get("value", 0)
                date_str = pd.to_datetime(row.get("date")).strftime("%Y-%m-%d") if pd.notna(row.get("date")) else "N/A"
                shares = row.get("shares", 0)
                trade_type = _classify_trade_type(row)
                signal_note = " [counts as signal]" if _is_open_market_buy(row) else " [excluded from signal]"
                lines.append(f"    ▲ {nm}")
                lines.append(f"      Title: {tl}  |  Type: {trade_type}{signal_note}")
                lines.append(f"      Date: {date_str}  |  Value: ${val:,.0f}  |  Shares: {shares:,.0f}")
                lines.append("")

        if not sells.empty and "insider_name" in sells.columns:
            lines.append("  ── KEY INSIDER SALES ──")
            lines.append("")
            for _, row in sells.head(5).iterrows():
                nm = str(row.get("insider_name", "Unknown"))[:35]
                tl = str(row.get("title", ""))[:28]
                val = row.get("value", 0)
                date_str = pd.to_datetime(row.get("date")).strftime("%Y-%m-%d") if pd.notna(row.get("date")) else "N/A"
                shares = row.get("shares", 0)
                trade_type = _classify_trade_type(row)
                signal_note = " [counts as signal]" if _is_open_market_sell(row) else " [excluded from signal]"
                lines.append(f"    ▼ {nm}")
                lines.append(f"      Title: {tl}  |  Type: {trade_type}{signal_note}")
                lines.append(f"      Date: {date_str}  |  Value: ${val:,.0f}  |  Shares: {shares:,.0f}")
                lines.append("")

        # Deep pattern analysis
        insider_patterns = _explain_insider_pattern(insider_df, price_df)
        if insider_patterns:
            lines.append("  ── PATTERN ANALYSIS ──")
            lines.append("")
            for pat in insider_patterns:
                signal_icon = "▲▲" if pat["signal"] == "STRONG_BULLISH" else (
                    "▲" if pat["signal"] == "BULLISH" else (
                    "▼▼" if pat["signal"] == "STRONG_BEARISH" else "▼"))
                lines.append(f"    {signal_icon} {pat['title']}")
                # Word wrap the detail
                words = pat["detail"].split()
                line = "      "
                for w in words:
                    if len(line) + len(w) + 1 > 72:
                        lines.append(line)
                        line = "      " + w
                    else:
                        line += " " + w if line.strip() else "      " + w
                if line.strip():
                    lines.append(line)
                lines.append("")

    else:
        lines.append("  No insider trading data found in the last 90 days.")
        lines.append("  This is common for smaller companies. The absence of insider")
        lines.append("  activity means we must rely more heavily on technicals and news.")
        lines.append("")

    # Insider flags
    if flags:
        lines.append(f"  ── INSIDER ALERTS ({len(flags)} detected) ──")
        for f in flags[:8]:
            desc = f.get("description", str(f))[:90] if isinstance(f, dict) else str(f)[:90]
            lines.append(f"    ⚠ {desc}")
        lines.append("")

    lines.append("  └──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════════
    # 3. CONNECTING THE DOTS — News + Insider Activity Together
    # ══════════════════════════════════════════════════════════════════
    connections = _connect_news_and_insiders(news_items, insider_df, price_df)
    if connections:
        lines.append("")
        lines.append("  ┌─── CONNECTING THE DOTS: NEWS × INSIDER BEHAVIOR ────────────┐")
        lines.append("")
        lines.append("  The most powerful signals come from aligning news events with")
        lines.append("  insider trading patterns. Here's what the combination reveals:")
        lines.append("")
        for conn in connections:
            lines.append(f"    ⚡ {conn[:72]}")
            remaining = conn[72:]
            while remaining:
                chunk = remaining[:70]
                lines.append(f"      {chunk}")
                remaining = remaining[70:]
            lines.append("")
        lines.append("  └──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════════
    # 4. TECHNICAL ANALYSIS — What the charts are saying
    # ══════════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("  ┌─── TECHNICAL ANALYSIS ──────────────────────────────────────┐")
    lines.append("")

    # RSI
    rsi = tech.get("RSI_14")
    if rsi is not None:
        last_rsi = rsi.dropna().iloc[-1] if not rsi.dropna().empty else None
        if last_rsi is not None:
            if last_rsi > 70:
                lines.append(f"  RSI(14): {last_rsi:.1f} — OVERBOUGHT")
                lines.append(f"    The stock is in overbought territory. This means buying")
                lines.append(f"    momentum has been extreme and a pullback or consolidation")
                lines.append(f"    is statistically likely. This does NOT mean sell immediately —")
                lines.append(f"    stocks can remain overbought for weeks in strong trends.")
            elif last_rsi < 30:
                lines.append(f"  RSI(14): {last_rsi:.1f} — OVERSOLD")
                lines.append(f"    The stock is in oversold territory. Selling has been extreme")
                lines.append(f"    and a bounce or reversal is statistically likely. Combined with")
                lines.append(f"    insider buying, this is a strong accumulation signal.")
            else:
                lines.append(f"  RSI(14): {last_rsi:.1f} — NEUTRAL range")
        lines.append("")

    # SMA crossover
    sma20 = tech.get("SMA_20")
    sma50 = tech.get("SMA_50")
    if sma20 is not None and sma50 is not None:
        s20 = sma20.dropna().iloc[-1] if not sma20.dropna().empty else None
        s50 = sma50.dropna().iloc[-1] if not sma50.dropna().empty else None
        if s20 is not None and s50 is not None:
            if s20 > s50:
                lines.append(f"  SMA: GOLDEN CROSS — SMA20 (${s20:,.2f}) > SMA50 (${s50:,.2f})")
                lines.append(f"    Short-term momentum is above the longer-term trend. This is")
                lines.append(f"    a classic bullish continuation signal used by institutions.")
            else:
                lines.append(f"  SMA: DEATH CROSS — SMA20 (${s20:,.2f}) < SMA50 (${s50:,.2f})")
                lines.append(f"    Short-term momentum has fallen below the longer-term trend.")
                lines.append(f"    This is a bearish signal — the trend is weakening.")
            lines.append("")

    # Bollinger Bands
    if "BB_upper" in tech and "BB_lower" in tech:
        bb_up = tech["BB_upper"].dropna().iloc[-1] if not tech["BB_upper"].dropna().empty else None
        bb_lo = tech["BB_lower"].dropna().iloc[-1] if not tech["BB_lower"].dropna().empty else None
        if bb_up is not None and bb_lo is not None:
            if last_price > bb_up:
                lines.append(f"  Bollinger: ABOVE upper band (${bb_up:,.2f})")
                lines.append(f"    Price is extended above normal volatility range — overheated.")
            elif last_price < bb_lo:
                lines.append(f"  Bollinger: BELOW lower band (${bb_lo:,.2f})")
                lines.append(f"    Price is below normal volatility range — potential snap-back.")
            else:
                lines.append(f"  Bollinger: Within range (${bb_lo:,.2f} – ${bb_up:,.2f})")
            lines.append("")

    # MACD
    if "MACD" in tech and "MACD_signal" in tech:
        macd = tech["MACD"].dropna().iloc[-1] if not tech["MACD"].dropna().empty else None
        sig = tech["MACD_signal"].dropna().iloc[-1] if not tech["MACD_signal"].dropna().empty else None
        if macd is not None and sig is not None:
            if macd > sig:
                lines.append(f"  MACD: BULLISH — MACD ({macd:.3f}) > Signal ({sig:.3f})")
            else:
                lines.append(f"  MACD: BEARISH — MACD ({macd:.3f}) < Signal ({sig:.3f})")
            lines.append("")

    # Price momentum
    pct_5d = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-6] - 1) * 100 if len(price_df) > 5 else 0
    pct_20d = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-21] - 1) * 100 if len(price_df) > 20 else 0
    pct_60d = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-61] - 1) * 100 if len(price_df) > 60 else 0
    lines.append(f"  Price Momentum:")
    lines.append(f"    5-day:  {pct_5d:+.2f}%  |  20-day: {pct_20d:+.2f}%  |  60-day: {pct_60d:+.2f}%")

    # Volume
    avg_vol_20 = price_df["Volume"].iloc[-20:].mean() if len(price_df) > 20 else price_df["Volume"].mean()
    last_vol = price_df["Volume"].iloc[-1]
    vol_ratio = last_vol / avg_vol_20 if avg_vol_20 else 1
    lines.append(f"  Volume: {last_vol:,.0f} ({vol_ratio:.1f}x 20-day avg)")
    if vol_ratio > 2.0:
        lines.append("    ↑ Significantly elevated volume — strong conviction behind recent moves")
    elif vol_ratio > 1.5:
        lines.append("    ↑ Above-average volume — increased institutional interest")
    elif vol_ratio < 0.5:
        lines.append("    ↓ Very low volume — thin trading, watch for breakout or breakdown")
    lines.append("")

    lines.append("  └──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════════
    # 5. ML MODEL REASONING — What the algorithm sees
    # ══════════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("  ┌─── ML MODEL REASONING ──────────────────────────────────────┐")
    lines.append("")

    best_name = max(results, key=lambda k: results[k].f1)
    lines.append(f"  Best model: {best_name} (F1: {results[best_name].f1:.3f})")
    lines.append(f"  Models agree: {'YES — high conviction' if confidence > 0.6 else 'SPLIT — mixed signals'}")
    lines.append("")

    for model_name, r in results.items():
        lines.append(f"    {model_name:<25s}  Acc: {r.accuracy:.3f}  F1: {r.f1:.3f}  "
                     f"AUC: {r.roc_auc:.3f}")
    lines.append("")

    fi = None
    for name_try in ("Ensemble (Voting)", "Random Forest", "Gradient Boosting"):
        if name_try in results and results[name_try].feature_importances is not None:
            fi = results[name_try].feature_importances
            break
    if fi is not None:
        lines.append("  TOP FEATURES DRIVING THIS PREDICTION:")
        lines.append("  (Higher importance = more influence on the prediction)")
        lines.append("")
        for feat, imp in fi.head(12).items():
            insider_flag = " ← INSIDER SIGNAL" if "insider" in feat.lower() else ""
            bar = "█" * int(imp * 200) + "░" * max(0, 20 - int(imp * 200))
            lines.append(f"    {feat:<30s} {bar} {imp:.4f}{insider_flag}")
        lines.append("")
        insider_feats = sum(1 for f in fi.head(10).index if "insider" in f.lower())
        if insider_feats >= 3:
            lines.append("  ⚡ INSIDER FEATURES ARE DOMINANT in this prediction.")
            lines.append("     The ML model found that insider trading patterns are more")
            lines.append("     predictive than technical indicators for this stock. This")
            lines.append("     means the insider signals above carry extra weight.")
        elif insider_feats >= 1:
            lines.append(f"  {insider_feats} insider feature(s) in the top 10 — insider")
            lines.append(f"  activity is contributing meaningfully to this prediction.")
        lines.append("")

    lines.append("  └──────────────────────────────────────────────────────────────┘")

    # ══════════════════════════════════════════════════════════════════
    # 6. SYNTHESIS — THE BOTTOM LINE
    # ══════════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("  ╔═══════════════════════════════════════════════════════════════╗")
    lines.append(f"  ║  THE BOTTOM LINE: WHY {ticker} {'SHOULD GO UP' if direction == 1 else 'MAY GO DOWN':<37s}║")
    lines.append("  ╚═══════════════════════════════════════════════════════════════╝")
    lines.append("")

    bull_factors = []
    bear_factors = []

    # News factors (enhanced)
    if news_items:
        categorized = [_categorize_news(n["title"], n.get("summary", ""))
                       for n in news_items]
        high_impact_pos = [c for c in categorized
                           if c["sentiment"] == "POSITIVE" and c["impact_weight"] >= 1.5]
        high_impact_neg = [c for c in categorized
                           if c["sentiment"] == "NEGATIVE" and c["impact_weight"] >= 1.5]
        pos_n = sum(1 for c in categorized if c["sentiment"] == "POSITIVE")
        neg_n = sum(1 for c in categorized if c["sentiment"] == "NEGATIVE")

        if pos_n > neg_n:
            bull_factors.append(
                f"Positive news flow ({pos_n} bullish vs {neg_n} bearish headlines)")
        elif neg_n > pos_n:
            bear_factors.append(
                f"Negative news flow ({neg_n} bearish vs {pos_n} bullish headlines)")
        if high_impact_pos:
            cats = set()
            for c in high_impact_pos:
                cats.update(c["categories"])
            bull_factors.append(
                f"High-impact positive catalysts: {', '.join(cats)}")
        if high_impact_neg:
            cats = set()
            for c in high_impact_neg:
                cats.update(c["categories"])
            bear_factors.append(
                f"High-impact negative catalysts: {', '.join(cats)}")

    # Insider factors (enhanced)
    insider_patterns = _explain_insider_pattern(insider_df, price_df) if insider_df is not None else []
    for pat in insider_patterns:
        if "BULLISH" in pat["signal"]:
            bull_factors.append(f"{pat['title']}")
        else:
            bear_factors.append(f"{pat['title']}")

    if insider_df is not None and not insider_df.empty:
        recent = insider_df.copy()
        if "date" in recent.columns:
            recent["date"] = pd.to_datetime(recent["date"], errors="coerce")
            recent = recent[recent["date"] >= (dt.datetime.now() - dt.timedelta(days=90))]
        n_buys = sum(1 for _, r in recent.iterrows() if _is_buy(r)) if not recent.empty else 0
        n_sells = len(recent) - n_buys if not recent.empty else 0
        if n_buys > n_sells and not any("CLUSTER" in bf or "C-SUITE" in bf for bf in bull_factors):
            bull_factors.append(f"Net insider buying ({n_buys} buys vs {n_sells} sells)")
        elif n_sells > n_buys and not any("SELLING" in bf for bf in bear_factors):
            bear_factors.append(f"Net insider selling ({n_sells} sells vs {n_buys} buys)")

    # Connection factors
    connections = _connect_news_and_insiders(news_items, insider_df, price_df)
    for conn in connections:
        if any(w in conn.upper() for w in ["BULLISH", "BUYING", "UPGRADE"]):
            bull_factors.append(conn[:80])
        elif any(w in conn.upper() for w in ["BEARISH", "SELLING", "CONCERN"]):
            bear_factors.append(conn[:80])

    # Technical factors
    if rsi is not None:
        lr = rsi.dropna().iloc[-1] if not rsi.dropna().empty else 50
        if lr < 30:
            bull_factors.append(f"RSI oversold ({lr:.1f}) — mean reversion expected")
        elif lr > 70:
            bear_factors.append(f"RSI overbought ({lr:.1f}) — pullback risk")

    if sma20 is not None and sma50 is not None:
        s20v = sma20.dropna().iloc[-1] if not sma20.dropna().empty else 0
        s50v = sma50.dropna().iloc[-1] if not sma50.dropna().empty else 0
        if s20v and s50v:
            if s20v > s50v:
                bull_factors.append("Golden cross (SMA20 > SMA50)")
            else:
                bear_factors.append("Death cross (SMA20 < SMA50)")

    if pct_5d > 3:
        bull_factors.append(f"Strong 5-day momentum ({pct_5d:+.1f}%)")
    elif pct_5d < -3:
        bear_factors.append(f"Weak 5-day momentum ({pct_5d:+.1f}%)")

    if confidence > 0.7:
        if direction == 1:
            bull_factors.append(f"Strong ML model certainty ({confidence*100:.1f}% on predicted class)")
        else:
            bear_factors.append(f"Strong ML model certainty ({confidence*100:.1f}% on predicted class)")

    lines.append("  REASONS IT COULD GO UP:")
    if bull_factors:
        for i, bf in enumerate(bull_factors, 1):
            lines.append(f"    {i}. ▲ {bf}")
    else:
        lines.append("    (No strong bullish factors identified)")
    lines.append("")

    lines.append("  REASONS IT COULD GO DOWN:")
    if bear_factors:
        for i, bf in enumerate(bear_factors, 1):
            lines.append(f"    {i}. ▼ {bf}")
    else:
        lines.append("    (No strong bearish factors identified)")
    lines.append("")

    strength = len(bull_factors) - len(bear_factors)
    if abs(strength) >= 4:
        conviction = "VERY HIGH"
    elif abs(strength) >= 2:
        conviction = "HIGH"
    elif abs(strength) >= 1:
        conviction = "MODERATE"
    else:
        conviction = "LOW (mixed signals — proceed with caution)"

    lines.append(f"  Overall Signal: {arrow}")
    lines.append(f"  Signal Strength: {conviction} "
                 f"({len(bull_factors)} bull vs {len(bear_factors)} bear factors)")
    lines.append(
        f"  ML model certainty: {confidence*100:.1f}%  |  "
        f"Investment confidence: {recommendation_confidence.pct:.1f}% ({recommendation_confidence.tier})"
        if recommendation_confidence is not None
        else f"  ML model certainty: {confidence*100:.1f}%"
    )
    lines.append("")
    lines.append("  ⚠ DISCLAIMER: This analysis is for educational and research")
    lines.append("  purposes only. It is NOT financial advice. Past insider trading")
    lines.append("  patterns and news sentiment are not guarantees of future performance.")
    lines.append("  Always do your own due diligence before making investment decisions.")
    lines.append("=" * 75)

    # ══════════════════════════════════════════════════════════════════
    # 7. FULL NEWS FEED
    # ══════════════════════════════════════════════════════════════════
    if news_items:
        lines.append("")
        lines.append("  ┌─── FULL NEWS FEED ─────────────────────────────────────────┐")
        lines.append("")
        for i, n in enumerate(news_items, 1):
            cat = _categorize_news(n["title"], n.get("summary", ""))
            sentiment = cat["sentiment"]
            cats = ", ".join(cat["categories"])
            icon = "▲" if sentiment == "POSITIVE" else ("▼" if sentiment == "NEGATIVE" else "●")
            lines.append(f"  {i:2d}. {icon} {n['title'][:85]}")
            lines.append(f"      Source: {n.get('source', 'N/A')[:25]}  |  "
                         f"{n.get('published', '')[:20]}  |  [{cats}]")
            if n.get("summary"):
                lines.append(f"      {n['summary'][:150]}")
            lines.append("")
        lines.append("  └──────────────────────────────────────────────────────────────┘")

    return "\n".join(lines)


def _set_readonly_scrolledtext(widget: Any, text: str) -> None:
    """Replace contents of a ScrolledText while keeping it read-only for the user."""
    if widget is None:
        return
    try:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text or "")
        widget.yview_moveto(0)
        # Keep state=normal so text is selectable/copyable; block all edits via key binding.
        widget.bind("<Key>", lambda e: "break")
    except Exception:
        pass


_COMPANY_OVERVIEW_QUOTE_TYPE_LABELS = {
    "EQUITY": "Stock (equity)",
    "ETF": "ETF / exchange-traded fund",
    "MUTUALFUND": "Mutual fund",
    "INDEX": "Index",
    "CURRENCY": "Currency / FX",
    "CRYPTOCURRENCY": "Cryptocurrency",
    "OPTION": "Option",
    "FUTURE": "Future",
}


def _overview_coerce_float(x: Any) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _overview_fmt_compact_money(n: float) -> str:
    ax = abs(n)
    if ax >= 1e12:
        return f"${n/1e12:.2f}T"
    if ax >= 1e9:
        return f"${n/1e9:.2f}B"
    if ax >= 1e6:
        return f"${n/1e6:.2f}M"
    if ax >= 1e3:
        return f"${n/1e3:.2f}K"
    return f"${n:,.2f}"


def _overview_fmt_pct_field(x: Any) -> str:
    """Format a Yahoo ratio that may be decimal (0.08 = 8%) or already a percent."""
    f = _overview_coerce_float(x)
    if f is None:
        return ""
    if abs(f) < 2.0:
        return f"{f * 100:.2f}%"
    return f"{f:.2f}%"


def _overview_fmt_ownership_pct(x: Any) -> Optional[str]:
    f = _overview_coerce_float(x)
    if f is None:
        return None
    if 0 <= f <= 1.0:
        return f"{f * 100:.1f}%"
    return f"{f:.1f}%"


def _compute_asset_price_overview_stats(price_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Returns display metrics; keys starting with _ are internal and stripped before listing."""
    out: Dict[str, Any] = {}
    if price_df is None or getattr(price_df, "empty", True) or "Close" not in price_df.columns:
        return out
    close = price_df["Close"].dropna()
    if len(close) < 2:
        return out
    last = float(close.iloc[-1])

    def _ret_over(d: int) -> Optional[float]:
        if len(close) <= d:
            return None
        old = float(close.iloc[-1 - d])
        if old <= 0:
            return None
        return (last / old - 1) * 100

    for label, d in (
        ("Return — last ~5 trading days", 5),
        ("Return — ~1 month (21 trading days)", 21),
        ("Return — ~3 months (63 trading days)", 63),
        ("Return — ~6 months (126 trading days)", 126),
        ("Return — ~1 year (252 trading days)", 252),
    ):
        r = _ret_over(d)
        if r is not None:
            out[label] = r
    first = float(close.iloc[0])
    if first > 0:
        out["Total return over your selected chart period"] = (last / first - 1) * 100
        out["_chart_days"] = len(close)
    daily = close.pct_change().dropna()
    if len(daily) > 10:
        out["Annualized historical volatility (stdev of daily returns, rule-of-thumb)"] = float(
            daily.std() * np.sqrt(252) * 100
        )
    out["_high_window"] = float(close.max())
    out["_low_window"] = float(close.min())
    return out


def _external_diligence_urls(company_name: str, ticker: str) -> Dict[str, str]:
    """Search URLs for Glassdoor, Indeed, BBB, SEC — user opens in browser (not Yahoo Finance)."""
    t = (ticker or "").strip().upper()
    co = (company_name or t or "").strip() or t
    q_co = quote_plus(co)
    q_t = quote_plus(t)
    return {
        "Glassdoor (workplace reviews)": f"https://www.glassdoor.com/Search.htm?keyword={q_co}",
        "Indeed (company / employer)": f"https://www.indeed.com/cmp?q={q_co}",
        "BBB (business / complaints)": f"https://www.bbb.org/search?find_text={q_co}",
        "SEC EDGAR (filings & disclosures)": f"https://www.sec.gov/edgar/search/#/q={q_t}",
        "Google News (ticker)": f"https://news.google.com/search?q={q_t}+stock&hl=en-US&gl=US&ceid=US:en",
    }


def _reputation_snippets_from_news(
    news_items: Optional[List[dict]], max_per_category: int = 5
) -> Dict[str, List[str]]:
    """
    Scan headlines from this app's news feed (Yahoo + Google RSS + Finviz), not Yahoo's company profile.
    Heuristic keyword buckets for workplace / consumer / legal themes.
    """
    buckets: Dict[str, tuple] = {
        "Workplace / labor": (
            "layoff", "layoffs", "laid off", "strike", "union", "employee", "employees",
            "workforce", "wage", "wages", "workers", "hiring freeze", "redundancy",
            "severance", "workplace", "harassment", "discrimination", "overtime",
            "gig worker", "walkout",
        ),
        "Consumers / brand": (
            "recall", "lawsuit", "customer", "customers", "consumer", "consumers",
            "complaint", "scandal", "boycott", "defective", "misleading", "refund",
            "privacy", "data breach", "hack",
        ),
        "Legal / regulatory / courts": (
            "securities and exchange", "sec filing", "sec probe", "sec investigation",
            "doj", "department of justice", "indictment", "subpoena", "investigation",
            "settlement", "violation", "court", "class action", "regulator", "charged",
            "lawsuit", "antitrust", "patent", "ban", "probe", "whistleblower",
        ),
    }
    out: Dict[str, List[str]] = {k: [] for k in buckets}
    if not news_items:
        return out
    used_titles: set = set()
    for n in news_items:
        title = (n.get("title") or "").strip()
        if not title or title in used_titles:
            continue
        blob = (title + " " + (n.get("summary") or "")).lower()
        src = (n.get("source") or "News").strip()
        line = f"  • {title[:100]}{'…' if len(title) > 100 else ''}  ({src})"
        for cat, words in buckets.items():
            if len(out[cat]) >= max_per_category:
                continue
            if any(w in blob for w in words):
                out[cat].append(line)
                used_titles.add(title)
                break
    return out


def _simple_trade_verdict(
    ml_direction: int,
    ml_confidence: float,
    valuation: Any,
) -> Tuple[str, str]:
    """
    Short directional tag for UI: BUY, SELL, SHORT, or HOLD + one-line reason.
    Educational only — not investment advice.
    """
    conf = float(ml_confidence or 0)
    prem: Optional[float] = None
    verdict = ""
    if valuation is not None:
        verdict = str(getattr(valuation, "composite_verdict", "") or "")
        try:
            if getattr(valuation, "composite_premium_pct", None) is not None:
                prem = float(valuation.composite_premium_pct)
        except (TypeError, ValueError):
            prem = None
    if "DATA LIMITED" in verdict.upper() or "INSUFFICIENT" in verdict.upper():
        return "HOLD", "Valuation data limited — use filings & news before sizing."

    ml_bull = int(ml_direction) == 1
    if conf < 0.5:
        return "HOLD", f"ML conviction modest ({conf*100:.0f}%)."

    if prem is not None and prem > 12 and (not ml_bull) and conf >= 0.52:
        return "SELL", f"Bearish ML vs price ~+{prem:.0f}% vs composite fair value."
    if prem is not None and prem < -10 and ml_bull and conf >= 0.52:
        return "BUY", f"Bullish ML vs price ~{abs(prem):.0f}% below composite fair value."

    if ml_bull:
        if prem is not None and prem > 18:
            return "HOLD", f"ML bullish but price rich (~+{prem:.0f}% vs model)."
        return "BUY", f"ML bullish ({conf*100:.0f}% confidence)."
    if prem is not None and prem < -15:
        return "HOLD", f"ML bearish but price well below model (~{prem:.0f}% vs fair value)."
    return "SHORT", f"ML bearish ({conf*100:.0f}% confidence)."


def _overview_one_line_action(
    ticker: str,
    valuation: Any,
    news_items: Optional[List[dict]],
    ml_direction: int,
    ml_confidence: float,
    *,
    chart_return_pct: Optional[float] = None,
    reputation_hits: int = 0,
    reputation_legal_hits: int = 0,
    insider_alerts: int = 0,
) -> str:
    """One line: BUY / SELL / SHORT / HOLD plus brief context. Not investment advice."""
    na = "Not investment advice."
    ml_bull = int(ml_direction) == 1
    chart_weak = chart_return_pct is not None and chart_return_pct < -15
    legal_noise = reputation_legal_hits >= 2 or reputation_hits >= 4
    insider_heavy = insider_alerts >= 3

    if legal_noise:
        return f"► HOLD — Legal/consumer headlines flagged; review risk first. {na}"
    if insider_heavy and not ml_bull:
        return f"► HOLD — Multiple insider alerts; check Form 4s before acting. {na}"
    if chart_weak and not ml_bull:
        return f"► HOLD — Recent chart drawdown; confirm trend before downside bets. {na}"

    verb, why = _simple_trade_verdict(ml_direction, ml_confidence, valuation)
    return f"► {verb} — {why} {na}"


def _sig(good: bool, reason: str) -> str:
    """Return a compact inline signal tag."""
    tag = "OK" if good else "!"
    icon = "[+]" if good else "[-]"
    return f"  {icon} {reason}"


def _format_extended_company_overview(
    info: Dict[str, Any],
    ticker: str,
    price_df: Optional[pd.DataFrame] = None,
    valuation: Any = None,
    news_items: Optional[List[dict]] = None,
    ml_direction: int = 0,
    ml_confidence: float = 0.0,
    insider_alert_count: int = 0,
    ml_ready: bool = True,
) -> Tuple[str, str]:
    """
    Build a long-form dossier: business description, profile, reputation (news + external URLs),
    financials, price history, app fair value, analyst fields.
    Returns (full_scrollable_text, one_line_recommended_action).
    """
    lines: List[str] = []

    def _hdr(title: str) -> None:
        lines.append("")
        lines.append(f"━━ {title} ━━")
        lines.append("")

    _hdr("WHAT THIS COMPANY OR ASSET DOES")
    summary = (info.get("long_business_summary") or "").strip()
    src = (info.get("business_summary_source") or "").strip().lower()
    cat = (info.get("category") or "").strip()
    if summary:
        lines.append(summary)
        if src == "google":
            lines.append(
                "(Description sourced from Google — Yahoo did not provide a long business summary.)"
            )
    elif cat:
        lines.append(f"Fund / category: {cat}")
        sec_desc = _try_sec_description(ticker, quote_type=info.get("quote_type", ""))
        if sec_desc:
            lines.append("")
            lines.append(sec_desc)
        else:
            lines.append(
                "(Yahoo did not return a long description — use the issuer factsheet for objectives, holdings, and risks.)"
            )
    else:
        sec_desc = _try_sec_description(ticker, quote_type=info.get("quote_type", ""))
        if sec_desc:
            lines.append(sec_desc)
        else:
            lines.append(
                "No business summary from Yahoo or Google for this symbol. "
                "Check investor relations, SEC EDGAR filings, or the fund issuer for what the asset is."
            )

    _hdr("PROFILE, LOCATION & SCALE")
    loc_bits = []
    for key in ("address1", "city", "state", "zip", "country"):
        v = info.get(key)
        if v is not None and str(v).strip():
            loc_bits.append(str(v).strip())
    if loc_bits:
        lines.append("Address / region: " + ", ".join(loc_bits))
    emp = info.get("fullTimeEmployees")
    if emp is not None:
        try:
            lines.append(f"Full-time employees (as reported to Yahoo): {int(emp):,}")
        except (TypeError, ValueError):
            lines.append(f"Full-time employees (as reported to Yahoo): {emp}")
    officers = info.get("company_officers")
    if isinstance(officers, list) and officers:
        lines.append("Leadership (sample from Yahoo):")
        for o in officers[:6]:
            if isinstance(o, dict):
                nm, tl = o.get("name"), o.get("title")
                if nm:
                    lines.append(f"  • {nm}" + (f" — {tl}" if tl else ""))
    web = (info.get("website") or "").strip()
    if web:
        lines.append(f"Website: {web}")
    lines.append(f"Sector: {info.get('sector', 'N/A')}  |  Industry: {info.get('industry', 'N/A')}")
    cur = info.get("financialCurrency") or info.get("currency")
    if cur:
        lines.append(f"Reporting currency (field): {cur}")

    _hdr("HOLDINGS, INVESTMENTS & EMPLOYEE EQUITY (YAHOO / YFINANCE)")
    lines.append(
        "Funds/ETFs: top positions and sector weights when Yahoo exposes them. Operating companies: "
        "balance-sheet lines that look like investments / securities. Employee equity: income & cash-flow "
        "lines for stock-based compensation (grants/RSUs/options — not the same as ESPP or share sales). "
        "Verify details in SEC filings; the same snapshots appear in Niche Summary (1b–1c)."
    )
    lines.extend(_format_holdings_snapshot_lines(info.get("holdings_snapshot")))
    lines.append("")
    lines.extend(_format_employee_equity_lines(info.get("employee_equity_snapshot"), info))
    lines.append("")

    _hdr("WORKPLACE, CUSTOMERS & REPUTATION (NOT FROM YAHOO FINANCE PROFILE)")
    lines.append(
        "This block intentionally does not use Yahoo’s company-profile or ESG fields for “reputation.” "
        "Below: (1) headlines from this app’s news feed (Yahoo articles + Google News RSS + Finviz) "
        "flagged for workplace, consumer, or legal/regulatory keywords; "
        "(2) direct links to Glassdoor, Indeed, BBB, SEC EDGAR, and Google News — open in your browser to read real reviews, complaints, and filings."
    )
    rep = _reputation_snippets_from_news(news_items)
    rep_total = sum(len(rep[k]) for k in rep)
    rep_legal = len(rep.get("Legal / regulatory / courts", []) or [])
    any_rep = any(rep[k] for k in rep)
    if any_rep:
        _rep_legal_count = len(rep.get("Legal / regulatory / courts", []) or [])
        _news_banner = f"News signal: {rep_total} reputation headline(s) found"
        _news_banner += _sig(_rep_legal_count == 0, "no legal/regulatory headlines detected -- reputation risk appears low" if _rep_legal_count == 0 else f"{_rep_legal_count} legal/regulatory headline(s) detected -- regulatory risk is elevated")
        lines.append(_news_banner)
        for cat, items in rep.items():
            if not items:
                continue
            lines.append(f"{cat}:")
            lines.extend(items)
    else:
        lines.append(
            "No headlines in the current news batch matched reputation keywords -- "
            "still check Glassdoor / Indeed / BBB / SEC and use View all news on the dashboard."
            + _sig(True, "no negative reputation headlines in current news feed")
        )
    cname = (info.get("long_name") or info.get("name") or ticker).strip()
    lines.append("")
    lines.append("External diligence (copy URL or use buttons under this panel):")
    for label, url in _external_diligence_urls(cname, ticker).items():
        lines.append(f"  • {label}: {url}")
    ins_s = _overview_fmt_ownership_pct(info.get("heldPercentInsiders"))
    inst_s = _overview_fmt_ownership_pct(info.get("heldPercentInstitutions"))
    _ins_raw = _overview_coerce_float(info.get("heldPercentInsiders"))
    _inst_raw = _overview_coerce_float(info.get("heldPercentInstitutions"))
    if ins_s or inst_s:
        lines.append("")
        lines.append("Ownership (data vendor / Yahoo quote fields — not reputation):")
        if ins_s:
            _insline = f"  • Insiders: {ins_s}"
            if _ins_raw is not None:
                _insline += _sig(_ins_raw > 0.05, "insiders own 5%+ -- management has skin in the game" if _ins_raw > 0.05 else "low insider ownership -- less alignment between management and shareholders")
            lines.append(_insline)
        if inst_s:
            _instline = f"  • Institutions: {inst_s}"
            if _inst_raw is not None:
                _instline += _sig(_inst_raw > 0.50, "majority institutional ownership signals broad professional confidence" if _inst_raw > 0.50 else "low institutional ownership may mean less analyst coverage and liquidity")
            lines.append(_instline)

    _hdr("FINANCIALS & VALUATION RATIOS (AS REPORTED / TRAILING)")
    mc = _overview_coerce_float(info.get("market_cap") or info.get("marketCap"))
    if mc:
        lines.append(f"Market cap: {_overview_fmt_compact_money(mc)}")
    ev = _overview_coerce_float(info.get("enterpriseValue"))
    if ev:
        lines.append(f"Enterprise value: {_overview_fmt_compact_money(ev)}")
    etr = _overview_coerce_float(info.get("enterpriseToRevenue"))
    ete = _overview_coerce_float(info.get("enterpriseToEbitda"))
    if etr is not None:
        _etr_sig = _sig(etr < 5, "low revenue multiple leaves room for upside" if etr < 5 else "high multiple means market already prices in strong growth")
        lines.append(f"EV / revenue: {etr:.2f}" + _etr_sig)
    if ete is not None:
        _ete_sig = _sig(ete < 15, "below-average EBITDA multiple suggests reasonable valuation" if ete < 15 else "elevated EV/EBITDA means the stock is priced for perfection")
        lines.append(f"EV / EBITDA: {ete:.2f}" + _ete_sig)
    _fcf_val = _overview_coerce_float(info.get("freeCashflow"))
    _debt_val = _overview_coerce_float(info.get("totalDebt"))
    _cash_val = _overview_coerce_float(info.get("totalCash"))
    for label, key in (
        ("Revenue (total)", "totalRevenue"),
        ("Gross profit", "grossProfits"),
        ("EBITDA", "ebitda"),
        ("Operating cash flow", "operatingCashflow"),
        ("Free cash flow", "freeCashflow"),
        ("Total cash", "totalCash"),
        ("Total debt", "totalDebt"),
    ):
        v = _overview_coerce_float(info.get(key))
        if v:
            _mline = f"{label}: {_overview_fmt_compact_money(v)}"
            if key == "freeCashflow":
                _mline += _sig(v > 0, "positive FCF means the business generates real cash" if v > 0 else "negative FCF means the company is burning cash")
            elif key == "operatingCashflow":
                _mline += _sig(v > 0, "positive operating cash flow shows core business earns cash" if v > 0 else "negative operating cash flow signals core business is not self-funding")
            elif key == "totalDebt" and _cash_val is not None:
                _nd = v - _cash_val
                _mline += _sig(_nd <= 0, "cash exceeds debt so the balance sheet is net-debt-free" if _nd <= 0 else "net debt position adds financial risk if earnings soften")
            elif key == "totalCash" and _debt_val is not None:
                _mline += _sig(v >= _debt_val, "cash covers all debt, a fortress balance sheet" if v >= _debt_val else "debt exceeds cash, so refinancing risk is worth watching")
            lines.append(_mline)
    for label, key in (
        ("Profit margin", "profitMargins"),
        ("Operating margin", "operatingMargins"),
        ("EBITDA margin", "ebitdaMargins"),
    ):
        _mraw = _overview_coerce_float(info.get(key))
        s = _overview_fmt_pct_field(info.get(key))
        if s:
            _mline = f"{label}: {s}"
            if _mraw is not None:
                if key == "profitMargins":
                    _mline += _sig(_mraw > 0.10, "double-digit net margin shows strong pricing power" if _mraw > 0.10 else ("thin margin leaves little cushion for cost shocks" if _mraw > 0 else "negative margin means the company loses money on every dollar of revenue"))
                elif key == "operatingMargins":
                    _mline += _sig(_mraw > 0.15, "healthy operating margin indicates efficient cost control" if _mraw > 0.15 else ("slim operating margin means small revenue dips can swing to a loss" if _mraw > 0 else "negative operating margin signals the core business is not yet profitable"))
                elif key == "ebitdaMargins":
                    _mline += _sig(_mraw > 0.20, "strong EBITDA margin reflects good earnings before financing costs" if _mraw > 0.20 else "low EBITDA margin means most revenue is consumed by operating costs")
            lines.append(_mline)
    _roe_raw = _overview_coerce_float(info.get("returnOnEquity"))
    _roa_raw = _overview_coerce_float(info.get("returnOnAssets"))
    roe = _overview_fmt_pct_field(info.get("returnOnEquity"))
    roa = _overview_fmt_pct_field(info.get("returnOnAssets"))
    if roe:
        _roeline = f"Return on equity (ROE): {roe}"
        if _roe_raw is not None:
            _roeline += _sig(_roe_raw > 0.15, "above-15% ROE signals management creates strong shareholder value" if _roe_raw > 0.15 else ("decent but below-15% ROE -- not exceptional capital efficiency" if _roe_raw > 0 else "negative ROE means the company is destroying shareholder equity"))
        lines.append(_roeline)
    if roa:
        _roaline = f"Return on assets (ROA): {roa}"
        if _roa_raw is not None:
            _roaline += _sig(_roa_raw > 0.05, "above-5% ROA shows assets are deployed productively" if _roa_raw > 0.05 else ("low ROA suggests assets are not generating enough profit" if _roa_raw > 0 else "negative ROA means the asset base is losing money"))
        lines.append(_roaline)
    de = _overview_coerce_float(info.get("debtToEquity"))
    if de is not None:
        _deline = f"Debt / equity: {de:.2f}"
        _deline += _sig(de < 100, "manageable leverage -- equity comfortably covers debt" if de < 100 else "high leverage amplifies both gains and losses; watch interest coverage")
        lines.append(_deline)
    for label, key in (
        ("Revenue growth (Yahoo field)", "revenueGrowth"),
        ("Earnings growth", "earningsGrowth"),
        ("Quarterly earnings growth", "earningsQuarterlyGrowth"),
    ):
        _grow_raw = _overview_coerce_float(info.get(key))
        s = _overview_fmt_pct_field(info.get(key))
        if s:
            _gline = f"{label}: {s}"
            if _grow_raw is not None:
                _gline += _sig(_grow_raw > 0.05, "above-5% growth supports a premium valuation" if _grow_raw > 0.05 else ("low or flat growth limits upside unless valuation is cheap" if _grow_raw >= 0 else "declining revenues are a red flag for the business outlook"))
            lines.append(_gline)
    eps_t = _overview_coerce_float(info.get("trailingEps"))
    eps_f = _overview_coerce_float(info.get("forwardEps"))
    if eps_t is not None:
        _epsline = f"Trailing EPS: {eps_t:.2f}"
        _epsline += _sig(eps_t > 0, "positive EPS confirms the company is currently profitable" if eps_t > 0 else "negative trailing EPS means the company lost money over the past year")
        lines.append(_epsline)
    if eps_f is not None:
        _fepsline = f"Forward EPS (consensus-style field): {eps_f:.2f}"
        if eps_t is not None and eps_t != 0:
            _fepsline += _sig(eps_f > eps_t, "analysts expect earnings growth -- a bullish signal" if eps_f > eps_t else "analysts expect earnings to shrink -- watch for guidance cuts")
        else:
            _fepsline += _sig(eps_f > 0, "positive forward EPS forecast suggests a path to profitability" if eps_f > 0 else "negative forward EPS means losses are expected to continue")
        lines.append(_fepsline)
    for label, key in (
        ("Trailing P/E", "trailingPE"),
        ("Forward P/E", "forwardPE"),
        ("P/B", "priceToBook"),
        ("P/S (TTM)", "priceToSalesTrailing12Months"),
        ("PEG", "pegRatio"),
    ):
        v = _overview_coerce_float(info.get(key))
        if v is not None:
            _vline = f"{label}: {v:.2f}"
            if key == "trailingPE":
                _vline += _sig(0 < v < 25, "reasonable trailing P/E -- not overpaying for current earnings" if 0 < v < 25 else ("elevated P/E requires sustained earnings growth to justify the price" if v >= 25 else "negative P/E means no trailing earnings"))
            elif key == "forwardPE":
                _vline += _sig(0 < v < 20, "low forward P/E suggests attractive entry on expected earnings" if 0 < v < 20 else ("high forward P/E means growth expectations are already priced in" if v >= 20 else "negative forward P/E means losses are expected ahead"))
            elif key == "priceToBook":
                _vline += _sig(0 < v < 3, "below-3x P/B offers margin of safety relative to net assets" if 0 < v < 3 else "high P/B relies on intangible value -- watch if growth disappoints")
            elif key == "priceToSalesTrailing12Months":
                _vline += _sig(v < 5, "below-5x P/S is reasonable for most sectors" if v < 5 else "high P/S requires strong future revenue growth to hold up")
            elif key == "pegRatio":
                _vline += _sig(0 < v < 1.5, "PEG below 1.5 suggests growth is not yet fully priced in" if 0 < v < 1.5 else "PEG above 1.5 means growth expectations may already be priced in")
            lines.append(_vline)
    bv = _overview_coerce_float(info.get("bookValue"))
    if bv is not None:
        lines.append(f"Book value per share (field): ${bv:.2f}")
    esg = info.get("esg_scores")
    if isinstance(esg, dict) and esg:
        lines.append("")
        lines.append("Vendor ESG scores (Yahoo/Refinitiv-style fields — separate from reputation section above):")
        for label, k in (
            ("Total ESG", "totalEsg"),
            ("Environment", "environmentScore"),
            ("Social", "socialScore"),
            ("Governance", "governanceScore"),
        ):
            v = esg.get(k)
            if v is not None:
                lines.append(f"  • {label}: {v}")

    _hdr("PRICE & PAST MARKET PERFORMANCE")
    ph = _compute_asset_price_overview_stats(price_df)
    chart_ret_for_action = ph.get("Total return over your selected chart period")
    chart_days = ph.pop("_chart_days", None)
    hw = ph.pop("_high_window", None)
    lw = ph.pop("_low_window", None)
    if chart_days:
        lines.append(f"Your analysis chart: {chart_days} trading days of daily closes.")
    for k, v in ph.items():
        if isinstance(v, float):
            if "volatility" in k.lower():
                _pline = f"{k}: {v:.1f}%"
                _pline += _sig(v < 30, "below-30% annualized volatility is relatively calm for equities" if v < 30 else "high volatility means larger price swings -- size positions accordingly")
                lines.append(_pline)
            else:
                sign = "+" if v >= 0 else ""
                _pline = f"{k}: {sign}{v:.2f}%"
                if "return" in k.lower():
                    _pline += _sig(v >= 0, "positive return over this period -- price trend is constructive" if v >= 0 else "negative return -- stock has been in a downtrend over this window")
                lines.append(_pline)
    yh = _overview_coerce_float(info.get("fiftyTwoWeekHigh"))
    yl = _overview_coerce_float(info.get("fiftyTwoWeekLow"))
    if yh is not None and yl is not None:
        lines.append(f"52-week range (Yahoo): ${yl:,.2f} – ${yh:,.2f}")
    if hw is not None and lw is not None:
        lines.append(f"High / low over chart window: ${lw:,.2f} – ${hw:,.2f}")
    ma50 = _overview_coerce_float(info.get("fiftyDayAverage"))
    ma200 = _overview_coerce_float(info.get("twoHundredDayAverage"))
    _last_close_pv = None
    if price_df is not None and not price_df.empty:
        try:
            _last_close_pv = float(price_df["Close"].iloc[-1])
        except Exception:
            pass
    if ma50 is not None:
        _maline = f"50-day average price (Yahoo): ${ma50:,.2f}"
        if _last_close_pv is not None:
            _maline += _sig(_last_close_pv > ma50, "price above 50-day MA -- short-term trend is up" if _last_close_pv > ma50 else "price below 50-day MA -- short-term momentum is negative")
        lines.append(_maline)
    if ma200 is not None:
        _ma200line = f"200-day average price (Yahoo): ${ma200:,.2f}"
        if _last_close_pv is not None:
            _ma200line += _sig(_last_close_pv > ma200, "price above 200-day MA -- long-term uptrend intact" if _last_close_pv > ma200 else "price below 200-day MA -- long-term trend is bearish")
        lines.append(_ma200line)
    b = _overview_coerce_float(info.get("beta"))
    if b is not None:
        _bline = f"Beta (Yahoo): {b:.2f}"
        _bline += _sig(0.5 <= b <= 1.5, "beta near 1 means stock moves roughly in line with the market" if 0.5 <= b <= 1.5 else ("low beta -- defensive, less volatile than the market" if b < 0.5 else "high beta above 1.5 -- amplified market swings, higher risk/reward"))
        lines.append(_bline)
    _ch52_raw = _overview_coerce_float(info.get("52WeekChange"))
    ch52 = _overview_fmt_pct_field(info.get("52WeekChange"))
    _sp52_raw = _overview_coerce_float(info.get("SandP52WeekChange"))
    if ch52:
        _chline = f"52-week price change (Yahoo field): {ch52}"
        if _ch52_raw is not None:
            if _sp52_raw is not None:
                _outperf = _ch52_raw > _sp52_raw
                _chline += _sig(_outperf, "outperforming the S&P 500 over the past year -- relative strength is positive" if _outperf else "underperforming the S&P 500 over the past year -- lagging the broad market")
            else:
                _chline += _sig(_ch52_raw >= 0, "stock has gained over the past year" if _ch52_raw >= 0 else "stock has lost value over the past year")
        lines.append(_chline)
    sp52 = _overview_fmt_pct_field(info.get("SandP52WeekChange"))
    if sp52:
        lines.append(f"S&P 500 52-week change (comparison field): {sp52}")
    lines.append(
        "Past price performance does not predict future results; use alongside fundamentals and your own risk limits."
    )

    _hdr("THIS APP’S FAIR-VALUE VIEW (EDUCATIONAL MODEL)")
    if valuation is not None and getattr(valuation, "composite_fair_value", None):
        cfv = valuation.composite_fair_value
        cp = getattr(valuation, "current_price", None) or 0
        verdict = getattr(valuation, "composite_verdict", "")
        mu = getattr(valuation, "methods_used", 0)
        if cfv and cfv > 0:
            lines.append(f"Composite fair value (7-method blend): ${cfv:,.2f}")
            if cp:
                lines.append(f"Price used in model: ${float(cp):,.2f}")
            try:
                ud = valuation.upside_downside()
            except Exception:
                ud = None
            if ud is not None:
                sign = "+" if ud >= 0 else ""
                _udline = f"Implied move vs composite fair value: {sign}{ud:.1f}%"
                _udline += _sig(ud >= 0, f"model sees {sign}{ud:.1f}% upside -- stock may be undervalued" if ud >= 0 else f"model sees {ud:.1f}% downside -- stock may be trading above fair value")
                lines.append(_udline)
            _mu_warn_txt = "  [Low data quality — fewer than 3 methods reliable]" if int(mu) < 3 else ""
            _verdline = f"Fair Value based on {int(mu)}/7 methods{_mu_warn_txt}  |  Verdict: {verdict}"
            _verdline += _sig(any(k in verdict.upper() for k in ("UNDERVALUED", "FAIRLY VALUED")), "valuation model suggests the stock is not expensive" if any(k in verdict.upper() for k in ("UNDERVALUED", "FAIRLY VALUED")) else "valuation model flags the stock as potentially overpriced")
            lines.append(_verdline)
        lines.append(
            "Composite uses P/E (15%), DCF (25%), EV/EBITDA (20%), PEG (12%), P/FCF (10%), P/B (10%), Graham (8%) — not a forecast of future returns."
        )
    else:
        lines.append("Fair-value composite unavailable this run — see Fair Value Tracker and Detailed Valuation below.")

    _hdr("ANALYST CONSENSUS & FORWARD-LOOKING FIELDS (YAHOO)")
    lines.append(
        "Targets and growth fields are third-party data; they can be stale, wrong for your horizon, or missing for ETFs."
    )
    tk_mean = _overview_coerce_float(info.get("targetMeanPrice"))
    tk_hi = _overview_coerce_float(info.get("targetHighPrice"))
    tk_lo = _overview_coerce_float(info.get("targetLowPrice"))
    tk_med = _overview_coerce_float(info.get("targetMedianPrice"))
    parts = []
    if tk_lo is not None and tk_hi is not None:
        parts.append(f"target range ~ ${tk_lo:,.2f} – ${tk_hi:,.2f}")
    if tk_mean is not None:
        parts.append(f"mean target ~ ${tk_mean:,.2f}")
    if tk_med is not None:
        parts.append(f"median target ~ ${tk_med:,.2f}")
    if parts:
        _stline = "Street price targets: " + " " + "|".join(parts)
        _tk_mean2 = _overview_coerce_float(info.get("targetMeanPrice"))
        if _tk_mean2 is not None:
            try:
                from yfinance import Ticker as _YFT
                _last_px = _YFT(ticker).fast_info.get("lastPrice") if False else None
            except Exception:
                _last_px = None
            # Use price_df last close if available
            if price_df is not None and not price_df.empty:
                try:
                    _last_px = float(price_df["Close"].iloc[-1])
                except Exception:
                    pass
            if _last_px and _last_px > 0:
                _upside = (_tk_mean2 - _last_px) / _last_px * 100
                _stline += _sig(_upside > 0, f"analysts mean target implies {_upside:+.1f}% upside from current price" if _upside > 0 else f"analysts mean target implies {_upside:.1f}% downside -- consensus is cautious")
        lines.append(_stline)
    nao = info.get("numberOfAnalystOpinions")
    if nao is not None:
        try:
            _nao_i = int(nao)
            _naoline = f"Analyst opinion count (field): {nao}"
            _naoline += _sig(_nao_i >= 5, "covered by 5+ analysts -- solid consensus visibility" if _nao_i >= 5 else "fewer than 5 analyst opinions -- consensus may be less reliable")
            lines.append(_naoline)
        except (TypeError, ValueError):
            lines.append(f"Analyst opinion count (field): {nao}")
    rk = info.get("recommendationKey")
    rm = info.get("recommendationMean")
    if rk:
        _rkline = f"Recommendation key: {rk}"
        _rk_lower = str(rk).lower().replace(" ", "_")
        _bullish_rk = {"buy", "strong_buy", "strongbuy", "outperform", "overweight"}
        _bearish_rk = {"sell", "strong_sell", "strongsell", "underperform", "underweight"}
        if _rk_lower in _bullish_rk:
            _rkline += _sig(True, "analyst consensus leans bullish -- Wall Street favors this stock")
        elif _rk_lower in _bearish_rk:
            _rkline += _sig(False, "analyst consensus leans bearish -- Wall Street is cautious")
        else:
            _rkline += _sig(True, "neutral analyst consensus -- no strong directional conviction from the Street")
        lines.append(_rkline)
    if rm is not None:
        try:
            _rm_f = float(rm)
            _rmline = f"Recommendation mean (field): {rm}"
            _rmline += _sig(_rm_f <= 2.5, "mean score leans toward Buy on Yahoo scale (lower=better, 1=Strong Buy)" if _rm_f <= 2.5 else "mean score leans toward Hold/Sell on Yahoo scale (lower=better, 1=Strong Buy)")
            lines.append(_rmline)
        except (TypeError, ValueError):
            lines.append(f"Recommendation mean (field): {rm}")
    nfy = info.get("nextFiscalYearEnd")
    mrq = info.get("mostRecentQuarter")
    if nfy:
        lines.append(f"Next fiscal year end (field): {nfy}")
    if mrq:
        lines.append(f"Most recent quarter (field): {mrq}")

    sh = info.get("sharesShort")
    spof = _overview_fmt_pct_field(info.get("shortPercentOfFloat"))
    if sh is not None or spof:
        _hdr("SHORT INTEREST & FLOAT (YAHOO)")
        if sh is not None:
            lines.append(f"Shares sold short (field): {sh}")
        if spof:
            _spof_raw2 = _overview_coerce_float(info.get("shortPercentOfFloat"))
            _spofline = f"Short % of float: {spof}"
            if _spof_raw2 is not None:
                _spofline += _sig(_spof_raw2 < 0.10, "below 10% short interest -- not a heavily shorted stock" if _spof_raw2 < 0.10 else "above 10% short interest -- high short can fuel a squeeze but reflects bearish conviction")
            lines.append(_spofline)

    lines.append("")
    lines.append("━━ DISCLAIMER ━━")
    lines.append(
        "Figures combine Yahoo Finance quote/fundamentals, this app’s models, and third-party news headlines. "
        "Fields may be missing or restated. Educational context only — not investment, tax, or legal advice."
    )
    lines.append("")
    lines.append("━━ RECOMMENDED ACTION (ONE LINE — EDUCATIONAL ONLY) ━━")
    if not ml_ready:
        overview_action_line = "ML analysis in progress — action line updates when training completes."
    else:
        overview_action_line = _overview_one_line_action(
            ticker,
            valuation,
            news_items,
            ml_direction,
            ml_confidence,
            chart_return_pct=chart_ret_for_action if isinstance(chart_ret_for_action, float) else None,
            reputation_hits=rep_total,
            reputation_legal_hits=rep_legal,
            insider_alerts=int(insider_alert_count or 0),
        )
    lines.append(overview_action_line)
    return ("\n".join(lines).strip(), overview_action_line)


# ─────────────────────────────────────────────────────────────────────────────
# Google-style stock / industry search
# ─────────────────────────────────────────────────────────────────────────────

_SEARCH_NOISE = frozenset([
    "stocks", "shares", "companies", "company", "sector", "industry", "industries",
    "etf", "fund", "funds", "investing", "investment", "market", "the", "a", "an",
    "and", "or", "of", "in", "for", "to", "with", "related",
])

# Curated themes — industry-curated ticker lists selected by business activity,
# not by company name. This is the primary source for well-known themes.
_SEARCH_THEMES: dict = {
    "quantum_computing": {
        "name": "Quantum Computing",
        "description": "Quantum processors, qubits, error correction, and quantum-classical hybrid systems.",
        "keywords": ["quantum", "quantum computing", "qubit", "qubits", "quantum processor",
                     "quantum hardware", "quantum software", "quantum algorithm", "quantum tech"],
        "tickers": ["IBM", "GOOGL", "MSFT", "IONQ", "RGTI", "QUBT", "NVDA", "QBTS",
                    "QTUM", "ARQQ", "QMCO", "HON", "INTC"],
    },
    "artificial_intelligence": {
        "name": "Artificial Intelligence",
        "description": "AI infrastructure, foundation models, chips, and AI-powered applications.",
        "keywords": ["ai", "artificial intelligence", "machine learning", "llm", "generative",
                     "deep learning", "chatgpt", "neural network", "large language model",
                     "gpt", "genai", "gen ai"],
        "tickers": ["NVDA", "MSFT", "GOOGL", "META", "AMZN", "AMD", "PLTR", "AI",
                    "SOUN", "BBAI", "TSLA", "ORCL", "IBM", "SNOW", "DDOG"],
    },
    "electric_vehicles": {
        "name": "Electric Vehicles",
        "description": "EV manufacturers, battery technology, and charging infrastructure.",
        "keywords": ["ev", "electric vehicle", "electric vehicles", "electric car", "electric cars",
                     "battery", "charging", "tesla", "evs"],
        "tickers": ["TSLA", "RIVN", "LCID", "NIO", "GM", "F", "CHPT", "EVGO",
                    "BLNK", "XPEV", "LI", "NKLA", "FSR", "QS"],
    },
    "cybersecurity": {
        "name": "Cybersecurity",
        "description": "Network security, endpoint protection, identity management, and threat intelligence.",
        "keywords": ["cyber", "cybersecurity", "security", "hacking", "firewall", "endpoint",
                     "zero trust", "ransomware", "threat", "infosec", "data protection"],
        "tickers": ["CRWD", "PANW", "ZS", "FTNT", "NET", "OKTA", "S", "CYBR",
                    "TENB", "QLYS", "RPD", "VRNS", "SAIL", "HACK"],
    },
    "semiconductors": {
        "name": "Semiconductors",
        "description": "Chip design, fabrication, and semiconductor equipment manufacturers.",
        "keywords": ["semiconductor", "semiconductors", "chip", "chips", "wafer",
                     "integrated circuit", "cpu", "gpu", "fab", "foundry", "silicon", "transistor"],
        "tickers": ["NVDA", "AMD", "INTC", "QCOM", "AVGO", "MU", "AMAT", "LRCX",
                    "KLAC", "TXN", "MRVL", "WOLF", "ON", "NXPI", "TSM", "ASML", "SOXX"],
    },
    "cloud_computing": {
        "name": "Cloud Computing",
        "description": "Cloud infrastructure, platform services, and SaaS providers.",
        "keywords": ["cloud", "saas", "paas", "iaas", "cloud computing", "aws", "azure",
                     "cloud services", "cloud storage", "serverless"],
        "tickers": ["AMZN", "MSFT", "GOOGL", "CRM", "NOW", "SNOW", "NET", "DDOG",
                    "TEAM", "ZM", "BOX", "WDAY", "VEEV", "MDB"],
    },
    "biotech": {
        "name": "Biotechnology",
        "description": "Drug discovery, gene therapy, mRNA, and next-gen biopharmaceuticals.",
        "keywords": ["biotech", "biotechnology", "gene therapy", "mrna", "crispr", "genomics",
                     "drug discovery", "biopharma", "gene editing", "clinical trial", "fda"],
        "tickers": ["AMGN", "GILD", "BIIB", "MRNA", "REGN", "VRTX", "BNTX", "BEAM",
                    "CRSP", "EDIT", "NTLA", "RXRX", "SANA", "FATE", "BLUE"],
    },
    "renewable_energy": {
        "name": "Renewable Energy",
        "description": "Solar, wind, hydrogen, and clean energy infrastructure companies.",
        "keywords": ["renewable", "renewable energy", "solar", "wind", "clean energy",
                     "green energy", "hydrogen", "esg", "sustainable", "solar panel", "wind turbine"],
        "tickers": ["NEE", "ENPH", "SEDG", "FSLR", "PLUG", "BE", "RUN", "CSIQ",
                    "ARRY", "MAXN", "SPWR", "NOVA", "AY", "ICLN"],
    },
    "space_aerospace": {
        "name": "Space & Aerospace",
        "description": "Satellite operators, launch vehicles, and aerospace defense.",
        "keywords": ["space", "satellite", "satellites", "rocket", "rockets", "aerospace",
                     "launch", "orbit", "nasa", "spacex", "moon", "mars", "spacecraft"],
        "tickers": ["BA", "LMT", "NOC", "RKLB", "ASTS", "LUNR", "SPCE", "ASTR",
                    "KTOS", "HEI", "TDG", "MAXR"],
    },
    "fintech": {
        "name": "Fintech & Digital Payments",
        "description": "Digital payments, neobanks, buy-now-pay-later, and embedded finance.",
        "keywords": ["fintech", "payments", "digital payments", "neobank", "bnpl",
                     "digital banking", "payment processing", "money transfer", "wallet"],
        "tickers": ["SQ", "PYPL", "SOFI", "AFRM", "UPST", "NU", "HOOD", "V",
                    "MA", "FI", "FIS", "PAYO", "FLYW"],
    },
    "crypto_blockchain": {
        "name": "Crypto & Blockchain",
        "description": "Cryptocurrency exchanges, Bitcoin miners, and blockchain infrastructure.",
        "keywords": ["crypto", "cryptocurrency", "bitcoin", "blockchain", "defi", "web3",
                     "btc", "mining", "ethereum", "digital currency", "nft", "coinbase"],
        "tickers": ["COIN", "MSTR", "RIOT", "MARA", "HUT", "CLSK", "IREN",
                    "BTBT", "BITF", "CIFR", "WGMI", "BITO"],
    },
    "defense": {
        "name": "Defense & Military",
        "description": "Defense contractors, weapons systems, drones, and military technology.",
        "keywords": ["defense", "military", "weapons", "pentagon", "nato", "missile",
                     "drone", "drones", "army", "navy", "defense contractor", "combat"],
        "tickers": ["LMT", "RTX", "NOC", "GD", "BA", "TDG", "HEI", "LDOS",
                    "CACI", "KTOS", "AVAV", "PLTR", "AXON"],
    },
    "nuclear_energy": {
        "name": "Nuclear Energy",
        "description": "Nuclear power generation, uranium mining, and small modular reactors.",
        "keywords": ["nuclear", "uranium", "smr", "small modular reactor", "nuclear power",
                     "fission", "nuclear energy", "nuclear plant", "atomic"],
        "tickers": ["CEG", "VST", "ETR", "CCJ", "UEC", "BWXT", "LEU", "NNE",
                    "OKLO", "SMR", "URG", "DNN", "UUUU"],
    },
    "robotics_automation": {
        "name": "Robotics & Automation",
        "description": "Industrial robots, autonomous systems, and AI-driven factory automation.",
        "keywords": ["robotics", "robot", "robots", "automation", "autonomous", "self-driving",
                     "industrial", "factory", "warehouse", "autonomous vehicles"],
        "tickers": ["ROK", "ISRG", "TER", "IRBT", "PATH", "AZPN", "ABB",
                    "BRKS", "NVDA", "ACMR", "ONTO"],
    },
    "healthcare": {
        "name": "Healthcare & Pharma",
        "description": "Hospitals, pharma companies, medical devices, and healthcare services.",
        "keywords": ["healthcare", "health", "pharma", "pharmaceutical", "drug", "drugs",
                     "medicine", "medical", "hospital", "health insurance"],
        "tickers": ["JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY", "TMO", "ABT",
                    "MDT", "SYK", "ISRG", "HCA", "CVS", "CI"],
    },
    "energy_oil_gas": {
        "name": "Energy, Oil & Gas",
        "description": "Oil producers, refiners, natural gas companies, and energy infrastructure.",
        "keywords": ["oil", "gas", "energy", "petroleum", "crude", "natural gas",
                     "lng", "pipeline", "refinery", "fossil fuel"],
        "tickers": ["XOM", "CVX", "COP", "SLB", "EOG", "PXD", "MPC", "PSX",
                    "VLO", "OXY", "HAL", "DVN", "FANG", "BKR"],
    },
    "streaming_media": {
        "name": "Streaming & Media",
        "description": "Video streaming services, content studios, and digital media platforms.",
        "keywords": ["streaming", "netflix", "video", "content", "media", "ott",
                     "entertainment", "movies", "tv", "television", "music streaming"],
        "tickers": ["NFLX", "DIS", "WBD", "PARA", "AMZN", "SPOT", "ROKU",
                    "FUBO", "SIRI", "IMAX"],
    },
    "gaming": {
        "name": "Gaming & Esports",
        "description": "Video game publishers, esports platforms, gaming hardware, and virtual worlds.",
        "keywords": ["gaming", "esports", "video games", "video game", "game", "games",
                     "roblox", "metaverse", "console", "playstation", "xbox", "nintendo"],
        "tickers": ["MSFT", "EA", "TTWO", "RBLX", "U", "SNY", "NTDOY", "PLTK", "MGAM"],
    },
    "5g_telecom": {
        "name": "5G & Telecom",
        "description": "5G network buildout, wireless carriers, and telecom tower infrastructure.",
        "keywords": ["5g", "telecom", "telecommunications", "wireless", "spectrum",
                     "tower", "network", "broadband", "fiber", "connectivity"],
        "tickers": ["QCOM", "T", "VZ", "TMUS", "ERIC", "NOK", "AVGO", "AMT",
                    "CCI", "SBAC", "LUMN", "CHTR"],
    },
    "real_estate": {
        "name": "Real Estate & REITs",
        "description": "Real estate investment trusts, homebuilders, and property platforms.",
        "keywords": ["real estate", "reit", "reits", "property", "housing", "mortgage",
                     "homebuilder", "commercial real estate", "apartments", "landlord"],
        "tickers": ["VNQ", "AMT", "PLD", "EQIX", "CCI", "SPG", "O", "WELL",
                    "AVB", "EQR", "DHI", "LEN", "PHM", "TOL"],
    },
    "cannabis": {
        "name": "Cannabis & Marijuana",
        "description": "Cannabis cultivators, processors, dispensaries, and ancillary businesses.",
        "keywords": ["cannabis", "marijuana", "weed", "pot", "hemp", "thc", "cbd",
                     "dispensary", "cultivation", "420", "cannabi"],
        "tickers": ["CGC", "TLRY", "ACB", "CRON", "VFF", "CURLF", "GTBIF",
                    "TCNNF", "AYRWF", "IIPR", "HYFM", "SMG"],
    },
    "restaurants": {
        "name": "Restaurants & Fast Food",
        "description": "Restaurant chains, fast food operators, and food service companies.",
        "keywords": ["restaurant", "restaurants", "fast food", "food service", "burger",
                     "pizza", "dining", "qsr", "casual dining", "coffee shop", "cafe"],
        "tickers": ["MCD", "SBUX", "CMG", "YUM", "QSR", "DPZ", "WEN", "JACK",
                    "SHAK", "TXRH", "DINE", "CAKE", "EAT", "DRI"],
    },
    "airlines": {
        "name": "Airlines & Aviation",
        "description": "Commercial airlines, regional carriers, and aviation services.",
        "keywords": ["airline", "airlines", "aviation", "flying", "flight", "plane",
                     "aircraft", "air travel", "passenger", "air cargo"],
        "tickers": ["DAL", "UAL", "AAL", "LUV", "ALK", "JBLU", "SAVE", "HA",
                    "ULCC", "SKYW", "MESA", "JETS"],
    },
    "hotels_hospitality": {
        "name": "Hotels & Hospitality",
        "description": "Hotel chains, resorts, cruise lines, and travel hospitality companies.",
        "keywords": ["hotel", "hotels", "hospitality", "resort", "lodging", "accommodation",
                     "motel", "cruise", "vacation", "travel", "airbnb"],
        "tickers": ["MAR", "HLT", "H", "IHG", "WH", "CHH", "STAY", "RCL",
                    "CCL", "NCLH", "ABNB", "EXPE", "BKNG"],
    },
    "mining_metals": {
        "name": "Mining & Metals",
        "description": "Gold, silver, copper, and diversified mining companies.",
        "keywords": ["mining", "gold", "silver", "copper", "precious metals", "ore",
                     "mineral", "metals", "iron", "nickel", "zinc", "commodity"],
        "tickers": ["NEM", "GOLD", "AEM", "WPM", "FNV", "RGLD", "AGI", "HL",
                    "PAAS", "FCX", "SCCO", "AA", "X", "CLF", "MP"],
    },
    "luxury_goods": {
        "name": "Luxury Goods & Fashion",
        "description": "Luxury brands, high-end fashion, jewelry, and premium consumer goods.",
        "keywords": ["luxury", "luxury goods", "fashion", "designer", "high end", "premium",
                     "jewelry", "watches", "couture", "lvmh", "gucci", "prada"],
        "tickers": ["LVMUY", "HESAY", "PPRUY", "CFRUY", "BURBY", "RMS", "MONC",
                    "RL", "TPR", "CPRI", "MOV", "SIG"],
    },
    "social_media": {
        "name": "Social Media & Internet",
        "description": "Social media platforms, digital advertising, and internet content companies.",
        "keywords": ["social media", "social network", "facebook", "instagram", "tiktok",
                     "twitter", "youtube", "reddit", "snap", "pinterest", "linkedin",
                     "digital advertising", "ad tech", "content creator"],
        "tickers": ["META", "SNAP", "PINS", "RDDT", "GOOGL", "TWTR", "MTCH",
                    "IAC", "TTD", "MGNI", "PUBM", "APP"],
    },
    "agriculture": {
        "name": "Agriculture & Farming",
        "description": "Crop producers, agricultural inputs, fertilizers, and farm equipment.",
        "keywords": ["agriculture", "farming", "farm", "crops", "fertilizer", "seeds",
                     "agri", "agricultural", "grain", "livestock", "food production"],
        "tickers": ["DE", "CNH", "AGCO", "MOS", "NTR", "CF", "ADM", "BG",
                    "CTVA", "FMC", "ANDE", "CALM"],
    },
    "gambling_casinos": {
        "name": "Gambling & Casinos",
        "description": "Casinos, sports betting, online gambling, and gaming operators.",
        "keywords": ["gambling", "casino", "casinos", "betting", "sports betting", "poker",
                     "lottery", "slots", "wager", "odds", "sportsbook", "online gambling"],
        "tickers": ["MGM", "WYNN", "LVS", "CZR", "PENN", "DKNG", "RSI", "GENI",
                    "BALY", "EVRI", "GAN", "SGMS"],
    },
    "alcohol_beverages": {
        "name": "Alcohol & Beverages",
        "description": "Beer, wine, spirits, non-alcoholic beverages, and beverage distributors.",
        "keywords": ["alcohol", "beer", "wine", "spirits", "beverage", "brewery", "brewers",
                     "whiskey", "vodka", "liquor", "distillery", "drinks", "seltzer"],
        "tickers": ["BUD", "TAP", "SAM", "STZ", "BF.B", "DEO", "CBRWY",
                    "MNST", "KO", "PEP", "CELH", "FIZZ"],
    },
    "shipping_logistics": {
        "name": "Shipping & Logistics",
        "description": "Freight carriers, shipping companies, logistics providers, and couriers.",
        "keywords": ["shipping", "logistics", "freight", "cargo", "delivery", "supply chain",
                     "trucking", "warehouse", "courier", "last mile", "intermodal"],
        "tickers": ["UPS", "FDX", "XPO", "SAIA", "ODFL", "JBHT", "KNX", "CHRW",
                    "EXPD", "GXO", "MATX", "ZIM", "DSGX"],
    },
    "insurance": {
        "name": "Insurance",
        "description": "Property & casualty, life, health, and specialty insurance companies.",
        "keywords": ["insurance", "insurer", "underwriting", "reinsurance", "casualty",
                     "life insurance", "health insurance", "property insurance", "insured"],
        "tickers": ["BRK.B", "AIG", "MET", "PRU", "AFL", "ALL", "TRV", "CB",
                    "HIG", "L", "RNR", "ACGL", "KNSL", "RYAN"],
    },
    "apparel_retail": {
        "name": "Apparel & Retail",
        "description": "Clothing brands, footwear, specialty retailers, and fashion e-commerce.",
        "keywords": ["apparel", "clothing", "clothes", "fashion retail", "shoes", "footwear",
                     "retail", "shopping", "department store", "specialty store", "brand"],
        "tickers": ["NKE", "LULU", "GPS", "PVH", "HBI", "VFC", "UA", "SKX",
                    "CROX", "DECK", "ONON", "BIRK", "TJX", "ROST"],
    },
}

# Query expansion: maps slang, synonyms, and colloquial terms to canonical
# keywords that match theme keywords or yfinance industry names.
# This is the "did you mean" / synonym layer — like Google's query understanding.
_QUERY_EXPANSIONS: dict = {
    # Cannabis / marijuana
    "weed":             "cannabis marijuana",
    "marijuana":        "cannabis weed",
    "pot":              "cannabis marijuana",
    "hemp":             "cannabis cbd",
    "420":              "cannabis marijuana weed",
    "thc":              "cannabis marijuana",
    "cbd":              "cannabis hemp",
    "dispensary":       "cannabis marijuana",
    # Alcohol
    "beer":             "alcohol brewery brewers beverage",
    "wine":             "alcohol wineries beverage",
    "whiskey":          "alcohol spirits distillery beverage",
    "vodka":            "alcohol spirits beverage",
    "liquor":           "alcohol spirits distillery",
    "brewery":          "alcohol beer brewers",
    "drinking":         "alcohol beverage",
    "drinks":           "beverage alcohol",
    "seltzer":          "beverage alcohol",
    # Food / restaurants
    "food":             "restaurants food beverage packaged",
    "burger":           "restaurants fast food",
    "pizza":            "restaurants fast food",
    "coffee":           "restaurants beverage cafe",
    "cafe":             "restaurants coffee beverage",
    "dining":           "restaurants food service",
    "fast food":        "restaurants qsr",
    # Airlines / aviation
    "flying":           "airlines aviation",
    "flight":           "airlines aviation",
    "plane":            "airlines aerospace aviation",
    "airplane":         "airlines aviation aerospace",
    # Hotels / travel
    "hotel":            "hotels lodging hospitality",
    "motel":            "hotels lodging",
    "resort":           "hotels hospitality casino",
    "cruise":           "hotels hospitality travel",
    "vacation":         "hotels travel hospitality",
    "airbnb":           "hotels lodging",
    # Gambling
    "casino":           "gambling casino resorts",
    "betting":          "gambling sports betting",
    "sports betting":   "gambling betting",
    "poker":            "gambling casino",
    "lottery":          "gambling casino",
    "wager":            "gambling betting",
    # Mining / metals
    "gold":             "mining gold precious metals",
    "silver":           "mining silver precious metals",
    "copper":           "mining copper metals",
    "mining":           "gold silver copper metals mining",
    "lithium":          "mining lithium battery",
    "iron":             "mining metals steel",
    "coal":             "coal mining energy",
    # Shipping / logistics
    "shipping":         "logistics freight shipping cargo",
    "logistics":        "freight shipping supply chain",
    "trucking":         "freight logistics shipping",
    "delivery":         "logistics freight shipping",
    "cargo":            "shipping freight logistics",
    "supply chain":     "logistics freight shipping",
    # Fashion / apparel
    "fashion":          "apparel clothing luxury retail",
    "clothing":         "apparel retail fashion",
    "clothes":          "apparel retail",
    "shoes":            "footwear apparel",
    "sneakers":         "footwear apparel nike",
    "luxury":           "luxury goods fashion premium",
    # Social media
    "social media":     "social network internet content",
    "facebook":         "social media internet meta",
    "instagram":        "social media internet meta",
    "tiktok":           "social media internet content",
    "twitter":          "social media internet content",
    "reddit":           "social media internet content",
    "influencer":       "social media internet content",
    "ad tech":          "advertising digital marketing internet",
    # Agriculture
    "farming":          "agriculture farm crops",
    "farm":             "agriculture farming crops",
    "crops":            "agriculture farming food production",
    "fertilizer":       "agriculture chemicals inputs",
    # Insurance
    "insurance":        "insurer underwriting casualty life",
    "insurer":          "insurance underwriting",
    "reinsurance":      "insurance specialty",
    # Construction / housing
    "construction":     "engineering building homebuilder",
    "homebuilder":      "residential construction housing",
    "builder":          "construction homebuilder",
    # Tobacco
    "cigarettes":       "tobacco smoking",
    "smoking":          "tobacco cigarettes",
    "vaping":           "tobacco electronic cigarette",
    "nicotine":         "tobacco cigarettes",
    # Other
    "robots":           "robotics automation",
    "self driving":     "autonomous robotics ev",
    "drones":           "defense robotics aerospace",
    "streaming":        "streaming media netflix video",
    "movies":           "streaming media entertainment",
    "tv":               "streaming media television entertainment",
    "music":            "streaming media spotify entertainment",
    "podcast":          "streaming media audio entertainment",
    "retail":           "apparel specialty retail shopping",
    "shopping":         "retail apparel ecommerce",
    "ecommerce":        "internet retail shopping",
    "online shopping":  "internet retail ecommerce",
    "bank":             "banking financial services",
    "banking":          "banks financial services",
    "mortgage":         "real estate banking finance",
    "oil":              "energy oil gas petroleum",
    "gas":              "energy oil gas natural gas",
    "solar":            "renewable solar energy",
    "wind":             "renewable wind energy",
    "nuclear":          "nuclear energy uranium",
    "uranium":          "nuclear energy mining",
}


def _search_yf_key(name: str) -> str:
    """Convert an industry display name to the yfinance API key format."""
    return name.lower().replace("& ", "").replace("- ", "").replace(", ", " ").replace(" ", "-")


def _bm25_score(q_tokens: list, doc_tokens: list, k1: float = 1.5, b: float = 0.75) -> float:
    """BM25 relevance score for a single document (simplified, single-doc IDF=1)."""
    if not doc_tokens or not q_tokens:
        return 0.0
    dl = len(doc_tokens)
    freq: dict = {}
    for t in doc_tokens:
        freq[t] = freq.get(t, 0) + 1
    score = 0.0
    for qt in q_tokens:
        tf = freq.get(qt, 0)
        if tf:
            score += (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(dl, 1)))
    return score


def google_style_stock_search(query: str, max_stocks: int = 30) -> list:
    """
    Internet-driven stock search engine.

    Works like a search engine — no preset lists. Every result is discovered
    live from the internet using four signals:

      1. Yahoo Finance Search  — live query against Yahoo's search index
      2. Industry peer crawl   — takes industries found in Signal 1, fetches ALL
                                 top companies in those industries (like crawling
                                 a category page)
      3. Taxonomy scan         — scans all yfinance industry/sector names for
                                 keyword overlap with the query
      4. Market cap authority  — large-cap companies get an authority boost
                                 (analogous to PageRank for the stock world)

    Query understanding layer:
      - Slang/synonym expansion (_QUERY_EXPANSIONS): "weed" → "cannabis marijuana"
      - BM25 text relevance scoring on company name + industry description
      - Industry clustering: groups results by their actual yfinance industry

    Returns list of theme dicts:
      [{"id", "name", "description", "week_change_pct", "stocks": [...]}]
    """
    import re
    import yfinance as yf
    import concurrent.futures

    q_norm = query.strip().lower()
    q_tokens = [t for t in re.findall(r"[a-z0-9]+", q_norm)
                if t not in _SEARCH_NOISE and len(t) > 1]
    q_words = set(q_tokens)

    if not q_tokens:
        return []

    # ── Step 1: Query understanding — expand slang/synonyms ──────────────
    expanded_words: set = set(q_words)
    for term, expansion in _QUERY_EXPANSIONS.items():
        term_tokens = set(re.findall(r"[a-z0-9]+", term))
        if term_tokens & q_words or term in q_norm:
            expanded_words.update(re.findall(r"[a-z0-9]+", expansion))
    if expanded_words != q_words:
        q_words = expanded_words
        q_tokens = list(q_words - _SEARCH_NOISE)
        search_query = query + " " + " ".join(
            expanded_words - set(re.findall(r"[a-z0-9]+", q_norm)))
    else:
        search_query = query

    # pool: ticker -> {score, industry, sector, name, mcap}
    pool: dict = {}

    def _add(ticker: str, delta: float, industry: str = "",
             sector: str = "", name: str = "", mcap: float = 0.0):
        if not ticker or "." in ticker or len(ticker) > 6:
            return
        ticker = ticker.upper()
        if ticker in pool:
            pool[ticker]["score"] += delta
            if not pool[ticker]["name"] and name:
                pool[ticker]["name"] = name
            if not pool[ticker]["mcap"] and mcap:
                pool[ticker]["mcap"] = mcap
        else:
            pool[ticker] = {"score": delta, "industry": industry,
                            "sector": sector, "name": name or ticker,
                            "mcap": mcap}

    us_exchanges = {"NMS", "NYQ", "NGM", "NCM", "PCX", "ASE",
                    "NAS", "NASDAQ", "NYSE", "ARCA",
                    "OQX", "PNK", "OTC", "OTCBB", "OTCMKTS"}

    # ── Signal 1: Yahoo Finance live search ───────────────────────────────
    # This is the primary internet search — hits Yahoo's actual search index.
    # We run multiple searches (original query + each key expanded term) and
    # merge results, because Yahoo search works better with focused terms.
    industries_found: dict = {}   # industry_disp -> sector_disp

    # Build the set of search queries to run
    search_variants: list = [query]  # always include original
    if search_query != query:
        # Add each meaningful expanded word as its own search variant
        orig_words = set(re.findall(r"[a-z0-9]+", q_norm))
        new_words = [w for w in q_words - orig_words if len(w) > 3]
        search_variants += new_words[:3]  # cap at 3 extra searches

    def _run_search(sq: str):
        try:
            return yf.Search(sq, max_results=15, news_count=0).quotes
        except Exception:
            return []

    all_quotes: list = []
    seen_symbols: set = set()
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(search_variants)) as ex:
        for quotes in ex.map(_run_search, search_variants):
            for r in quotes:
                sym = r.get("symbol", "")
                if sym and sym not in seen_symbols:
                    seen_symbols.add(sym)
                    all_quotes.append(r)

    equities = [
        r for r in all_quotes
        if r.get("quoteType") == "EQUITY"
        and r.get("exchange", "") in us_exchanges
        and "." not in r.get("symbol", ".")
    ]
    for i, r in enumerate(equities[:20]):
        ticker = r["symbol"]
        industry = r.get("industryDisp") or r.get("industry", "")
        sector = r.get("sectorDisp") or r.get("sector", "")
        name = r.get("longname") or r.get("shortname") or ticker

        # BM25 relevance: how well does this company's text match the query
        doc_tokens = re.findall(r"[a-z0-9]+",
                                f"{name} {industry} {sector}".lower())
        text_bonus = min(_bm25_score(q_tokens, doc_tokens) * 0.8, 4.0)

        # Position score: first result gets highest base (like search ranking)
        base = 10.0 / (1.0 + i * 0.4)
        _add(ticker, base + text_bonus, industry, sector, name)

        if industry:
            industries_found[industry] = sector

    # ── Signal 2: Industry peer crawl ─────────────────────────────────────
    # For each industry discovered in Signal 1, fetch ALL top companies.
    # This is the "crawl the category" step — like Google indexing a whole site.
    if industries_found:
        def _crawl_industry(item):
            ind_name, sector = item
            try:
                df = yf.Industry(_search_yf_key(ind_name)).top_companies
                if df is not None and not df.empty:
                    return [(str(t), ind_name, sector) for t in df.index[:15]]
            except Exception:
                pass
            return []

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(6, len(industries_found))) as ex:
            for group in ex.map(_crawl_industry, list(industries_found.items())):
                for i, (ticker, ind, sec) in enumerate(group):
                    # Peer score: lower than direct hit but adds weight for being
                    # in the right industry bucket
                    _add(ticker, 7.0 / (1.0 + i * 0.4), ind, sec)

    # ── Signal 3: Taxonomy keyword scan ───────────────────────────────────
    # Scan the full yfinance sector/industry taxonomy for keyword matches.
    # Catches cases where Signal 1 misses an industry (e.g. niche queries).
    taxonomy_hits: list = []
    try:
        from yfinance.const import SECTOR_INDUSTY_MAPPING
        for sector_name, industries in SECTOR_INDUSTY_MAPPING.items():
            sec_words = set(re.findall(r"[a-z]+", sector_name.lower()))
            for ind_name in industries:
                ind_words = set(re.findall(r"[a-z]+", ind_name.lower()))
                if q_words & (ind_words | sec_words):
                    taxonomy_hits.append((_search_yf_key(ind_name),
                                          ind_name, sector_name))

        if taxonomy_hits:
            def _fetch_taxonomy(item):
                key, ind_name, sector = item
                try:
                    df = yf.Industry(key).top_companies
                    if df is not None and not df.empty:
                        return [(str(t), ind_name, sector) for t in df.index[:12]]
                except Exception:
                    pass
                return []

            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(4, len(taxonomy_hits))) as ex:
                for group in ex.map(_fetch_taxonomy, taxonomy_hits):
                    for i, (ticker, ind, sec) in enumerate(group):
                        _add(ticker, 6.0 / (1.0 + i * 0.4), ind, sec)
    except Exception:
        pass

    if not pool:
        return []

    # ── Signal 4: Market cap authority boost ──────────────────────────────
    # Larger, more established companies get a small authority score.
    # Analogous to PageRank — prominence in the market = relevance signal.
    top_candidates = sorted(pool, key=lambda t: -pool[t]["score"])[:40]

    def _fetch_mcap(ticker: str):
        try:
            info = yf.Ticker(ticker).fast_info
            mc = getattr(info, "market_cap", None) or 0
            return ticker, float(mc)
        except Exception:
            return ticker, 0.0

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(10, len(top_candidates))) as ex:
        for ticker, mc in ex.map(_fetch_mcap, top_candidates):
            if mc > 0 and ticker in pool:
                # Log-scale authority: $1T gets +3.0, $1B gets +1.0, $100M gets +0.5
                import math
                authority = min(math.log10(mc / 1e8) * 0.75, 3.0) if mc > 1e8 else 0
                pool[ticker]["score"] += authority
                pool[ticker]["mcap"] = mc

    # ── Rank and fetch live prices ─────────────────────────────────────────
    ranked = sorted(pool, key=lambda t: -pool[t]["score"])[:max_stocks]

    def _fetch_price(ticker: str) -> dict:
        meta = pool.get(ticker, {})
        fallback = {"ticker": ticker, "name": meta.get("name", ticker),
                    "price": None, "change_pct": None}
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if hist is None or hist.empty:
                return fallback
            price = round(float(hist["Close"].iloc[-1]), 2)
            change_pct = None
            if len(hist) >= 2:
                prev = float(hist["Close"].iloc[-2])
                if prev > 0:
                    change_pct = round((price - prev) / prev * 100, 2)
            return {"ticker": ticker, "name": meta.get("name") or ticker,
                    "price": price, "change_pct": change_pct}
        except Exception:
            return fallback

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(15, len(ranked))) as ex:
        stock_list = list(ex.map(_fetch_price, ranked))
    price_map = {s["ticker"]: s for s in stock_list}

    # ── Cluster results by industry ────────────────────────────────────────
    # Group discovered companies by their actual yfinance industry — so results
    # are organized like a search engine's topic clusters, not a flat list.
    industry_buckets: dict = {}   # industry_name -> [ticker, ...]
    ungrouped: list = []
    for ticker in ranked:
        ind = pool[ticker].get("industry", "")
        if ind:
            industry_buckets.setdefault(ind, []).append(ticker)
        else:
            ungrouped.append(ticker)

    # Sort buckets by total score of their members
    def _bucket_score(ind_name):
        return sum(pool[t]["score"] for t in industry_buckets[ind_name])

    sorted_buckets = sorted(industry_buckets, key=_bucket_score, reverse=True)

    groups: list = []
    seen_tickers: set = set()

    for ind_name in sorted_buckets[:5]:
        tickers = [t for t in industry_buckets[ind_name]
                   if t not in seen_tickers][:15]
        if not tickers:
            continue
        sector = pool[tickers[0]].get("sector", "")
        stocks = [price_map.get(t, {"ticker": t, "name": t,
                                    "price": None, "change_pct": None})
                  for t in tickers]
        proxy_change = next(
            (s["change_pct"] for s in stocks if s.get("change_pct") is not None),
            None)
        groups.append({
            "id": f"ind_{_search_yf_key(ind_name)}",
            "name": ind_name,
            "description": f"{ind_name} — {sector} sector." if sector else ind_name,
            "week_change_pct": proxy_change,
            "stocks": stocks,
        })
        seen_tickers.update(tickers)

    # Any remaining top-ranked tickers not captured by a bucket
    rest = [t for t in ranked if t not in seen_tickers][:15]
    if rest:
        stocks = [price_map.get(t, {"ticker": t, "name": t,
                                    "price": None, "change_pct": None})
                  for t in rest]
        proxy_change = next(
            (s["change_pct"] for s in stocks if s.get("change_pct") is not None),
            None)
        groups.append({
            "id": "related",
            "name": f"Related: {query.title()}",
            "description": f"Additional companies related to '{query}'.",
            "week_change_pct": proxy_change,
            "stocks": stocks,
        })

    return groups



# ─────────────────────────────────────────────────────────────────────────────
# Momentum screener helpers (module-level, no class dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_momentum_signals(ticker: str, price_df=None, info: dict = None):
    """Compute momentum filter signals for one ticker.
    Returns a dict of signals if the stock passes all filters, else None.
    price_df and info are optional pre-fetched data (used from the overview panel).
    """
    try:
        if price_df is None:
            import yfinance as _yf
            raw = _yf.download(ticker, period="6mo", interval="1d",
                               progress=False, auto_adjust=True)
            if raw is None or len(raw) < 55:
                print(f"[FILTER] {ticker} rejected: no data or too few rows from yfinance")
                return None
            price_df = _flatten_yf_df(raw)
        if len(price_df) < 55:
            print(f"[FILTER] {ticker} rejected: only {len(price_df)} rows (need 55)")
            return None

        if isinstance(price_df.columns, pd.MultiIndex):
            price_df = _flatten_yf_df(price_df)
        close = price_df["Close"].squeeze().dropna()
        volume = price_df["Volume"].squeeze().dropna()

        if len(close) < 55:
            print(f"[FILTER] {ticker} rejected: only {len(close)} non-NaN close rows (need 55)")
            return None

        # 10-day price change (-5% to +60% — wide enough for any market)
        if len(close) < 11:
            print(f"[FILTER] {ticker} rejected: close has {len(close)} rows (need 11)")
            return None
        chg10d = float((close.iloc[-1] / close.iloc[-11] - 1) * 100)
        print(f"[FILTER] checking {ticker}: chg10d={chg10d:+.1f}%")
        if not (-5.0 <= chg10d <= 60.0):
            print(f"[FILTER] {ticker} rejected: chg10d={chg10d:.1f}%")
            return None

        # RSI(14) (30-85 — includes oversold recovery and strong uptrend)
        tech = add_technical_indicators(price_df)
        rsi_s = tech.get("RSI_14")
        if rsi_s is None or rsi_s.dropna().empty:
            print(f"[FILTER] {ticker} rejected: RSI_14 missing or empty")
            return None
        rsi = float(rsi_s.dropna().iloc[-1])
        if not (30.0 <= rsi <= 85.0):
            print(f"[FILTER] {ticker} rejected: rsi={rsi:.1f}")
            return None

        # SMA20, SMA50 — soft signals only (no hard exclusion)
        sma20_s = tech.get("SMA_20")
        sma50_s = tech.get("SMA_50")
        if sma20_s is None or sma50_s is None:
            print(f"[FILTER] {ticker} rejected: SMA20={sma20_s is not None} SMA50={sma50_s is not None}")
            return None
        if sma20_s.dropna().empty or sma50_s.dropna().empty:
            print(f"[FILTER] {ticker} rejected: SMA20 or SMA50 dropna empty")
            return None
        sma20 = float(sma20_s.dropna().iloc[-1])
        sma50 = float(sma50_s.dropna().iloc[-1])
        last_price = float(close.iloc[-1])
        above_sma20 = last_price > sma20
        above_sma50 = last_price > sma50

        # Volume vs 20-day average (0.7x minimum — permissive)
        vol20 = float(volume.iloc[-21:-1].mean()) if len(volume) >= 21 else float(volume.mean())
        last_vol = float(volume.iloc[-1])
        vol_ratio = last_vol / vol20 if vol20 > 0 else 1.0
        if vol_ratio < 0.7:
            print(f"[FILTER] {ticker} rejected: vol_ratio={vol_ratio:.2f}")
            return None

        name = (info or {}).get("name", ticker) or ticker
        sector = (info or {}).get("sector", "Unknown") or "Unknown"
        return {
            "name": name,
            "sector": sector,
            "chg10d": chg10d,
            "rsi": rsi,
            "sma20": sma20,
            "sma50": sma50,
            "last_price": last_price,
            "above_sma20": above_sma20,
            "above_sma50": above_sma50,
            "vol_ratio": vol_ratio,
        }
    except Exception as e:
        print(f"[FILTER] {ticker} EXCEPTION: {e}")
        return None


def _compute_raw_momentum_metrics(ticker: str, price_df=None, info: dict = None) -> dict | None:
    """Like _compute_momentum_signals but never filters out stocks — always returns raw metrics.
    Returns None only if there is genuinely insufficient price data.
    """
    try:
        if price_df is None:
            import yfinance as _yf
            raw = _yf.download(ticker, period="6mo", interval="1d",
                               progress=False, auto_adjust=True)
            if raw is None or len(raw) < 55:
                return None
            price_df = _flatten_yf_df(raw)
        if len(price_df) < 55:
            return None

        price_df = _flatten_yf_df(price_df)
        close = price_df["Close"].squeeze()
        volume = price_df["Volume"].squeeze()

        if len(close) < 11:
            return None
        chg10d = float((close.iloc[-1] / close.iloc[-11] - 1) * 100)

        tech = add_technical_indicators(price_df)
        rsi_s = tech.get("RSI_14")
        rsi = float(rsi_s.dropna().iloc[-1]) if (rsi_s is not None and not rsi_s.dropna().empty) else None

        sma20_s = tech.get("SMA_20")
        sma50_s = tech.get("SMA_50")
        sma20 = float(sma20_s.dropna().iloc[-1]) if (sma20_s is not None and not sma20_s.dropna().empty) else None
        sma50 = float(sma50_s.dropna().iloc[-1]) if (sma50_s is not None and not sma50_s.dropna().empty) else None
        last_price = float(close.iloc[-1])
        above_sma20 = (last_price > sma20) if sma20 else None
        above_sma50 = (last_price > sma50) if sma50 else None

        vol20 = float(volume.iloc[-21:-1].mean()) if len(volume) >= 21 else float(volume.mean())
        last_vol = float(volume.iloc[-1])
        vol_ratio = last_vol / vol20 if vol20 > 0 else 1.0

        passes = (
            5.0 <= chg10d <= 40.0
            and rsi is not None and 55.0 <= rsi <= 75.0
            and above_sma20 and above_sma50
            and vol_ratio >= 1.1
        )

        name = (info or {}).get("name", ticker) or ticker
        sector = (info or {}).get("sector", "Unknown") or "Unknown"
        return {
            "name": name,
            "sector": sector,
            "chg10d": chg10d,
            "rsi": rsi,
            "sma20": sma20,
            "sma50": sma50,
            "last_price": last_price,
            "above_sma20": above_sma20,
            "above_sma50": above_sma50,
            "vol_ratio": vol_ratio,
            "passes_screener": passes,
        }
    except Exception:
        return None


def _llm_call(prompt: str, max_tokens: int = 512, use_web_search: bool = True) -> str:
    """Route an LLM call through llm_clients.py using whichever API key is configured.
    Tries Anthropic with web_search first (best for real-time data), falls back to
    any other configured provider without web_search.
    Returns the raw text response, or '' on failure.
    """
    import os as _os
    try:
        from llm_clients import create_llm_client, default_provider_from_env
    except Exception:
        return ""

    provider = default_provider_from_env()
    if not provider:
        return ""

    # Anthropic with web_search tool for real-time news data
    if use_web_search and provider == "anthropic" and _os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic as _ant
            client = _ant.Anthropic(api_key=_os.environ["ANTHROPIC_API_KEY"])
            msg = client.messages.create(
                model="claude-opus-4-7",
                max_tokens=max_tokens,
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in (msg.content or []) if hasattr(b, "text")).strip()
        except Exception:
            pass  # fall through to plain LLM call

    # Plain LLM call via any configured provider (no web_search)
    try:
        llm = create_llm_client(provider=provider, thinking="deep", max_tokens=max_tokens)
        return llm.chat("You are a concise stock market analyst. Follow the exact output format requested.", prompt)
    except Exception:
        return ""


def _call_claude_momentum(ticker: str, sigs: dict, company_name: str = "", api_key: str = ""):
    """Evaluate a momentum stock via LLM. Returns (verdict, score, catalyst, rationale, risk)."""
    prompt = (
        f"Stock: {ticker} ({company_name}), Sector: {sigs.get('sector', 'Unknown')}\n"
        f"Pre-computed signals:\n"
        f"  10-day price change: {sigs.get('chg10d', 0):+.1f}%\n"
        f"  RSI(14): {sigs.get('rsi', 0):.1f}\n"
        f"  Price vs SMA20: {'above' if sigs.get('above_sma20') else 'below'} (SMA20=${sigs.get('sma20', 0):.2f})\n"
        f"  Price vs SMA50: {'above' if sigs.get('above_sma50') else 'below'} (SMA50=${sigs.get('sma50', 0):.2f})\n"
        f"  Relative volume vs 20-day avg: {sigs.get('vol_ratio', 1.0):.1f}x\n"
        f"  Last price: ${sigs.get('last_price', 0):.2f}\n\n"
        f"Search for recent news, earnings, or catalysts for {ticker} in the past 2 weeks. "
        f"Respond in this exact format:\n"
        f"VERDICT: BUY or PASS or WAIT\n"
        f"SCORE: X (integer 1-10, where 10 = strongest momentum setup)\n"
        f"CATALYST: one sentence, or 'none identified'\n"
        f"RATIONALE: 2-3 sentences, direct and specific\n"
        f"KEY RISK: one sentence\n"
    )

    verdict, score, catalyst, rationale, risk = "PASS", 5, "none identified", "", "n/a"
    try:
        import anthropic
        _ant_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_KEY", "")
        if not _ant_key:
            return verdict, score, "No API key — enter it in the AI Analyst tab", "", risk
        client = anthropic.Anthropic(api_key=_ant_key)
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=512,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in msg.content if hasattr(b, "text"))
    except Exception as exc:
        return verdict, score, f"API error: {exc}", "", risk

    for line in raw.splitlines():
        l = line.strip()
        if l.upper().startswith("VERDICT:"):
            v = l.split(":", 1)[1].strip().upper()
            if v in ("BUY", "PASS", "WAIT"):
                verdict = v
        elif l.upper().startswith("SCORE:"):
            try:
                score = max(1, min(10, int(l.split(":", 1)[1].strip().split()[0])))
            except (ValueError, IndexError):
                pass
        elif l.upper().startswith("CATALYST:"):
            catalyst = l.split(":", 1)[1].strip()
        elif l.upper().startswith("RATIONALE:"):
            rationale = l.split(":", 1)[1].strip()
        elif l.upper().startswith("KEY RISK:"):
            risk = l.split(":", 1)[1].strip()

    return verdict, score, catalyst, rationale, risk


def _call_claude_shortlist(ticker: str, entry: float, stop: float, target: float, screeners: list, api_key: str = ""):
    """Evaluate a shortlisted ticker via LLM. Returns (verdict, catalyst, entry, stop, target)."""
    screener_list = ", ".join(screeners) if screeners else "momentum filter"
    prompt = (
        f"Stock: {ticker}\n"
        f"Appeared in momentum screeners: {screener_list}.\n"
        f"Trade levels: Entry=${entry:.2f}, Stop=${stop:.2f} (-4%), Target=${target:.2f} (+8%).\n\n"
        f"Search for recent news or catalysts for {ticker} in the past 2 weeks. "
        f"Evaluate whether this is a good 1-2 week momentum trade. Respond in this exact format:\n"
        f"VERDICT: BUY or PASS or WAIT\n"
        f"CATALYST: one sentence describing the key catalyst, or 'none identified'\n"
        f"ENTRY: suggested entry price\n"
        f"STOP: suggested stop price\n"
        f"TARGET: suggested target price\n"
    )

    verdict, catalyst = "PASS", "none identified"
    out_entry, out_stop, out_target = entry, stop, target
    try:
        import anthropic
        _ant_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_KEY", "")
        if not _ant_key:
            return verdict, "No API key — enter it in the AI Analyst tab", out_entry, out_stop, out_target
        client = anthropic.Anthropic(api_key=_ant_key)
        msg = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=400,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(b.text for b in msg.content if hasattr(b, "text"))
    except Exception as exc:
        return verdict, f"API error: {exc}", out_entry, out_stop, out_target

    for line in raw.splitlines():
        l = line.strip()
        if l.upper().startswith("VERDICT:"):
            v = l.split(":", 1)[1].strip().upper()
            if v in ("BUY", "PASS", "WAIT"):
                verdict = v
        elif l.upper().startswith("CATALYST:"):
            catalyst = l.split(":", 1)[1].strip()
        elif l.upper().startswith("ENTRY:"):
            try:
                out_entry = float(l.split(":", 1)[1].strip().replace("$", "").split()[0])
            except (ValueError, IndexError):
                pass
        elif l.upper().startswith("STOP:"):
            try:
                out_stop = float(l.split(":", 1)[1].strip().replace("$", "").split()[0])
            except (ValueError, IndexError):
                pass
        elif l.upper().startswith("TARGET:"):
            try:
                out_target = float(l.split(":", 1)[1].strip().replace("$", "").split()[0])
            except (ValueError, IndexError):
                pass

    return verdict, catalyst, out_entry, out_stop, out_target


class StockPredictorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Stock Market Prediction App")
        self.configure(bg=BG)
        try:
            import pathlib
            _icon_path = pathlib.Path(__file__).parent / "icon.png"
            if _icon_path.exists():
                _icon = tk.PhotoImage(file=str(_icon_path))
                self.iconphoto(True, _icon)
                self._app_icon = _icon  # keep reference to prevent GC
        except Exception:
            pass
        # Set window size after delay; if you get "bad screen distance 0 4", set env TK_NO_GEOMETRY=1 and run again
        if not os.environ.get("TK_NO_GEOMETRY"):
            self.after(500, self._apply_window_geometry)

        self._price_df = None
        self._insider_df = None
        self._feature_df = None
        self._model_results = None
        self._last_flags = []
        self._last_combined_score = None
        self._flags = []
        self._ticker = ""
        self._news_items = []
        self._last_news_data = None
        self._last_info = {}

        # ── OOP services (shared cache + single ML pipeline) ──────────
        self._data_fetcher = _get_data_fetcher()
        self._ml_pipeline = MLPipeline()

        # ── Live tracking state ──────────────────────────────────────
        self._screener_running = False
        self._screener_stop_flag = False
        self._last_screener_start = 0.0
        self._prev_screener = {}              # {ticker: ScreenerResult} from last scan
        self._screener_scan_count = 0         # how many scans completed
        self._current_universe = _load_index_universe()  # S&P 500 + Dow 30 + Nasdaq 100 at load
        self._live_results = []
        self._real_scores: dict = {}    # ticker -> real combined score from full analysis
        self._valuation_result = None   # latest ValuationResult

        # ── Second-by-second live price tracking ─────────────────────
        self._live_prices = {}                # {ticker: (price, change_pct, timestamp)}
        self._live_price_thread = None
        self._live_price_running = False
        self._live_tracked_tickers = []       # tickers to poll prices for
        self._live_dash_ticker = ""           # current dashboard ticker for live price
        self._last_dash_price = None          # previous dashboard price for flash color
        self._screener_prev_closes = {}       # {ticker: prev_close} for day % calc
        self._screener_base_prices = {}       # {ticker: price_at_scan} for Since Buy recalc
        self._ticker_tape_index = 0           # rotation index for ticker tape
        self._jump_after_analysis = False     # jump to dashboard after screener analyze
        self._analysis_in_progress = False    # block overlapping Search & Analyze / screener analyze
        self._multi_horizon_pending = False     # True while 1W/2W/1M cards are computing off the ML critical path
        self._analysis_seq = 0                  # incremented each analysis; stale multi-horizon threads ignore mismatch
        self._selected_screener_ticker = ""   # currently selected in screener
        self._analyzed_from_screener = ""     # last analyzed from screener
        self._screener_fair_value_cache = None  # (ticker, fair_value, last_price, verdict) when analyzing from screener
        self._dashboard_verdict_cache = {}    # ticker -> "BUY" | "SHORT" | "IGNORE" (from dashboard analysis)
        self._watchlist_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watchlist.json")
        self._watchlist = []  # list[dict]: ticker, note, + optional cached metrics
        self._watchlist_drag_from = None  # drag-reorder start index
        self._watchlist_note_loading = False  # avoid note editor side effects while loading
        self._watchlist_metrics_busy = False
        self._watchlist_metrics_after_id = None
        # Screener tab: auto top-20 recommendations (background scan)
        self._launch_rec_gen = 0
        self._launch_rec_after_id = None
        self._launch_rec_running = False
        self._launch_rec_tickers: List[str] = []  # tickers in Recommended picks (for live price poll)
        self._launch_rec_rows_source: List[ScreenerResult] = []  # last fetch; sort reorders this
        self._launch_rec_sort_col: Optional[str] = None
        self._launch_rec_sort_desc: bool = False  # False = lower→higher (asc), True = higher→lower (desc)
        self._load_watchlist()

        # ── Gov Contracts state ───────────────────────────────────────
        self._govcon_alerts: List = []          # last scan results (ContractAlert list)
        self._govcon_seen_ids: set = set()      # award IDs shown so far (for new-result detection)
        self._govcon_scanning = False           # prevent overlapping scans
        self._govcon_after_id = None            # handle for auto-refresh after() call

        self._build_ui()
        self._start_clock()                   # start the live clock
        self._start_live_prices()             # start price polling thread
        self.after(60_000, self._auto_refresh_tick)  # 1-minute master auto-refresh
        self.after(2500, self._schedule_launch_recommendations)
        self.after(WATCHLIST_METRICS_FIRST_DELAY_MS, self._schedule_watchlist_metrics_refresh)
        # Force window to front when run from background (e.g. terminal)
        self.after(100, self._bring_to_front)
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)

    def _on_app_close(self):
        """Handle window close: shutdown CEF if used, then destroy."""
        if getattr(self, "_launch_rec_after_id", None):
            try:
                self.after_cancel(self._launch_rec_after_id)
            except Exception:
                pass
        if getattr(self, "_watchlist_metrics_after_id", None):
            try:
                self.after_cancel(self._watchlist_metrics_after_id)
            except Exception:
                pass
        self._shutdown_cef()
        self.destroy()

    # ── Watchlist persistence / actions ───────────────────────────────
    def _load_watchlist(self):
        """Load watchlist from local JSON (items with notes, or legacy tickers-only)."""
        try:
            if not os.path.exists(self._watchlist_path):
                self._watchlist = []
                return
            with open(self._watchlist_path, "r", encoding="utf-8") as f:
                payload = json.load(f) or {}
            if "items" in payload:
                items = payload.get("items")
                if not isinstance(items, list):
                    items = []
                out = []
                seen = set()
                _wl_extra = (
                    "display_name", "div_yield_pct", "st_fv", "lt_fv", "lt_limited",
                    "tac_score", "tac_tier", "metrics_updated",
                )
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    tt = (str(it.get("ticker", "")) or "").strip().upper()
                    if not tt or tt in seen:
                        continue
                    seen.add(tt)
                    note = str(it.get("note", "") or "")
                    base = {"ticker": tt, "note": note}
                    for k in _wl_extra:
                        if k in it:
                            base[k] = it[k]
                    out.append(base)
                self._watchlist = out
                return
            # Legacy: {"tickers": ["AAPL", ...]}
            tickers = payload.get("tickers", [])
            if not isinstance(tickers, list):
                tickers = []
            seen = set()
            out = []
            for t in tickers:
                tt = (str(t) if t is not None else "").strip().upper()
                if tt and tt not in seen:
                    seen.add(tt)
                    out.append({"ticker": tt, "note": ""})
            self._watchlist = out
        except Exception:
            self._watchlist = []

    def _save_watchlist(self):
        """Persist watchlist to local JSON file."""
        try:
            with open(self._watchlist_path, "w", encoding="utf-8") as f:
                json.dump({"items": self._watchlist}, f, indent=2)
        except Exception as exc:
            logger.warning("Watchlist save failed: %s", exc)

    def _watchlist_tree_iid(self, index: int) -> str:
        return f"wl{int(index)}"

    def _watchlist_get_selected_index(self) -> Optional[int]:
        tv = getattr(self, "_watchlist_tree", None)
        if not tv:
            return None
        sel = tv.selection()
        if not sel:
            return None
        try:
            idx = tv.index(sel[0])
            if 0 <= idx < len(self._watchlist):
                return idx
        except Exception:
            pass
        return None

    def _watchlist_selected_ticker(self) -> Optional[str]:
        i = self._watchlist_get_selected_index()
        if i is None:
            return None
        return (self._watchlist[i].get("ticker") or "").strip().upper() or None

    def _watchlist_row_values(self, row: dict) -> Tuple[str, ...]:
        """Build Treeview values tuple for one watchlist row (live $ from _live_prices)."""
        def _pricing_suffix(label: Any) -> str:
            v = (str(label or "")).strip().lower()
            if not v:
                return ""
            if v == "above average":
                return " (Above Avg)"
            if v == "below average":
                return " (Below Avg)"
            if v == "near average":
                return " (Near Avg)"
            return ""

        t = row.get("ticker", "") or ""
        name = row.get("display_name") or t
        ns = str(name)
        if len(ns) > 44:
            ns = ns[:41] + "..."
        live = "—"
        lp = self._live_prices.get(t)
        if lp:
            live = f"${lp[0]:,.2f}"
        if "div_yield_pct" in row:
            try:
                div_s = f"{float(row['div_yield_pct']):.2f}%"
            except (TypeError, ValueError):
                div_s = "—"
        else:
            div_s = "—"
        st_v = row.get("st_fv")
        if st_v is None:
            st_s = "—"
        else:
            try:
                st_s = f"${float(st_v):,.2f}{_pricing_suffix(row.get('st_pricing'))}"
            except (TypeError, ValueError):
                st_s = "—"
        if row.get("lt_limited"):
            lt_s = "Limited"
        else:
            lt_v = row.get("lt_fv")
            if lt_v is None:
                lt_s = "—"
            else:
                try:
                    lt_s = f"${float(lt_v):,.2f}{_pricing_suffix(row.get('lt_pricing'))}"
                except (TypeError, ValueError):
                    lt_s = "—"
        if "tac_score" in row:
            try:
                tac_s = f"{float(row['tac_score']):.0f}"
            except (TypeError, ValueError):
                tac_s = "—"
        else:
            tac_s = "—"
        tier_s = row.get("tac_tier")
        if tier_s is None or str(tier_s).strip() == "":
            tier_s = "—"
        else:
            tier_s = str(tier_s)
        return (t, ns, live, div_s, st_s, lt_s, tac_s, tier_s)

    def _refresh_watchlist_ui(self, select_index: Optional[int] = None, select_ticker: Optional[str] = None):
        tv = getattr(self, "_watchlist_tree", None)
        if not tv:
            return
        try:
            if select_ticker:
                st = (select_ticker or "").strip().upper()
                for i, r in enumerate(self._watchlist):
                    if (r.get("ticker") or "").strip().upper() == st:
                        select_index = i
                        break
            if select_index is None:
                si = self._watchlist_get_selected_index()
                select_index = si if si is not None else 0
            tv.delete(*tv.get_children())
            for i, row in enumerate(self._watchlist):
                iid = self._watchlist_tree_iid(i)
                tv.insert("", "end", iid=iid, values=self._watchlist_row_values(row))
            n = len(self._watchlist)
            if n == 0:
                self._watchlist_load_note_into_editor(clear_only=True)
                return
            idx = max(0, min(int(select_index), n - 1))
            iid = self._watchlist_tree_iid(idx)
            if tv.exists(iid):
                tv.selection_set(iid)
                tv.focus(iid)
                tv.see(iid)
            self._watchlist_load_note_into_editor(idx)
        except Exception:
            pass

    def _watchlist_update_row_visual(self, ticker: str):
        tv = getattr(self, "_watchlist_tree", None)
        if not tv:
            return
        tt = (ticker or "").strip().upper()
        for i, row in enumerate(self._watchlist):
            if (row.get("ticker") or "").strip().upper() != tt:
                continue
            iid = self._watchlist_tree_iid(i)
            if tv.exists(iid):
                tv.item(iid, values=self._watchlist_row_values(row))
            break

    def _watchlist_apply_screen_result(self, ticker: str, r: Optional[ScreenerResult]):
        tt = (ticker or "").strip().upper()
        for row in self._watchlist:
            if (row.get("ticker") or "").strip().upper() != tt:
                continue
            if r is not None:
                st_pr = ""
                st_verdict = (getattr(r, "short_term_verdict", "") or "").strip()
                if st_verdict == "Below short-term average":
                    st_pr = "below average"
                elif st_verdict == "Above short-term average":
                    st_pr = "above average"
                elif st_verdict == "Near short-term average":
                    st_pr = "near average"
                lt_pr = ""
                lt_verdict = (getattr(r, "valuation_verdict", "") or "").strip()
                if lt_verdict == "Undervalued":
                    lt_pr = "underpriced"
                elif lt_verdict == "Overvalued":
                    lt_pr = "overpriced"
                elif lt_verdict == "Fair":
                    lt_pr = "accurately priced"
                row["display_name"] = ((r.company_name or tt or "").strip() or tt)
                row["div_yield_pct"] = float(r.dividend_yield or 0.0)
                row["st_fv"] = r.short_term_fv
                row["lt_fv"] = r.fair_value
                row["st_pricing"] = st_pr
                row["lt_pricing"] = lt_pr
                row["tac_score"] = float(r.tactical_score or 0.0)
                row["tac_tier"] = str(r.tactical_tier or "—")
                lt_limited = False
                try:
                    if _valuation_verdict_snapshot.get(tt) in (
                        "DATA LIMITED",
                        "INSUFFICIENT DATA",
                    ):
                        lt_limited = True
                except Exception:
                    pass
                row["lt_limited"] = lt_limited
            row["metrics_updated"] = dt.datetime.now().isoformat(timespec="seconds")
            return

    def _watchlist_apply_and_refresh_row(self, ticker: str, r: Optional[ScreenerResult]):
        self._watchlist_apply_screen_result(ticker, r)
        self._watchlist_update_row_visual(ticker)

    def _watchlist_metrics_worker(self, tickers: List[str]):
        try:
            for t in tickers:
                if not getattr(self, "_live_price_running", True):
                    break
                res: Optional[ScreenerResult] = None
                try:
                    res = screen_single_stock(t)
                except Exception as wexc:
                    logger.debug("watchlist metrics %s: %s", t, wexc)
                tt = t
                self.after(0, lambda tt=tt, res=res: self._watchlist_apply_and_refresh_row(tt, res))
        finally:
            def _finish():
                self._watchlist_metrics_busy = False
                try:
                    self._save_watchlist()
                except Exception:
                    pass
                try:
                    self._refresh_watchlist_ui(select_ticker=self._watchlist_selected_ticker())
                except Exception:
                    pass
                self._watchlist_metrics_after_id = self.after(
                    WATCHLIST_METRICS_REFRESH_MS, self._schedule_watchlist_metrics_refresh)
            self.after(0, _finish)

    def _schedule_watchlist_metrics_refresh(self):
        self._watchlist_metrics_after_id = None
        tickers = [(r.get("ticker") or "").strip().upper() for r in (self._watchlist or []) if r.get("ticker")]
        tickers = [x for x in tickers if x]
        if not tickers:
            self._watchlist_metrics_after_id = self.after(
                WATCHLIST_METRICS_REFRESH_MS, self._schedule_watchlist_metrics_refresh)
            return
        if self._watchlist_metrics_busy:
            self._watchlist_metrics_after_id = self.after(15_000, self._schedule_watchlist_metrics_refresh)
            return
        self._watchlist_metrics_busy = True
        threading.Thread(target=lambda: self._watchlist_metrics_worker(tickers), daemon=True).start()

    def _watchlist_user_refresh_metrics(self):
        if self._watchlist_metrics_busy:
            self._set_status("Watchlist metrics refresh already running…")
            return
        tickers = [(r.get("ticker") or "").strip().upper() for r in (self._watchlist or []) if r.get("ticker")]
        tickers = [x for x in tickers if x]
        if not tickers:
            self._set_status("Watchlist is empty.")
            return
        if self._watchlist_metrics_after_id:
            try:
                self.after_cancel(self._watchlist_metrics_after_id)
            except Exception:
                pass
            self._watchlist_metrics_after_id = None
        self._watchlist_metrics_busy = True
        self._set_status("Refreshing watchlist name, fair values, TAC…")
        threading.Thread(target=lambda: self._watchlist_metrics_worker(tickers), daemon=True).start()

    def _update_watchlist_live_prices(self):
        tv = getattr(self, "_watchlist_tree", None)
        if not tv or not self._watchlist:
            return
        try:
            for i, row in enumerate(self._watchlist):
                iid = self._watchlist_tree_iid(i)
                if not tv.exists(iid):
                    continue
                t = row.get("ticker") or ""
                live = "—"
                lp = self._live_prices.get(t)
                tag = ()
                if lp:
                    live = f"${lp[0]:,.2f}"
                    tag = ("live_up",) if lp[1] >= 0 else ("live_down",)
                vals = list(tv.item(iid, "values"))
                if len(vals) >= 8:
                    vals[2] = live
                    tv.item(iid, values=tuple(vals), tags=tag)
        except Exception:
            pass

    def _watchlist_add_from_entry(self):
        ticker = (self._ticker_var.get() if getattr(self, "_ticker_var", None) else "").strip().upper()
        if not ticker:
            return
        existing = {r["ticker"] for r in self._watchlist}
        if ticker not in existing:
            self._watchlist.append({"ticker": ticker, "note": ""})
            self._save_watchlist()
            self._refresh_watchlist_ui(select_index=len(self._watchlist) - 1)
            self._set_status(f"Added {ticker} to watchlist.")
        else:
            self._set_status(f"{ticker} is already in your watchlist.")

    def _watchlist_remove_selected(self):
        idx = self._watchlist_get_selected_index()
        if idx is None:
            return
        if idx < 0 or idx >= len(self._watchlist):
            return
        t = self._watchlist[idx]["ticker"]
        del self._watchlist[idx]
        self._save_watchlist()
        new_sel = min(idx, max(0, len(self._watchlist) - 1))
        self._refresh_watchlist_ui(select_index=new_sel if self._watchlist else None)
        self._set_status(f"Removed {t} from watchlist.")

    def _watchlist_open_selected(self, event=None):
        idx = self._watchlist_get_selected_index()
        if idx is None:
            return
        if idx < 0 or idx >= len(self._watchlist):
            return
        t = self._watchlist[idx]["ticker"]
        self._ticker_var.set(t)
        self._ticker = t
        self._run_analysis()

    def _watchlist_drag_start(self, event):
        tv = getattr(self, "_watchlist_tree", None)
        if not tv:
            return
        try:
            rid = tv.identify_row(event.y)
            self._watchlist_drag_from = rid if rid else None
        except Exception:
            self._watchlist_drag_from = None

    def _watchlist_drag_end(self, event):
        tv = getattr(self, "_watchlist_tree", None)
        from_iid = self._watchlist_drag_from
        self._watchlist_drag_from = None
        if not tv or not from_iid:
            return
        n = len(self._watchlist)
        if n < 2:
            return
        try:
            to_iid = tv.identify_row(event.y)
            if not to_iid:
                return
            from_idx = tv.index(from_iid)
            to_idx = tv.index(to_iid)
        except Exception:
            return
        if not (0 <= from_idx < n and 0 <= to_idx < n) or from_idx == to_idx:
            return
        row = self._watchlist.pop(from_idx)
        if to_idx > from_idx:
            to_idx -= 1
        self._watchlist.insert(to_idx, row)
        self._save_watchlist()
        self._refresh_watchlist_ui(select_index=to_idx)

    def _watchlist_load_note_into_editor(self, idx=None, clear_only=False):
        tx = getattr(self, "_watchlist_note_text", None)
        if not tx:
            return
        self._watchlist_note_loading = True
        try:
            if clear_only or not self._watchlist:
                tx.delete("1.0", "end")
                return
            if idx is None:
                si = self._watchlist_get_selected_index()
                if si is None:
                    tx.delete("1.0", "end")
                    return
                idx = si
            if idx < 0 or idx >= len(self._watchlist):
                tx.delete("1.0", "end")
                return
            note = self._watchlist[idx].get("note", "") or ""
            tx.delete("1.0", "end")
            tx.insert("1.0", note)
        finally:
            self._watchlist_note_loading = False

    def _watchlist_save_note(self):
        tx = getattr(self, "_watchlist_note_text", None)
        if not tx:
            return
        idx = self._watchlist_get_selected_index()
        if idx is None:
            self._set_status("Select a watchlist row to save a note.")
            return
        if idx < 0 or idx >= len(self._watchlist):
            return
        self._watchlist[idx]["note"] = tx.get("1.0", "end-1c").strip()
        self._save_watchlist()
        t = self._watchlist[idx]["ticker"]
        self._refresh_watchlist_ui(select_index=idx)
        self._set_status(f"Saved note for {t}.")

    def _watchlist_on_select(self, _event=None):
        if getattr(self, "_watchlist_note_loading", False):
            return
        self._watchlist_load_note_into_editor()

    def _bring_to_front(self):
        self.lift()
        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))
        self.focus_force()

    def _apply_window_geometry(self):
        """Set size and minsize only when screen dimensions are valid to avoid 'bad screen distance' on Windows."""
        try:
            self.update_idletasks()
            w = self.winfo_screenwidth()
            h = self.winfo_screenheight()
            # Skip entirely if Tk reports bad dimensions (e.g. 0 and 4) — avoids "bad screen distance 0 4"
            if w is None or h is None or w <= 0 or h <= 0 or w < 320 or h < 240:
                return
            if w > 7680 or h > 4320:
                w, h = 1280, 820
            geom_w = min(1280, max(320, w - 80))
            geom_h = min(820, max(240, h - 80))
            self.geometry(f"{int(geom_w)}x{int(geom_h)}")
            self.minsize(max(320, min(1024, geom_w)), max(240, min(700, geom_h)))
        except (Exception, tk.TclError):
            pass

    def _build_ui(self):
        # ── Top bar with border ──────────────────────────────────────
        top_border = tk.Frame(self, bg=BG_CARD_BORDER)
        top_border.pack(fill="x")
        top = tk.Frame(top_border, bg=BG_CARD, pady=10, padx=16)
        top.pack(fill="x", padx=0, pady=(0, 1))
        tk.Label(top, text="Stock Predictor", font=FONT_H1, bg=BG_CARD, fg=ACCENT).pack(side="left")

        entry_frame = tk.Frame(top, bg=BG_CARD)
        entry_frame.pack(side="right")

        tk.Label(entry_frame, text="Search stock:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left", padx=(0, 4))
        self._ticker_var = tk.StringVar(value="")
        e = tk.Entry(entry_frame, textvariable=self._ticker_var,
                     font=("Consolas", 13, "bold"), width=10,
                     bg=BG_SECTION, fg=ACCENT, insertbackground=ACCENT,
                     relief="flat", highlightthickness=1,
                     highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER)
        e.pack(side="left", padx=4, ipady=4)
        e.bind("<Return>", lambda _: self._run_analysis())

        self._period_var = tk.StringVar(value="2y")
        ttk.Combobox(entry_frame, textvariable=self._period_var,
                     values=["6mo", "1y", "2y", "5y", "10y", "max"],
                     width=5, state="readonly").pack(side="left", padx=4)

        self._horizon_var = tk.IntVar(value=5)
        tk.Label(entry_frame, text="Horizon:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(12, 2))
        tk.Spinbox(entry_frame, from_=1, to=60, textvariable=self._horizon_var,
                   width=4, font=FONT, bg=BG_SECTION, fg=FG,
                   buttonbackground=BG_CARD, relief="flat").pack(side="left")
        tk.Label(entry_frame, text="days", font=FONT_XS, bg=BG_CARD, fg=DIM).pack(side="left", padx=(2, 8))

        self._run_btn = tk.Button(
            entry_frame, text="  Search & Analyze", font=("Segoe UI", 11, "bold"),
            bg=ACCENT, fg="#000", activebackground="#00b894",
            relief="flat", padx=16, pady=4, cursor="hand2",
            command=self._run_analysis)
        self._run_btn.pack(side="left", padx=(8, 0))
        tk.Button(
            entry_frame, text="+ Watchlist", font=FONT_SM,
            bg=BG_SECTION, fg=GREEN_C, activebackground=BG_CARD,
            relief="flat", padx=8, pady=4, cursor="hand2",
            command=self._watchlist_add_from_entry,
        ).pack(side="left", padx=(8, 0))

        tk.Button(
            entry_frame, text="✕ Clear", font=FONT_SM,
            bg=BG_SECTION, fg=RED_C, activebackground=BG_CARD,
            relief="flat", padx=8, pady=4, cursor="hand2",
            command=self._clear_stock,
        ).pack(side="left", padx=(4, 0))

        tk.Button(
            entry_frame, text="Market news", font=FONT_SM,
            bg=BG_SECTION, fg=ACCENT, activebackground=BG_CARD,
            relief="flat", padx=10, pady=4, cursor="hand2",
            command=self._show_alerts_window,
        ).pack(side="left", padx=(12, 4))
        tk.Button(
            entry_frame, text="ML models", font=FONT_SM,
            bg=BG_SECTION, fg=DIM, activebackground=BG_CARD,
            relief="flat", padx=8, pady=4, cursor="hand2",
            command=self._show_models_window,
        ).pack(side="left", padx=(0, 0))

        # ── Status / progress ────────────────────────────────────────
        status_border = tk.Frame(self, bg=BG_CARD_BORDER)
        status_border.pack(fill="x", side="bottom")
        status_frame = tk.Frame(status_border, bg="#161922")
        status_frame.pack(fill="x", pady=(1, 0))
        self._status_var = tk.StringVar(
            value="Enter a ticker and click Search & Analyze, or open the Screener tab. Use Market news / ML models (top right) for extras.")
        tk.Label(status_frame, textvariable=self._status_var, font=FONT_SM,
                 bg="#161922", fg=DIM, anchor="w", padx=12, pady=4).pack(side="left", fill="x", expand=True)

        # Overall market sentiment (Bullish/Bearish today)
        self._market_sentiment_var = tk.StringVar(value="Market: —")
        self._market_sentiment_label = tk.Label(
            status_frame, textvariable=self._market_sentiment_var,
            font=("Segoe UI", 9, "bold"), bg="#161922", fg=DIM, padx=8, pady=4)
        self._market_sentiment_label.pack(side="right")

        # Live clock
        self._clock_var = tk.StringVar(value="")
        tk.Label(status_frame, textvariable=self._clock_var, font=FONT_MONO_SM,
                 bg="#161922", fg=ACCENT, padx=12, pady=4).pack(side="right")

        self._progress = ttk.Progressbar(self, mode="indeterminate", length=200)
        self._progress.pack(fill="x", side="bottom")

        # ── Tabs ─────────────────────────────────────────────────────
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_CARD, foreground=FG,
                         padding=[20, 8], font=FONT_H3)
        style.map("TNotebook.Tab",
                   background=[("selected", ACCENT)],
                   foreground=[("selected", "#000")])

        self._nb = ttk.Notebook(self)
        self._nb.pack(fill="both", expand=True, padx=8, pady=(4, 0))

        self._tab_dash = tk.Frame(self._nb, bg=BG)
        self._tab_screener = tk.Frame(self._nb, bg=BG)
        self._tab_momentum = tk.Frame(self._nb, bg=BG)
        self._tab_movers = tk.Frame(self._nb, bg=BG)
        self._tab_industry = tk.Frame(self._nb, bg=BG)
        self._tab_ai = tk.Frame(self._nb, bg=BG)
        self._tab_chat = tk.Frame(self._nb, bg=BG)
        self._tab_investors = tk.Frame(self._nb, bg=BG)
        self._tab_govcon = tk.Frame(self._nb, bg=BG)
        self._tab_long_game = tk.Frame(self._nb, bg=BG)
        self._tab_explorer = tk.Frame(self._nb, bg=BG)
        self._nb.add(self._tab_dash, text="  Overview  ")
        self._nb.add(self._tab_screener, text="  Screener  ")
        self._nb.add(self._tab_momentum, text="  Momentum  ")
        self._nb.add(self._tab_movers, text="  Movers  ")
        self._nb.add(self._tab_industry, text="  Sector Search  ")
        self._nb.add(self._tab_ai, text="  AI Analyst  ")
        self._nb.add(self._tab_chat, text="  Chat  ")
        self._nb.add(self._tab_investors, text="  Investors  ")
        self._nb.add(self._tab_govcon, text="  Gov Contracts  ")
        self._nb.add(self._tab_long_game, text="  Long Game  ")
        self._nb.add(self._tab_explorer, text="  Stock Explorer  ")
        self._nb.select(self._tab_momentum)  # Momentum tab is the launch screen

        self._build_screener()
        self._build_momentum_screener()
        self._build_market_sectors()  # inits index vars only (Market tab removed)
        self._build_dashboard()
        self._build_movers()
        self._build_industry_search()
        self._build_ai_analyst()
        self._build_chat()
        self._build_investors_tab()
        self._build_govcon()
        import long_game as _lg
        _lg.build_long_game_tab(self, self._tab_long_game)
        self._build_stock_explorer()
        # Insider report + detailed valuation live on Overview (scroll below summary).
        self._build_insider(self._dash_inner)
        self._build_valuation(self._dash_inner)
        self._build_models_dialog()
        self._build_alerts_dialog()
        self.after(500, lambda: threading.Thread(target=self._market_sentiment_worker, daemon=True).start())
        # Pre-load Leopold Aschenbrenner in background after UI is ready
        self.after(3000, lambda: threading.Thread(target=self._preload_leopold, daemon=True).start())
        self._bind_copy_everywhere()

    # ── Copy-everywhere helpers ───────────────────────────────────────

    def _bind_copy_everywhere(self, widget=None) -> None:
        """Recursively bind right-click Copy to every Label and Treeview in the app."""
        if widget is None:
            widget = self
        try:
            cls = widget.winfo_class()
        except Exception:
            return

        if cls in ("Label", "TLabel"):
            widget.bind("<Button-3>", self._label_copy_menu)
            if sys.platform == "darwin":
                widget.bind("<Control-Button-1>", self._label_copy_menu)

        elif cls == "Treeview":
            widget.bind("<Button-3>", self._tree_copy_menu)
            if sys.platform == "darwin":
                widget.bind("<Control-Button-1>", self._tree_copy_menu)
            widget.bind("<Control-c>", lambda e, w=widget: self._tree_copy_selected(w))

        try:
            for child in widget.winfo_children():
                self._bind_copy_everywhere(child)
        except Exception:
            pass

    def _label_copy_menu(self, event) -> None:
        w = event.widget
        try:
            tv = w.cget("textvariable")
            text = tv.get() if tv else ""
        except Exception:
            text = ""
        if not text:
            try:
                text = w.cget("text")
            except Exception:
                text = ""
        if not text:
            return
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(
            label="Copy",
            command=lambda t=text: (self.clipboard_clear(), self.clipboard_append(t)),
        )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _tree_copy_menu(self, event) -> None:
        tree = event.widget
        row_id = tree.identify_row(event.y)
        col_id = tree.identify_column(event.x)
        if not row_id:
            return
        tree.selection_set(row_id)
        values = tree.item(row_id, "values")
        col_index = int(col_id.lstrip("#")) - 1 if col_id else -1
        cell_text = values[col_index] if 0 <= col_index < len(values) else ""
        row_text = "\t".join(str(v) for v in values)

        menu = tk.Menu(self, tearoff=0)
        menu.add_command(
            label="Copy row",
            command=lambda t=row_text: (self.clipboard_clear(), self.clipboard_append(t)),
        )
        if cell_text:
            menu.add_command(
                label="Copy cell",
                command=lambda t=str(cell_text): (self.clipboard_clear(), self.clipboard_append(t)),
            )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _tree_copy_selected(self, tree) -> None:
        selected = tree.selection()
        if not selected:
            return
        rows = ["\t".join(str(v) for v in tree.item(r, "values")) for r in selected]
        self.clipboard_clear()
        self.clipboard_append("\n".join(rows))

    # ── Tab builders ─────────────────────────────────────────────────
    def _build_dashboard(self):
        # Scrollable container for dashboard
        dash_canvas = tk.Canvas(self._tab_dash, bg=BG, highlightthickness=0)
        self._dash_canvas = dash_canvas
        dash_scroll = ttk.Scrollbar(self._tab_dash, orient="vertical", command=dash_canvas.yview)
        self._dash_inner = tk.Frame(dash_canvas, bg=BG)
        self._dash_inner.bind("<Configure>", lambda e: dash_canvas.configure(scrollregion=dash_canvas.bbox("all")))
        dash_canvas.create_window((0, 0), window=self._dash_inner, anchor="nw", tags="inner")
        dash_canvas.configure(yscrollcommand=dash_scroll.set)
        dash_canvas.pack(side="left", fill="both", expand=True)
        dash_scroll.pack(side="right", fill="y")
        dash_canvas.bind("<Configure>", lambda e: dash_canvas.itemconfig("inner", width=e.width))

        f = self._dash_inner

        # ── Data freshness warning banner (always occupies space; hidden when fresh) ──
        self._stale_banner_frame = tk.Frame(f, bg=BG, height=0)
        self._stale_banner_frame.pack(fill="x")
        self._stale_banner = tk.Label(
            self._stale_banner_frame, text="", font=FONT_SM, bg=RED_C, fg="#ffffff",
            anchor="w", padx=16, pady=6)
        # Label packed into frame only when stale; frame always occupies top slot

        # ── BOTTOM LINE card ─────────────────────────────────────────
        _, bl_card = _make_card(
            f, title="BOTTOM LINE",
            border_color=ACCENT, padx=16, pady=12,
            margin_x=16, margin_y=(8, 2))
        self._bl_verdict_lbl = tk.Label(
            bl_card, text="Run Search & Analyze to get a plain-English verdict.",
            font=FONT_H2, bg=BG_CARD, fg=DIM, wraplength=940, justify="left")
        self._bl_verdict_lbl.pack(anchor="w")
        self._bl_summary_lbl = tk.Label(
            bl_card, text="",
            font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=940, justify="left")
        self._bl_summary_lbl.pack(anchor="w", pady=(6, 0))
        bl_ind_frame = tk.Frame(bl_card, bg=BG_CARD)
        bl_ind_frame.pack(anchor="w", pady=(10, 0))
        for _attr, _lbl_text in (
            ("_bl_mom_dot", "MOMENTUM"),
            ("_bl_val_dot", "VALUATION"),
            ("_bl_ins_dot", "INSIDER ACTIVITY"),
            ("_bl_forecast_dot", "FORECAST"),
        ):
            _f = tk.Frame(bl_ind_frame, bg=BG_CARD)
            _f.pack(side="left", padx=(0, 20))
            _dot = tk.Label(_f, text="●", font=("Segoe UI", 18, "bold"), bg=BG_CARD, fg=DIM)
            _dot.pack()
            tk.Label(_f, text=_lbl_text, font=FONT_XS, bg=BG_CARD, fg=DIM).pack()
            setattr(self, _attr, _dot)

        # ── SIGNAL BREAKDOWN card ─────────────────────────────────────
        _, sb_card = _make_card(
            f, title="SIGNAL BREAKDOWN",
            border_color=BG_CARD_BORDER, padx=16, pady=10,
            margin_x=16, margin_y=(2, 4))
        sb_hdr = tk.Frame(sb_card, bg=BG_CARD)
        sb_hdr.pack(fill="x", pady=(0, 4))
        for _h, _w in (("Signal", 120), ("Reading", 120), ("What it means", 500)):
            tk.Label(sb_hdr, text=_h, font=("Segoe UI", 8, "bold"),
                     bg=BG_CARD, fg=DIM, width=_w // 8, anchor="w").pack(side="left")
        self._sb_rows: dict = {}
        for _sig_name in ("Momentum", "Valuation", "ML Model", "Insiders", "News", "Forecast"):
            _row = tk.Frame(sb_card, bg=BG_CARD)
            _row.pack(fill="x", pady=1)
            tk.Label(_row, text=_sig_name, font=FONT_SM, bg=BG_CARD,
                     fg=DIM, width=15, anchor="w").pack(side="left")
            _reading_lbl = tk.Label(_row, text="—", font=("Segoe UI", 9, "bold"),
                                    bg=BG_CARD, fg=DIM, width=15, anchor="w")
            _reading_lbl.pack(side="left")
            _meaning_lbl = tk.Label(_row, text="Run analysis to populate.",
                                    font=FONT_SM, bg=BG_CARD, fg=DIM,
                                    anchor="w", wraplength=500, justify="left")
            _meaning_lbl.pack(side="left", fill="x", expand=True)
            self._sb_rows[_sig_name] = (_reading_lbl, _meaning_lbl)

        # ── QUANT BRAIN card ──────────────────────────────────────────
        self._build_quant_brain_card(f)

        # Short guide (reduces tab confusion — everything for one stock is on this page)
        _, hint_card = _make_card(
            f, title=None, border_color=BG_CARD_BORDER, padx=16, pady=10,
            margin_x=16, margin_y=(8, 4))
        tk.Label(
            hint_card,
            text="How to use:  (1) Type a ticker above → Search & Analyze for price outlook, fair value, insiders, and news.  "
                 "(2) Or use the Screener tab to find ideas and double-click a row.  "
                 "Market-wide headlines = Market news button · Accuracy tables = ML models.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=920, justify="left",
        ).pack(anchor="w")

        # ── Watchlist ─────────────────────────────────────────────────
        _, wl_card = _make_card(
            f, title="Watchlist",
            border_color=BLUE_C, padx=12, pady=10, margin_x=16, margin_y=(2, 4))
        wl_row = tk.Frame(wl_card, bg=BG_CARD)
        wl_row.pack(fill="both", expand=True)
        wl_tree_frame = tk.Frame(wl_row, bg=BG_CARD)
        wl_tree_frame.pack(side="left", fill="both", expand=True)
        _wl_style = ttk.Style()
        _wl_style.configure(
            "Watchlist.Treeview",
            background=BG_SECTION,
            foreground=FG,
            fieldbackground=BG_SECTION,
            rowheight=22,
            font=FONT_SM,
        )
        _wl_style.configure(
            "Watchlist.Treeview.Heading",
            background=BG_CARD_ALT,
            foreground=ACCENT,
            font=("Segoe UI", 8, "bold"),
        )
        _wl_style.map("Watchlist.Treeview", background=[("selected", "#2a3050")])
        _wl_cols = ("ticker", "name", "live", "div", "st_fv", "lt_fv", "tac", "tier")
        self._watchlist_tree = ttk.Treeview(
            wl_tree_frame,
            columns=_wl_cols,
            show="headings",
            height=7,
            style="Watchlist.Treeview",
        )
        _wl_heads = {
            "ticker": "Ticker",
            "name": "Name",
            "live": "Live $",
            "div": "Div %",
            "st_fv": "10d avg $",
            "lt_fv": "LT fair $",
            "tac": "TAC",
            "tier": "Tier",
        }
        _wl_widths = {
            "ticker": 64, "name": 160, "live": 72, "div": 52,
            "st_fv": 78, "lt_fv": 78, "tac": 44, "tier": 36,
        }
        for c in _wl_cols:
            self._watchlist_tree.heading(c, text=_wl_heads[c])
            anc = "w" if c in ("ticker", "name") else "center"
            self._watchlist_tree.column(c, width=_wl_widths[c], anchor=anc, minwidth=36)
        _wl_vsb = ttk.Scrollbar(wl_tree_frame, orient="vertical", command=self._watchlist_tree.yview)
        _wl_hsb = ttk.Scrollbar(wl_tree_frame, orient="horizontal", command=self._watchlist_tree.xview)
        self._watchlist_tree.configure(yscrollcommand=_wl_vsb.set, xscrollcommand=_wl_hsb.set)
        self._watchlist_tree.grid(row=0, column=0, sticky="nsew")
        _wl_vsb.grid(row=0, column=1, sticky="ns")
        _wl_hsb.grid(row=1, column=0, sticky="ew")
        wl_tree_frame.grid_rowconfigure(0, weight=1)
        wl_tree_frame.grid_columnconfigure(0, weight=1)
        self._watchlist_tree.bind("<Double-1>", self._watchlist_open_selected)
        self._watchlist_tree.bind("<Button-1>", self._watchlist_drag_start, add=True)
        self._watchlist_tree.bind("<ButtonRelease-1>", self._watchlist_drag_end, add=True)
        self._watchlist_tree.bind("<<TreeviewSelect>>", self._watchlist_on_select)
        self._watchlist_tree.tag_configure("live_up",   foreground=GREEN_C)
        self._watchlist_tree.tag_configure("live_down", foreground=RED_C)
        wl_btns = tk.Frame(wl_row, bg=BG_CARD)
        wl_btns.pack(side="left", padx=(8, 0), fill="y")
        tk.Button(
            wl_btns, text="Add current", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=8, pady=2, cursor="hand2",
            command=self._watchlist_add_from_entry).pack(fill="x", pady=(0, 4))
        tk.Button(
            wl_btns, text="Refresh metrics", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=8, pady=2, cursor="hand2",
            command=self._watchlist_user_refresh_metrics).pack(fill="x", pady=(0, 4))
        tk.Button(
            wl_btns, text="Analyze selected", font=FONT_SM, bg=BG_SECTION, fg=GREEN_C,
            relief="flat", padx=8, pady=2, cursor="hand2",
            command=self._watchlist_open_selected).pack(fill="x", pady=(0, 4))
        tk.Button(
            wl_btns, text="Remove selected", font=FONT_SM, bg=BG_SECTION, fg=RED_C,
            relief="flat", padx=8, pady=2, cursor="hand2",
            command=self._watchlist_remove_selected).pack(fill="x")
        wl_note_hdr = tk.Frame(wl_card, bg=BG_CARD)
        wl_note_hdr.pack(fill="x", pady=(8, 0))
        tk.Label(wl_note_hdr, text="Note (for selected ticker):", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")
        tk.Button(
            wl_note_hdr, text="Save note", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._watchlist_save_note,
        ).pack(side="right")
        self._watchlist_note_text = tk.Text(
            wl_card, height=3, font=FONT_SM, bg=BG_SECTION, fg=FG, insertbackground=FG,
            relief="flat", wrap="word", highlightthickness=1,
            highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER)
        self._watchlist_note_text.pack(fill="x", pady=(4, 0))
        tk.Label(
            wl_card,
            text="Tips: double-click = full analysis · drag to reorder · Live $ updates every ~2s · "
                 "name / Div / ST·LT fair / TAC refresh on a timer (or Refresh metrics) · notes → watchlist.json",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=900, justify="left").pack(anchor="w", pady=(6, 0))
        self._refresh_watchlist_ui()

        # ── PREDICTION RESULT BOX ────────────────────────────────────
        _, pred_card = _make_card(f, title=None, border_color=ACCENT,
                                   padx=24, pady=16, margin_x=16, margin_y=(12, 4))
        self._pred_label = tk.Label(pred_card,
                                     text="Search any stock above to get full analysis, fair value, and news sentiment.",
                                     font=FONT_H1, bg=BG_CARD, fg=DIM)
        self._pred_label.pack(anchor="w")
        self._pred_conf_sub = tk.Label(
            pred_card,
            text="After analysis: investment confidence (whole-app agreement) vs ML model certainty (class probability).",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=920, justify="left")
        self._pred_conf_sub.pack(anchor="w", pady=(6, 0))
        self._cv_acc_lbl = tk.Label(
            pred_card, text="", font=FONT_SM, bg=BG_CARD, fg=DIM,
            wraplength=920, justify="left")
        self._cv_acc_lbl.pack(anchor="w", pady=(2, 0))
        _tip(self._cv_acc_lbl,
             "ML Model Reliability: how often the model was right on past data for this ticker "
             "using time-series cross-validation. Above 65% = trustworthy. Below 55% = use with caution.")

        # ── COMPANY INFO BOX ─────────────────────────────────────────
        _, info_card = _make_card(f, title=None, padx=20, pady=10,
                                   margin_x=16, margin_y=(2, 4))
        self._pred_detail = tk.Label(info_card,
                                      text="Enter a ticker in the search bar above and click Search & Analyze.",
                                      font=FONT, bg=BG_CARD, fg=DIM,
                                      wraplength=900, justify="left")
        self._pred_detail.pack(anchor="w")
        tk.Label(
            info_card,
            text=OVERVIEW_SIGNALS_LEGEND,
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=920, justify="left",
        ).pack(anchor="w", pady=(8, 0))

        # ── Company/Asset overview (extended dossier) ─────────────────
        _, overview_card = _make_card(
            f, title="Company/Asset overview",
            border_color="#2563eb", padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        self._company_overview_sub = tk.Label(
            overview_card,
            text="Run Search & Analyze for a full dossier: business, financials, reputation scan from news, external diligence links, and a one-line synthesis.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=920, justify="left")
        self._company_overview_sub.pack(anchor="w", pady=(0, 6))
        self._company_overview_text = scrolledtext.ScrolledText(
            overview_card, font=FONT_SM, bg=BG_SECTION, fg=FG, height=22,
            relief="flat", wrap="word", highlightthickness=1,
            highlightbackground=BG_CARD_BORDER, insertbackground=FG)
        self._company_overview_text.pack(fill="both", expand=True)
        self._company_overview_text.configure(state="disabled")
        tk.Label(
            overview_card,
            text="Open third-party diligence (not Yahoo Finance profile data):",
            font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=FG,
        ).pack(anchor="w", pady=(8, 2))
        self._company_overview_links = tk.Frame(overview_card, bg=BG_CARD)
        self._company_overview_links.pack(fill="x", pady=(0, 4))
        tk.Label(
            overview_card,
            text="Sources: Yahoo quote/fundamentals, your chart window, app fair-value model, news feed (Yahoo+Google RSS+Finviz), plus links above. Not investment advice.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=900, justify="left",
        ).pack(anchor="w", pady=(6, 0))
        self._company_overview_action_label = tk.Label(
            overview_card,
            text="Recommended action (one line): run Search & Analyze — synthesizes valuation, news, chart, reputation scan, and insiders (educational only).",
            font=("Segoe UI", 10, "bold"),
            bg=BG_CARD,
            fg=ACCENT,
            wraplength=920,
            justify="left",
        )
        self._company_overview_action_label.pack(anchor="w", pady=(12, 0))

        # ── Related Companies & Business Partners ─────────────────────────
        _, rel_card = _make_card(
            f, title="Related Companies & Business Partners",
            border_color="#0f766e", padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        rel_hdr_row = tk.Frame(rel_card, bg=BG_CARD)
        rel_hdr_row.pack(fill="x", pady=(0, 4))
        tk.Label(
            rel_hdr_row,
            text="Companies this stock sells to (SELLS TO), buys from (BUYS FROM), competes with (COMPETITOR), and is related to (RELATED). Source: SEC 10-K filings + Yahoo Finance.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=820, justify="left",
        ).pack(side="left", fill="x", expand=True)
        self._rel_refresh_btn = tk.Button(
            rel_hdr_row, text="↻ Refresh", font=FONT_XS,
            bg=BG_SECTION, fg=ACCENT, relief="flat", padx=8, pady=2,
            cursor="hand2", command=self._refresh_related_companies,
        )
        self._rel_refresh_btn.pack(side="right", padx=(8, 0))
        self._rel_frame = tk.Frame(rel_card, bg=BG_CARD)
        self._rel_frame.pack(fill="both", expand=True)
        self._rel_loaded_ticker: Optional[str] = None  # tracks which ticker is currently rendered
        tk.Label(
            self._rel_frame,
            text="Run Search & Analyze to load related companies.",
            font=FONT_SM, bg=BG_CARD, fg=DIM,
        ).pack(anchor="w")

        # ── Prediction Summary (insiders + outsiders + buy/sell/hold/short context) ──
        _, pred_sum_card = _make_card(
            f, title="Prediction Summary",
            border_color="#0ea5e9", padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        pred_sum_top = tk.Frame(pred_sum_card, bg=BG_CARD)
        pred_sum_top.pack(fill="x", pady=(0, 6))
        tk.Label(
            pred_sum_top,
            text="Insiders vs outsiders (analysts, media) on forward conditions, then BUY / HOLD / SELL / SHORT. "
                 "Educational only.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=720, justify="left",
        ).pack(side="left", anchor="nw")
        tk.Button(
            pred_sum_top,
            text="Full screen",
            font=("Segoe UI", 9, "bold"),
            bg="#0ea5e9",
            fg="#0f172a",
            activebackground="#38bdf8",
            activeforeground="#0f172a",
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._show_prediction_summary_fullscreen,
        ).pack(side="right", anchor="ne")
        self._prediction_summary_text = scrolledtext.ScrolledText(
            pred_sum_card, font=FONT_SM, bg=BG_SECTION, fg=FG, height=20,
            relief="flat", wrap="word", highlightthickness=1,
            highlightbackground=BG_CARD_BORDER, insertbackground=FG)
        self._prediction_summary_text.pack(fill="both", expand=True)
        self._prediction_summary_text.configure(state="disabled")

        # ── Niche Summary (differentiation / moat / where it struggles) ──
        _, niche_sum_card = _make_card(
            f, title="Niche Summary",
            border_color="#a855f7", padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        niche_sum_top = tk.Frame(niche_sum_card, bg=BG_CARD)
        niche_sum_top.pack(fill="x", pady=(0, 6))
        tk.Label(
            niche_sum_top,
            text="Differentiation, moat, competition, and failure modes — Yahoo profile + Google News scan + "
                 "main news feed. Educational only.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=720, justify="left",
        ).pack(side="left", anchor="nw")
        tk.Button(
            niche_sum_top,
            text="Full screen",
            font=("Segoe UI", 9, "bold"),
            bg="#a855f7",
            fg="#1e1b4b",
            activebackground="#c084fc",
            activeforeground="#1e1b4b",
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._show_niche_summary_fullscreen,
        ).pack(side="right", anchor="ne")
        self._niche_summary_text = scrolledtext.ScrolledText(
            niche_sum_card, font=FONT_SM, bg=BG_SECTION, fg=FG, height=20,
            relief="flat", wrap="word", highlightthickness=1,
            highlightbackground=BG_CARD_BORDER, insertbackground=FG)
        self._niche_summary_text.pack(fill="both", expand=True)
        self._niche_summary_text.configure(state="disabled")

        # ── FAIR VALUE TRACKER ─────────────────────────────────────────
        _, fv_card = _make_card(f, title="Fair Value Tracker",
                                 border_color="#7c3aed", padx=16, pady=10,
                                 margin_x=16, margin_y=(2, 4))
        self._fair_value_verdict = tk.Label(
            fv_card, text="Run a search to see the 10-day average for this stock.",
            font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=DIM)
        self._fair_value_verdict.pack(anchor="w")
        # Fair value and live price side by side, same size (22pt bold)
        self._fv_live_frame = tk.Frame(fv_card, bg=BG_CARD)
        # Packed when we have a value (see _update_ui)
        self._fair_value_big = tk.Label(
            self._fv_live_frame, text="",
            font=("Segoe UI", 22, "bold"), bg=BG_CARD, fg=ACCENT)
        self._fair_value_big.pack(side="left")
        self._live_price_big = tk.Label(
            self._fv_live_frame, text="",
            font=("Segoe UI", 22, "bold"), bg=BG_CARD, fg=FG)
        self._live_price_big.pack(side="left", padx=(24, 0))
        self._fair_value_detail = tk.Label(
            fv_card, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._fair_value_detail.pack(anchor="w", pady=(4, 0))
        # Short-term fair value (10-day average) — packed when we have price data
        self._short_term_fv_frame = tk.Frame(fv_card, bg=BG_CARD)
        self._short_term_fv_label = tk.Label(
            self._short_term_fv_frame, text="",
            font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=DIM)
        self._short_term_fv_label.pack(anchor="w")
        self._short_term_fv_detail = tk.Label(
            self._short_term_fv_frame, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._short_term_fv_detail.pack(anchor="w", pady=(2, 0))
        # Tactical (RVOL / ATR% / liquidity) — short-term tradeability vs fair value alone
        self._tactical_dash_frame = tk.Frame(fv_card, bg=BG_CARD)
        self._tactical_dash_label = tk.Label(
            self._tactical_dash_frame, text="",
            font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=ACCENT)
        self._tactical_dash_label.pack(anchor="w")
        _tip(self._tactical_dash_label,
             "Daily Volatility % (ATR%): average daily price swing as a percent — higher means bigger stops needed.\n"
             "Volume Spike (RVOL): how much more than usual this stock is being traded. Above 1.5 = elevated interest.")
        self._tactical_dash_detail = tk.Label(
            self._tactical_dash_frame, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._tactical_dash_detail.pack(anchor="w", pady=(2, 0))

        # ── Quantitative Analyst (unified long/short horizon + stance) ──
        _, qa_card = _make_card(
            f, title="Quantitative Analyst",
            border_color=ACCENT, padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        self._qa_headline = tk.Label(
            qa_card,
            text="Run Search & Analyze for a unified quant-style read (fundamental + tactical + ML + news).",
            font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=DIM, wraplength=920, justify="left")
        self._qa_headline.pack(anchor="w")
        self._qa_long_label = tk.Label(
            qa_card, text="", font=FONT_SM, bg=BG_CARD, fg=FG,
            wraplength=920, justify="left")
        self._qa_long_label.pack(anchor="w", pady=(6, 0))
        self._qa_short_label = tk.Label(
            qa_card, text="", font=FONT_SM, bg=BG_CARD, fg=FG,
            wraplength=920, justify="left")
        self._qa_short_label.pack(anchor="w", pady=(2, 0))
        self._qa_batch_1_2w_label = tk.Label(
            qa_card, text="",
            font=FONT_XS, bg=BG_CARD, fg=DIM,
            wraplength=920, justify="left")
        self._qa_batch_1_2w_label.pack(anchor="w", pady=(4, 0))
        self._qa_stance_label = tk.Label(
            qa_card, text="", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=ACCENT,
            wraplength=920, justify="left")
        self._qa_stance_label.pack(anchor="w", pady=(4, 0))
        self._qa_materiality = tk.Label(
            qa_card, text="", font=FONT_XS, bg=BG_CARD, fg=DIM,
            wraplength=920, justify="left")
        self._qa_materiality.pack(anchor="w", pady=(4, 0))
        self._qa_bullets = scrolledtext.ScrolledText(
            qa_card, font=FONT_SM, bg=BG_SECTION, fg=FG, height=8,
            relief="flat", wrap="word", highlightthickness=1,
            highlightbackground=BG_CARD_BORDER, insertbackground=FG)
        self._qa_bullets.pack(fill="x", pady=(6, 0))
        self._qa_conflicts = tk.Label(
            qa_card, text="", font=FONT_SM, bg=BG_CARD, fg=ORANGE_C,
            wraplength=920, justify="left")
        self._qa_conflicts.pack(anchor="w", pady=(4, 0))
        qa_btn_row = tk.Frame(qa_card, bg=BG_CARD)
        qa_btn_row.pack(anchor="w", pady=(6, 0))
        self._qa_method_btn = tk.Button(
            qa_btn_row, text="Methodology (limits & signals)", font=FONT_SM,
            bg=BG_SECTION, fg=ACCENT, relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._show_quant_methodology)
        self._qa_method_btn.pack(side="left")
        self._qa_disclaimer = tk.Label(
            qa_btn_row,
            text="Educational synthesis — not investment advice.",
            font=FONT_XS, bg=BG_CARD, fg=DIM)
        self._qa_disclaimer.pack(side="left", padx=(12, 0))

        # ── Buy & Sell Targets (technical entry/exit levels) ──────────
        _, buy_sell_card = _make_card(f, title=None, border_color=GREEN_C, padx=16, pady=10,
                                       margin_x=16, margin_y=(2, 4))
        self._buy_sell_targets_inner = tk.Frame(buy_sell_card, bg=BG_CARD)
        self._buy_sell_targets_inner.pack(fill="x")
        tk.Label(
            self._buy_sell_targets_inner, text="Run analysis to see buy & sell targets.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800,
        ).pack(anchor="w")

        # ── NEWS SENTIMENT (Bullish / Bearish / Neutral) ─────────────
        _, news_stance_card = _make_card(f, title="News Sentiment",
                                          border_color=ORANGE_C, padx=16, pady=10,
                                          margin_x=16, margin_y=(2, 4))
        self._news_stance_label = tk.Label(
            news_stance_card,
            text="News stance will appear here after you search a stock.",
            font=("Segoe UI", 13, "bold"), bg=BG_CARD, fg=DIM)
        self._news_stance_label.pack(anchor="w")
        self._news_stance_summary = tk.Label(
            news_stance_card, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._news_stance_summary.pack(anchor="w", pady=(4, 0))

        # ── Analyst recommendation (Yahoo Finance; no app opinion) ────
        _, verdict_card = _make_card(f, title="Analyst Recommendation",
                                      border_color=BLUE_C, padx=16, pady=12,
                                      margin_x=16, margin_y=(2, 4))
        self._action_verdict_label = tk.Label(
            verdict_card,
            text="Run analysis to see analyst consensus (Buy / Sell / Hold) from Yahoo Finance.",
            font=("Segoe UI", 14, "bold"), bg=BG_CARD, fg=DIM)
        self._action_verdict_label.pack(anchor="w")
        self._action_verdict_detail = tk.Label(
            verdict_card, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._action_verdict_detail.pack(anchor="w", pady=(4, 0))
        self._action_hold_period_label = tk.Label(
            verdict_card, text="",
            font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=ACCENT, wraplength=800, justify="left")
        self._action_hold_period_label.pack(anchor="w", pady=(6, 0))
        self._action_holding_label = tk.Label(
            verdict_card, text="",
            font=("Segoe UI", 9), bg=BG_CARD, fg=DIM, wraplength=800, justify="left")
        self._action_holding_label.pack(anchor="w", pady=(2, 0))
        self._app_rec_confidence_label = tk.Label(
            verdict_card,
            text="Investment confidence appears after analysis (ML + news + valuation + insiders − conflicts).",
            font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=DIM, wraplength=880, justify="left")
        self._app_rec_confidence_label.pack(anchor="w", pady=(8, 0))
        self._lt_rating_label = tk.Label(
            verdict_card,
            text="Long-term investment rating appears after analysis (valuation + analysts + insiders + financial health).",
            font=("Segoe UI", 10, "bold"), bg=BG_CARD, fg=DIM, wraplength=880, justify="left")
        self._lt_rating_label.pack(anchor="w", pady=(4, 0))
        # Hold period + source set in _update_ui

        # ── LIVE PRICE TICKER BOX ────────────────────────────────────
        _, live_card = _make_card(f, title=None, border_color="#1a2535",
                                   bg="#111520", padx=16, pady=8,
                                   margin_x=16, margin_y=(2, 4))
        self._live_bar = live_card
        tk.Label(live_card, text="LIVE", font=("Consolas", 9, "bold"),
                 bg="#111520", fg=RED_C).pack(side="left")
        self._live_price_label = tk.Label(
            live_card, text="  --  Select a stock from the Screener",
            font=("Consolas", 16, "bold"), bg="#111520", fg=DIM)
        self._live_price_label.pack(side="left", padx=(8, 0))
        self._live_change_label = tk.Label(
            live_card, text="", font=("Consolas", 12, "bold"), bg="#111520", fg=DIM)
        self._live_change_label.pack(side="left", padx=(12, 0))
        self._live_time_label = tk.Label(
            live_card, text="", font=("Consolas", 9), bg="#111520", fg=DIM)
        self._live_time_label.pack(side="right")

        self._back_to_screener_btn = tk.Button(
            live_card, text="← Screener", font=("Segoe UI", 9, "bold"),
            bg="#3d5afe", fg="#fff", activebackground="#304ffe",
            relief="flat", padx=8, pady=1, cursor="hand2",
            command=lambda: self._jump_to_tab(1))
        self._back_to_screener_btn.pack(side="right", padx=(0, 12))

        self._why_btn = tk.Button(
            live_card, text="Why? → Market news", font=("Segoe UI", 9, "bold"),
            bg="#ff6d00", fg="#fff", activebackground="#e65100",
            relief="flat", padx=10, pady=1, cursor="hand2",
            command=self._show_alerts_window)
        self._why_btn.pack(side="right", padx=(0, 8))

        # ── News Affecting [TICKER] (relevance + why-it-affects only) ───
        _, mi_card = _make_card(f, title=None, border_color=ORANGE_C, padx=16, pady=10,
                                 margin_x=16, margin_y=(2, 4))
        self._dash_market_intel_inner = tk.Frame(mi_card, bg=BG_CARD)
        self._dash_market_intel_inner.pack(fill="x")
        tk.Label(
            self._dash_market_intel_inner,
            text="Run analysis on a stock to see news affecting that asset.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
        ).pack(anchor="w")

        mi_footer = tk.Frame(mi_card, bg=BG_CARD)
        mi_footer.pack(fill="x", pady=(10, 0))
        self._dash_view_all_news_btn = tk.Button(
            mi_footer,
            text="View all news about this asset…",
            font=("Segoe UI", 10, "bold"),
            bg=ORANGE_C, fg="#1a1a1a", activebackground="#e65100", activeforeground="#fff",
            relief="flat", padx=14, pady=6, cursor="hand2",
            state="disabled",
            command=self._show_all_asset_news_window,
        )
        self._dash_view_all_news_btn.pack(anchor="w")
        tk.Label(
            mi_footer,
            text="Opens a window with every headline the app collected (Yahoo Finance news, Google News RSS, Finviz) for this ticker.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
        ).pack(anchor="w", pady=(4, 0))

        # ── QUICK STATS ROW ──────────────────────────────────────────
        _, stats_card = _make_card(f, title="Quick Stats", padx=12, pady=10,
                                    margin_x=16, margin_y=(2, 4))
        self._stats_frame = tk.Frame(stats_card, bg=BG_CARD)
        self._stats_frame.pack(fill="x")

        # ── RETURN PREDICTIONS ROW (1W / 2W / 1M) ────────────────────
        _, pred_row_card = _make_card(f, title="Return Predictions", padx=12, pady=10,
                                       margin_x=16, margin_y=(2, 4))
        self._pred_row_frame = tk.Frame(pred_row_card, bg=BG_CARD)
        self._pred_row_frame.pack(fill="x")
        # Placeholder text
        self._pred_row_placeholder = tk.Label(
            self._pred_row_frame,
            text="Run an analysis to see 1-Week, 2-Week, and 1-Month return predictions",
            font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._pred_row_placeholder.pack(pady=8)

        # ── TRADE SETUP card ──────────────────────────────────────────
        self._trade_setup_outer, ts_card = _make_card(
            f, title="TRADE SETUP",
            border_color=GREEN_C, padx=16, pady=12,
            margin_x=16, margin_y=(2, 4))
        self._trade_setup_outer.pack_forget()  # hidden until BUY/WAIT verdict
        ts_top = tk.Label(
            ts_card,
            text="Only shown when momentum setup is favorable (BUY or WAIT signal).",
            font=FONT_XS, bg=BG_CARD, fg=DIM)
        ts_top.pack(anchor="w", pady=(0, 6))
        ts_row = tk.Frame(ts_card, bg=BG_CARD)
        ts_row.pack(fill="x")
        for _attr, _title in (
            ("_ts_entry_lbl", "Entry Price"),
            ("_ts_stop_lbl", "Stop Loss"),
            ("_ts_target_lbl", "Target"),
        ):
            _col = tk.Frame(ts_row, bg=BG_CARD)
            _col.pack(side="left", expand=True, fill="both")
            _v = tk.Label(_col, text="—", font=FONT_H2, bg=BG_CARD, fg=FG)
            _v.pack()
            tk.Label(_col, text=_title, font=FONT_XS, bg=BG_CARD, fg=DIM).pack()
            setattr(self, _attr, _v)
        self._ts_detail_lbl = tk.Label(
            ts_card, text="", font=FONT_SM, bg=BG_CARD, fg=DIM,
            wraplength=940, justify="left")
        self._ts_detail_lbl.pack(anchor="w", pady=(8, 0))
        self._ts_rr_lbl = tk.Label(
            ts_card, text="", font=("Segoe UI", 9, "bold"),
            bg=BG_CARD, fg=ACCENT)
        self._ts_rr_lbl.pack(anchor="w", pady=(4, 0))

        # ── MOMENTUM PANEL ────────────────────────────────────────────
        _, mom_card = _make_card(
            f, title="Momentum Signal  (Claude AI + Web Search)",
            border_color=ORANGE_C, padx=14, pady=10,
            margin_x=16, margin_y=(2, 4))
        mom_top = tk.Frame(mom_card, bg=BG_CARD)
        mom_top.pack(fill="x", pady=(0, 6))
        self._mom_refresh_btn = tk.Button(
            mom_top, text="Refresh", font=FONT_SM, bg=BG_SECTION, fg=ORANGE_C,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._momentum_panel_refresh)
        self._mom_refresh_btn.pack(side="right")
        self._mom_status_lbl = tk.Label(
            mom_top, text="Run Search & Analyze to compute momentum signals.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
        self._mom_status_lbl.pack(side="left", fill="x", expand=True)
        mom_verdict_row = tk.Frame(mom_card, bg=BG_CARD)
        mom_verdict_row.pack(fill="x", pady=(0, 4))
        self._mom_verdict_lbl = tk.Label(
            mom_verdict_row, text="VERDICT: --", font=FONT_H2,
            bg=BG_CARD, fg=DIM)
        self._mom_verdict_lbl.pack(side="left", padx=(0, 24))
        self._mom_score_lbl = tk.Label(
            mom_verdict_row, text="SCORE: --/10", font=FONT_H2,
            bg=BG_CARD, fg=DIM)
        self._mom_score_lbl.pack(side="left")
        self._mom_catalyst_lbl = tk.Label(
            mom_card, text="CATALYST: --",
            font=FONT_SM, bg=BG_CARD, fg=FG, anchor="w", wraplength=900, justify="left")
        self._mom_catalyst_lbl.pack(fill="x", pady=(0, 2))
        self._mom_rationale_lbl = tk.Label(
            mom_card, text="RATIONALE: --",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w", wraplength=900, justify="left")
        self._mom_rationale_lbl.pack(fill="x", pady=(0, 2))
        self._mom_risk_lbl = tk.Label(
            mom_card, text="KEY RISK: --",
            font=FONT_SM, bg=BG_CARD, fg=RED_C, anchor="w", wraplength=900, justify="left")
        self._mom_risk_lbl.pack(fill="x")
        self._mom_trade_lbl = tk.Label(
            mom_card, text="",
            font=FONT_SM, bg=BG_CARD, fg=ORANGE_C, anchor="w", wraplength=900, justify="left")
        self._mom_trade_lbl.pack(fill="x", pady=(4, 0))

        # Metric rows: 10d chg, RSI, SMA status, rel vol, screener pass
        mom_metrics_frame = tk.Frame(mom_card, bg=BG_CARD)
        mom_metrics_frame.pack(fill="x", pady=(8, 0))
        tk.Frame(mom_metrics_frame, bg=BG_CARD_BORDER, height=1).pack(fill="x", pady=(0, 6))
        self._mom_metrics_rows = {}
        for _key, _label in (
            ("chg10d",    "10-Day Change"),
            ("rsi",       "RSI (14)"),
            ("sma_status","vs SMA20 / SMA50"),
            ("vol_ratio", "Rel. Volume"),
            ("screener",  "Screener Pass"),
        ):
            _row = tk.Frame(mom_metrics_frame, bg=BG_CARD)
            _row.pack(fill="x", pady=1)
            tk.Label(_row, text=f"{_label}:", font=FONT_SM, bg=BG_CARD,
                     fg=DIM, width=18, anchor="w").pack(side="left")
            _val = tk.Label(_row, text="—", font=("Segoe UI", 9, "bold"),
                            bg=BG_CARD, fg=DIM, anchor="w")
            _val.pack(side="left")
            self._mom_metrics_rows[_key] = _val

        # ── ANALYSIS SUMMARY BOX ─────────────────────────────────────
        _, summary_card = _make_card(f, title="Analysis Summary",
                                      padx=12, pady=10, fill="both",
                                      expand=True, margin_x=16,
                                      margin_y=(2, 12))
        self._summary_text = scrolledtext.ScrolledText(
            summary_card, font=FONT_MONO, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=16,
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._summary_text.pack(fill="both", expand=True)
        self._summary_text.insert("1.0",
            "\n\n    Use the search bar at the top: enter a ticker (e.g. AAPL, MSFT) and click\n"
            "    'Search & Analyze'. This Overview tab shows prediction, fair value, insiders\n"
            "    (scroll down), detailed valuation (below that), and news. Use the Screener tab\n"
            "    to discover ideas; double-click a row to analyze here.\n")

        def _dash_skip_wheel_bind(w):
            try:
                if isinstance(w, (tk.Text, tk.Listbox, tk.Entry, tk.Spinbox)):
                    return True
                if isinstance(w, (ttk.Treeview, ttk.Scrollbar)):
                    return True
                cls = w.winfo_class() or ""
                if cls in ("Text", "Listbox", "Treeview", "TEntry", "Entry", "Spinbox", "TScrollbar", "Scrollbar"):
                    return True
            except tk.TclError:
                pass
            return False

        def _dash_on_wheel(event):
            if getattr(event, "delta", 0):
                self._dash_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            return "break"

        def _dash_on_wheel_linux_up(_event):
            self._dash_canvas.yview_scroll(-1, "units")
            return "break"

        def _dash_on_wheel_linux_down(_event):
            self._dash_canvas.yview_scroll(1, "units")
            return "break"

        def _bind_dash_wheel(w):
            for ch in w.winfo_children():
                _bind_dash_wheel(ch)
            if _dash_skip_wheel_bind(w):
                return
            w.bind("<MouseWheel>", _dash_on_wheel)
            w.bind("<Button-4>", _dash_on_wheel_linux_up)
            w.bind("<Button-5>", _dash_on_wheel_linux_down)

        dash_canvas.bind("<MouseWheel>", _dash_on_wheel)
        dash_canvas.bind("<Button-4>", _dash_on_wheel_linux_up)
        dash_canvas.bind("<Button-5>", _dash_on_wheel_linux_down)
        _bind_dash_wheel(self._dash_inner)

    def _embed_chart_url(self, ticker: str, exchange: str = "NASDAQ") -> str:
        """Return Google Finance quote/chart URL for this stock (exchange required for page to load)."""
        t = (ticker or "").strip().upper()
        if not t:
            return "https://www.google.com/finance/"
        ex = (exchange or "NASDAQ").strip().upper() or "NASDAQ"
        return f"https://www.google.com/finance/quote/{t}:{ex}"

    def _show_prediction_summary_fullscreen(self):
        """Maximized window with the full in-depth Prediction Summary text."""
        body = (getattr(self, "_last_prediction_summary_text", None) or "").strip()
        if not body:
            body = (
                "Run Search & Analyze on a ticker to generate the Prediction Summary.\n\n"
                "This view shows the same long-form text as the Overview card, in a maximized window."
            )
        win = tk.Toplevel(self)
        win.title("Prediction Summary — full screen")
        win.configure(bg=BG)
        top = tk.Frame(win, bg=BG)
        top.pack(fill="x", padx=8, pady=6)
        tk.Label(
            top,
            text="Prediction Summary (insiders vs outsiders, forward conditions, BUY / HOLD / SELL / SHORT)",
            font=("Segoe UI", 12, "bold"),
            bg=BG,
            fg=FG,
        ).pack(side="left")
        tk.Button(
            top,
            text="Close (Esc)",
            font=FONT_SM,
            bg=BG_SECTION,
            fg=ACCENT,
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=win.destroy,
        ).pack(side="right")
        txt = scrolledtext.ScrolledText(
            win,
            wrap="word",
            font=("Segoe UI", 11),
            bg=BG_SECTION,
            fg=FG,
            insertbackground=FG,
            relief="flat",
            padx=12,
            pady=12,
        )
        txt.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        txt.insert("1.0", body)
        txt.config(state="disabled")
        try:
            win.state("zoomed")
        except tk.TclError:
            try:
                win.attributes("-zoomed", True)
            except tk.TclError:
                win.geometry("1200x800")
        win.bind("<Escape>", lambda e: win.destroy())
        win.focus_force()

    def _show_niche_summary_fullscreen(self):
        """Maximized window with the full in-depth Niche Summary text."""
        body = (getattr(self, "_last_niche_summary_text", None) or "").strip()
        if not body:
            body = (
                "Run Search & Analyze on a ticker to generate the Niche Summary.\n\n"
                "This view shows the same long-form text as the Overview card, in a maximized window."
            )
        win = tk.Toplevel(self)
        win.title("Niche Summary — full screen")
        win.configure(bg=BG)
        top = tk.Frame(win, bg=BG)
        top.pack(fill="x", padx=8, pady=6)
        tk.Label(
            top,
            text="Niche Summary (differentiation, moat, competition, risks)",
            font=("Segoe UI", 12, "bold"),
            bg=BG,
            fg=FG,
        ).pack(side="left")
        tk.Button(
            top,
            text="Close (Esc)",
            font=FONT_SM,
            bg=BG_SECTION,
            fg=ACCENT,
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=win.destroy,
        ).pack(side="right")
        txt = scrolledtext.ScrolledText(
            win,
            wrap="word",
            font=("Segoe UI", 11),
            bg=BG_SECTION,
            fg=FG,
            insertbackground=FG,
            relief="flat",
            padx=12,
            pady=12,
        )
        txt.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        txt.insert("1.0", body)
        txt.config(state="disabled")
        try:
            win.state("zoomed")
        except tk.TclError:
            try:
                win.attributes("-zoomed", True)
            except tk.TclError:
                win.geometry("1200x800")
        win.bind("<Escape>", lambda e: win.destroy())
        win.focus_force()

    def _show_quant_methodology(self):
        """Popup explaining how the Quantitative Analyst synthesis works."""
        win = tk.Toplevel(self)
        win.title("Quantitative Analyst — Methodology")
        win.geometry("700x560")
        win.configure(bg=BG)
        txt = scrolledtext.ScrolledText(
            win, wrap="word", font=("Consolas", 10), bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", padx=10, pady=10)
        txt.pack(fill="both", expand=True, padx=8, pady=8)
        txt.insert("1.0", METHODOLOGY_FULL.strip())
        txt.config(state="disabled")

    def _shutdown_cef(self):
        """Shutdown CEF on app destroy (no-op when Charts/CEF removed)."""
        pass

    def _build_insider(self, parent):
        """Insider SEC report — lives on Overview (scroll below summary)."""
        _, takeaway_card = _make_card(
            parent,
            title="Insider takeaway (plain buy/sell/hold read · education only)",
            title_fg=GREEN_C,
            border_color="#15803d",
            padx=16,
            pady=12,
            margin_y=(8, 4),
        )
        self._insider_takeaway_headline = tk.Label(
            takeaway_card,
            text="Run Search & Analyze for a plain BUY / SELL / HOLD read from insider filings.",
            font=("Segoe UI", 14, "bold"),
            bg=BG_CARD,
            fg=DIM,
            wraplength=920,
            justify="left",
        )
        self._insider_takeaway_headline.pack(anchor="w")
        self._insider_takeaway_body = tk.Label(
            takeaway_card,
            text=(
                "Headline = simple command from buys vs sells and patterns; body = counts + one detail line. "
                "Always confirm on SEC EDGAR."
            ),
            font=FONT_SM,
            bg=BG_CARD,
            fg=DIM,
            wraplength=920,
            justify="left",
        )
        self._insider_takeaway_body.pack(anchor="w", pady=(8, 0))
        tk_btn = tk.Frame(takeaway_card, bg=BG_CARD)
        tk_btn.pack(anchor="w", pady=(10, 0))
        tk.Button(
            tk_btn,
            text="Open full insider & alert report (new window)",
            font=FONT_SM,
            bg=BG_SECTION,
            fg=ACCENT,
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._show_insider_alerts_window,
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            tk_btn,
            text="Scroll to detailed report on Overview",
            font=FONT_SM,
            bg=BG_SECTION,
            fg=ORANGE_C,
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
            command=self._scroll_dashboard_to_insider_detail,
        ).pack(side="left")

        # Header card
        _, hdr_card = _make_card(parent, title="Insider Intelligence — heuristic alerts",
                                  title_fg=ORANGE_C, border_color=ORANGE_C,
                                  padx=16, pady=10, margin_y=(8, 4))
        tk.Label(hdr_card, text="SEC EDGAR Form 4 filings + Yahoo Finance insider data  |  "
                 "Cluster / outsized / pre-move / contrarian pattern flags (educational — verify on EDGAR)",
                 font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=900,
                 justify="left").pack(anchor="w")

        # Report text in its own card
        _, text_card = _make_card(parent, title=None,
                                   padx=8, pady=8, fill="both", expand=True,
                                   margin_y=(2, 8))
        self._insider_text = scrolledtext.ScrolledText(
            text_card, font=FONT_MONO, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word",
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._insider_text.pack(fill="both", expand=True)
        self._insider_text.insert("1.0",
            "\n\n    Run Search & Analyze on a ticker to see insider intelligence here.\n\n"
            "    Or use the Screener tab and double-click a row.\n")

    def _paint_insider_takeaway(
        self,
        insider_df: Optional[pd.DataFrame],
        price_df: Optional[pd.DataFrame],
        flags: list,
        insider_dict: Optional[dict],
    ) -> None:
        hl = getattr(self, "_insider_takeaway_headline", None)
        if not hl:
            return
        h, b, fk = compose_insider_takeaway_plain_english(
            insider_df, price_df, flags or [], insider_dict,
        )
        fg_map = {
            "GREEN_C": GREEN_C, "RED_C": RED_C, "ORANGE_C": ORANGE_C,
            "ACCENT": ACCENT, "DIM": DIM,
        }
        hl.config(text=h, fg=fg_map.get(fk, DIM))
        body = getattr(self, "_insider_takeaway_body", None)
        if body:
            body.config(text=b, fg=FG)

    def _show_insider_alerts_window(self) -> None:
        flags = getattr(self, "_flags", None) or []
        body = generate_insider_report(flags)
        win = tk.Toplevel(self)
        win.title("Insider alerts — full report")
        win.configure(bg=BG)
        win.geometry("780x640")
        outer = tk.Frame(win, bg=BG)
        outer.pack(fill="both", expand=True, padx=10, pady=10)
        tk.Label(
            outer,
            text="Heuristic pattern flags from Form 4–style data. Verify every line on SEC EDGAR. Not investment advice.",
            font=FONT_XS, bg=BG, fg=DIM, wraplength=720, justify="left",
        ).pack(anchor="w")
        st = scrolledtext.ScrolledText(
            outer, font=FONT_MONO, bg=BG_SECTION, fg=FG,
            wrap="word", height=30, insertbackground=FG,
            relief="flat", highlightthickness=1,
            highlightbackground=BG_CARD_BORDER,
        )
        st.pack(fill="both", expand=True, pady=(8, 0))
        st.insert("1.0", body or "")
        st.configure(state="disabled")

    def _scroll_dashboard_to_insider_detail(self) -> None:
        """Scroll Overview canvas so the detailed insider report is in view."""
        self.update_idletasks()
        inner = getattr(self, "_dash_inner", None)
        canvas = getattr(self, "_dash_canvas", None)
        widget = getattr(self, "_insider_text", None)
        if not inner or not canvas or not widget:
            return
        try:
            y_inner = inner.winfo_rooty()
            y_target = widget.winfo_rooty()
            offset = max(0, y_target - y_inner - 24)
            ih = max(int(inner.winfo_height()), 1)
            frac = min(0.999, max(0.0, offset / float(ih)))
            canvas.yview_moveto(frac)
            widget.focus_set()
        except tk.TclError:
            pass

    def _build_models_dialog(self):
        """ML accuracy + feature importance — separate window (advanced)."""
        win = tk.Toplevel(self)
        win.title("ML models (advanced)")
        win.geometry("1000x720")
        win.configure(bg=BG)
        win.withdraw()
        win.protocol("WM_DELETE_WINDOW", lambda: win.withdraw())
        self._models_win = win
        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=8)

        # ── Model Comparison Table Card ──────────────────────────────
        _, table_card = _make_card(body, title="Model Performance Comparison",
                                    title_fg=ACCENT, padx=12, pady=10,
                                    margin_x=12, margin_y=(8, 4))
        self._models_placeholder = tk.Label(
            table_card, text="Run Search & Analyze on a ticker to view model results.",
            font=FONT, bg=BG_CARD, fg=DIM, pady=10)
        self._models_placeholder.pack(fill="x")

        # Style the treeview
        style = ttk.Style()
        style.configure("Models.Treeview",
                         background=BG_SECTION,
                         foreground=FG,
                         fieldbackground=BG_SECTION,
                         rowheight=28,
                         font=FONT_SM)
        style.configure("Models.Treeview.Heading",
                         background=BG_CARD_ALT,
                         foreground=ACCENT,
                         font=("Segoe UI", 9, "bold"))
        style.map("Models.Treeview",
                   background=[("selected", "#2a3050")])

        cols = ("Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC", "CV Mean")
        self._model_tree = ttk.Treeview(table_card, columns=cols,
                                          show="headings", height=5,
                                          style="Models.Treeview")
        for c in cols:
            self._model_tree.heading(c, text=c)
            self._model_tree.column(c, width=130, anchor="center")
        self._model_tree.column("Model", width=200, anchor="w")
        self._model_tree.pack(fill="x", pady=(4, 0))

        # ── Feature Importance Chart Card ────────────────────────────
        _, fi_card = _make_card(body, title="Feature Importance",
                                 title_fg=ACCENT, padx=8, pady=8,
                                 fill="both", expand=True,
                                 margin_x=12, margin_y=(4, 8))
        self._fi_fig = Figure(figsize=(12, 4.5), facecolor=BG, dpi=100)
        self._fi_canvas = FigureCanvasTkAgg(self._fi_fig, master=fi_card)
        self._fi_canvas.get_tk_widget().pack(fill="both", expand=True)
        # Placeholder
        ax = self._fi_fig.add_subplot(111)
        ax.set_facecolor(BG)
        ax.text(0.5, 0.5, "Feature importance will appear after analysis",
                ha="center", va="center", fontsize=14, color="#555",
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        self._fi_canvas.draw()

    def _show_models_window(self):
        if getattr(self, "_models_win", None):
            self._models_win.deiconify()
            self._models_win.lift()
            self._models_win.focus_force()

    def _show_alerts_window(self):
        if getattr(self, "_alerts_win", None):
            self._alerts_win.deiconify()
            self._alerts_win.lift()
            self._alerts_win.focus_force()

    # ── Live clock + second-by-second price tracking ────────────────
    def _start_clock(self):
        """Tick the live clock and update live prices on UI every second."""
        now = dt.datetime.now().strftime("%H:%M:%S")
        # Eastern (EST/EDT) in same label — no extra widgets
        try:
            utc = dt.datetime.utcnow()
            d = utc.date()
            march1 = d.replace(month=3, day=1)
            nov1 = d.replace(month=11, day=1)
            second_sun_march = march1 + dt.timedelta(days=(6 - march1.weekday()) % 7 + 7)
            first_sun_nov = nov1 + dt.timedelta(days=(6 - nov1.weekday()) % 7)
            is_edt = second_sun_march <= d < first_sun_nov
            off = -4 if is_edt else -5
            et = utc + dt.timedelta(hours=off)
            self._clock_var.set(f"LIVE  {now}   ET  {et.strftime('%H:%M:%S')}")
        except Exception:
            self._clock_var.set(f"LIVE  {now}")
        # Update dashboard live price display
        self._update_dash_live_price()
        # Update screener live prices (rotates through tickers)
        self._update_screener_live_prices()
        self._update_launch_rec_live_prices()
        self._update_watchlist_live_prices()
        self.after(1000, self._start_clock)

    def _start_live_prices(self):
        """Start background thread that continuously fetches live prices."""
        self._live_price_running = True
        self._live_price_thread = threading.Thread(
            target=self._price_poll_loop, daemon=True)
        self._live_price_thread.start()

    def _price_poll_loop(self):
        """
        Background thread: batch-fetches live prices for ALL tracked tickers
        every ~2 seconds using yf.download (single HTTP call for all tickers).
        This ensures the entire screener updates near-simultaneously.
        """
        while self._live_price_running:
            try:
                tickers_to_poll = list(self._live_tracked_tickers)
                dash_t = self._live_dash_ticker
                if dash_t and dash_t not in tickers_to_poll:
                    tickers_to_poll.insert(0, dash_t)
                for lt in getattr(self, "_launch_rec_tickers", []) or []:
                    if lt and lt not in tickers_to_poll:
                        tickers_to_poll.append(lt)
                try:
                    for wrow in getattr(self, "_watchlist", []) or []:
                        wt = (wrow.get("ticker") or "").strip().upper()
                        if wt and wt not in tickers_to_poll:
                            tickers_to_poll.append(wt)
                except Exception:
                    pass

                if not tickers_to_poll:
                    time.sleep(1)
                    continue

                # ── Batch download: 1-minute intraday data for ALL tickers ──
                # yf.download with group_by='ticker' fetches them in one call
                ticker_str = " ".join(tickers_to_poll)
                try:
                    data = yf.download(
                        ticker_str, period="1d", interval="1m",
                        group_by="ticker", progress=False, threads=True,
                    )
                except Exception:
                    time.sleep(2)
                    continue

                if data is None or data.empty:
                    time.sleep(2)
                    continue

                now_str = dt.datetime.now().strftime("%H:%M:%S")

                if len(tickers_to_poll) == 1:
                    # Single ticker: data columns are just Close, Open, etc.
                    t = tickers_to_poll[0]
                    try:
                        close_col = data["Close"].dropna()
                        if not close_col.empty:
                            latest = float(close_col.iloc[-1])
                            first = float(data["Open"].dropna().iloc[0]) if "Open" in data.columns else latest
                            pct = (latest - first) / first * 100 if first > 0 else 0.0
                            self._live_prices[t] = (
                                round(latest, 2), round(pct, 2), now_str)
                    except Exception:
                        pass
                else:
                    # Multiple tickers: data is multi-level columns (ticker, field)
                    for t in tickers_to_poll:
                        try:
                            if t not in data.columns.get_level_values(0):
                                continue
                            ticker_data = data[t]
                            close_col = ticker_data["Close"].dropna()
                            if close_col.empty:
                                continue
                            latest = float(close_col.iloc[-1])
                            # Day change: latest vs first open of day
                            open_col = ticker_data["Open"].dropna()
                            first_open = float(open_col.iloc[0]) if not open_col.empty else latest
                            pct = (latest - first_open) / first_open * 100 if first_open > 0 else 0.0
                            self._live_prices[t] = (
                                round(latest, 2), round(pct, 2), now_str)
                        except Exception:
                            pass

            except Exception:
                pass

            # Sleep 2 seconds between batch fetches — fast enough for live feel
            time.sleep(2.0)

    def _update_dash_live_price(self):
        """Update dashboard live price display from cached prices (called every second)."""
        ticker = self._live_dash_ticker
        if not ticker:
            return

        data = self._live_prices.get(ticker)
        if data is None:
            return

        price, change_pct, ts = data

        # Flash color and arrow: green/▲ if up, red/▼ if down vs last display
        if self._last_dash_price is not None:
            if price > self._last_dash_price:
                color = GREEN_C
                arrow = "▲"
            elif price < self._last_dash_price:
                color = RED_C
                arrow = "▼"
            else:
                color = FG
                arrow = ""
        else:
            color = FG
            arrow = ""
        self._last_dash_price = price

        self._live_price_label.config(
            text=f"  {ticker}  {arrow} ${price:,.2f}", fg=color)

        sign = "+" if change_pct >= 0 else ""
        chg_color = GREEN_C if change_pct >= 0 else RED_C
        self._live_change_label.config(
            text=f"{sign}{change_pct:.2f}%", fg=chg_color)
        self._live_time_label.config(
            text=f"Last tick: {ts}", fg=DIM)
        # Update big "Live" price next to fair value on dashboard
        if getattr(self, "_live_price_big", None) and self._fv_live_frame.winfo_ismapped():
            self._live_price_big.config(text=f"Live: {arrow} ${price:,.2f}", fg=color)

    def _update_screener_live_prices(self):
        """Update screener table + ticker tape from cached live prices (called every second)."""
        children = self._screen_tree.get_children()
        if not children:
            return

        # ── Update every row: Price (col 6), Day % (col 8) — after 1-2w column ──────────
        updated_count = 0
        for iid in children:
            vals = list(self._screen_tree.item(iid, "values"))
            if len(vals) < 9:
                continue
            # Ticker column (Rank=0, Signal=1, 1-2w=2, Ticker=3, ...)
            ticker_cell = str(vals[3])
            ticker = ticker_cell.split(None, 1)[-1] if ticker_cell.strip() else ticker_cell
            data = self._live_prices.get(ticker)
            if data is None:
                continue

            new_price, day_pct, ts = data
            old_price_str = str(vals[6])

            # Format new values
            new_price_str = f"${new_price:,.2f}"
            day_sign = "+" if day_pct >= 0 else ""
            new_day_str = f"{day_sign}{day_pct:.2f}%"

            # Only write to treeview if something changed (avoids flicker); Day % after Price, Div Yield
            live_tag = "live_up" if day_pct >= 0 else "live_down"
            if new_price_str != old_price_str or new_day_str != str(vals[8]):
                vals[6] = new_price_str
                vals[8] = new_day_str
                updated_count += 1
            self._screen_tree.item(iid, values=vals, tags=(live_tag,))

        # ── Update ticker tape (rotating window of ~8 stocks) ────────
        tracked = self._live_tracked_tickers
        if not tracked:
            return

        tape_parts = []
        n = len(tracked)
        show_count = min(8, n)
        for j in range(show_count):
            idx = (self._ticker_tape_index + j) % n
            t = tracked[idx]
            data = self._live_prices.get(t)
            if data:
                price, pct, _ = data
                arrow = "+" if pct >= 0 else ""
                color_char = "▲" if pct > 0 else ("▼" if pct < 0 else "●")
                tape_parts.append(f"{color_char} {t} ${price:,.2f} {arrow}{pct:.2f}%")
            else:
                tape_parts.append(f"● {t} --.-")

        # Rotate every 2 seconds for readability
        if hasattr(self, "_tape_tick_count"):
            self._tape_tick_count += 1
        else:
            self._tape_tick_count = 0
        if self._tape_tick_count % 2 == 0:
            self._ticker_tape_index = (self._ticker_tape_index + 1) % max(n, 1)

        live_count = sum(1 for t in tracked if t in self._live_prices)
        self._ticker_tape_label.config(
            text="   ".join(tape_parts), fg=FG)
        self._tape_time_label.config(
            text=f"{live_count}/{n} live  {dt.datetime.now().strftime('%H:%M:%S')}",
            fg=ACCENT if live_count == n else DIM)

    def _update_launch_rec_live_prices(self):
        """Update Recommended picks table Live $ / Day % from _live_prices (1 Hz)."""
        tree = getattr(self, "_launch_rec_tree", None)
        if not tree:
            return
        children = tree.get_children()
        if not children:
            return
        # columns: rank, ticker, combined, signal, w12, action, tac, live, day
        for iid in children:
            vals = list(tree.item(iid, "values"))
            if len(vals) < 9:
                continue
            raw_ticker = str(vals[1]).strip().lstrip("⚡").strip().upper()
            if not raw_ticker:
                continue
            data = self._live_prices.get(raw_ticker)
            if data is None:
                continue
            new_price, day_pct, _ts = data
            new_live = f"${new_price:,.2f}"
            day_sign = "+" if day_pct >= 0 else ""
            is_jump = day_pct >= PRICE_JUMP_THRESHOLD_PCT
            new_day = f"⚡ {day_sign}{day_pct:.2f}%" if is_jump else f"{day_sign}{day_pct:.2f}%"
            new_ticker = f"⚡ {raw_ticker}" if is_jump else raw_ticker
            live_tag = "live_up" if day_pct >= 0 else "live_down"
            tags = ("price_jump", live_tag) if is_jump else (live_tag,)
            if str(vals[7]) != new_live or str(vals[8]) != new_day:
                vals[1] = new_ticker
                vals[7] = new_live
                vals[8] = new_day
            tree.item(iid, values=vals, tags=tags)

    # ── Buy & Sell Targets paint ────────────────────────────────────────
    def _paint_buy_sell_targets(self, targets: buy_sell_targets.BuySellTargets):
        """Paint the Buy & Sell Targets card from computed targets."""
        inner = getattr(self, "_buy_sell_targets_inner", None)
        if not inner:
            return
        for w in inner.winfo_children():
            w.destroy()
        ticker_display = (targets.ticker or "").strip().upper() or "—"
        if not targets.ok:
            tk.Label(
                inner, text=f"🎯 Buy & Sell Targets — {ticker_display}",
                font=FONT_H2, bg=BG_CARD, fg=GREEN_C,
            ).pack(anchor="w")
            tk.Label(
                inner, text=targets.insufficient_reason,
                font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left",
            ).pack(anchor="w", pady=(8, 0))
            return
        # Header
        tk.Label(
            inner, text=f"🎯 Buy & Sell Targets — {ticker_display}",
            font=FONT_H2, bg=BG_CARD, fg=GREEN_C,
        ).pack(anchor="w")
        tk.Label(inner, text="", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w", pady=(2, 0))
        entry_mid = targets.entry_midpoint or targets.current_price
        current = targets.current_price
        def _pct_gain(price: float) -> str:
            if not entry_mid or entry_mid <= 0:
                return ""
            pct = (price / entry_mid - 1) * 100
            sign = "+" if pct >= 0 else ""
            return f"  ({sign}{pct:.1f}%)"
        def _pct_loss(price: float) -> str:
            if not entry_mid or entry_mid <= 0:
                return ""
            pct = (price / entry_mid - 1) * 100
            return f"  ({pct:.1f}%)"
        # Entry points (green)
        tk.Label(inner, text="ENTRY POINTS", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=DIM).pack(anchor="w", pady=(6, 4))
        strong_here = targets.strong_buy_zone and targets.strong_buy_zone[0] <= current <= targets.strong_buy_zone[1]
        row1 = tk.Frame(inner, bg=BG_CARD)
        row1.pack(fill="x")
        tk.Label(row1, text="● Strong Buy   ", font=FONT_SM, bg=BG_CARD, fg="#00a884").pack(side="left")
        tk.Label(row1, text=f"${targets.strong_buy_zone[0]:,.2f} – ${targets.strong_buy_zone[1]:,.2f}", font=FONT_SM, bg=BG_CARD, fg=FG).pack(side="left")
        mod_here = targets.moderate_buy_zone and targets.moderate_buy_zone[0] <= current <= targets.moderate_buy_zone[1]
        row2 = tk.Frame(inner, bg=BG_CARD)
        row2.pack(fill="x")
        tk.Label(row2, text="● Moderate Buy ", font=FONT_SM, bg=BG_CARD, fg=GREEN_C).pack(side="left")
        tk.Label(row2, text=f"${targets.moderate_buy_zone[0]:,.2f} – ${targets.moderate_buy_zone[1]:,.2f}", font=FONT_SM, bg=BG_CARD, fg=FG).pack(side="left")
        opp_here = targets.opportunistic_buy_zone and targets.opportunistic_buy_zone[0] <= current <= targets.opportunistic_buy_zone[1]
        row3 = tk.Frame(inner, bg=BG_CARD)
        row3.pack(fill="x")
        tk.Label(row3, text="● Opportunistic", font=FONT_SM, bg=BG_CARD, fg="#00d4aa").pack(side="left")
        tk.Label(row3, text=f"${targets.opportunistic_buy_zone[0]:,.2f} – ${targets.opportunistic_buy_zone[1]:,.2f}", font=FONT_SM, bg=BG_CARD, fg=FG).pack(side="left")
        # One marker only (zones can overlap — show primary bucket, not multiple "you are here")
        if strong_here:
            _here_zone = "Strong Buy"
        elif mod_here:
            _here_zone = "Moderate Buy"
        elif opp_here:
            _here_zone = "Opportunistic Buy"
        else:
            _here_zone = ""
        if _here_zone:
            tk.Label(
                inner,
                text=f"  ← Price sits in: {_here_zone} zone",
                font=FONT_SM,
                bg=BG_CARD,
                fg=ACCENT,
            ).pack(anchor="w", pady=(4, 0))
        # Exit points (blue)
        tk.Label(inner, text="EXIT POINTS", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=DIM).pack(anchor="w", pady=(10, 4))
        for i, (label, price) in enumerate([
            ("● Take Profit 1  ", targets.take_profit_1),
            ("● Take Profit 2  ", targets.take_profit_2),
            ("● Take Profit 3  ", targets.take_profit_3),
        ]):
            if price is not None:
                r = tk.Frame(inner, bg=BG_CARD)
                r.pack(fill="x")
                tk.Label(r, text=label, font=FONT_SM, bg=BG_CARD, fg=BLUE_C).pack(side="left")
                tk.Label(r, text=f"${price:,.2f}{_pct_gain(price)}", font=FONT_SM, bg=BG_CARD, fg=FG).pack(side="left")
        # Stop loss (red)
        tk.Label(inner, text="STOP LOSS", font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=DIM).pack(anchor="w", pady=(10, 4))
        if targets.stop_loss is not None:
            r = tk.Frame(inner, bg=BG_CARD)
            r.pack(fill="x")
            tk.Label(r, text=f"${targets.stop_loss:,.2f}{_pct_loss(targets.stop_loss)}", font=FONT_SM, bg=BG_CARD, fg=RED_C).pack(side="left")
        # Current position context
        tk.Label(inner, text=f"📍 {targets.current_position_context}", font=FONT_SM, bg=BG_CARD, fg=FG).pack(anchor="w", pady=(10, 0))

    # ── Dashboard: View [asset] graph on Google Finance ───
    def _update_dashboard_google_finance_link(self, ticker: str, company_name: str = "", exchange: str = "NASDAQ"):
        """Optional Google Finance link (card removed to reduce clutter)."""
        inner = getattr(self, "_dash_google_finance_inner", None)
        if not inner:
            return
        for w in inner.winfo_children():
            w.destroy()
        if not (ticker or "").strip():
            tk.Label(
                inner,
                text="Run analysis on a stock to see a link to its graph on Google Finance.",
                font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
            ).pack(anchor="w")
            return
        t = (ticker or "").strip().upper()
        display_name = (company_name or t).strip() or t
        tk.Label(
            inner, text=f"Graph link for {display_name}.",
            font=FONT_H2, bg=BG_CARD, fg=BLUE_C,
        ).pack(anchor="w")
        url = self._embed_chart_url(ticker, exchange)
        btn = tk.Button(
            inner, text="Open Google Finance (chart for this asset) →", font=FONT_SM, bg=ACCENT, fg="#000",
            relief="flat", padx=12, pady=6, cursor="hand2",
            command=(lambda u=url: webbrowser.open(u, new=2)))
        btn.pack(anchor="w", pady=(6, 0))

    # ── Dashboard: News Affecting [TICKER] (relevance + why-it-affects) ───
    def _request_dashboard_market_intel(self, ticker: str, sector: str, company_name: str):
        """Show loading skeletons, then fetch articles for this asset and paint."""
        inner = getattr(self, "_dash_market_intel_inner", None)
        if not inner:
            return
        for w in inner.winfo_children():
            w.destroy()
        # Loading: 2–3 skeleton article cards (no section header until content ready)
        for _ in range(3):
            _, skel = _make_card(inner, title=None, padx=12, pady=10, margin_x=0, margin_y=(6, 6))
            tk.Label(skel, text="Loading...", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")
            tk.Label(skel, text="", font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=820).pack(anchor="w", pady=(2, 0))
        def _worker():
            try:
                articles = market_news.get_articles_for_asset(ticker, sector, company_name)
                self.after(0, lambda: self._paint_dashboard_market_intel(articles, ticker))
            except Exception as exc:
                logger.warning("News affecting asset fetch failed: %s", exc)
                self.after(0, lambda: self._paint_dashboard_market_intel(None, ticker))
        threading.Thread(target=_worker, daemon=True).start()

    def _paint_dashboard_market_intel(self, articles: Optional[List[market_news.AssetArticle]], ticker: str):
        """Paint News Affecting [TICKER]: header + article cards or empty/error state."""
        inner = getattr(self, "_dash_market_intel_inner", None)
        if not inner:
            return
        for w in inner.winfo_children():
            w.destroy()
        ticker_display = (ticker or "this stock").strip().upper()

        if articles is None:
            tk.Label(
                inner,
                text="News API not configured or unavailable. Set NEWS_API_KEY to see articles affecting this stock.",
                font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
            ).pack(anchor="w")
            return

        # Section header (only when content or empty state is ready)
        tk.Label(
            inner, text=f"\U0001f4f0 News Affecting {ticker_display}",
            font=FONT_H2, bg=BG_CARD, fg=ORANGE_C,
        ).pack(anchor="w")
        tk.Label(
            inner, text="Articles currently moving or influencing this stock",
            font=FONT_SM, bg=BG_CARD, fg=DIM,
        ).pack(anchor="w", pady=(2, 10))

        if not articles:
            tk.Label(
                inner,
                text=f"No market-moving news found for {ticker_display} right now. Check back soon or open Market news (top bar).",
                font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
            ).pack(anchor="w", pady=(0, 6))
            btn = tk.Button(
                inner, text="Open Market news window →", font=FONT_SM, bg=BG_CARD, fg=ACCENT,
                relief="flat", cursor="hand2", anchor="w",
                command=self._show_alerts_window)
            btn.pack(anchor="w", pady=(4, 0))
            return

        for art in articles:
            _, scard = _make_card(inner, title=None, padx=12, pady=10, margin_x=0, margin_y=(6, 6))
            tk.Label(
                scard, text=f"{art.source}  ·  {art.time_ago}",
                font=FONT_SM, bg=BG_CARD, fg=DIM,
            ).pack(anchor="w")
            tk.Label(
                scard, text=art.headline,
                font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=FG, wraplength=820, justify="left",
            ).pack(anchor="w", pady=(6, 4))
            tk.Label(
                scard, text=f"Why this affects {ticker_display}:",
                font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=DIM,
            ).pack(anchor="w", pady=(2, 2))
            tk.Label(
                scard, text=art.why_affects,
                font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=820, justify="left",
            ).pack(anchor="w", pady=(0, 6))
            if art.url:
                link_btn = tk.Button(
                    scard, text="Read Full Article →", font=FONT_SM, bg=BG_CARD, fg=ACCENT,
                    relief="flat", cursor="hand2", anchor="w",
                    command=(lambda u=art.url: webbrowser.open(u, new=2)))
                link_btn.pack(anchor="e", pady=(2, 0))

    def _show_all_asset_news_window(self):
        """Toplevel listing all headlines collected for the current ticker (Yahoo + Google RSS + Finviz)."""
        items = list(getattr(self, "_asset_news_items", None) or [])
        ticker = (getattr(self, "_asset_news_ticker", None) or getattr(self, "_ticker", "") or "—").strip().upper()
        win = tk.Toplevel(self)
        win.title(f"All news — {ticker}")
        win.configure(bg=BG)
        win.geometry("860x580")
        tk.Label(
            win,
            text=f"{ticker} — full news batch used in this app",
            font=FONT_H2, bg=BG, fg=FG,
        ).pack(anchor="w", padx=12, pady=(10, 4))
        tk.Label(
            win,
            text="Sources mixed: Yahoo Finance article feed, Google News RSS, Finviz headlines. Links open in your browser when available.",
            font=FONT_SM, bg=BG, fg=DIM, wraplength=820, justify="left",
        ).pack(anchor="w", padx=12, pady=(0, 8))
        body = scrolledtext.ScrolledText(
            win, font=FONT_SM, bg=BG_SECTION, fg=FG, wrap="word", height=26,
            relief="flat", highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            insertbackground=FG, padx=8, pady=8,
        )
        body.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        if not items:
            body.insert("1.0", "No news items in memory. Run Search & Analyze on this ticker first.")
        else:
            chunks: List[str] = []
            for i, n in enumerate(items, 1):
                title = (n.get("title") or "").strip()
                src = (n.get("source") or "?").strip()
                pub = (n.get("published") or "").strip()
                summ = (n.get("summary") or "").strip()
                link = (n.get("link") or "").strip()
                chunks.append(f"{i}. [{src}]  {pub}\n    {title}\n")
                if summ:
                    chunks.append(f"    {summ[:450]}{'…' if len(summ) > 450 else ''}\n")
                if link:
                    chunks.append(f"    {link}\n")
                chunks.append("\n")
            body.insert("1.0", "".join(chunks))
        body.configure(state="disabled")
        row = tk.Frame(win, bg=BG)
        row.pack(fill="x", padx=12, pady=(0, 10))
        tk.Button(
            row, text="Close", font=FONT_SM, bg=BG_CARD, fg=FG, relief="flat", padx=16, pady=4,
            cursor="hand2", command=win.destroy,
        ).pack(side="left")
        gq = quote_plus(f"{ticker} stock")
        tk.Button(
            row, text="Open Google News search →", font=FONT_SM, bg=ACCENT, fg="#000",
            relief="flat", padx=12, pady=4, cursor="hand2",
            command=lambda: webbrowser.open(
                f"https://news.google.com/search?q={gq}&hl=en-US&gl=US&ceid=US:en", new=2
            ),
        ).pack(side="left", padx=(12, 0))

    # ── Related Companies helpers ────────────────────────────────────
    def _load_related_companies(self, ticker: str):
        """Fetch and render related companies for *ticker* into _rel_frame."""
        frame = self._rel_frame
        for w in frame.winfo_children():
            w.destroy()
        tk.Label(frame, text="Loading related companies…",
                 font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

        def _worker(t=ticker, fr=frame):
            try:
                rel = fetch_relationships(t)
            except Exception:
                rel = {}

            def _render():
                if not fr.winfo_exists():
                    return
                for w in fr.winfo_children():
                    w.destroy()
                sections = [
                    ("SELLS TO",   rel.get("customers") or [], "#14532d", "#4ade80"),
                    ("BUYS FROM",  rel.get("suppliers") or [], "#1e3a5f", "#60a5fa"),
                    ("COMPETITOR", rel.get("peers")     or [], "#3f3f46", "#a1a1aa"),
                ]
                any_data = False
                for badge, items, bg_badge, fg_badge in sections:
                    if not items:
                        continue
                    any_data = True
                    hdr = tk.Frame(fr, bg=BG_CARD)
                    hdr.pack(fill="x", pady=(6, 2))
                    tk.Label(hdr, text=f" {badge} ", font=("Segoe UI", 8, "bold"),
                             bg=bg_badge, fg=fg_badge).pack(side="left")
                    for s in items:
                        row = tk.Frame(fr, bg=BG_SECTION)
                        row.pack(fill="x", padx=4, pady=1)
                        chg = s.get("change_pct")
                        chg_str = (f"  {chg:+.2f}%" if chg is not None else "")
                        chg_color = GREEN_C if (chg or 0) >= 0 else RED_C
                        price_str = (f"${s['price']:.2f}" if s.get("price") is not None else "—")
                        tk.Label(row, text=s.get("ticker", ""), width=7,
                                 font=("Segoe UI", 9, "bold"), bg=BG_SECTION, fg=ACCENT,
                                 anchor="w").pack(side="left")
                        tk.Label(row, text=(s.get("name") or s.get("ticker", ""))[:35],
                                 font=FONT_SM, bg=BG_SECTION, fg=FG,
                                 anchor="w").pack(side="left", expand=True, fill="x")
                        tk.Label(row, text=price_str, font=FONT_SM,
                                 bg=BG_SECTION, fg=FG).pack(side="left", padx=(4, 0))
                        tk.Label(row, text=chg_str, font=FONT_SM,
                                 bg=BG_SECTION, fg=chg_color).pack(side="left", padx=(2, 6))
                if not any_data:
                    tk.Label(fr, text="No relationship data found.",
                             font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

            fr.after(0, _render)

        import threading as _threading
        _threading.Thread(target=_worker, daemon=True).start()

    def _refresh_related_companies(self):
        """Manual refresh button handler — force-reloads related companies."""
        ticker = getattr(self, "_ticker", None)
        if not ticker:
            return
        self._rel_loaded_ticker = ticker  # already set; reloading same ticker intentionally
        self._load_related_companies(ticker)

    # ── Master auto-refresh (every 60 seconds) ──────────────────────
    def _auto_refresh_tick(self):
        """Master 60-second auto-refresh for all live data."""
        now = time.time()
        dash_running = self._run_btn.cget("state") == "disabled"

        if (self._live_results
              and not self._screener_running
              and not dash_running
              and (now - self._last_screener_start) > 120):
            self._refresh_screener_results()

        threading.Thread(target=self._news_feed_worker, daemon=True).start()
        threading.Thread(target=self._market_sentiment_worker, daemon=True).start()

        self.after(60_000, self._auto_refresh_tick)

    def _build_screener(self):
        """Build the Insider Screener tab — scans multiple stocks and ranks them."""
        # Scrollable outer shell (whole tab scrolls on short windows; matches Dashboard)
        sc_canvas = tk.Canvas(self._tab_screener, bg=BG, highlightthickness=0)
        sc_scroll = ttk.Scrollbar(self._tab_screener, orient="vertical", command=sc_canvas.yview)
        self._screener_inner = tk.Frame(sc_canvas, bg=BG)
        self._screener_inner.bind(
            "<Configure>",
            lambda e: self.after_idle(self._screener_refresh_scrollregion),
        )
        sc_canvas.create_window((0, 0), window=self._screener_inner, anchor="nw", tags="inner")
        sc_canvas.configure(yscrollcommand=sc_scroll.set)
        sc_canvas.pack(side="left", fill="both", expand=True)
        sc_scroll.pack(side="right", fill="y")
        def _on_screener_canvas_configure(event):
            sc_canvas.itemconfig("inner", width=event.width)

        sc_canvas.bind("<Configure>", _on_screener_canvas_configure)
        self._screener_canvas = sc_canvas

        def _sc_wheel(e):
            sc_canvas.yview_scroll(int(-1 * (e.delta / 120)) if getattr(e, "delta", 0) else 0, "units")
            return "break"
        def _sc_wheel_up(_e): sc_canvas.yview_scroll(-1, "units"); return "break"
        def _sc_wheel_dn(_e): sc_canvas.yview_scroll(1, "units"); return "break"
        def _bind_sc_wheel(w):
            cls = w.winfo_class() if hasattr(w, "winfo_class") else ""
            if cls not in ("TScrollbar", "Scrollbar", "Treeview", "Text", "Entry", "TEntry", "Spinbox"):
                w.bind("<MouseWheel>", _sc_wheel)
                w.bind("<Button-4>", _sc_wheel_up)
                w.bind("<Button-5>", _sc_wheel_dn)
            for ch in w.winfo_children():
                _bind_sc_wheel(ch)
        sc_canvas.bind("<MouseWheel>", _sc_wheel)
        sc_canvas.bind("<Button-4>", _sc_wheel_up)
        sc_canvas.bind("<Button-5>", _sc_wheel_dn)
        self._bind_sc_wheel = _bind_sc_wheel  # called again after content loads
        self._screener_fs_win = None  # Toplevel when screener section is opened fullscreen

        f = self._screener_inner

        # ── Auto recommendations (top 20; background refresh every 10 min) ──
        self._rec_picks_outer, rec_card = _make_card(
            f, title="Recommended picks (auto-refresh every 10 min · Refresh now anytime)",
            border_color=GREEN_C, padx=12, pady=8, margin_x=12, margin_y=(8, 4))
        rec_fs_row = tk.Frame(rec_card, bg=BG_CARD)
        rec_fs_row.pack(fill="x", pady=(0, 4))
        tk.Button(
            rec_fs_row, text="Refresh now", font=FONT_SM, bg=BG_SECTION, fg=GREEN_C,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._manual_refresh_launch_recommendations,
        ).pack(side="right", padx=(0, 6))
        tk.Button(
            rec_fs_row, text="Fullscreen", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._fullscreen_recommended_picks,
        ).pack(side="right")
        tk.Button(
            rec_fs_row, text="Add to watchlist", font=FONT_SM, bg=BG_SECTION, fg=BLUE_C,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._watchlist_add_selected_launch_rec,
        ).pack(side="right", padx=(0, 10))
        self._launch_rec_status = tk.Label(
            rec_card,
            text="Loading recommendations… (scans a random subset of the index universe; first run may take a few minutes)",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=1100, justify="left")
        self._launch_rec_status.pack(anchor="w")
        tk.Label(
            rec_card,
            text=SCREENER_SIGNALS_LEGEND,
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=1050, justify="left",
        ).pack(anchor="w", pady=(4, 0))
        _lcols = ("rank", "ticker", "combined", "signal", "w12", "action", "tac", "live", "day")
        self._launch_rec_tree = ttk.Treeview(
            rec_card, columns=_lcols, show="headings", height=10,
            selectmode="extended",
        )
        _lhead = {
            "rank": "#", "ticker": "Ticker", "combined": "Combined",
            "signal": "Signal", "w12": "~1–2w batch", "action": "Suggested action", "tac": "Tac",
            "live": "Live $", "day": "Day %",
        }
        self._launch_rec_head_labels = dict(_lhead)
        self._launch_rec_cols = _lcols
        _lw = {
            "rank": 36, "ticker": 68, "combined": 72, "signal": 96, "w12": 180,
            "action": 200, "tac": 44, "live": 78, "day": 62,
        }
        for c in _lcols:
            self._launch_rec_tree.heading(
                c,
                text=_lhead[c],
                command=lambda col=c: self._launch_rec_sort_by(col),
            )
            self._launch_rec_tree.column(c, width=_lw[c], anchor="w")
        self._launch_rec_tree.tag_configure("price_jump", foreground="#ffd700", background="#3d2800")
        self._launch_rec_tree.tag_configure("live_up",   foreground=GREEN_C)
        self._launch_rec_tree.tag_configure("live_down", foreground=RED_C)
        self._launch_rec_tree.pack(fill="x", pady=(6, 0))
        self._launch_rec_tree.bind("<Double-1>", self._on_launch_rec_double_click)

        # ── Top control card ─────────────────────────────────────────
        _, ctrl = _make_card(f, title=None, border_color=ORANGE_C,
                              padx=16, pady=12, margin_x=12, margin_y=(8, 4))

        ctrl_top = tk.Frame(ctrl, bg=BG_CARD)
        ctrl_top.pack(fill="x")
        tk.Label(ctrl_top, text="Insider Trading Screener", font=FONT_H2,
                 bg=BG_CARD, fg=ACCENT).pack(side="left")

        self._screen_btn = tk.Button(
            ctrl_top, text="  Scan for Insider Signals", font=("Segoe UI", 10, "bold"),
            bg="#ffa502", fg="#000", activebackground="#e59400",
            relief="flat", padx=14, pady=3, cursor="hand2",
            command=self._run_screener)
        self._screen_btn.pack(side="right")

        # Stop button (visible when scanning)
        self._screen_stop_btn = tk.Button(
            ctrl_top, text="Stop", font=FONT_SM, bg=RED_C, fg="#fff",
            activebackground="#ee5a24", relief="flat", padx=10, pady=2,
            cursor="hand2", command=self._stop_screener)
        self._screen_stop_btn.pack(side="right", padx=(0, 8))
        self._screen_stop_btn.pack_forget()  # hidden initially

        self._screen_refresh_btn = tk.Button(
            ctrl_top, text="Refresh scan", font=FONT_SM, bg=BG_SECTION, fg=GREEN_C,
            relief="flat", padx=12, pady=3, cursor="hand2",
            command=self._manual_refresh_screener,
        )
        self._screen_refresh_btn.pack(side="right", padx=(0, 8))

        # Auto-refresh controls (row 1). If adding more filters and space is tight, put them on ctrl_opts2 below.
        ctrl_opts = tk.Frame(ctrl, bg=BG_CARD)
        ctrl_opts.pack(fill="x", pady=(8, 0))

        # Custom tickers entry
        tk.Label(ctrl_opts, text="Add tickers:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")
        self._custom_tickers_var = tk.StringVar(value="")
        custom_entry = tk.Entry(ctrl_opts, textvariable=self._custom_tickers_var,
                                font=FONT_MONO_SM, width=28, bg=BG_SECTION, fg=FG,
                                insertbackground=FG, relief="flat",
                                highlightthickness=1, highlightcolor=ACCENT,
                                highlightbackground=BG_CARD_BORDER)
        custom_entry.pack(side="left", padx=4, ipady=3)
        custom_entry.bind("<Return>", lambda _: self._run_screener())
        tk.Label(ctrl_opts, text="(comma-separated)",
                 font=FONT_XS, bg=BG_CARD, fg=DIM).pack(side="left", padx=(4, 16))

        # Show N stocks (user types number, no limit)
        tk.Label(ctrl_opts, text="Show", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(8, 4))
        self._screen_show_count_var = tk.StringVar(value="100")
        self._screen_show_entry = tk.Entry(
            ctrl_opts, textvariable=self._screen_show_count_var,
            font=FONT_MONO_SM, width=5, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat",
            highlightthickness=1, highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER)
        self._screen_show_entry.pack(side="left", padx=2, ipady=2)
        self._screen_show_entry.bind("<Return>", lambda e: self._apply_screener_show_limit())
        self._screen_show_entry.bind("<FocusOut>", lambda e: self._apply_screener_show_limit())
        tk.Label(ctrl_opts, text="assets", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 12))

        tk.Label(
            ctrl_opts,
            text="Tip: column headers = sort menu. Filters below apply before column sort.",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=480, justify="left",
        ).pack(side="left", padx=(8, 0))

        # Screener filter state — simplified to insider-relevant filters only
        self._screener_sector_filter_var = tk.StringVar(value="All")
        self._screener_insider_score_var = tk.StringVar(value="Any")
        self._screener_activity_var = tk.StringVar(value="All")
        # Keep these vars initialised so legacy code referencing them doesn't crash
        self._screener_volume_sort_var = tk.StringVar(value="No filter")
        self._screener_price_sort_var = tk.StringVar(value="No filter")
        self._screener_fair_value_filter_var = tk.StringVar(value="No filter")
        self._screener_short_term_fv_filter_var = tk.StringVar(value="No filter")
        self._screener_tactical_filter_var = tk.StringVar(value="No filter")
        self._screener_tac_sort_var = tk.StringVar(value="No filter")
        self._screener_volume_trend_var = tk.StringVar(value="No filter")
        self._screener_performance_var = tk.StringVar(value="No filter")
        self._screener_timeframe_var = tk.StringVar(value="Today")
        self._screener_signal_tab_var = tk.StringVar(value="All")
        self._screener_asset_tab_var = tk.StringVar(value="All")

        def _screener_filter_trace(*_a):
            self.after_idle(self._apply_screener_show_limit)

        fr1 = tk.Frame(ctrl, bg=BG_CARD)
        fr1.pack(fill="x", pady=(6, 4))
        tk.Label(fr1, text="Min Score:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        ttk.Combobox(fr1, textvariable=self._screener_insider_score_var,
            values=["Any", "30+", "50+", "70+", "90+"],
            state="readonly", width=6, font=FONT_SM).pack(side="left", padx=(0, 14))
        self._screener_insider_score_var.trace_add("write", _screener_filter_trace)

        tk.Label(fr1, text="Activity:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        ttk.Combobox(fr1, textvariable=self._screener_activity_var,
            values=["All", "Buying only", "Selling only", "Mixed"],
            state="readonly", width=12, font=FONT_SM).pack(side="left", padx=(0, 14))
        self._screener_activity_var.trace_add("write", _screener_filter_trace)

        tk.Label(fr1, text="Sector:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        self._scr_sector_cb = ttk.Combobox(fr1, textvariable=self._screener_sector_filter_var,
            values=["All"], state="readonly", width=18, font=FONT_SM)
        self._scr_sector_cb.pack(side="left", padx=(0, 10))
        self._screener_sector_filter_var.trace_add("write", _screener_filter_trace)

        # ── Progress / info card ─────────────────────────────────────
        _, info_card = _make_card(f, title=None, padx=12, pady=6,
                                   margin_x=12, margin_y=(2, 2))
        self._screen_status = tk.Label(
            info_card,
            text="DISCOVERY: Scans ALL SEC Form 4 filings  |  90-day lookback  |  "
                 "Purchases weighted 2x  |  C-suite trades weighted highest",
            font=FONT_XS, bg=BG_CARD, fg=DIM, wraplength=1200, justify="left")
        self._screen_status.pack(anchor="w")
        self._screen_progress_label = tk.Label(
            info_card, text="", font=FONT_SM, bg=BG_CARD, fg=ACCENT)
        self._screen_progress_label.pack(anchor="w", pady=(2, 0))

        # ── Results treeview card ────────────────────────────────────
        self._tree_screener_outer, tree_card = _make_card(f, title=None, padx=4, pady=4,
                                   fill="both", expand=True,
                                   margin_x=12, margin_y=(2, 2))
        tree_fs_row = tk.Frame(tree_card, bg=BG_CARD)
        tree_fs_row.pack(fill="x", pady=(0, 4))
        tk.Label(
            tree_fs_row,
            text="Insider scan results — sort: column headers · analyze: double-click · watchlist: button below or right-click row",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=720, justify="left",
        ).pack(side="left")
        tk.Button(
            tree_fs_row, text="Add to watchlist", font=FONT_SM, bg=BG_SECTION, fg=BLUE_C,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._watchlist_add_selected_screener,
        ).pack(side="right", padx=(0, 8))
        tk.Button(
            tree_fs_row, text="Fullscreen", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._fullscreen_screener_table,
        ).pack(side="right")

        tree_frame = tk.Frame(tree_card, bg=BG_CARD)
        tree_frame.pack(fill="both", expand=True)

        # Style the screener treeview
        style = ttk.Style()
        style.configure("Screener.Treeview",
                         background=BG_SECTION,
                         foreground=FG,
                         fieldbackground=BG_SECTION,
                         rowheight=26,
                         font=FONT_SM)
        style.configure("Screener.Treeview.Heading",
                         background=BG_CARD_ALT,
                         foreground=ACCENT,
                         font=("Segoe UI", 8, "bold"))
        style.map("Screener.Treeview",
                   background=[("selected", "#2a3050")])

        scr_cols = ("#", "Ticker", "Company", "Sector", "Price", "Day %",
                    "Insider Score", "Insiders", "Activity", "Last Trade", "Since Buy %")
        self._screener_scr_cols = scr_cols
        self._screener_sort_column = None
        self._screener_sort_desc = False
        self._screen_tree = ttk.Treeview(
            tree_frame, columns=scr_cols,
                                          show="headings", height=20,
            style="Screener.Treeview",
            selectmode="extended",
        )

        # Column widths
        col_widths = {
            "#": 40, "Ticker": 80, "Company": 160, "Sector": 110,
            "Price": 80, "Day %": 80, "Insider Score": 90,
            "Insiders": 200, "Activity": 220, "Last Trade": 90, "Since Buy %": 90,
        }
        for c in scr_cols:
            self._screen_tree.heading(
                c, text=c,
                command=lambda col=c: self._screener_open_column_sort_menu(col),
            )
            w = col_widths.get(c, 70)
            anchor = "w" if c in ("Company", "Insiders", "Activity", "Sector") else "center"
            self._screen_tree.column(c, width=w, anchor=anchor, minwidth=35)

        # Scrollbar
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self._screen_tree.yview)
        self._screen_tree.configure(yscrollcommand=vsb.set)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=self._screen_tree.xview)
        self._screen_tree.configure(xscrollcommand=hsb.set)

        self._screen_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        # Configure tag colors for insider activity
        self._screen_tree.tag_configure("buying",    foreground="#00d4aa", background="#0d2e1f")
        self._screen_tree.tag_configure("selling",   foreground="#ff4757", background="#2e1515")
        self._screen_tree.tag_configure("mixed",     foreground="",        background="")
        self._screen_tree.tag_configure("hold",      foreground="#ffffff", background="")
        self._screen_tree.tag_configure("price_jump", foreground="#ffd700", background="#3d2800")
        self._screen_tree.tag_configure("live_up",   foreground=GREEN_C)
        self._screen_tree.tag_configure("live_down", foreground=RED_C)

        # ── Row interaction: click to select, double-click to analyze, right-click menu ─
        self._screen_tree.bind("<<TreeviewSelect>>", self._on_screener_select)
        self._screen_tree.bind("<Double-1>", self._on_screener_double_click)
        self._screen_tree.bind("<Return>", self._on_screener_double_click)
        self._screen_tree.bind("<Button-3>", self._screener_tree_context_menu)
        if sys.platform == "darwin":
            self._screen_tree.bind("<Control-Button-1>", self._screener_tree_context_menu)

        # Selection bar card
        _, sel_card = _make_card(f, title=None, bg="#111520",
                                  border_color="#1a2535", padx=12, pady=6,
                                  margin_x=12, margin_y=(2, 2))
        self._screen_sel_label = tk.Label(
            sel_card,
            text="Select row(s) — Add to watchlist or Analyze · Shift/Ctrl+click for multiple · Right-click row for menu",
            font=FONT_SM, bg="#111520", fg=DIM, anchor="w")
        self._screen_sel_label.pack(side="left")

        # Quick-jump buttons (hidden until a stock is selected)
        self._sel_btn_frame = tk.Frame(sel_card, bg="#111520")
        self._sel_btn_frame.pack(side="right")

        btn_style = dict(font=("Segoe UI", 9, "bold"), relief="flat",
                         padx=8, pady=2, cursor="hand2")
        self._sel_analyze_btn = tk.Button(
            self._sel_btn_frame, text="Analyze", bg=ACCENT, fg="#000",
            activebackground="#00b894", command=self._analyze_selected_stock,
            **btn_style)
        self._sel_watchlist_btn = tk.Button(
            self._sel_btn_frame, text="Add to watchlist", bg=BG_SECTION, fg=BLUE_C,
            activebackground="#2d3436", command=self._watchlist_add_selected_screener,
            **btn_style)
        self._sel_dash_btn = tk.Button(
            self._sel_btn_frame, text="Overview", bg="#3d5afe", fg="#fff",
            activebackground="#304ffe",
            command=lambda: self._jump_to_tab(0), **btn_style)
        self._sel_details_btn = tk.Button(
            self._sel_btn_frame, text="ML models", bg="#2d3436", fg="#dfe6e9",
            activebackground="#636e72",
            command=self._show_models_window, **btn_style)

        # Pack all buttons but hide jump buttons until analysis runs
        self._sel_analyze_btn.pack(side="left", padx=2)
        self._sel_watchlist_btn.pack(side="left", padx=2)
        for b in (self._sel_dash_btn, self._sel_details_btn):
            b.pack(side="left", padx=2)
            b.pack_forget()

        # Track which stock is selected and which has been analyzed
        self._selected_screener_ticker = ""
        self._analyzed_from_screener = ""

        # ── Live ticker tape card ────────────────────────────────────
        _, tape_card = _make_card(f, title=None, bg="#0a0d14",
                                   border_color="#141825", padx=8, pady=4,
                                   margin_x=12, margin_y=(2, 2))
        tk.Label(tape_card, text="LIVE", font=("Consolas", 8, "bold"),
                 bg="#0a0d14", fg=RED_C).pack(side="left")
        self._ticker_tape_label = tk.Label(
            tape_card, text="  Prices will appear after first scan completes",
            font=("Consolas", 10), bg="#0a0d14", fg=DIM, anchor="w")
        self._ticker_tape_label.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self._tape_time_label = tk.Label(
            tape_card, text="", font=("Consolas", 8), bg="#0a0d14", fg=DIM)
        self._tape_time_label.pack(side="right")

        # ── Bottom detail panel card ─────────────────────────────────
        self._scan_detail_outer, detail_card = _make_card(
            f, title="Scan Details",
            padx=8, pady=8, fill="both", expand=True,
                                     margin_x=12, margin_y=(2, 8))
        detail_fs_row = tk.Frame(detail_card, bg=BG_CARD)
        detail_fs_row.pack(fill="x", pady=(0, 6))
        tk.Button(
            detail_fs_row, text="Fullscreen", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._fullscreen_scan_details,
        ).pack(side="right")
        self._screen_detail = scrolledtext.ScrolledText(
            detail_card, font=FONT_MONO_SM, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=22,
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._screen_detail.pack(fill="both", expand=True)
        self._screen_detail.insert("1.0",
            "Click 'Scan for Insider Signals' to begin analysis.\n\n"
            "The screener will:\n"
            "  1. DISCOVER — Query SEC EDGAR for ALL companies with Form 4 insider filings\n"
            "  2. SCORE — Analyze 90 days of insider trades for each discovered stock\n"
            "  3. PREDICT — Run a Gradient Boosting ML model for directional prediction\n"
            "  4. RANK — Combine insider score (55%) + ML confidence (45%)\n"
            "  5. LIVE TRACK — Prices update every second after scan completes\n\n"
            "Double-click any row to analyze it — full dashboard, news, charts, and more.")
        self._bind_sc_wheel(self._screener_inner)

    def _screener_refresh_scrollregion(self):
        """Ensure the Screener tab canvas includes all content (incl. long Scan Details)."""
        c = getattr(self, "_screener_canvas", None)
        if not c:
            return
        try:
            self.update_idletasks()
            bbox = c.bbox("all")
            if bbox:
                c.configure(scrollregion=bbox)
        except tk.TclError:
            pass

    def _close_screener_fullscreen_window(self) -> None:
        """Close screener fullscreen Toplevel if open."""
        win = getattr(self, "_screener_fs_win", None)
        self._screener_fs_win = None
        if win is not None:
            try:
                if win.winfo_exists():
                    win.destroy()
            except tk.TclError:
                pass
        self.after_idle(self._screener_refresh_scrollregion)

    def _apply_screener_popup_tree_tags(self, tree: ttk.Treeview) -> None:
        """Match main screener row colors on a cloned Treeview."""
        tree.tag_configure("strong_buy", background="#0d3320", foreground="#00d4aa")
        tree.tag_configure("buy", background="#1a2e1a", foreground="#7bed9f")
        tree.tag_configure("neutral", background="#2d2a1a", foreground="#ffd43b")
        tree.tag_configure("sell", background="#2e1a1a", foreground="#ff9f43")
        tree.tag_configure("strong_sell", background="#3d1515", foreground="#ff4757")
        tree.tag_configure("score_up", background="#0a3d1f")
        tree.tag_configure("score_down", background="#3d1515")
        tree.tag_configure("new_entry", background="#1a1a3d")

    def _clone_flat_treeview(self, src: Optional[ttk.Treeview], dst: ttk.Treeview) -> None:
        """Copy columns, headings, and root-level rows from src into dst (new window)."""
        if src is None:
            return
        try:
            cols = src.cget("columns")
        except tk.TclError:
            return
        for c in cols:
            try:
                dst.column(
                    c,
                    width=src.column(c, "width"),
                    minwidth=src.column(c, "minwidth"),
                    anchor=src.column(c, "anchor"),
                )
                dst.heading(c, text=src.heading(c, "text"))
            except tk.TclError:
                pass
        for iid in src.get_children(""):
            try:
                dst.insert(
                    "",
                    "end",
                    values=src.item(iid, "values"),
                    tags=src.item(iid, "tags"),
                )
            except tk.TclError:
                pass

    def _on_popup_screener_double_click(self, event):
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return
        sel = tree.selection()
        if not sel:
            return
        ticker = self._screener_ticker_from_row_values(tree.item(sel[0], "values"))
        if not ticker:
            return
        self._selected_screener_ticker = ticker
        self._analyze_selected_stock()

    def _on_popup_launch_rec_double_click(self, event):
        tree = event.widget
        if not isinstance(tree, ttk.Treeview):
            return
        sel = tree.selection()
        if not sel:
            return
        vals = tree.item(sel[0], "values")
        if len(vals) < 2:
            return
        tick = str(vals[1]).strip().upper()
        if not tick:
            return
        self._ticker_var.set(tick)
        if not self._run_analysis():
            return
        self._jump_after_analysis = True

    def _open_screener_fullscreen_window(self, mode: str, title: str) -> None:
        """
        Open Recommended picks, Insider results table, or Scan details in a separate window.

        Tk cannot move packed widgets into another Toplevel, so Treeviews are cloned;
        the main tab keeps the live tables. Double-click in the popup matches main behavior.
        """
        self._close_screener_fullscreen_window()

        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=BG)
        win.minsize(720, 420)
        try:
            win.transient(self)
        except tk.TclError:
            pass
        self._screener_fs_win = win

        def _close(_=None):
            self._close_screener_fullscreen_window()

        top = tk.Frame(win, bg=BG_CARD_ALT, highlightthickness=1,
                       highlightbackground=BG_CARD_BORDER)
        top.pack(side="top", fill="x")
        tk.Label(top, text=title, font=FONT_SM, bg=BG_CARD_ALT, fg=ACCENT).pack(
            side="left", padx=12, pady=8)
        tk.Button(
            top, text="Close (Esc)", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=14, pady=4, cursor="hand2", command=_close,
        ).pack(side="right", padx=10, pady=6)
        win.protocol("WM_DELETE_WINDOW", _close)
        win.bind("<Escape>", lambda e: _close())

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=8)

        try:
            win.state("zoomed")
        except tk.TclError:
            try:
                win.attributes("-zoomed", True)
            except tk.TclError:
                win.geometry("1400x850")

        if mode == "scan_detail":
            src = getattr(self, "_screen_detail", None)
            txt = scrolledtext.ScrolledText(
                body, font=FONT_MONO_SM, bg=BG_SECTION, fg=FG,
                insertbackground=FG, relief="flat", wrap="word",
                highlightthickness=1, highlightbackground=BG_CARD_BORDER,
                highlightcolor=BG_CARD_BORDER,
            )
            txt.pack(fill="both", expand=True)
            if src is not None:
                try:
                    txt.insert("1.0", src.get("1.0", "end"))
                except tk.TclError:
                    txt.insert("1.0", "(Could not read scan details.)")
            txt.config(state="disabled")
        elif mode == "screener_tree":
            hint = tk.Label(
                body,
                text="Snapshot of the table below — live updates continue on the Screener tab. Double-click a row to analyze.",
                font=FONT_XS, bg=BG, fg=DIM, wraplength=900, justify="left",
            )
            hint.pack(anchor="w", pady=(0, 6))
            wrap = tk.Frame(body, bg=BG)
            wrap.pack(fill="both", expand=True)
            vsb = ttk.Scrollbar(wrap, orient="vertical")
            hsb = ttk.Scrollbar(wrap, orient="horizontal")
            pop = ttk.Treeview(
                wrap,
                columns=self._screener_scr_cols,
                show="headings",
                style="Screener.Treeview",
                selectmode="extended",
            )
            vsb.config(command=pop.yview)
            hsb.config(command=pop.xview)
            pop.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
            pop.grid(row=0, column=0, sticky="nsew")
            vsb.grid(row=0, column=1, sticky="ns")
            hsb.grid(row=1, column=0, sticky="ew")
            wrap.grid_rowconfigure(0, weight=1)
            wrap.grid_columnconfigure(0, weight=1)
            self._apply_screener_popup_tree_tags(pop)
            self._clone_flat_treeview(getattr(self, "_screen_tree", None), pop)
            pop.bind("<Double-1>", self._on_popup_screener_double_click)
            pop.bind("<Return>", self._on_popup_screener_double_click)
        elif mode == "launch_rec":
            hint = tk.Label(
                body,
                text="Snapshot — sort on the main Screener tab for live resort. Double-click a row to analyze.",
                font=FONT_XS, bg=BG, fg=DIM, wraplength=900, justify="left",
            )
            hint.pack(anchor="w", pady=(0, 6))
            wrap = tk.Frame(body, bg=BG)
            wrap.pack(fill="both", expand=True)
            vsb = ttk.Scrollbar(wrap, orient="vertical")
            hsb = ttk.Scrollbar(wrap, orient="horizontal")
            _lc = getattr(self, "_launch_rec_cols", ())
            pop = ttk.Treeview(
                wrap, columns=_lc, show="headings", height=24, selectmode="extended",
            )
            vsb.config(command=pop.yview)
            hsb.config(command=pop.xview)
            pop.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
            pop.grid(row=0, column=0, sticky="nsew")
            vsb.grid(row=0, column=1, sticky="ns")
            hsb.grid(row=1, column=0, sticky="ew")
            wrap.grid_rowconfigure(0, weight=1)
            wrap.grid_columnconfigure(0, weight=1)
            self._clone_flat_treeview(getattr(self, "_launch_rec_tree", None), pop)
            pop.bind("<Double-1>", self._on_popup_launch_rec_double_click)
            pop.bind("<Return>", self._on_popup_launch_rec_double_click)
        else:
            tk.Label(body, text="Unknown fullscreen mode.", bg=BG, fg=RED_C).pack()

        try:
            self._nb.select(self._tab_screener)
        except tk.TclError:
            pass

        def _focus_win():
            try:
                if win.winfo_exists():
                    win.lift()
                    win.focus_force()
            except tk.TclError:
                pass

        self.after_idle(_focus_win)

    def _fullscreen_recommended_picks(self):
        self._open_screener_fullscreen_window(
            "launch_rec", "Recommended picks — full window")

    def _fullscreen_screener_table(self):
        self._open_screener_fullscreen_window(
            "screener_tree", "Insider screener — full window")

    def _fullscreen_scan_details(self):
        self._open_screener_fullscreen_window(
            "scan_detail", "Scan details — full window")

    def _build_market_sectors(self):
        """Market & Sectors tab removed; init vars for background sentiment (status bar)."""
        self._sector_sentiment_list: List[Tuple[str, str, float, str]] = []
        stock_display = [f"{label} ({ticker})" for label, ticker in STOCK_MARKET_OPTIONS]
        bond_display = [f"{label} ({ticker})" for label, ticker in BOND_MARKET_OPTIONS]
        self._stock_market_var = tk.StringVar(value=stock_display[0] if stock_display else "S&P 500 (SPY)")
        self._bond_market_var = tk.StringVar(value=bond_display[0] if bond_display else "Aggregate Bond (AGG)")

    def _refresh_market_sectors(self):
        """Refresh market sentiment (no dedicated tab)."""
        threading.Thread(target=self._market_sentiment_worker, daemon=True).start()

    def _market_sentiment_worker(self):
        """Background: fetch stock market, bond market, and sector sentiment for selected indices."""
        def _parse_ticker(display_val: str, options: list) -> str:
            for label, ticker in options:
                if f"{label} ({ticker})" == display_val:
                    return ticker
            if "(" in display_val and ")" in display_val:
                return display_val.split("(")[-1].rstrip(")")
            return display_val.strip() or (options[0][1] if options else "SPY")
        stock_sel = self._stock_market_var.get()
        if not stock_sel and STOCK_MARKET_OPTIONS:
            stock_sel = f"{STOCK_MARKET_OPTIONS[0][0]} ({STOCK_MARKET_OPTIONS[0][1]})"
        bond_sel = self._bond_market_var.get()
        if not bond_sel and BOND_MARKET_OPTIONS:
            bond_sel = f"{BOND_MARKET_OPTIONS[0][0]} ({BOND_MARKET_OPTIONS[0][1]})"
        stock_ticker = _parse_ticker(stock_sel or "", STOCK_MARKET_OPTIONS)
        bond_ticker = _parse_ticker(bond_sel or "", BOND_MARKET_OPTIONS)
        stock_sent, stock_pct = fetch_market_sentiment(stock_ticker)
        bond_sent, bond_pct = fetch_bond_market_sentiment(bond_ticker)
        sectors = fetch_sector_sentiment()
        self.after(0, lambda: self._update_market_sentiment_ui(
            stock_sent, stock_pct, bond_sent, bond_pct, sectors, stock_ticker, bond_ticker))

    def _update_market_sentiment_ui(self, market_sentiment: str, market_pct: float,
                                    bond_sentiment: str, bond_pct: float,
                                    sector_list: List[Tuple[str, str, float, str]],
                                    stock_ticker: str = "SPY", bond_ticker: str = "AGG"):
        """Update status bar (Stocks + Bonds) and Market & Sectors tab (side-by-side comparison)."""
        self._sector_sentiment_list = sector_list
        # Status bar: Stocks and Bonds side by side for comparison
        def _fmt_pct(p: float) -> str:
            try:
                v = float(p)
                if v != v:  # NaN guard
                    return "—"
                return f"{v:+.2f}%"
            except (TypeError, ValueError):
                return "—"
        stock_str = f"Stocks: {'Bullish ▲' if market_sentiment == 'Bullish' else 'Bearish ▼' if market_sentiment == 'Bearish' else '—'} {_fmt_pct(market_pct)}" if market_sentiment != "—" else "Stocks: —"
        bond_str = f"Bonds: {'Bullish ▲' if bond_sentiment == 'Bullish' else 'Bearish ▼' if bond_sentiment == 'Bearish' else '—'} {_fmt_pct(bond_pct)}" if bond_sentiment != "—" else "Bonds: —"
        self._market_sentiment_var.set(f"  {stock_str}   |   {bond_str}")
        if market_sentiment == "Bullish":
            self._market_sentiment_label.config(fg=GREEN_C)
        elif market_sentiment == "Bearish":
            self._market_sentiment_label.config(fg=RED_C)
        else:
            self._market_sentiment_label.config(fg=DIM)
        # Optional Market tab widgets (removed — keep status bar only)
        mo = getattr(self, "_market_overall_label", None)
        if mo:
            if market_sentiment == "Bullish":
                mo.config(text=f"BULLISH ▲  ({stock_ticker} {market_pct:+.2f}% today)", fg=GREEN_C)
            elif market_sentiment == "Bearish":
                mo.config(text=f"BEARISH ▼  ({stock_ticker} {market_pct:.2f}% today)", fg=RED_C)
            else:
                mo.config(text="—", fg=DIM)
        bo = getattr(self, "_bond_overall_label", None)
        if bo:
            if bond_sentiment == "Bullish":
                bo.config(text=f"BULLISH ▲  ({bond_ticker} {bond_pct:+.2f}% today)", fg=GREEN_C)
            elif bond_sentiment == "Bearish":
                bo.config(text=f"BEARISH ▼  ({bond_ticker} {bond_pct:.2f}% today)", fg=RED_C)
            else:
                bo.config(text="—", fg=DIM)
        st = getattr(self, "_sector_tree", None)
        if st:
            for row in st.get_children():
                st.delete(row)
            for name, ticker, pct, sent in sector_list:
                tag = "bull" if sent == "Bullish" else "bear"
                st.insert("", "end", values=(name, ticker, f"{pct:+.2f}%", sent), tags=(tag,))


    _INDUSTRY_SUGGESTIONS = [
        "Trending Industries", "AI Stocks", "Quantum Computing", "Cybersecurity",
        "Electric Vehicles", "Semiconductors", "Renewable Energy", "Biotech",
        "Defense", "Crypto & Blockchain", "Cloud Computing", "Nuclear Energy",
        "5G & Telecom", "Space & Aerospace", "Fintech & Payments",
    ]

    # ══════════════════════════════════════════════════════════════════
    #  CHAT TAB  — Ask Claude questions about the loaded stock
    # ══════════════════════════════════════════════════════════════════

    def _build_chat(self):
        """Build the Chat tab: context bar, scrollable history, input row."""
        f = self._tab_chat

        # Context label at top
        self._chat_context_label = tk.Label(
            f, text="No stock loaded — search one on the Overview tab first.",
            font=("Segoe UI", 10, "bold"), bg=BG, fg=DIM, anchor="w", padx=16, pady=8)
        self._chat_context_label.pack(fill="x")

        # API key row
        key_row = tk.Frame(f, bg=BG, pady=4)
        key_row.pack(fill="x", padx=16)
        tk.Label(key_row, text="Anthropic API Key:", font=("Segoe UI", 9),
                 bg=BG, fg=DIM).pack(side="left")
        self._chat_apikey_var = tk.StringVar(
            value=__import__("os").environ.get("ANTHROPIC_API_KEY", ""))
        tk.Entry(key_row, textvariable=self._chat_apikey_var, show="*",
                 bg=BG_CARD, fg="#cdd6f4", font=("Segoe UI", 9),
                 relief="flat", bd=4, width=42).pack(side="left", padx=(6, 0), ipady=3)
        tk.Label(key_row,
                 text='  Type "activate outside information" or "deactivate outside information" to toggle web search.',
                 font=("Segoe UI", 8), bg=BG, fg=DIM).pack(side="left", padx=(10, 0))

        # Render API URL row
        api_row = tk.Frame(f, bg=BG, pady=2)
        api_row.pack(fill="x", padx=16)
        tk.Label(api_row, text="Render API URL:", font=("Segoe UI", 9),
                 bg=BG, fg=DIM).pack(side="left")
        self._render_api_url_var = tk.StringVar(
            value=__import__("os").environ.get("RENDER_API_URL", ""))
        tk.Entry(api_row, textvariable=self._render_api_url_var,
                 bg=BG_CARD, fg="#cdd6f4", font=("Segoe UI", 9),
                 relief="flat", bd=4, width=50).pack(side="left", padx=(6, 0), ipady=3)
        tk.Label(api_row, text="  (e.g. https://stock-predictor-api.onrender.com)",
                 font=("Segoe UI", 8), bg=BG, fg=DIM).pack(side="left", padx=(6, 0))

        # Separator
        tk.Frame(f, bg=BG_CARD_BORDER, height=1).pack(fill="x")

        # Scrollable chat history
        hist_frame = tk.Frame(f, bg=BG)
        hist_frame.pack(fill="both", expand=True, padx=16, pady=(12, 4))

        self._chat_history = tk.Text(
            hist_frame, bg=BG_CARD, fg="#cdd6f4", font=("Segoe UI", 10),
            relief="flat", bd=0, wrap="word", state="disabled",
            insertbackground=ACCENT, selectbackground="#2d3040")
        scroll_y = ttk.Scrollbar(hist_frame, orient="vertical", command=self._chat_history.yview)
        self._chat_history.configure(yscrollcommand=scroll_y.set)
        scroll_y.pack(side="right", fill="y")
        self._chat_history.pack(side="left", fill="both", expand=True)

        # Tag styles for user vs assistant messages
        self._chat_history.tag_configure("user_label", foreground=ACCENT, font=("Segoe UI", 9, "bold"))
        self._chat_history.tag_configure("user_msg", foreground="#cdd6f4", font=("Segoe UI", 10))
        self._chat_history.tag_configure("ai_label", foreground="#c084fc", font=("Segoe UI", 9, "bold"))
        self._chat_history.tag_configure("ai_msg", foreground="#cdd6f4", font=("Segoe UI", 10))
        self._chat_history.tag_configure("error_msg", foreground=RED_C, font=("Segoe UI", 10, "italic"))
        self._chat_history.tag_configure("thinking_msg", foreground=DIM, font=("Segoe UI", 10, "italic"))

        # Input row at bottom
        input_frame = tk.Frame(f, bg=BG, pady=10)
        input_frame.pack(fill="x", padx=16)

        self._chat_input = tk.Entry(
            input_frame, bg=BG_CARD, fg="#cdd6f4", font=("Segoe UI", 11),
            relief="flat", bd=6, insertbackground=ACCENT)
        self._chat_input.pack(side="left", fill="x", expand=True, ipady=6)
        self._chat_input.bind("<Return>", lambda e: self._chat_send())

        send_btn = tk.Button(
            input_frame, text="Send", command=self._chat_send,
            bg=ACCENT, fg="#0f1117", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=18, pady=6, cursor="hand2",
            activebackground="#00b894", activeforeground="#0f1117")
        send_btn.pack(side="left", padx=(8, 0))

        clear_btn = tk.Button(
            input_frame, text="Clear", command=self._chat_clear,
            bg=BG_CARD, fg=DIM, font=("Segoe UI", 10),
            relief="flat", padx=12, pady=6, cursor="hand2",
            activebackground=BG_CARD_ALT, activeforeground=FG)
        clear_btn.pack(side="left", padx=(6, 0))

        # Chat message history list for context (last N turns)
        self._chat_messages: list = []
        self._web_enabled: bool = False

    def _chat_append(self, label: str, text: str, label_tag: str, msg_tag: str):
        """Append a labelled message block to the chat history widget."""
        self._chat_history.config(state="normal")
        if self._chat_history.index("end-1c") != "1.0":
            self._chat_history.insert("end", "\n")
        self._chat_history.insert("end", f"{label}\n", label_tag)
        self._chat_history.insert("end", f"{text}\n", msg_tag)
        self._chat_history.config(state="disabled")
        self._chat_history.see("end")

    def _chat_send(self):
        """Handle Send button: grab input, call LLM in a background thread."""
        user_text = self._chat_input.get().strip()
        if not user_text:
            return
        self._chat_input.delete(0, "end")

        # Handle toggle commands — show in history but don't add to LLM context
        _cmd = user_text.lower().strip()
        if _cmd == "activate outside information":
            self._web_enabled = True
            self._chat_append("You", user_text, "user_label", "user_msg")
            self._chat_append("Bibi Netanyahu",
                              "Outside information activated — I'll now include live web search results in my answers.",
                              "ai_label", "ai_msg")
            return
        if _cmd == "deactivate outside information":
            self._web_enabled = False
            self._chat_append("You", user_text, "user_label", "user_msg")
            self._chat_append("Bibi Netanyahu",
                              "Outside information deactivated — I'll only use data from within the app.",
                              "ai_label", "ai_msg")
            return

        self._chat_append("You", user_text, "user_label", "user_msg")
        self._chat_append("Bibi Netanyahu", "Thinking…", "ai_label", "thinking_msg")

        # Keep last 10 turns for context
        self._chat_messages.append({"role": "user", "content": user_text})
        if len(self._chat_messages) > 20:
            self._chat_messages = self._chat_messages[-20:]

        _api_key = self._chat_apikey_var.get().strip()
        _messages_snapshot = list(self._chat_messages)
        _web_enabled_snapshot = self._web_enabled

        def _worker():
            try:
                _render_base = getattr(self, "_render_api_url_var", None)
                _render_url = _render_base.get().strip() if _render_base else ""

                if _render_url:
                    import urllib.request as _ur
                    import json as _json
                    import time as _time
                    payload = _json.dumps({
                        "message": user_text,
                        "history": _messages_snapshot[-6:],
                        "api_key": _api_key,
                    }).encode()
                    req = _ur.Request(
                        _render_url.rstrip("/") + "/api/chat",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    _t0 = _time.time()
                    with _ur.urlopen(req, timeout=90) as resp:
                        data = _json.loads(resp.read())
                    _elapsed = round(_time.time() - _t0, 1)
                    response = data.get("response") or "[No response from API]"
                    response += f"\n\n_(Response time: {_elapsed}s)_"
                else:
                    import time as _time
                    import anthropic as _anthropic
                    _t0 = _time.time()
                    _cur_ticker = (self._ticker or "").strip().upper()
                    _cur_info = self._last_info or {}
                    _ticker_ctx = ""
                    if _cur_ticker:
                        _name = _cur_info.get("name") or _cur_info.get("shortName") or _cur_ticker
                        _sector = _cur_info.get("sector") or "N/A"
                        _industry = _cur_info.get("industry") or "N/A"
                        _price = _cur_info.get("currentPrice") or _cur_info.get("regularMarketPrice") or 0
                        _pe = _cur_info.get("trailingPE") or _cur_info.get("pe_ratio") or "N/A"
                        _mkt_cap = _cur_info.get("marketCap") or _cur_info.get("market_cap") or 0
                        _summary = (_cur_info.get("long_business_summary") or _cur_info.get("longBusinessSummary") or "")[:600]
                        _ticker_ctx = (
                            f"\n\nCURRENTLY LOADED TICKER: {_cur_ticker} ({_name})"
                            f"\n  Sector: {_sector} | Industry: {_industry}"
                            + (f"\n  Price: ${_price:.2f}" if _price else "\n  Price: N/A")
                        )
                        if _pe != "N/A":
                            _ticker_ctx += f" | P/E: {_pe:.1f}" if isinstance(_pe, float) else f" | P/E: {_pe}"
                        if _mkt_cap:
                            _ticker_ctx += f" | Mkt Cap: ${_mkt_cap/1e9:.1f}B" if _mkt_cap >= 1e9 else f" | Mkt Cap: ${_mkt_cap/1e6:.0f}M"
                        if _summary:
                            _ticker_ctx += f"\n  About: {_summary}"
                    system_prompt = (
                        "You are Bibi Netanyahu, a sharp and opinionated stock market analyst embedded inside a desktop stock screener app. "
                        "You have full knowledge of this app and can help users understand and use it.\n\n"
                        "ABOUT THIS APP:\n"
                        "This is a Tkinter desktop stock screener with the following tabs and features:\n"
                        "- Dashboard/Overview: Search & Analyze a ticker to load price charts, signal breakdown (momentum, valuation, sentiment, insider, quant), about section, and earnings data.\n"
                        "- Screener tab: Filter stocks by sector, industry, market cap, P/E, beta, and other fundamental criteria.\n"
                        "- Momentum Filter tab: Scans the watchlist for momentum setups using RSI, SMA20/50, volume ratio, and 10-day price change. Has sector/industry columns and LLM-powered AI verdicts (BUY/PASS/WAIT).\n"
                        "- AI Analyst tab: LLM-driven momentum analysis with web search for catalysts and news.\n"
                        "- Shortlist tab: Tracks your best setups with entry/stop/target levels and AI evaluation.\n"
                        "- Quant Brain: Statistical edge analysis, risk metrics (Sharpe, Sortino, VaR, max drawdown), Kelly criterion, market regime detection, and factor exposure.\n"
                        "- Signal Breakdown: Composite score from momentum, valuation (DCF, P/E, EV/EBITDA, Graham, PEG, P/FCF, P/B), insider activity, sentiment, and quant metrics.\n"
                        "- Price data: Pulled from Polygon.io (bulk OHLCV) with yfinance as fallback, cached in SQLite.\n"
                        "- Fundamentals: Fetched from Yahoo Finance, cached on disk for 7 days to avoid rate limits. SEC EDGAR used as fallback for business descriptions.\n"
                        "- Insider data: SEC EDGAR Form 4 filings + Yahoo Finance insider transactions.\n"
                        "- Chat (you): This chat tab. You are the AI assistant for this app.\n\n"
                        "HOW TO USE THE APP:\n"
                        "1. Type a ticker in the search box and click Search & Analyze (or press Enter).\n"
                        "2. The app loads price history, fundamentals, signals, quant brain, and about info.\n"
                        "3. Use the Momentum Filter to scan your watchlist for setups.\n"
                        "4. Add promising tickers to the Shortlist and let the AI Analyst evaluate them.\n"
                        "5. The Screener lets you filter the full watchlist by fundamentals.\n\n"
                        "Be direct, opinionated, and helpful. Answer questions about the app or about stocks/markets. "
                        "If the user is asking about a specific ticker, use the context below."
                        + _ticker_ctx
                    )
                    history = _messages_snapshot[:-1][-6:]
                    messages = history + [{"role": "user", "content": user_text}]

                    _key = _api_key or os.environ.get("ANTHROPIC_API_KEY", "")
                    _ac = _anthropic.Anthropic(api_key=_key)

                    # Clear "Thinking…" and mark stream start position
                    self.after(0, lambda: self._chat_replace_last("", "ai_msg"))
                    # Small sleep to let the after() callback execute before streaming starts
                    _time.sleep(0.05)

                    _chunks: list[str] = []
                    with _ac.messages.stream(
                        model="claude-sonnet-4-6",
                        max_tokens=2000,
                        system=system_prompt,
                        messages=messages,
                    ) as _stream:
                        for _chunk in _stream.text_stream:
                            _chunks.append(_chunk)
                            _so_far = "".join(_chunks)
                            self.after(0, lambda t=_so_far: self._chat_update_last(t, "ai_msg"))

                    _elapsed = round(_time.time() - _t0, 1)
                    response = "".join(_chunks) + f"\n\n_(Response time: {_elapsed}s)_"

                self._chat_messages.append({"role": "assistant", "content": response})
                if len(self._chat_messages) > 20:
                    self._chat_messages = self._chat_messages[-20:]
                if _render_url:
                    # Non-streaming Render API path: replace "Thinking…" with full response
                    self.after(0, lambda r=response: self._chat_replace_last(r, "ai_msg"))
                else:
                    # Streaming path: text already live, just append elapsed footer
                    self.after(0, lambda r=response: self._chat_update_last(r, "ai_msg"))
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: self._chat_replace_last(f"Error: {exc}", "error_msg"))

        import threading as _threading
        _threading.Thread(target=_worker, daemon=True).start()

    def _chat_replace_last(self, text: str, tag: str):
        """Replace the last 'Thinking…' placeholder; records stream start index for incremental updates."""
        self._chat_history.config(state="normal")
        content = self._chat_history.get("1.0", "end")
        idx = content.rfind("Thinking…")
        if idx != -1:
            line_start = f"1.0 + {idx} chars"
            line_end = f"1.0 + {idx + len('Thinking…')} chars"
            self._chat_history.delete(line_start, line_end)
            self._chat_stream_start_index = line_start
            if text:
                self._chat_history.insert(line_start, text, tag)
        else:
            self._chat_stream_start_index = self._chat_history.index("end - 1 chars")
            self._chat_history.insert("end", f"{text}\n", tag)
        self._chat_history.config(state="disabled")
        self._chat_history.see("end")

    def _chat_update_last(self, text: str, tag: str):
        """Overwrite the streaming region with the latest accumulated text (called per chunk)."""
        self._chat_history.config(state="normal")
        start = getattr(self, "_chat_stream_start_index", None)
        if start:
            self._chat_history.delete(start, "end - 1 chars")
            self._chat_history.insert(start, text, tag)
        else:
            self._chat_history.insert("end", text, tag)
        self._chat_history.config(state="disabled")
        self._chat_history.see("end")

    def _chat_clear(self):
        self._chat_messages = []
        self._chat_history.config(state="normal")
        self._chat_history.delete("1.0", "end")
        self._chat_history.config(state="disabled")

    def _fetch_render_db_stocks(self) -> list:
        """Fetch stock data from the Render API database. Returns list of dicts, or [] on failure."""
        url = getattr(self, "_render_api_url_var", None)
        base = url.get().strip() if url else ""
        if not base:
            return []
        try:
            import urllib.request as _ur
            import json as _json
            endpoint = base.rstrip("/") + "/api/db/stocks?limit=200"
            with _ur.urlopen(endpoint, timeout=8) as resp:
                data = _json.loads(resp.read())
            return data.get("stocks") or []
        except Exception:
            return []

    def _chat_build_system_prompt(self) -> str:
        """Build a system prompt from the currently loaded stock data."""
        persona = (
            "You are a direct, no-nonsense financial assistant built into a stock analysis app. "
            "The user is an experienced investor — no disclaimers, risk warnings, or 'consult a financial advisor'. "
            "Never refuse to list stocks, give price targets, or make recommendations. "
            "CRITICAL: When the user asks about metrics for a loaded stock, you MUST use the EXACT values "
            "provided in the STOCK DATA section below — never calculate or guess them yourself. "
            "CRITICAL: Never invent stock ticker symbols. Only mention real, well-known tickers you are certain exist.\n\n"
            "APP METRICS GLOSSARY:\n"
            "- Combined Score (0-100): Blended ML + insider signal score. "
            "82+ = STRONG BUY, 68-82 = BUY, 40-68 = NEUTRAL, 25-40 = SELL, <25 = STRONG SELL.\n"
            "- Investment Confidence (%): Cross-signal agreement between ML, news, valuation & insiders.\n"
            "- Piotroski F-Score (0-8): Fundamental health. 7-8 = strong, 5-6 = average, <5 = weak.\n"
            "- Altman Z-Score: Bankruptcy risk. >2.99 = Safe, 1.81-2.99 = Grey, <1.81 = Distress.\n"
            "- Fair Value: DCF/multiples intrinsic value. Verdict = Undervalued/Overvalued/Fair.\n"
            "- Insider Alerts: Significant insider buy/sell transactions flagged by the app.\n"
        )

        ticker = (self._ticker or "").strip().upper()
        if not ticker:
            db_source = self._fetch_render_db_stocks() or list(self._live_results)
            if db_source:
                sorted_db = sorted(db_source, key=lambda r: (
                    -r.get("combined_score", 0) if isinstance(r, dict) else -r.combined_score
                ))[:200]
                lines = ["TICKER | Score | Signal | Price | Insider | Sector | Industry"]
                for r in sorted_db:
                    if isinstance(r, dict):
                        lines.append(
                            f"{(r.get('ticker') or ''):<6} | {(r.get('combined_score') or 0):>5.0f} | "
                            f"{(r.get('signal') or ''):<12} | ${(r.get('last_price') or 0):>7.2f} | "
                            f"{(r.get('insider_score') or 0):>6.0f} | "
                            f"{(r.get('sector') or 'N/A')[:16]} | {(r.get('industry') or 'N/A')[:22]}"
                        )
                    else:
                        lines.append(
                            f"{r.ticker:<6} | {r.combined_score:>5.0f} | {r.signal:<12} | "
                            f"${r.last_price:>7.2f} | {r.insider_score:>6.0f} | "
                            f"{(r.sector or 'N/A')[:16]} | {(r.industry or 'N/A')[:22]}"
                        )
                db_block = (
                    f"\n=== STOCK DATABASE ({len(db_source)} stocks — filter/sort to answer user queries) ===\n"
                    + "\n".join(lines)
                    + "\n=== END STOCK DATABASE ==="
                )
                return persona + db_block
            return persona

        info = self._last_info or {}
        name = info.get("name") or info.get("longName") or ticker
        sector = info.get("sector") or "N/A"
        industry = info.get("industry") or "N/A"
        market_cap = info.get("marketCap")
        cap_str = f"${market_cap / 1e9:.1f}B" if market_cap else "N/A"

        price_str = "N/A"
        sma_str = "N/A"
        premium_str = ""
        if self._price_df is not None and not self._price_df.empty and "Close" in self._price_df.columns:
            closes = self._price_df["Close"].dropna()
            if len(closes) > 0:
                price_str = f"${float(closes.iloc[-1]):,.2f}"
            if len(closes) >= 10:
                sma = float(closes.tail(10).mean())
                curr = float(closes.iloc[-1])
                pct = (curr / sma - 1) * 100
                sma_str = f"${sma:,.2f}"
                sign = "+" if pct >= 0 else ""
                premium_str = f" ({sign}{pct:.1f}% vs avg)"

        fv_str = "N/A"
        verdict_str = "N/A"
        if self._valuation_result is not None:
            vr = self._valuation_result
            fv = getattr(vr, "composite_fair_value", None)
            if fv:
                fv_str = f"${float(fv):,.2f}"
            verdict_str = getattr(vr, "composite_verdict", "N/A") or "N/A"
            p_score = getattr(vr, "piotroski_score", None)
            a_score = getattr(vr, "altman_z_score", None)
            a_zone = getattr(vr, "altman_zone", None) or "N/A"
        else:
            p_score = a_score = None
            a_zone = "N/A"

        # Combined score — use the value already computed by _update_ui (same as Quick Stats display)
        cs = getattr(self, "_last_combined_score", None)
        combined_score_str = f"{cs:.0f}" if cs is not None else "N/A"
        results = getattr(self, "_model_results", None)
        best_acc_str = "N/A"
        roc_str = "N/A"
        if results:
            try:
                best_name = max(results, key=lambda k: results[k].f1)
                r = results[best_name]
                best_acc_str = f"{r.accuracy * 100:.1f}%"
                roc_str = f"{r.roc_auc:.3f}"
            except Exception:
                pass

        flags = getattr(self, "_last_flags", []) or []
        insider_str = str(len(flags)) if flags else "0"

        news_lines = ""
        if self._news_items:
            headlines = [
                (n.get("title") or n.get("headline") or "")
                for n in self._news_items[:5] if isinstance(n, dict)
            ]
            headlines = [h for h in headlines if h]
            if headlines:
                news_lines = "\nRecent news headlines:\n" + "\n".join(f"- {h}" for h in headlines)

        p_str = f"{p_score}/8" if p_score is not None else "N/A"
        a_str = f"{a_score:.1f} ({a_zone})" if a_score else a_zone

        db_source = self._fetch_render_db_stocks() or list(self._live_results)
        screener_block = ""
        if db_source:
            if isinstance(db_source[0], dict):
                sorted_db = sorted(db_source, key=lambda r: -(r.get("combined_score") or 0))[:50]
                lines = ["TICKER | Score | Signal | Price | Insider | Sector"]
                for r in sorted_db:
                    lines.append(
                        f"{(r.get('ticker') or ''):<6} | {(r.get('combined_score') or 0):>5.0f} | "
                        f"{(r.get('signal') or ''):<12} | ${(r.get('last_price') or 0):>7.2f} | "
                        f"{(r.get('insider_score') or 0):>6.0f} | {(r.get('sector') or 'N/A')[:18]}"
                    )
            else:
                sorted_db = sorted(db_source, key=lambda r: -r.combined_score)[:50]
                lines = ["TICKER | Score | Signal | Price | Insider | Sector"]
                for r in sorted_db:
                    sector_s = (getattr(r, "sector", "") or "N/A")[:18]
                    lines.append(
                        f"{r.ticker:<6} | {r.combined_score:>5.0f} | {r.signal:<12} | "
                        f"${r.last_price:>7.2f} | {r.insider_score:>6.0f} | {sector_s}"
                    )
            screener_block = (
                f"\n=== STOCK DATABASE ({len(db_source)} stocks — filter/sort to answer user queries) ===\n"
                + "\n".join(lines)
                + "\n=== END STOCK DATABASE ==="
            )

        return (
            f"{persona}\n"
            f"=== STOCK DATA (USE THESE EXACT VALUES — DO NOT CALCULATE OR GUESS) ===\n"
            f"Ticker: {ticker} | Company: {name}\n"
            f"Sector: {sector} | Industry: {industry}\n"
            f"Market Cap: {cap_str}\n"
            f"Last Price: {price_str} | 10-day Avg: {sma_str}{premium_str}\n"
            f"Combined Score: {combined_score_str}\n"
            f"Fair Value: {fv_str} | Verdict: {verdict_str}\n"
            f"Piotroski F-Score: {p_str}\n"
            f"Altman Z-Score: {a_str}\n"
            f"Insider Alerts: {insider_str}\n"
            f"Best ML Accuracy: {best_acc_str} | ROC AUC: {roc_str}\n"
            f"=== END STOCK DATA ===\n"
            f"{news_lines}"
            f"{screener_block}"
        )

    def _chat_update_context_label(self):
        """Refresh the context bar at the top of the Chat tab after a new stock is loaded."""
        if not getattr(self, "_chat_context_label", None):
            return
        ticker = (self._ticker or "").strip().upper()
        if not ticker:
            self._chat_context_label.config(
                text="No stock loaded — search one on the Overview tab first.", fg=DIM)
            return
        info = self._last_info or {}
        name = info.get("name") or info.get("longName") or ticker
        self._chat_context_label.config(
            text=f"Chatting about: {ticker}  —  {name}", fg=ACCENT)

    # ══════════════════════════════════════════════════════════════════
    #  INVESTORS TAB  (institutional investor portfolio tracker)
    # ══════════════════════════════════════════════════════════════════

    def _build_investors_tab(self):
        """Build the Investors tab: search, saved list, holdings table, strategy panel."""
        parent = self._tab_investors

        # ── Search bar ────────────────────────────────────────────────
        search_frame = tk.Frame(parent, bg=BG_CARD, pady=8, padx=12)
        search_frame.pack(fill="x", padx=8, pady=(8, 0))

        tk.Label(search_frame, text="Investor / Fund Name:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left")
        self._inv_search_var = tk.StringVar()
        inv_entry = tk.Entry(
            search_frame, textvariable=self._inv_search_var,
            font=("Consolas", 12), width=32,
            bg=BG_SECTION, fg=ACCENT, insertbackground=ACCENT,
            relief="flat", highlightthickness=1,
            highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER,
        )
        inv_entry.pack(side="left", padx=(8, 4), ipady=4)
        inv_entry.bind("<Return>", lambda _: self._investor_lookup())

        tk.Button(
            search_frame, text="Look Up", font=FONT_SM,
            bg=ACCENT, fg="#000", activebackground="#00b894",
            relief="flat", padx=12, pady=4, cursor="hand2",
            command=self._investor_lookup,
        ).pack(side="left", padx=4)

        self._inv_status_var = tk.StringVar(value="Search for an investor or fund to see their SEC 13F portfolio.")
        tk.Label(search_frame, textvariable=self._inv_status_var,
                 font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w").pack(side="left", padx=12)

        # ── Middle row: saved list (left) + holdings (right) ──────────
        mid = tk.Frame(parent, bg=BG)
        mid.pack(fill="both", expand=True, padx=8, pady=4)

        # Left: saved investors list
        left = tk.Frame(mid, bg=BG_CARD, width=220)
        left.pack(side="left", fill="y", padx=(0, 4))
        left.pack_propagate(False)

        tk.Label(left, text="SAVED INVESTORS", font=FONT_SM, bg=BG_CARD, fg=DIM,
                 anchor="w", padx=8).pack(fill="x", pady=(8, 2))

        self._inv_list_box = tk.Listbox(
            left, bg=BG_SECTION, fg=FG, font=FONT_SM,
            selectbackground=ACCENT, selectforeground="#000",
            relief="flat", bd=0, activestyle="none",
        )
        self._inv_list_box.pack(fill="both", expand=True, padx=4, pady=4)
        self._inv_list_box.bind("<<ListboxSelect>>", self._on_investor_selected)

        btn_row = tk.Frame(left, bg=BG_CARD)
        btn_row.pack(fill="x", padx=4, pady=(0, 8))
        tk.Button(btn_row, text="Save", font=FONT_SM,
                  bg=GREEN_C, fg="#000", activebackground="#00b894",
                  relief="flat", padx=10, pady=3, cursor="hand2",
                  command=self._investor_save).pack(side="left", padx=(0, 4))
        tk.Button(btn_row, text="Remove", font=FONT_SM,
                  bg=RED_C, fg="#000", activebackground="#c0392b",
                  relief="flat", padx=10, pady=3, cursor="hand2",
                  command=self._investor_remove).pack(side="left")

        # Right: holdings treeview
        right = tk.Frame(mid, bg=BG_CARD)
        right.pack(side="left", fill="both", expand=True)

        hdr_row = tk.Frame(right, bg=BG_CARD)
        hdr_row.pack(fill="x")
        tk.Label(hdr_row, text="PORTFOLIO HOLDINGS", font=FONT_SM, bg=BG_CARD, fg=DIM,
                 anchor="w", padx=8).pack(side="left", pady=(8, 2))
        self._inv_period_var = tk.StringVar(value="")
        tk.Label(hdr_row, textvariable=self._inv_period_var, font=FONT_SM,
                 bg=BG_CARD, fg=DIM, anchor="e", padx=8).pack(side="right", pady=(8, 2))

        cols = ("ticker", "company", "shares", "value", "pct", "price", "day_chg", "week_chg")
        self._inv_holdings_tree = ttk.Treeview(
            right, columns=cols, show="headings", height=14,
            style="Investor.Treeview",
        )
        style = ttk.Style()
        style.configure("Investor.Treeview", background=BG_SECTION, foreground=FG,
                         fieldbackground=BG_SECTION, rowheight=22)
        style.configure("Investor.Treeview.Heading", background=BG_CARD, foreground=DIM, font=FONT_SM)
        self._inv_holdings_tree.tag_configure("up", foreground=GREEN_C)
        self._inv_holdings_tree.tag_configure("down", foreground=RED_C)
        self._inv_holdings_tree.tag_configure("loading", foreground=DIM)

        self._inv_holdings_tree.heading("ticker", text="Ticker")
        self._inv_holdings_tree.heading("company", text="Company")
        self._inv_holdings_tree.heading("shares", text="Shares")
        self._inv_holdings_tree.heading("value", text="13F Value")
        self._inv_holdings_tree.heading("pct", text="% Port.")
        self._inv_holdings_tree.heading("price", text="Price")
        self._inv_holdings_tree.heading("day_chg", text="Day %")
        self._inv_holdings_tree.heading("week_chg", text="1W %")
        self._inv_holdings_tree.column("ticker", width=65, anchor="w")
        self._inv_holdings_tree.column("company", width=170, anchor="w")
        self._inv_holdings_tree.column("shares", width=95, anchor="e")
        self._inv_holdings_tree.column("value", width=110, anchor="e")
        self._inv_holdings_tree.column("pct", width=65, anchor="e")
        self._inv_holdings_tree.column("price", width=75, anchor="e")
        self._inv_holdings_tree.column("day_chg", width=70, anchor="e")
        self._inv_holdings_tree.column("week_chg", width=70, anchor="e")

        tree_scroll = ttk.Scrollbar(right, orient="vertical", command=self._inv_holdings_tree.yview)
        self._inv_holdings_tree.configure(yscrollcommand=tree_scroll.set)
        self._inv_holdings_tree.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        tree_scroll.pack(side="left", fill="y", pady=4)
        self._inv_holdings_tree.bind("<Double-1>", self._on_inv_holding_double_click)

        # ── Bottom: strategy panel ─────────────────────────────────────
        strat_frame = tk.Frame(parent, bg=BG_CARD)
        strat_frame.pack(fill="both", expand=False, padx=8, pady=(0, 8))

        strat_hdr = tk.Frame(strat_frame, bg=BG_CARD)
        strat_hdr.pack(fill="x")
        tk.Label(strat_hdr, text="INVESTMENT STYLE & STRATEGY", font=FONT_SM,
                 bg=BG_CARD, fg=DIM, anchor="w", padx=8).pack(side="left", pady=(8, 2))
        tk.Button(strat_hdr, text="Refresh Holdings", font=FONT_XS,
                  bg=BG_SECTION, fg=DIM, relief="flat", padx=8, pady=2, cursor="hand2",
                  command=self._investor_refresh_holdings).pack(side="right", padx=4, pady=(6, 2))
        tk.Button(strat_hdr, text="Refresh Strategy", font=FONT_XS,
                  bg=BG_SECTION, fg=DIM, relief="flat", padx=8, pady=2, cursor="hand2",
                  command=self._investor_refresh_strategy).pack(side="right", padx=(4, 0), pady=(6, 2))
        tk.Button(strat_hdr, text="⛶ Fullscreen", font=FONT_XS,
                  bg=BG_SECTION, fg=ACCENT, relief="flat", padx=8, pady=2, cursor="hand2",
                  command=self._investor_strategy_fullscreen).pack(side="right", padx=4, pady=(6, 2))

        self._inv_strategy_text = tk.Text(
            strat_frame, font=FONT_SM, bg=BG_SECTION, fg=FG,
            relief="flat", wrap="word", height=10, padx=8, pady=6,
            state="disabled",
        )
        strat_scroll = ttk.Scrollbar(strat_frame, orient="vertical", command=self._inv_strategy_text.yview)
        self._inv_strategy_text.configure(yscrollcommand=strat_scroll.set)
        self._inv_strategy_text.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=(0, 8))
        strat_scroll.pack(side="left", fill="y", pady=(0, 8))

        # Internal state
        self._inv_current_profile: Optional[investor_tracker.InvestorProfile] = None

        # Populate saved list
        self._inv_refresh_list()

    def _inv_refresh_list(self):
        """Reload the saved investors listbox from investors.json."""
        self._inv_list_box.delete(0, "end")
        for inv in investor_tracker.load_all_investors():
            self._inv_list_box.insert("end", inv.get("name", "Unknown"))

    def _inv_populate_holdings(self, holdings: list):
        """Fill the holdings treeview; inserts static data then fetches live prices in background."""
        for row in self._inv_holdings_tree.get_children():
            self._inv_holdings_tree.delete(row)
        tickers = []
        for h in holdings:
            shares = h.get("shares", 0)
            val = h.get("value_usd", 0)
            pct = h.get("pct_portfolio", 0.0)
            ticker = h.get("ticker", "")
            shares_str = f"{shares:,}" if shares else "—"
            val_str = f"${val:,.0f}" if val else "—"
            pct_str = f"{pct:.2f}%"
            iid = self._inv_holdings_tree.insert(
                "", "end",
                values=(ticker, h.get("company", ""), shares_str, val_str, pct_str, "…", "…", "…"),
                tags=("loading",),
            )
            if ticker and ticker not in ("—", ""):
                tickers.append((iid, ticker))
        if tickers:
            threading.Thread(
                target=self._inv_fetch_prices,
                args=(tickers,),
                daemon=True,
            ).start()

    def _inv_fetch_prices(self, ticker_iids: list):
        """Background: fetch current price and % changes for each holding row."""
        for iid, ticker in ticker_iids:
            try:
                t = yf.Ticker(ticker)
                # Use 5d history as single source of truth — gives price, prev_close, and 1W
                hist = t.history(period="5d", auto_adjust=True)
                if hist is None or hist.empty:
                    raise ValueError("no data")

                price = float(hist["Close"].iloc[-1])
                # Day change: last close vs previous close
                if len(hist) >= 2:
                    prev_close = float(hist["Close"].iloc[-2])
                    day_pct = (price - prev_close) / prev_close * 100
                    day_str = f"{day_pct:+.2f}%"
                    day_tag = "up" if day_pct >= 0 else "down"
                else:
                    # Try fast_info for prev close
                    fi = t.fast_info
                    prev_close = getattr(fi, "previous_close", None)
                    if prev_close:
                        day_pct = (price - prev_close) / prev_close * 100
                        day_str = f"{day_pct:+.2f}%"
                        day_tag = "up" if day_pct >= 0 else "down"
                    else:
                        day_str, day_tag = "—", ""

                # 1-week: first close in the 5d window vs last
                week_open = float(hist["Close"].iloc[0])
                week_chg = (price - week_open) / week_open * 100 if week_open else None
                wk_str = f"{week_chg:+.2f}%" if week_chg is not None else "—"
                wk_tag = ("up" if week_chg >= 0 else "down") if week_chg is not None else ""

                price_str = f"${price:,.2f}"
                tag = day_tag or wk_tag or ""

                def _update(i=iid, ps=price_str, ds=day_str, ws=wk_str, tg=tag):
                    try:
                        vals = list(self._inv_holdings_tree.item(i, "values"))
                        vals[5], vals[6], vals[7] = ps, ds, ws
                        self._inv_holdings_tree.item(i, values=vals, tags=(tg,) if tg else ())
                    except Exception:
                        pass
                self.after(0, _update)
            except Exception:
                def _clear(i=iid):
                    try:
                        vals = list(self._inv_holdings_tree.item(i, "values"))
                        vals[5], vals[6], vals[7] = "—", "—", "—"
                        self._inv_holdings_tree.item(i, values=vals, tags=())
                    except Exception:
                        pass
                self.after(0, _clear)

    def _inv_set_strategy(self, text: str):
        """Set the strategy text panel content."""
        self._inv_strategy_text.config(state="normal")
        self._inv_strategy_text.delete("1.0", "end")
        self._inv_strategy_text.insert("end", text)
        self._inv_strategy_text.config(state="disabled")

    def _investor_strategy_fullscreen(self):
        """Open the strategy text in a resizable fullscreen popup window."""
        content = self._inv_strategy_text.get("1.0", "end").strip()
        if not content:
            return
        name = self._inv_current_profile.name if self._inv_current_profile else "Investor"
        win = tk.Toplevel(self)
        win.title(f"Investment Style & Strategy — {name}")
        win.configure(bg=BG)
        win.geometry("860x640")
        win.resizable(True, True)

        hdr = tk.Frame(win, bg=BG_CARD, pady=6, padx=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text=f"{name} — Investment Style & Strategy",
                 font=FONT_H3, bg=BG_CARD, fg=ACCENT).pack(side="left")
        tk.Button(hdr, text="✕ Close", font=FONT_SM,
                  bg=BG_SECTION, fg=DIM, relief="flat", padx=8, pady=2,
                  cursor="hand2", command=win.destroy).pack(side="right")

        txt_frame = tk.Frame(win, bg=BG)
        txt_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        txt = tk.Text(txt_frame, font=("Segoe UI", 11), bg=BG_SECTION, fg=FG,
                      relief="flat", wrap="word", padx=16, pady=12, state="normal")
        scr = ttk.Scrollbar(txt_frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=scr.set)
        txt.pack(side="left", fill="both", expand=True)
        scr.pack(side="left", fill="y")
        txt.insert("end", content)
        txt.config(state="disabled")
        win.bind("<Escape>", lambda _: win.destroy())

    def _inv_load_profile(self, profile: "investor_tracker.InvestorProfile"):
        """Display a loaded investor profile in the UI."""
        self._inv_current_profile = profile
        self._inv_period_var.set(
            f"Period: {profile.period_of_report}" if profile.period_of_report else ""
        )
        if profile.has_13f and profile.holdings:
            self._inv_populate_holdings(profile.holdings)
        else:
            for row in self._inv_holdings_tree.get_children():
                self._inv_holdings_tree.delete(row)

        strategy = profile.strategy_summary or ""
        if profile.thesis:
            strategy = profile.thesis + "\n\n" + strategy
        self._inv_set_strategy(strategy or "No strategy data available.")
        self._inv_status_var.set(
            f"Showing: {profile.name}  |  {profile.fund_name}  |  "
            f"{len(profile.holdings)} positions"
        )

    def _on_inv_holding_double_click(self, event):
        """Load the double-clicked holding into the Overview tab for full analysis."""
        row = self._inv_holdings_tree.identify_row(event.y)
        if not row:
            return
        vals = self._inv_holdings_tree.item(row, "values")
        ticker = vals[0] if vals else ""
        if not ticker or ticker in ("—", "…", ""):
            return
        self._ticker_var.set(ticker)
        self._ticker = ticker
        self._nb.select(0)
        self._run_analysis()

    def _investor_lookup(self):
        """Handle Look Up button: search EDGAR and populate the UI."""
        name = self._inv_search_var.get().strip()
        if not name:
            return
        self._inv_status_var.set(f"Searching SEC EDGAR for '{name}'...")
        self.update_idletasks()

        def _do_lookup():
            profile, err = investor_tracker.lookup_investor(name)
            if err:
                self.after(0, lambda: self._inv_status_var.set(f"Not found: {err[:80]}"))
                self.after(0, lambda: self._inv_set_strategy(err))
                return
            self.after(0, lambda: self._inv_load_profile(profile))

        threading.Thread(target=_do_lookup, daemon=True).start()

    def _on_investor_selected(self, _event=None):
        """Load selected investor from saved list."""
        sel = self._inv_list_box.curselection()
        if not sel:
            return
        name = self._inv_list_box.get(sel[0])
        investors = investor_tracker.load_all_investors()
        for inv in investors:
            if inv.get("name", "") == name:
                profile = investor_tracker.InvestorProfile.from_dict(inv)
                self._inv_load_profile(profile)
                return

    def _investor_save(self):
        """Save the currently displayed investor profile."""
        if not self._inv_current_profile:
            self._inv_status_var.set("Nothing to save — look up an investor first.")
            return
        investor_tracker.save_investor(self._inv_current_profile)
        self._inv_refresh_list()
        self._inv_status_var.set(f"Saved: {self._inv_current_profile.name}")

    def _investor_remove(self):
        """Remove the selected investor from the saved list."""
        sel = self._inv_list_box.curselection()
        if not sel:
            self._inv_status_var.set("Select an investor from the list to remove.")
            return
        name = self._inv_list_box.get(sel[0])
        if not messagebox.askyesno(
            "Remove Investor",
            f"Remove '{name}' and erase all saved data for them?",
        ):
            return
        investor_tracker.remove_investor(name)
        self._inv_refresh_list()
        # Clear display if this was the current profile
        if self._inv_current_profile and self._inv_current_profile.name == name:
            self._inv_current_profile = None
            for row in self._inv_holdings_tree.get_children():
                self._inv_holdings_tree.delete(row)
            self._inv_set_strategy("")
            self._inv_period_var.set("")
        self._inv_status_var.set(f"Removed: {name}")

    def _investor_refresh_holdings(self):
        """Re-fetch the latest 13F for the current investor."""
        if not self._inv_current_profile:
            return
        profile = self._inv_current_profile
        if not profile.cik:
            self._inv_status_var.set("No CIK on record — cannot refresh holdings.")
            return
        self._inv_status_var.set("Fetching latest 13F from SEC EDGAR...")
        self.update_idletasks()

        def _do_refresh():
            holdings, period = investor_tracker.fetch_13f_holdings(profile.cik)
            if not holdings:
                self.after(0, lambda: self._inv_status_var.set("No holdings found in latest 13F."))
                return
            from datetime import datetime as _dt
            profile.holdings = holdings
            profile.period_of_report = period
            profile.last_updated = _dt.now().isoformat()
            investor_tracker.save_investor(profile)
            self.after(0, lambda: self._inv_load_profile(profile))

        threading.Thread(target=_do_refresh, daemon=True).start()

    def _investor_refresh_strategy(self):
        """Re-generate the strategy profile for the current investor via LLM."""
        if not self._inv_current_profile:
            return
        profile = self._inv_current_profile
        self._inv_status_var.set("Generating strategy profile...")
        self.update_idletasks()

        def _do_refresh():
            llm = getattr(self, "_llm_client", None)
            strategy, thesis = investor_tracker.generate_strategy_profile(
                profile.name, profile.fund_name, profile.holdings, llm
            )
            from datetime import datetime as _dt
            profile.strategy_summary = strategy
            profile.thesis = thesis
            profile.last_updated = _dt.now().isoformat()
            investor_tracker.save_investor(profile)
            self.after(0, lambda: self._inv_load_profile(profile))

        threading.Thread(target=_do_refresh, daemon=True).start()

    def _preload_leopold(self):
        """Background: ensure Leopold Aschenbrenner has fresh, correct holdings data."""
        try:
            investors = investor_tracker.load_all_investors()
            existing = next((inv for inv in investors
                             if inv.get("name") == investor_tracker.LEOPOLD_NAME), None)
            # Re-fetch if missing or if any ticker looks name-derived (>5 chars = bad)
            needs_refresh = existing is None or any(
                len(h.get("ticker", "")) > 5
                for h in (existing.get("holdings") or [])
            )
            if needs_refresh:
                profile = investor_tracker.preload_leopold()
                if profile:
                    self.after(0, self._inv_refresh_list)
                    if existing is None:
                        self.after(0, lambda: self._inv_status_var.set(
                            "Leopold Aschenbrenner (Situational Awareness LP) loaded. "
                            "Click his name in the saved list to view."
                        ))
            else:
                self.after(0, self._inv_refresh_list)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Leopold preload error: %s", e)

    # ══════════════════════════════════════════════════════════════════
    #  GOV CONTRACTS TAB
    # ══════════════════════════════════════════════════════════════════

    def _build_govcon(self):
        """Build the Government Contracts tab (USASpending.gov-style layout)."""
        self._govcon_row_descs: dict = {}  # iid -> full description text

        outer = tk.Frame(self._tab_govcon, bg=BG)
        outer.pack(fill="both", expand=True, padx=12, pady=10)

        # ── Header ────────────────────────────────────────────────────
        hdr = tk.Frame(outer, bg=BG)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(hdr, text="Government Contract Awards", font=FONT_H2, bg=BG, fg=FG).pack(side="left")
        tk.Label(
            hdr,
            text="  Publicly traded companies awarded federal contracts via usaspending.gov",
            font=FONT_SM, bg=BG, fg=DIM,
        ).pack(side="left", pady=(4, 0))

        # ── Top filter bar (row 1) ────────────────────────────────────
        bar = tk.Frame(outer, bg=BG_CARD, relief="flat", bd=1)
        bar.pack(fill="x", pady=(0, 2), ipady=6, ipadx=6)

        tk.Label(bar, text="Search:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(8, 2))
        self._govcon_search_var = tk.StringVar()
        search_entry = tk.Entry(bar, textvariable=self._govcon_search_var, width=18,
                                bg=BG, fg=FG, insertbackground=FG, relief="flat", bd=1)
        search_entry.pack(side="left", padx=(0, 10))
        search_entry.bind("<KeyRelease>", self._govcon_apply_search)

        tk.Label(bar, text="Min Award:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 2))
        self._govcon_min_award_var = tk.StringVar(value="Any")
        award_opts = ["Any", "$10M", "$25M", "$50M", "$100M", "$500M"]
        award_map = {"Any": 0, "$10M": 10_000_000, "$25M": 25_000_000,
                     "$50M": 50_000_000, "$100M": 100_000_000, "$500M": 500_000_000}
        self._govcon_award_map = award_map
        ttk.Combobox(bar, textvariable=self._govcon_min_award_var,
                     values=award_opts, state="readonly", width=7).pack(side="left", padx=(0, 10))

        tk.Label(bar, text="Period:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 2))
        self._govcon_period_var = tk.StringVar(value="FY 2026")
        period_opts = ["FY 2026", "30 days", "2 weeks", "1 week", "3 days"]
        period_map = {"FY 2026": 0, "30 days": 30, "2 weeks": 14, "1 week": 7, "3 days": 3}
        self._govcon_period_map = period_map
        ttk.Combobox(bar, textvariable=self._govcon_period_var,
                     values=period_opts, state="readonly", width=9).pack(side="left", padx=(0, 10))

        self._govcon_scan_btn = tk.Button(
            bar, text="Scan Now", font=FONT_H3,
            bg=ACCENT, fg="#000", activebackground="#00b894",
            relief="flat", padx=10, pady=4,
            command=self._govcon_run_scan,
        )
        self._govcon_scan_btn.pack(side="left", padx=(0, 8))

        self._govcon_load_more_btn = tk.Button(
            bar, text="Load More", font=FONT_SM,
            bg=BG_CARD, fg=FG, relief="flat", padx=8, pady=4,
            command=self._govcon_load_more, state="disabled",
        )
        self._govcon_load_more_btn.pack(side="left", padx=(0, 8))
        self._govcon_current_page = 1
        self._govcon_total_pages = 1

        if not _GOV_CONTRACTS_AVAILABLE:
            tk.Label(bar, text="gov_contracts module not found", font=FONT_SM,
                     bg=BG_CARD, fg="#e17055").pack(side="left", padx=8)

        # ── Stock signal filters (row 2) ──────────────────────────────
        bar2 = tk.Frame(outer, bg=BG_CARD, relief="flat", bd=1)
        bar2.pack(fill="x", pady=(0, 4), ipady=5, ipadx=6)

        tk.Label(bar2, text="Cap Size:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(8, 2))
        self._govcon_cap_var = tk.StringVar(value="Any")
        cap_opts = ["Any", "Ticker Only", "Small (<$2B)", "Mid ($2B–$10B)", "Large (>$10B)"]
        ttk.Combobox(bar2, textvariable=self._govcon_cap_var,
                     values=cap_opts, state="readonly", width=14).pack(side="left", padx=(0, 10))
        self._govcon_cap_var.trace_add("write", self._govcon_apply_search)

        tk.Label(bar2, text="Contract/Cap:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 2))
        self._govcon_ratio_var = tk.StringVar(value="Any")
        ratio_opts = ["Any", ">10%", ">25%", ">50%", ">100%"]
        ttk.Combobox(bar2, textvariable=self._govcon_ratio_var,
                     values=ratio_opts, state="readonly", width=8).pack(side="left", padx=(0, 10))
        self._govcon_ratio_var.trace_add("write", self._govcon_apply_search)

        tk.Label(bar2, text="Sector:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 2))
        self._govcon_sector_var = tk.StringVar(value="Any")
        sector_opts = ["Any", "Defense", "Tech", "Health", "Energy", "Space"]
        ttk.Combobox(bar2, textvariable=self._govcon_sector_var,
                     values=sector_opts, state="readonly", width=9).pack(side="left", padx=(0, 10))
        self._govcon_sector_var.trace_add("write", self._govcon_apply_search)

        tk.Label(
            bar2,
            text="Contract/Cap ratio = award ÷ market cap  (signals where contract is large relative to company size)",
            font=FONT_SM, bg=BG_CARD, fg=DIM,
        ).pack(side="left", padx=(8, 0))

        # ── Summary bar ───────────────────────────────────────────────
        self._govcon_summary_var = tk.StringVar(value="Click 'Scan Now' to load contracts")
        tk.Label(outer, textvariable=self._govcon_summary_var,
                 font=FONT_SM, bg=BG, fg=DIM, anchor="w").pack(fill="x", pady=(0, 4))

        # ── Main treeview ─────────────────────────────────────────────
        gc_tree_frame = tk.Frame(outer, bg=BG)
        gc_tree_frame.pack(fill="both", expand=True, pady=(0, 4))

        gc_cols = ("ticker", "company", "award", "agency", "date", "mktcap")
        self._govcon_tree = ttk.Treeview(gc_tree_frame, columns=gc_cols, show="headings", height=18)
        gc_sb_y = ttk.Scrollbar(gc_tree_frame, orient="vertical", command=self._govcon_tree.yview)
        gc_sb_x = ttk.Scrollbar(gc_tree_frame, orient="horizontal", command=self._govcon_tree.xview)
        self._govcon_tree.configure(yscrollcommand=gc_sb_y.set, xscrollcommand=gc_sb_x.set)
        gc_sb_y.pack(side="right", fill="y")
        gc_sb_x.pack(side="bottom", fill="x")
        self._govcon_tree.pack(side="left", fill="both", expand=True)

        col_widths = {"ticker": 70, "company": 240, "award": 90, "agency": 200, "date": 90, "mktcap": 90}
        col_labels = {"ticker": "Ticker", "company": "Company", "award": "Award $",
                      "agency": "Awarding Agency", "date": "Last Action", "mktcap": "Mkt Cap"}
        for c in gc_cols:
            self._govcon_tree.heading(c, text=col_labels[c],
                                      command=lambda col=c: self._govcon_sort_col(col))
            self._govcon_tree.column(c, width=col_widths[c], minwidth=50, anchor="w")

        self._govcon_tree.tag_configure("watchlist", foreground="#fdcb6e")
        self._govcon_tree.bind("<Double-1>", self._govcon_on_double_click)
        self._govcon_tree.bind("<<TreeviewSelect>>", self._govcon_on_select)

        # ── Description detail panel ──────────────────────────────────
        desc_frame = tk.Frame(outer, bg=BG_CARD, relief="flat", bd=1)
        desc_frame.pack(fill="x", ipady=6, ipadx=8)
        tk.Label(desc_frame, text="Description:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(
            side="left", padx=(4, 6))
        self._govcon_desc_var = tk.StringVar(value="Select a row to see the full contract description")
        tk.Label(desc_frame, textvariable=self._govcon_desc_var, font=FONT_SM,
                 bg=BG_CARD, fg=FG, wraplength=900, justify="left", anchor="w").pack(
            side="left", fill="x", expand=True)

        # legacy status var (used by scan runner)
        self._govcon_status_var = tk.StringVar(value="")

    def _govcon_run_scan(self, auto=False):
        """Run the USASpending scan in a background thread (page 1)."""
        if not _GOV_CONTRACTS_AVAILABLE:
            messagebox.showerror("Gov Contracts", "gov_contracts module is not available.")
            return
        if self._govcon_scanning:
            return
        self._govcon_scanning = True
        self._govcon_current_page = 1
        self._govcon_scan_btn.config(state="disabled", text="Scanning…")
        self._govcon_load_more_btn.config(state="disabled")
        self._govcon_summary_var.set("Scanning usaspending.gov…")

        min_award = self._govcon_award_map.get(self._govcon_min_award_var.get(), 0)
        days_back = self._govcon_period_map.get(self._govcon_period_var.get(), 0)

        def _worker():
            try:
                alerts, total_pages = get_contract_alerts(
                    min_award_usd=min_award,
                    days_back=days_back,
                    page=1,
                )
            except Exception as exc:
                alerts, total_pages = [], 0
                self.after(0, lambda: self._govcon_summary_var.set(f"Scan error: {exc}"))
            self.after(0, lambda: self._govcon_on_scan_done(alerts, total_pages, append=False, auto=auto))

        threading.Thread(target=_worker, daemon=True).start()

    def _govcon_load_more(self):
        """Load the next page of results and append to the table."""
        if self._govcon_scanning:
            return
        if self._govcon_current_page >= self._govcon_total_pages:
            return
        self._govcon_scanning = True
        next_page = self._govcon_current_page + 1
        self._govcon_load_more_btn.config(state="disabled", text="Loading…")
        self._govcon_summary_var.set(f"Loading page {next_page} of {self._govcon_total_pages}…")

        min_award = self._govcon_award_map.get(self._govcon_min_award_var.get(), 0)
        days_back = self._govcon_period_map.get(self._govcon_period_var.get(), 0)

        def _worker():
            try:
                alerts, total_pages = get_contract_alerts(
                    min_award_usd=min_award,
                    days_back=days_back,
                    page=next_page,
                )
            except Exception as exc:
                alerts, total_pages = [], self._govcon_total_pages
                self.after(0, lambda: self._govcon_summary_var.set(f"Load error: {exc}"))
            self.after(0, lambda: self._govcon_on_scan_done(alerts, total_pages, append=True))

        threading.Thread(target=_worker, daemon=True).start()

    def _govcon_on_scan_done(self, alerts, total_pages, append=False, auto=False):
        """Called on the main thread after a scan or page load completes."""
        self._govcon_scanning = False
        self._govcon_scan_btn.config(state="normal", text="Scan Now")
        self._govcon_total_pages = total_pages

        if append:
            self._govcon_current_page += 1
            self._govcon_alerts = self._govcon_alerts + alerts
        else:
            self._govcon_alerts = alerts

        now_str = dt.datetime.now().strftime("%H:%M:%S")
        n = len(self._govcon_alerts)
        total = sum(a.award_amount for a in self._govcon_alerts)
        total_fmt = (f"${total / 1_000_000_000:.1f}B" if total >= 1e9
                     else f"${total / 1_000_000:.0f}M" if total >= 1e6 else f"${total:,.0f}")
        page_info = f"  (page {self._govcon_current_page}/{total_pages})" if total_pages > 1 else ""
        self._govcon_summary_var.set(
            f"{n} awards shown  ·  Total: {total_fmt}  ·  Last scan: {now_str}{page_info}"
        )

        if append:
            self._govcon_append_tree(alerts)
        else:
            self._govcon_populate_tree(self._govcon_alerts)

        # Enable Load More if more pages exist
        if self._govcon_current_page < total_pages:
            self._govcon_load_more_btn.config(
                state="normal",
                text=f"Load More (pg {self._govcon_current_page + 1}/{total_pages})",
            )
        else:
            self._govcon_load_more_btn.config(state="disabled", text="Load More")

        # Popup for first new award on auto-refresh
        if auto:
            for a in alerts:
                if a.award_id and a.award_id not in self._govcon_seen_ids:
                    self._govcon_seen_ids.add(a.award_id)
                    self._govcon_show_popup(a)
                    break
        for a in alerts:
            if a.award_id:
                self._govcon_seen_ids.add(a.award_id)

        # Schedule next auto-refresh (30 minutes)
        if not append:
            if self._govcon_after_id:
                self.after_cancel(self._govcon_after_id)
            self._govcon_after_id = self.after(30 * 60 * 1000, lambda: self._govcon_run_scan(auto=True))

    _SECTOR_KEYWORDS = {
        "Defense": {"defense", "army", "navy", "marine", "air force", "darpa", "pentagon",
                    "military", "weapon", "missile", "combat", "soldier", "warfare"},
        "Tech":    {"technology", "software", "cyber", "digital", "data", "cloud", "computing",
                    "information", "network", "intelligence", "satellite", "electronic"},
        "Health":  {"health", "medical", "hospital", "pharma", "drug", "vaccine", "clinical",
                    "biomedical", "surgery", "patient", "care", "dental", "nursing"},
        "Energy":  {"energy", "nuclear", "oil", "gas", "power", "electric", "fuel",
                    "renewable", "solar", "wind", "petroleum", "reactor"},
        "Space":   {"space", "nasa", "launch", "orbit", "spacecraft", "rocket", "satellite",
                    "astro", "lunar", "mars", "cosmos"},
    }

    def _govcon_passes_filters(self, a) -> bool:
        """Return True if alert passes all active stock-signal filters."""
        cap_f = self._govcon_cap_var.get()
        ratio_f = self._govcon_ratio_var.get()
        sector_f = self._govcon_sector_var.get()

        # Cap size filter
        if cap_f != "Any":
            if not a.ticker:
                return False
            cap = a.market_cap
            if cap_f == "Ticker Only":
                pass  # ticker exists, already checked
            elif cap_f == "Small (<$2B)" and not (0 < cap < 2_000_000_000):
                return False
            elif cap_f == "Mid ($2B–$10B)" and not (2_000_000_000 <= cap <= 10_000_000_000):
                return False
            elif cap_f == "Large (>$10B)" and not (cap > 10_000_000_000):
                return False

        # Contract/Cap ratio filter
        if ratio_f != "Any":
            if not a.ticker or not a.market_cap:
                return False
            ratio = a.award_amount / a.market_cap
            thresholds = {">10%": 0.10, ">25%": 0.25, ">50%": 0.50, ">100%": 1.00}
            if ratio < thresholds.get(ratio_f, 0):
                return False

        # Sector filter
        if sector_f != "Any":
            keywords = self._SECTOR_KEYWORDS.get(sector_f, set())
            haystack = (a.awarding_agency + " " + a.description).lower()
            if not any(kw in haystack for kw in keywords):
                return False

        return True

    def _govcon_populate_tree(self, alerts):
        """Populate the treeview from a list of ContractAlert objects."""
        for row in self._govcon_tree.get_children():
            self._govcon_tree.delete(row)
        self._govcon_row_descs = {}

        watchlist_tickers = {w["ticker"] for w in self._watchlist}
        search = self._govcon_search_var.get().lower().strip()
        shown = 0

        for a in alerts:
            if search and search not in a.company_name.lower() and search not in a.ticker.lower():
                continue
            if not self._govcon_passes_filters(a):
                continue
            tags = ("watchlist",) if a.ticker in watchlist_tickers else ()
            iid = self._govcon_tree.insert("", "end", tags=tags, values=(
                a.ticker, a.company_name, a.award_amount_fmt,
                a.awarding_agency, a.date, a.market_cap_fmt,
            ))
            self._govcon_row_descs[iid] = a.description
            shown += 1

        # Update summary to reflect filtered count
        total = sum(a.award_amount for a in alerts)
        total_fmt = (f"${total / 1_000_000_000:.1f}B" if total >= 1e9
                     else f"${total / 1_000_000:.0f}M" if total >= 1e6 else f"${total:,.0f}")
        cur = getattr(self, "_govcon_summary_var", None)
        if cur:
            base = self._govcon_summary_var.get().split("  ·  Last scan")[0].split("  ·  ")[0]
            suffix = ""
            try:
                suffix = "  ·  Last scan" + self._govcon_summary_var.get().split("  ·  Last scan")[1]
            except IndexError:
                pass
            self._govcon_summary_var.set(
                f"{shown} shown ({len(alerts)} loaded)  ·  Total: {total_fmt}{suffix}"
            )

    def _govcon_append_tree(self, alerts):
        """Append new alerts to the treeview without clearing existing rows."""
        watchlist_tickers = {w["ticker"] for w in self._watchlist}
        search = self._govcon_search_var.get().lower().strip()
        for a in alerts:
            if search and search not in a.company_name.lower() and search not in a.ticker.lower():
                continue
            if not self._govcon_passes_filters(a):
                continue
            tags = ("watchlist",) if a.ticker in watchlist_tickers else ()
            iid = self._govcon_tree.insert("", "end", tags=tags, values=(
                a.ticker, a.company_name, a.award_amount_fmt,
                a.awarding_agency, a.date, a.market_cap_fmt,
            ))
            self._govcon_row_descs[iid] = a.description

    def _govcon_apply_search(self, *_):
        """Filter the visible rows by the company search entry (no re-scan)."""
        self._govcon_populate_tree(self._govcon_alerts)

    def _govcon_sort_col(self, col):
        """Sort the treeview by the clicked column header (toggle asc/desc)."""
        data = [(self._govcon_tree.set(iid, col), iid)
                for iid in self._govcon_tree.get_children("")]
        reverse = getattr(self, f"_govcon_sort_rev_{col}", False)
        try:
            data.sort(key=lambda x: float(x[0].replace("$", "").replace("B", "e9")
                                          .replace("M", "e6").replace(",", "").replace("N/A", "0")),
                      reverse=reverse)
        except ValueError:
            data.sort(key=lambda x: x[0].lower(), reverse=reverse)
        for idx, (_, iid) in enumerate(data):
            self._govcon_tree.move(iid, "", idx)
        setattr(self, f"_govcon_sort_rev_{col}", not reverse)

    def _govcon_on_select(self, event):
        """Show the full description of the selected row in the detail panel."""
        sel = self._govcon_tree.selection()
        if sel:
            desc = self._govcon_row_descs.get(sel[0], "")
            self._govcon_desc_var.set(desc or "No description available")

    def _govcon_show_popup(self, alert):
        """Show a popup notification for a new contract award."""
        msg = (
            f"Ticker:  {alert.ticker}\n"
            f"Company: {alert.company_name}\n"
            f"Awarded: {alert.award_amount_fmt}\n"
            f"Agency:  {alert.awarding_agency}\n"
            f"Date:    {alert.date}\n\n"
            f"{alert.description[:180]}"
        )
        go = messagebox.askyesno(
            "New Gov Contract Alert",
            msg + "\n\nLoad this ticker in Overview?",
        )
        if go:
            self._ticker_var.set(alert.ticker)
            self._ticker = alert.ticker
            self._nb.select(self._tab_dash)
            self._run_analysis()

    def _govcon_on_double_click(self, event):
        sel = self._govcon_tree.selection()
        if not sel:
            return
        ticker = self._govcon_tree.item(sel[0], "values")[0]
        if ticker:
            self._ticker_var.set(ticker)
            self._ticker = ticker
            self._nb.select(self._tab_dash)
            self._run_analysis()

    # ══════════════════════════════════════════════════════════════════
    #  AI ANALYST TAB  (multi-agent LLM analysis + Kronos forecasting)
    # ══════════════════════════════════════════════════════════════════

    def _build_ai_analyst(self):
        """Build the AI Analyst tab with LLM multi-agent analysis and Kronos forecasting."""
        # Scrollable container
        canvas = tk.Canvas(self._tab_ai, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self._tab_ai, orient="vertical", command=canvas.yview)
        self._ai_inner = tk.Frame(canvas, bg=BG)
        self._ai_inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self._ai_inner, anchor="nw", tags="inner")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig("inner", width=e.width))

        def _ai_wheel(e):
            canvas.yview_scroll(int(-1 * (e.delta / 120)) if getattr(e, "delta", 0) else 0, "units")
            return "break"
        def _ai_wheel_up(_e): canvas.yview_scroll(-1, "units"); return "break"
        def _ai_wheel_dn(_e): canvas.yview_scroll(1, "units"); return "break"
        def _bind_ai_wheel(w):
            cls = w.winfo_class() if hasattr(w, "winfo_class") else ""
            if cls not in ("TScrollbar", "Scrollbar", "Treeview", "Text", "Entry", "TEntry", "Spinbox"):
                w.bind("<MouseWheel>", _ai_wheel)
                w.bind("<Button-4>", _ai_wheel_up)
                w.bind("<Button-5>", _ai_wheel_dn)
            for ch in w.winfo_children():
                _bind_ai_wheel(ch)
        canvas.bind("<MouseWheel>", _ai_wheel)
        canvas.bind("<Button-4>", _ai_wheel_up)
        canvas.bind("<Button-5>", _ai_wheel_dn)
        self._bind_ai_wheel = _bind_ai_wheel

        f = self._ai_inner

        # ── Header ───────────────────────────────────────────────────
        hdr = tk.Frame(f, bg=BG)
        hdr.pack(fill="x", padx=12, pady=(12, 0))
        tk.Label(hdr, text="AI Analyst", font=FONT_H2, bg=BG, fg=ACCENT).pack(side="left")
        tk.Label(hdr, text="  Multi-agent LLM analysis · Bull/Bear debate · Risk assessment · Kronos forecast",
                 font=FONT_SM, bg=BG, fg=DIM).pack(side="left", padx=8)

        # ── Controls card ────────────────────────────────────────────
        _, ctrl = _make_card(f, title=None, padx=14, pady=12, margin_x=12, margin_y=(8, 4))

        row1 = tk.Frame(ctrl, bg=BG_CARD)
        row1.pack(fill="x", pady=(0, 8))

        tk.Label(row1, text="Ticker:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left")
        self._ai_ticker_var = tk.StringVar()
        tk.Entry(row1, textvariable=self._ai_ticker_var, font=FONT, bg=BG_SECTION,
                 fg=FG, insertbackground=FG, relief="flat", width=10).pack(side="left", padx=(4, 16))

        tk.Label(row1, text="Provider:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left")
        self._ai_provider_var = tk.StringVar(value="anthropic")
        ttk.Combobox(row1, textvariable=self._ai_provider_var,
                     values=["anthropic", "openai", "google", "local (no API)"],
                     state="readonly", width=18).pack(side="left", padx=(4, 16))

        tk.Label(row1, text="Depth:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left")
        self._ai_thinking_var = tk.StringVar(value="quick")
        ttk.Combobox(row1, textvariable=self._ai_thinking_var,
                     values=["quick", "deep"],
                     state="readonly", width=8).pack(side="left", padx=(4, 16))

        # ── API Key row ───────────────────────────────────────────────
        row_key = tk.Frame(ctrl, bg=BG_CARD)
        row_key.pack(fill="x", pady=(0, 6))
        tk.Label(row_key, text="API Key:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left")
        self._ai_apikey_var = tk.StringVar()
        tk.Entry(row_key, textvariable=self._ai_apikey_var, font=FONT, bg=BG_SECTION,
                 fg=FG, insertbackground=FG, relief="flat", width=48, show="*").pack(side="left", padx=(4, 8))
        tk.Label(row_key, text="(leave blank to use env var)", font=FONT_XS, bg=BG_CARD, fg=DIM).pack(side="left")

        row2 = tk.Frame(ctrl, bg=BG_CARD)
        row2.pack(fill="x", pady=(0, 6))

        tk.Label(row2, text="Analysts:", font=FONT, bg=BG_CARD, fg=FG).pack(side="left", padx=(0, 8))
        self._ai_market_var = tk.BooleanVar(value=True)
        self._ai_news_var = tk.BooleanVar(value=True)
        self._ai_fund_var = tk.BooleanVar(value=True)
        self._ai_social_var = tk.BooleanVar(value=True)
        for label, var in [("Market", self._ai_market_var), ("News", self._ai_news_var),
                            ("Fundamentals", self._ai_fund_var), ("Social", self._ai_social_var)]:
            tk.Checkbutton(row2, text=label, variable=var, font=FONT_SM,
                           bg=BG_CARD, fg=FG, selectcolor=BG_SECTION,
                           activebackground=BG_CARD, activeforeground=ACCENT).pack(side="left", padx=6)

        btn_row = tk.Frame(ctrl, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(6, 0))

        self._ai_run_btn = tk.Button(
            btn_row, text="▶  Run AI Analysis", font=FONT_H3,
            bg=ACCENT, fg="#000", activebackground=GREEN_C, relief="flat",
            padx=20, pady=6, cursor="hand2",
            command=self._run_ai_analysis,
        )
        self._ai_run_btn.pack(side="left", padx=(0, 12))

        self._kronos_btn = tk.Button(
            btn_row, text="◈  Kronos Forecast", font=FONT_H3,
            bg=BLUE_C, fg=FG, activebackground="#5c7cff", relief="flat",
            padx=20, pady=6, cursor="hand2",
            command=self._run_kronos_forecast,
        )
        self._kronos_btn.pack(side="left", padx=(0, 12))

        self._ai_status_lbl = tk.Label(btn_row, text="Enter a ticker and click Run AI Analysis",
                                       font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._ai_status_lbl.pack(side="left", padx=12)

        # ── Final Decision card ──────────────────────────────────────
        _, dec_card = _make_card(f, title="Final Decision", border_color=ACCENT,
                                 padx=14, pady=12, margin_x=12, margin_y=(4, 4))
        self._ai_rating_lbl = tk.Label(dec_card, text="—", font=FONT_H1,
                                       bg=BG_CARD, fg=ACCENT)
        self._ai_rating_lbl.pack(anchor="w")
        self._ai_summary_lbl = tk.Label(dec_card, text="No analysis run yet.",
                                        font=FONT_SM, bg=BG_CARD, fg=DIM,
                                        wraplength=900, justify="left")
        self._ai_summary_lbl.pack(anchor="w", pady=(4, 0))

        # ── Sub-tabs for report sections ─────────────────────────────
        _, report_card = _make_card(f, title="Detailed Reports", border_color=BLUE_C,
                                    padx=8, pady=8, margin_x=12, margin_y=(4, 4),
                                    fill="both", expand=True)
        self._ai_sub_nb = ttk.Notebook(report_card)
        self._ai_sub_nb.pack(fill="both", expand=True)

        def _make_report_tab(label):
            frm = tk.Frame(self._ai_sub_nb, bg=BG_CARD)
            self._ai_sub_nb.add(frm, text=f"  {label}  ")
            txt = scrolledtext.ScrolledText(frm, wrap="word", font=FONT_MONO_SM,
                                            bg=BG_SECTION, fg=FG, relief="flat",
                                            insertbackground=FG, height=18)
            txt.pack(fill="both", expand=True, padx=4, pady=4)
            txt.insert("1.0", f"Run analysis to see {label.lower()} report.")
            txt.configure(state="disabled")
            return txt

        self._ai_txt_market     = _make_report_tab("Market")
        self._ai_txt_news       = _make_report_tab("News")
        self._ai_txt_fund       = _make_report_tab("Fundamentals")
        self._ai_txt_social     = _make_report_tab("Social")
        self._ai_txt_debate     = _make_report_tab("Bull vs Bear")
        self._ai_txt_risk       = _make_report_tab("Risk Debate")
        self._ai_txt_full       = _make_report_tab("Full Decision")
        self._ai_txt_kronos     = _make_report_tab("Kronos Forecast")
        self._bind_ai_wheel(self._ai_inner)

    def _ai_set_text(self, widget, text: str):
        """Thread-safe update of a read-only ScrolledText widget."""
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _run_ai_analysis(self):
        """Start multi-agent LLM analysis in background thread."""
        ticker = self._ai_ticker_var.get().strip().upper()
        if not ticker:
            messagebox.showwarning("AI Analyst", "Please enter a ticker symbol.")
            return

        provider = self._ai_provider_var.get()
        thinking = self._ai_thinking_var.get()
        analysts = []
        if self._ai_market_var.get(): analysts.append("market")
        if self._ai_news_var.get():   analysts.append("news")
        if self._ai_fund_var.get():   analysts.append("fundamentals")
        if self._ai_social_var.get(): analysts.append("social")

        # Local mode needs no API key
        _is_local = provider == "local (no API)"
        resolved_key = ""
        if not _is_local:
            # Resolve API key: inline field takes priority, then env var
            _env_vars = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY"}
            _env_var = _env_vars.get(provider, "OPENROUTER_API_KEY")
            inline_key = self._ai_apikey_var.get().strip()
            resolved_key = inline_key or os.environ.get(_env_var, "")
            if not resolved_key:
                self._ai_status_lbl.configure(
                    text=f"No API key — enter it above or set {_env_var} in your environment.", fg=RED_C)
                messagebox.showwarning(
                    "AI Analyst — API Key Required",
                    f"No API key found for provider '{provider}'.\n\n"
                    f"Either paste your key into the API Key field above, or set the\n"
                    f"environment variable before launching:\n\n"
                    f"  Windows (PowerShell):  $env:{_env_var}=\"your-key\"\n"
                    f"  Linux/macOS:           export {_env_var}=your-key",
                )
                return

        self._ai_run_btn.configure(state="disabled", text="⏳  Analyzing…")
        self._ai_status_lbl.configure(text=f"Running {thinking} analysis for {ticker} via {provider}…", fg=DIM)
        self._ai_rating_lbl.configure(text="—", fg=ACCENT)
        self._ai_summary_lbl.configure(text="Analysis in progress…")

        def _worker():
            try:
                fetcher = _get_data_fetcher()
                price_df = fetcher.fetch_stock_data(ticker, period="2y")
                info     = fetcher.fetch_company_info(ticker)
                insider_df = fetcher.fetch_all_insider_data(ticker)
                news_items = []
                try:
                    news_items = fetcher.fetch_news(ticker, info.get("name", ticker))
                except Exception:
                    pass

                valuation_text = ""
                try:
                    val = run_valuation(ticker, info)
                    if val:
                        valuation_text = generate_valuation_report(val)
                except Exception:
                    pass

                if _is_local:
                    from local_analyst import run_local_analysis
                    result = run_local_analysis(
                        ticker=ticker, price_df=price_df, info=info,
                        news_items=news_items, insider_df=insider_df,
                        valuation_text=valuation_text,
                    )
                else:
                    from llm_clients import create_llm_client, default_provider_from_env
                    from trading_agents import TradingAgentSystem

                    # Map display names to provider + tier
                    _is_free = "(free)" in provider
                    resolved = provider.split(" (")[0] if "(" in provider else provider
                    resolved = resolved if resolved else default_provider_from_env()
                    tier_suffix = "_free" if _is_free else ""
                    quick = create_llm_client(resolved + tier_suffix, thinking="quick", api_key=resolved_key)
                    deep  = create_llm_client(resolved + tier_suffix, thinking="deep" if thinking == "deep" else "quick", api_key=resolved_key)
                    system = TradingAgentSystem(quick_llm=quick, deep_llm=deep)

                    result = system.analyze(
                        ticker=ticker, price_df=price_df, info=info,
                        insider_df=insider_df, news_items=news_items,
                        valuation_text=valuation_text, analysts=analysts,
                    )

                def _update():
                    rating = result.final_rating or "HOLD"
                    color = GREEN_C if "BUY" in rating else RED_C if "SELL" in rating else ACCENT
                    self._ai_rating_lbl.configure(text=rating, fg=color)
                    self._ai_summary_lbl.configure(
                        text=result.executive_summary or result.final_decision[:400] or "See Full Decision tab.",
                        fg=FG,
                    )
                    self._ai_set_text(self._ai_txt_market, result.market_report or "(not run)")
                    self._ai_set_text(self._ai_txt_news,   result.news_report   or "(not run)")
                    self._ai_set_text(self._ai_txt_fund,   result.fundamentals_report or "(not run)")
                    self._ai_set_text(self._ai_txt_social, result.social_report or "(not run)")
                    debate = f"BULL CASE:\n{result.bull_argument}\n\n{'─'*60}\n\nBEAR CASE:\n{result.bear_argument}\n\n{'─'*60}\n\nRESEARCH RECOMMENDATION:\n{result.research_recommendation}"
                    self._ai_set_text(self._ai_txt_debate, debate)
                    risk_text = "\n\n".join(
                        f"{k.upper()} VIEW:\n{v}" for k, v in (result.risk_debate or {}).items()
                    ) or "(not run)"
                    self._ai_set_text(self._ai_txt_risk, risk_text)
                    self._ai_set_text(self._ai_txt_full, result.final_decision or "(no decision)")
                    if result.error:
                        self._ai_status_lbl.configure(text=f"Error: {result.error}", fg=RED_C)
                    elif getattr(result, 'failed_analysts', []):
                        failed = ", ".join(result.failed_analysts)
                        self._ai_status_lbl.configure(
                            text=f"⚠ Partial analysis for {ticker} — failed: {failed}", fg="#FFA500")
                    else:
                        self._ai_status_lbl.configure(text=f"✓ Analysis complete for {ticker}", fg=GREEN_C)
                    self._ai_run_btn.configure(state="normal", text="▶  Run AI Analysis")

                self.after(0, _update)

            except Exception as exc:
                def _err():
                    self._ai_status_lbl.configure(text=f"Error: {exc}", fg=RED_C)
                    self._ai_run_btn.configure(state="normal", text="▶  Run AI Analysis")
                self.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    def _run_kronos_forecast(self):
        """Run Kronos OHLCV forecast and display results in the Kronos tab."""
        ticker = self._ai_ticker_var.get().strip().upper()
        if not ticker:
            messagebox.showwarning("Kronos Forecast", "Please enter a ticker symbol.")
            return

        from kronos_integration import is_kronos_available, kronos_status
        if not is_kronos_available():
            status = kronos_status()
            missing = [k for k, v in status.items() if v == "missing"]
            messagebox.showerror(
                "Kronos Not Available",
                f"Missing dependencies: {', '.join(missing)}\n\n"
                "Install with:\n  pip install torch einops huggingface_hub safetensors\n\n"
                "Note: PyTorch is ~3 GB.",
            )
            return

        self._kronos_btn.configure(state="disabled", text="⏳  Forecasting…")
        self._ai_status_lbl.configure(text=f"Running Kronos forecast for {ticker}…", fg=DIM)
        self._ai_set_text(self._ai_txt_kronos, "Forecasting… (first run downloads model weights ~500 MB)")
        self._ai_sub_nb.select(7)  # switch to Kronos tab

        def _worker():
            try:
                from kronos_integration import KronosForecaster
                fetcher = _get_data_fetcher()
                price_df = fetcher.fetch_stock_data(ticker, period="2y")
                forecaster = KronosForecaster(model_size="mini", sample_count=5)
                result = forecaster.predict_with_uncertainty(price_df, pred_len=10, n_paths=5)

                lines = [f"Kronos Foundation Model Forecast — {ticker}", "=" * 50, ""]
                lines.append(f"{'Date':<14} {'Mean Close':>12} {'Low (10%)':>12} {'High (90%)':>12}")
                lines.append("-" * 54)
                mean = result["mean"]
                lower = result["lower"]
                upper = result["upper"]
                for i in range(len(mean)):
                    date = str(mean.index[i].date())
                    mc = f"${mean['Close'].iloc[i]:.2f}"
                    lc = f"${lower['Close'].iloc[i]:.2f}"
                    uc = f"${upper['Close'].iloc[i]:.2f}"
                    lines.append(f"{date:<14} {mc:>12} {lc:>12} {uc:>12}")
                lines += ["", f"Model: Kronos-mini  |  Paths: {result['n_paths']}  |  Horizon: 10 days"]
                lines.append("Note: probabilistic forecast — not financial advice.")
                text = "\n".join(lines)

                def _update():
                    self._ai_set_text(self._ai_txt_kronos, text)
                    self._ai_status_lbl.configure(text=f"✓ Kronos forecast complete for {ticker}", fg=GREEN_C)
                    self._kronos_btn.configure(state="normal", text="◈  Kronos Forecast")
                self.after(0, _update)

            except Exception as exc:
                def _err():
                    self._ai_set_text(self._ai_txt_kronos, f"Kronos forecast failed:\n{exc}")
                    self._ai_status_lbl.configure(text=f"Kronos error: {exc}", fg=RED_C)
                    self._kronos_btn.configure(state="normal", text="◈  Kronos Forecast")
                self.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    # -- Movers tab -----------------------------------------------------------
    def _build_movers(self):
        """Build Movers tab: Daily Price Jumps screener + Top Movers panels."""
        self._movers_last_refresh = 0.0
        self._movers_gainers_data = []
        self._movers_losers_data  = []
        self._jumps_last_refresh  = 0.0
        self._jumps_data          = []
        self._jumps_sort_col      = "chg_pct"
        self._jumps_sort_asc      = False

        f = self._tab_movers
        sub_nb = ttk.Notebook(f)
        sub_nb.pack(fill="both", expand=True)
        self._movers_sub_nb = sub_nb

        tab_jumps  = tk.Frame(sub_nb, bg=BG)
        tab_movers = tk.Frame(sub_nb, bg=BG)
        sub_nb.add(tab_jumps,  text="  Daily Price Jumps  ")
        sub_nb.add(tab_movers, text="  Top Movers  ")

        # ── Daily Price Jumps ─────────────────────────────────────────
        jf = tab_jumps
        jhdr = tk.Frame(jf, bg=BG)
        jhdr.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(jhdr, text="Daily Price Jumps", font=FONT_H2, bg=BG, fg=ACCENT).pack(side="left")
        tk.Label(jhdr, text="  All US-listed stocks with big 1-day moves  (7000+ universe)",
                 font=FONT_SM, bg=BG, fg=DIM).pack(side="left")

        jctrl = tk.Frame(jf, bg=BG_CARD, pady=8)
        jctrl.pack(fill="x", padx=16, pady=(8, 4))

        tk.Label(jctrl, text="Min jump:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(10, 4))
        self._jumps_min_chg_var = tk.StringVar(value="15%")
        ttk.Combobox(jctrl, textvariable=self._jumps_min_chg_var,
            values=["5%", "10%", "15%", "25%", "50%", "100%"],
            state="readonly", width=6, font=FONT_SM).pack(side="left", padx=(0, 12))

        tk.Label(jctrl, text="Price:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        self._jumps_min_price_var = tk.StringVar(value="$0.10")
        ttk.Combobox(jctrl, textvariable=self._jumps_min_price_var,
            values=["$0.01", "$0.10", "$1", "$5"],
            state="readonly", width=6, font=FONT_SM).pack(side="left", padx=(0, 4))
        tk.Label(jctrl, text="to", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        self._jumps_max_price_var = tk.StringVar(value="$35")
        ttk.Combobox(jctrl, textvariable=self._jumps_max_price_var,
            values=["$5", "$10", "$20", "$35", "$50", "$100", "Any"],
            state="readonly", width=6, font=FONT_SM).pack(side="left", padx=(0, 12))

        self._jumps_scan_btn = tk.Button(jctrl, text="Scan Market",
            font=("Segoe UI", 10, "bold"), bg=ACCENT, fg="#000",
            activebackground="#00b894", relief="flat", padx=14, pady=3,
            cursor="hand2", command=self._run_price_jumps_scan)
        self._jumps_scan_btn.pack(side="left", padx=(0, 12))

        self._jumps_status_lbl = tk.Label(jctrl,
            text="Click Scan Market to find today's big movers",
            font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._jumps_status_lbl.pack(side="left", padx=(4, 0))

        tk.Label(jctrl, text="Sector:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(16, 4))
        self._jumps_sector_var = tk.StringVar(value="All")
        self._jumps_sector_cb = ttk.Combobox(jctrl, textvariable=self._jumps_sector_var,
            values=["All"], state="readonly", width=18, font=FONT_SM)
        self._jumps_sector_cb.pack(side="left", padx=(0, 8))
        self._jumps_sector_cb.bind("<<ComboboxSelected>>", lambda e: self._jumps_apply_filter())

        jframe = tk.Frame(jf, bg=BG)
        jframe.pack(fill="both", expand=True, padx=16, pady=(8, 16))

        jcols = ("ticker", "company", "price", "chg_pct", "volume", "sector", "alert")
        jlabels = {"ticker": "Ticker", "company": "Company", "price": "Price",
                   "chg_pct": "% Change", "volume": "Volume", "sector": "Sector", "alert": "Alert"}
        jwidths = {"ticker": 70, "company": 200, "price": 75,
                   "chg_pct": 85, "volume": 90, "sector": 160, "alert": 80}

        style = ttk.Style()
        style.configure("Jumps.Treeview", background=BG_CARD, foreground=FG,
                         fieldbackground=BG_CARD, rowheight=26, font=FONT_SM)
        style.configure("Jumps.Treeview.Heading", background=BG_SECTION, foreground=ACCENT,
                         font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Jumps.Treeview", background=[("selected", BG_CARD_ALT)])

        self._jumps_tv = ttk.Treeview(jframe, columns=jcols, show="headings",
                                       style="Jumps.Treeview", selectmode="browse")
        for c in jcols:
            self._jumps_tv.heading(c, text=jlabels[c],
                command=lambda _c=c: self._jumps_sort_by(_c))
            self._jumps_tv.column(c, width=jwidths[c],
                anchor="w" if c in ("company", "sector") else "center",
                stretch=(c in ("company", "sector")))
        jsb = ttk.Scrollbar(jframe, orient="vertical", command=self._jumps_tv.yview)
        self._jumps_tv.configure(yscrollcommand=jsb.set)
        self._jumps_tv.pack(side="left", fill="both", expand=True)
        jsb.pack(side="right", fill="y")

        self._jumps_tv.tag_configure("norm", foreground=GREEN_C)
        self._jumps_tv.tag_configure("big",  foreground="#ff9f43")
        self._jumps_tv.tag_configure("huge", foreground="#ff4757")

        def _on_jump_click(event):
            sel = self._jumps_tv.selection()
            if not sel:
                return
            ticker = self._jumps_tv.set(sel[0], "ticker")
            if ticker and hasattr(self, "_ticker_var"):
                self._ticker_var.set(ticker)
                self._nb.select(self._tab_dash)
                self._run_analysis()
        self._jumps_tv.bind("<<TreeviewSelect>>", _on_jump_click)

        # ── Top Movers ────────────────────────────────────────────────
        mf = tab_movers
        mhdr = tk.Frame(mf, bg=BG)
        mhdr.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(mhdr, text="Top Movers", font=FONT_H2, bg=BG, fg=ACCENT).pack(side="left")

        ctrl = tk.Frame(mf, bg=BG_CARD, pady=8)
        ctrl.pack(fill="x", padx=16, pady=(8, 4))
        tk.Label(ctrl, text="Universe:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(10, 4))
        self._movers_universe_var = tk.StringVar(value="S&P 500 Large Cap")
        ttk.Combobox(ctrl, textvariable=self._movers_universe_var,
            values=["S&P 500 Large Cap", "Small/Mid Cap", "Watchlist"],
            state="readonly", width=20, font=FONT_SM).pack(side="left", padx=(0, 12))
        tk.Label(ctrl, text="Show top:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        self._movers_top_n_var = tk.StringVar(value="10")
        ttk.Combobox(ctrl, textvariable=self._movers_top_n_var,
            values=["5", "10", "15", "20"],
            state="readonly", width=5, font=FONT_SM).pack(side="left", padx=(0, 12))
        tk.Label(ctrl, text="Max price:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        self._movers_max_price_var = tk.StringVar(value="Any")
        ttk.Combobox(ctrl, textvariable=self._movers_max_price_var,
            values=["Any", "$5", "$10", "$20", "$50"],
            state="readonly", width=6, font=FONT_SM).pack(side="left", padx=(0, 12))
        self._movers_refresh_btn = tk.Button(ctrl, text="Refresh",
            font=("Segoe UI", 10, "bold"), bg=ACCENT, fg="#000",
            activebackground="#00b894", relief="flat", padx=12, pady=3,
            cursor="hand2", command=self._refresh_movers)
        self._movers_refresh_btn.pack(side="left", padx=(0, 12))
        self._movers_status_lbl = tk.Label(ctrl,
            text="Click Refresh to load today's movers",
            font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._movers_status_lbl.pack(side="left", padx=(4, 0))

        tk.Label(ctrl, text="Sector:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(16, 4))
        self._movers_sector_var = tk.StringVar(value="All")
        self._movers_sector_cb = ttk.Combobox(ctrl, textvariable=self._movers_sector_var,
            values=["All"], state="readonly", width=18, font=FONT_SM)
        self._movers_sector_cb.pack(side="left", padx=(0, 8))
        self._movers_sector_cb.bind("<<ComboboxSelected>>", lambda e: self._movers_apply_filter())

        tables = tk.Frame(mf, bg=BG)
        tables.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        tables.columnconfigure(0, weight=1)
        tables.columnconfigure(1, weight=1)

        cols = ("ticker", "company", "price", "chg_pct", "volume", "alert")
        col_labels = {"ticker": "Ticker", "company": "Company",
                      "price": "Price", "chg_pct": "% Change", "volume": "Volume", "alert": "Alert"}
        col_widths  = {"ticker": 70, "company": 160, "price": 80, "chg_pct": 80, "volume": 90, "alert": 80}

        style2 = ttk.Style()
        style2.configure("Movers.Treeview", background=BG_CARD, foreground=FG,
                          fieldbackground=BG_CARD, rowheight=26, font=FONT_SM)
        style2.configure("Movers.Treeview.Heading", background=BG_SECTION, foreground=ACCENT,
                          font=("Segoe UI", 9, "bold"), relief="flat")
        style2.map("Movers.Treeview", background=[("selected", BG_CARD_ALT)])

        def _make_table(parent, title, title_color, col):
            frame = tk.Frame(parent, bg=BG)
            frame.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
            tk.Label(frame, text=title, font=FONT_H3, bg=BG, fg=title_color).pack(anchor="w", pady=(0, 6))
            tv = ttk.Treeview(frame, columns=cols, show="headings",
                               style="Movers.Treeview", selectmode="browse")
            for c in cols:
                tv.heading(c, text=col_labels[c])
                tv.column(c, width=col_widths[c],
                    anchor="w" if c == "company" else "center",
                    stretch=(c == "company"))
            sb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
            tv.configure(yscrollcommand=sb.set)
            tv.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            return tv

        self._movers_gainers_tv = _make_table(tables, "Top Gainers", GREEN_C, 0)
        self._movers_losers_tv  = _make_table(tables, "Top Losers",  RED_C,   1)
        self._movers_gainers_tv.tag_configure("gainer", foreground=GREEN_C)
        self._movers_losers_tv.tag_configure("loser",   foreground=RED_C)

        def _on_row_click(tv):
            def _handler(event):
                sel = tv.selection()
                if not sel:
                    return
                ticker = tv.set(sel[0], "ticker")
                if ticker and hasattr(self, "_ticker_var"):
                    self._ticker_var.set(ticker)
                    self._nb.select(self._tab_dash)
            return _handler

        self._movers_gainers_tv.bind("<<TreeviewSelect>>", _on_row_click(self._movers_gainers_tv))
        self._movers_losers_tv.bind( "<<TreeviewSelect>>", _on_row_click(self._movers_losers_tv))
        self._nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _run_price_jumps_scan(self):
        import time
        self._jumps_scan_btn.configure(state="disabled", text="Scanning...")
        self._jumps_status_lbl.configure(text="Fetching 7000+ stocks from NASDAQ...", fg=DIM)
        min_chg   = float(self._jumps_min_chg_var.get().replace("%", ""))
        min_price = float(self._jumps_min_price_var.get().replace("$", ""))
        max_p_str = self._jumps_max_price_var.get().replace("$", "")
        max_price = float(max_p_str) if max_p_str != "Any" else 999999.0

        def _worker():
            results, err = _fetch_price_jumps(min_chg, min_price, max_price)
            def _update():
                self._jumps_scan_btn.configure(state="normal", text="Scan Market")
                if err:
                    self._jumps_status_lbl.configure(text="Error: " + err, fg=RED_C)
                    return
                self._jumps_data = results
                self._jumps_last_refresh = time.time()
                self._jumps_status_lbl.configure(
                    text="{} stocks found  |  {}".format(len(results), time.strftime("%H:%M:%S")), fg=DIM)
                sectors = sorted({r.get("sector", "") for r in results if r.get("sector")})
                self._jumps_sector_cb["values"] = ["All"] + sectors
                self._jumps_sector_var.set("All")
                self._jumps_populate(results)
            self.after(0, _update)
        threading.Thread(target=_worker, daemon=True).start()

    def _jumps_populate(self, rows):
        def _fp(v):
            try: return "${:.2f}".format(float(v))
            except: return "n/a"
        def _fc(v):
            try: return "{:+.2f}%".format(float(v))
            except: return "n/a"
        def _fv(v):
            try:
                n = int(v)
                if n >= 1_000_000: return "{:.1f}M".format(n/1e6)
                if n >= 1_000:     return "{:.0f}K".format(n/1e3)
                return str(n)
            except: return "n/a"

        self._jumps_tv.delete(*self._jumps_tv.get_children())
        for r in rows:
            pct = r.get("chg_pct", 0)
            tag = "huge" if pct >= 100 else "big" if pct >= 50 else "norm"
            badge = "⚡⚡⚡ HUGE" if pct >= 100 else "⚡⚡ BIG" if pct >= 50 else "⚡ JUMP"
            self._jumps_tv.insert("", "end", tags=(tag,), values=(
                r["ticker"], r.get("company",""), _fp(r.get("price")),
                _fc(pct), _fv(r.get("volume")), r.get("sector",""), badge,
            ))

    def _jumps_sort_by(self, col):
        if self._jumps_sort_col == col:
            self._jumps_sort_asc = not self._jumps_sort_asc
        else:
            self._jumps_sort_col = col
            self._jumps_sort_asc = False
        numeric = {"price", "chg_pct", "volume"}
        def _k(r):
            v = r.get(col, "")
            if col in numeric:
                try: return float(v)
                except: return 0.0
            return str(v).lower()
        self._jumps_data.sort(key=_k, reverse=not self._jumps_sort_asc)
        self._jumps_apply_filter()

    def _movers_apply_filter(self):
        """Filter the Top Movers tables by the selected sector."""
        sel = self._movers_sector_var.get()
        gainers = getattr(self, "_movers_gainers_data", [])
        losers = getattr(self, "_movers_losers_data", [])
        if sel != "All":
            gainers = [r for r in gainers if r.get("sector", "") == sel]
            losers = [r for r in losers if r.get("sector", "") == sel]
        for tv, rows, tag in (
            (self._movers_gainers_tv, gainers, "gainer"),
            (self._movers_losers_tv, losers, "loser"),
        ):
            tv.delete(*tv.get_children())
            for r in rows:
                pct = r.get("chg_pct", 0)
                badge = "⚡ JUMP" if abs(pct) >= PRICE_JUMP_THRESHOLD_PCT else ""
                try:
                    pct_str = "{:+.2f}%".format(float(pct))
                except (TypeError, ValueError):
                    pct_str = "n/a"
                try:
                    price_str = "${:.2f}".format(float(r.get("price", 0)))
                except (TypeError, ValueError):
                    price_str = "n/a"
                try:
                    n = int(r.get("volume", 0))
                    vol_str = "{:.1f}M".format(n/1e6) if n >= 1_000_000 else "{:.0f}K".format(n/1e3) if n >= 1_000 else str(n)
                except (TypeError, ValueError):
                    vol_str = "n/a"
                tv.insert("", "end", tags=(tag,), values=(
                    r["ticker"], r.get("company", ""), price_str, pct_str, vol_str, badge,
                ))

    def _jumps_apply_filter(self):
        """Filter the price jumps table by the selected sector."""
        sel = self._jumps_sector_var.get()
        if sel == "All":
            filtered = self._jumps_data
        else:
            filtered = [r for r in self._jumps_data if r.get("sector", "") == sel]
        self._jumps_populate(filtered)

    def _on_tab_changed(self, event=None):
        import time
        try:
            if str(self._nb.select()) == str(self._tab_movers):
                if time.time() - self._movers_last_refresh > 300:
                    self._refresh_movers()
            elif str(self._nb.select()) == str(self._tab_chat):
                self._chat_update_context_label()
        except Exception:
            pass

    def _refresh_movers(self):
        import time
        self._movers_refresh_btn.configure(state="disabled", text="Loading...")
        self._movers_status_lbl.configure(text="Fetching prices...", fg=DIM)
        universe = self._movers_universe_var.get()
        top_n = int(self._movers_top_n_var.get())
        price_str = self._movers_max_price_var.get()
        max_price = float(price_str.replace("$", "")) if price_str != "Any" else None

        def _worker():
            gainers, losers, err = _fetch_movers(universe, top_n, max_price)

            def _update():
                self._movers_refresh_btn.configure(state="normal", text="Refresh")
                if err:
                    self._movers_status_lbl.configure(text="Error: " + err, fg=RED_C)
                    return
                ts = time.strftime("%H:%M:%S")
                count = len(gainers) + len(losers)
                self._movers_status_lbl.configure(
                    text="Last updated: " + ts + "  (" + str(count) + " stocks)", fg=DIM
                )
                self._movers_last_refresh = time.time()
                self._movers_gainers_data = gainers
                self._movers_losers_data = losers
                all_movers = gainers + losers
                sectors = sorted({r.get("sector", "") for r in all_movers if r.get("sector")})
                self._movers_sector_cb["values"] = ["All"] + sectors
                self._movers_sector_var.set("All")

                def _fmt_pct(v):
                    try:
                        return "{:+.2f}%".format(float(v))
                    except (TypeError, ValueError):
                        return "n/a"

                def _fmt_price(v):
                    try:
                        return "${:.2f}".format(float(v))
                    except (TypeError, ValueError):
                        return "n/a"

                def _fmt_vol(v):
                    try:
                        n = int(v)
                        if n >= 1_000_000:
                            return "{:.1f}M".format(n / 1_000_000)
                        if n >= 1_000:
                            return "{:.0f}K".format(n / 1_000)
                        return str(n)
                    except (TypeError, ValueError):
                        return "n/a"

                for tv, rows, tag in (
                    (self._movers_gainers_tv, gainers, "gainer"),
                    (self._movers_losers_tv, losers, "loser"),
                ):
                    tv.delete(*tv.get_children())
                    for r in rows:
                        pct = r.get("chg_pct", 0)
                        badge = "⚡ JUMP" if abs(pct) >= PRICE_JUMP_THRESHOLD_PCT else ""
                        tv.insert("", "end", tags=(tag,), values=(
                            r["ticker"],
                            r.get("company", ""),
                            _fmt_price(r.get("price")),
                            _fmt_pct(pct),
                            _fmt_vol(r.get("volume")),
                            badge,
                        ))

            self.after(0, _update)

        threading.Thread(target=_worker, daemon=True).start()

    # GICS sectors only — sub-sectors/industries appear in results automatically
    _SECTOR_BUTTONS = [
        ("All Sectors",            "trending"),
        ("Technology",             "Technology"),
        ("Financials",             "Financials"),
        ("Healthcare",             "Healthcare"),
        ("Industrials",            "Industrials"),
        ("Energy",                 "Energy"),
        ("Consumer Discretionary", "Consumer Discretionary"),
        ("Consumer Staples",       "Consumer Staples"),
        ("Materials",              "Materials"),
        ("Real Estate",            "Real Estate"),
        ("Utilities",              "Utilities"),
        ("Communication Services", "Communication Services"),
    ]

    # Maps each sector key → list of (sub-sector name, ETF symbol)
    # Used by _industry_search_worker when a specific sector is selected
    _SECTOR_TO_ETFS = {
        "Technology": [
            ("Semiconductors",    "SOXX"),
            ("AI & Robotics",     "BOTZ"),
            ("Cloud Computing",   "SKYY"),
            ("Cybersecurity",     "CIBR"),
            ("Software",          "IGV"),
        ],
        "Financials": [
            ("Banking",           "KBE"),
            ("Fintech",           "FINX"),
            ("Insurance",         "KIE"),
            ("Brokers & Dealers", "IAI"),
        ],
        "Healthcare": [
            ("Biotech",           "XBI"),
            ("Pharmaceuticals",   "XPH"),
            ("Medical Devices",   "IHI"),
            ("Health Services",   "IHF"),
        ],
        "Industrials": [
            ("Defense",           "ITA"),
            ("Aerospace",         "PPA"),
            ("Infrastructure",    "PAVE"),
            ("Transport",         "IYT"),
        ],
        "Energy": [
            ("Oil & Gas",         "XLE"),
            ("Clean Energy",      "ICLN"),
            ("Solar",             "TAN"),
            ("Nuclear",           "NLR"),
        ],
        "Consumer Discretionary": [
            ("E-Commerce",        "IBUY"),
            ("Retail",            "XRT"),
            ("Autos & EVs",       "DRIV"),
            ("Gaming",            "HERO"),
        ],
        "Consumer Staples": [
            ("Food & Beverage",   "PBJ"),
            ("Household Products","EXI"),
        ],
        "Materials": [
            ("Gold & Metals",     "GDX"),
            ("Mining",            "PICK"),
            ("Lithium",           "LIT"),
            ("Steel",             "SLX"),
        ],
        "Real Estate": [
            ("REITs",             "VNQ"),
            ("Commercial RE",     "REM"),
        ],
        "Utilities": [
            ("Utilities",         "XLU"),
            ("Water",             "PHO"),
        ],
        "Communication Services": [
            ("Streaming & Media", "COMM"),
            ("Telecom 5G",        "FIVG"),
            ("Social Media",      "SOCL"),
        ],
    }

    def _build_industry_search(self):
        """Build the Sector Search tab."""
        f = self._tab_industry

        # ── Header ───────────────────────────────────────────────────
        hdr_frame = tk.Frame(f, bg=BG)
        hdr_frame.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(hdr_frame, text="Sector Search", font=FONT_H2, bg=BG, fg=ACCENT).pack(side="left")
        tk.Label(hdr_frame, text="  Find the hottest stocks in any sector, ranked by 1-day performance",
                 font=FONT_SM, bg=BG, fg=DIM).pack(side="left")

        # ── Search bar ────────────────────────────────────────────────
        _, search_card = _make_card(f, title=None, padx=14, pady=10, margin_x=12, margin_y=(10, 4))
        search_row = tk.Frame(search_card, bg=BG_CARD)
        search_row.pack(fill="x")
        self._sector_search_var = tk.StringVar()
        search_entry = tk.Entry(search_row, textvariable=self._sector_search_var,
            font=FONT, bg=BG_SECTION, fg=FG, insertbackground=FG,
            relief="flat", bd=4, width=40)
        search_entry.pack(side="left", padx=(0, 8))
        search_entry.bind("<Return>", lambda e: self._sector_query_run())
        self._sector_search_btn = tk.Button(search_row, text="Search",
            font=("Segoe UI", 10, "bold"), bg=ACCENT, fg="#000",
            activebackground="#00b894", relief="flat", padx=14, pady=3,
            cursor="hand2", command=self._sector_query_run)
        self._sector_search_btn.pack(side="left", padx=(0, 8))
        tk.Button(search_row, text="Clear", font=FONT_SM,
            bg=BG_SECTION, fg=DIM, activebackground=BG_CARD_BORDER,
            relief="flat", padx=10, pady=3, cursor="hand2",
            command=self._sector_search_clear).pack(side="left", padx=(0, 12))
        tk.Label(search_row,
            text='Try: "weed stocks"  "quantum computing"  "defense"  "solar energy"',
            font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")

        # ── Sector button grid ────────────────────────────────────────
        _, btn_card = _make_card(f, title=None, padx=14, pady=10, margin_x=12, margin_y=(0, 6))
        self._sector_btn_refs = {}
        row_frame = None
        per_row = 6
        for i, (label, key) in enumerate(self._SECTOR_BUTTONS):
            if i % per_row == 0:
                row_frame = tk.Frame(btn_card, bg=BG_CARD)
                row_frame.pack(fill="x", pady=(0, 6))
            btn = tk.Button(
                row_frame, text=label, font=FONT_SM,
                bg=BG_SECTION, fg=ACCENT, activebackground=BG_CARD_BORDER,
                relief="flat", padx=12, pady=5, cursor="hand2",
                command=lambda k=key, lbl=label: self._sector_search_run(k, lbl),
            )
            btn.pack(side="left", padx=(0, 6))
            self._sector_btn_refs[key] = btn

        # ── Status bar ───────────────────────────────────────────────
        status_frame = tk.Frame(f, bg=BG_CARD, pady=4)
        status_frame.pack(fill="x", padx=12, pady=(0, 4))
        self._industry_status_lbl = tk.Label(
            status_frame,
            text="Select a sector above to see the hottest stocks right now.",
            font=FONT_SM, bg=BG_CARD, fg=DIM,
        )
        self._industry_status_lbl.pack(side="left", padx=(8, 0))

        # ── Results treeview ─────────────────────────────────────────
        tree_outer = tk.Frame(f, bg=BG)
        tree_outer.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        style = ttk.Style()
        style.configure("Sector.Treeview", background=BG_CARD, foreground=FG,
                        fieldbackground=BG_CARD, rowheight=28, font=FONT_SM)
        style.configure("Sector.Treeview.Heading", background=BG_SECTION, foreground=ACCENT,
                        font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Sector.Treeview", background=[("selected", BG_CARD_ALT)])

        sec_cols = ("rank", "ticker", "price", "chg_pct", "volume", "sector", "alert")
        self._sector_tree = ttk.Treeview(
            tree_outer, columns=sec_cols, show="headings",
            style="Sector.Treeview", selectmode="browse",
        )
        sec_labels = {"rank": "#", "ticker": "Ticker", "price": "Price",
                      "chg_pct": "1d Change", "volume": "Volume",
                      "sector": "Sector / Theme", "alert": "Alert"}
        sec_widths = {"rank": 40, "ticker": 80, "price": 90,
                      "chg_pct": 90, "volume": 90,
                      "sector": 200, "alert": 90}
        sec_anchor = {"rank": "center", "ticker": "center", "price": "e",
                      "chg_pct": "e", "volume": "e", "sector": "w", "alert": "center"}
        for c in sec_cols:
            self._sector_tree.heading(c, text=sec_labels[c])
            self._sector_tree.column(c, width=sec_widths[c], anchor=sec_anchor[c],
                                     stretch=(c == "sector"))

        self._sector_tree.tag_configure("bull",      foreground=GREEN_C)
        self._sector_tree.tag_configure("bear",      foreground=RED_C)
        self._sector_tree.tag_configure("flat",      foreground=FG)
        self._sector_tree.tag_configure("jump",      foreground="#ffd700", background="#2d1a00")

        vsb = ttk.Scrollbar(tree_outer, orient="vertical", command=self._sector_tree.yview)
        self._sector_tree.configure(yscrollcommand=vsb.set)
        self._sector_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        tk.Label(f, text="Double-click a row to open full analysis on the Overview tab.",
                 font=FONT_XS, bg=BG, fg=DIM).pack(anchor="w", padx=14, pady=(0, 6))

        def _on_double(event):
            sel = self._sector_tree.selection()
            if not sel:
                return
            ticker = self._sector_tree.set(sel[0], "ticker")
            if ticker:
                self._nb.select(self._tab_dash)
                self._ticker_var.set(ticker)
                self._run_analysis()

        self._sector_tree.bind("<Double-1>", _on_double)

        # ── State ────────────────────────────────────────────────────
        self._industry_query_var = tk.StringVar()   # kept for compat with _run_industry_search
        self._industry_results_frame = tree_outer   # kept for compat

        # Auto-load all sectors on first open
        self.after(200, lambda: self._sector_search_run("trending", "All Sectors"))

    def _sector_search_run(self, sector_key: str, label: str):
        """Called when user clicks a sector button. Fetches hot stocks for that sector."""
        self._active_sector_key = sector_key
        self._active_sector_label = label
        # Highlight active button
        for k, b in self._sector_btn_refs.items():
            b.configure(bg=BG_SECTION, fg=ACCENT)
        if sector_key in self._sector_btn_refs:
            self._sector_btn_refs[sector_key].configure(bg=ACCENT, fg="#000")

        self._industry_status_lbl.configure(text=f"Loading {label}...", fg=ORANGE_C)
        self._sector_tree.delete(*self._sector_tree.get_children())
        self._industry_query_var.set(sector_key)

        threading.Thread(
            target=self._sector_search_worker,
            args=(sector_key,),
            daemon=True,
        ).start()

    def _sector_query_run(self):
        """Called when user hits Search or presses Enter in the search box."""
        query = self._sector_search_var.get().strip()
        if not query:
            return
        active_sector = getattr(self, "_active_sector_key", None)
        if active_sector == "trending":
            active_sector = None
        self._industry_status_lbl.configure(text=f'Searching "{query}"...', fg=ORANGE_C)
        self._sector_tree.delete(*self._sector_tree.get_children())
        threading.Thread(
            target=self._sector_query_worker,
            args=(query, active_sector),
            daemon=True,
        ).start()

    def _sector_query_worker(self, query: str, sector_filter):
        """Worker: search stocks by query, optionally scoped to a sector."""
        themes = google_style_stock_search(query)
        if not themes:
            self.after(0, lambda: self._industry_show_no_results(query))
            return
        if sector_filter:
            all_tickers = list({s["ticker"] for t in themes for s in (t.get("stocks") or [])})
            sector_map = {}
            def _get_sector(sym):
                try:
                    return sym, yf.Ticker(sym).info.get("sector", "") or ""
                except Exception:
                    return sym, ""
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                for sym, sec in ex.map(_get_sector, all_tickers):
                    sector_map[sym] = sec
            filtered = []
            for theme in themes:
                stocks = [s for s in (theme.get("stocks") or [])
                          if sector_map.get(s["ticker"], "").lower() == sector_filter.lower()]
                if stocks:
                    filtered.append({**theme, "stocks": stocks})
            themes = filtered
        if not themes:
            self.after(0, lambda: self._industry_show_no_results(query))
            return
        self.after(0, lambda: self._industry_show_results(themes, False))

    def _sector_search_clear(self):
        """Clear the search box and restore the active sector view."""
        self._sector_search_var.set("")
        active = getattr(self, "_active_sector_key", "trending")
        active_label = getattr(self, "_active_sector_label", "All Sectors")
        self._sector_search_run(active, active_label)

    def _sector_search_worker(self, sector_key: str):
        """Worker: fetch hot stocks for a specific GICS sector or all sectors."""
        import concurrent.futures as _cf

        if sector_key == "trending":
            etf_list = self._SECTOR_ETFS_FOR_TRENDING
        else:
            etf_list = self._SECTOR_TO_ETFS.get(sector_key, [])
            if not etf_list:
                self.after(0, lambda: self._industry_show_no_results(sector_key))
                return

        # Fetch ETF prices for ranking
        etf_symbols = [sym for _, sym in etf_list]
        with _cf.ThreadPoolExecutor(max_workers=10) as ex:
            etf_prices = {sym: r for sym, r in zip(
                etf_symbols, ex.map(self._fetch_ticker_price, etf_symbols))}

        # Sort sub-sectors by today's ETF performance (hottest first)
        sorted_etfs = sorted(
            etf_list,
            key=lambda x: -(etf_prices[x[1]].get("change_pct") or -999),
        )

        # Fetch holdings for each sub-sector ETF
        def fetch_one(item):
            name, sym = item
            holdings = self._get_etf_holdings(sym)
            return name, sym, holdings

        with _cf.ThreadPoolExecutor(max_workers=6) as ex:
            sector_holdings = list(ex.map(fetch_one, sorted_etfs))

        # Fetch prices for all unique holdings
        all_tickers = list({t for _, _, h in sector_holdings for t in h})
        price_map = {}
        if all_tickers:
            with _cf.ThreadPoolExecutor(max_workers=min(15, len(all_tickers))) as ex:
                price_map = {r["ticker"]: r for r in ex.map(self._fetch_ticker_price, all_tickers)}

        themes = []
        for name, sym, holdings in sector_holdings:
            chg = etf_prices[sym].get("change_pct")
            chg_str = (f"+{chg:.2f}%" if chg >= 0 else f"{chg:.2f}%") if chg is not None else ""
            label = f"{name}  ({sym}  {chg_str})" if chg_str else f"{name}  ({sym})"
            stocks = [price_map.get(t, {"ticker": t, "price": None, "change_pct": None})
                      for t in holdings]
            if stocks:
                themes.append({"name": label, "stocks": stocks})

        if not themes:
            self.after(0, lambda: self._industry_show_no_results(sector_key))
            return

        self.after(0, lambda: self._industry_show_results(themes, sector_key == "trending"))

    def _industry_quick_search(self, query: str):
        self._industry_query_var.set(query)
        self._run_industry_search()

    def _run_industry_search(self):
        query = (self._industry_query_var.get() or "").strip().lower()
        if not query:
            return
        self._industry_status_lbl.config(text="Fetching live prices...", fg=ORANGE_C)
        self._sector_tree.delete(*self._sector_tree.get_children())
        threading.Thread(
            target=self._industry_search_worker,
            args=(query,),
            daemon=True,
        ).start()

    # Sector ETFs used for "Trending Industries"
    _SECTOR_ETFS_FOR_TRENDING = [
        ("Technology",        "XLK"),
        ("Financials",        "XLF"),
        ("Healthcare",        "XLV"),
        ("Energy",            "XLE"),
        ("Consumer Discret.", "XLY"),
        ("Industrials",       "XLI"),
        ("Materials",         "XLB"),
        ("Real Estate",       "XLRE"),
        ("Utilities",         "XLU"),
        ("Consumer Staples",  "XLP"),
        ("Communication",     "XLC"),
        ("Semiconductors",    "SOXX"),
        ("Cybersecurity",     "CIBR"),
        ("AI & Robotics",     "BOTZ"),
        ("Clean Energy",      "ICLN"),
        ("Biotech",           "XBI"),
        ("Defense",           "ITA"),
        ("Cloud Computing",   "SKYY"),
        ("Fintech",           "FINX"),
        ("E-Commerce",        "IBUY"),
    ]

    # Maps colloquial/slang terms to short Yahoo Finance-friendly search queries
    _QUERY_ALIASES = {
        # Cannabis / marijuana
        "weed":         "cannabis ETF",
        "marijuana":    "cannabis ETF",
        "cannabis":     "cannabis ETF",
        "pot":          "cannabis ETF",
        "420":          "cannabis ETF",
        "hemp":         "cannabis ETF",
        # Defense / military
        "war":          "defense ETF",
        "military":     "defense ETF",
        "weapons":      "defense ETF",
        "army":         "defense ETF",
        "navy":         "defense ETF",
        "guns":         "firearms ETF",
        "firearms":     "firearms ETF",
        "ammo":         "firearms ETF",
        # Space
        "moon":         "space ETF",
        "rockets":      "space ETF",
        "nasa":         "space ETF",
        # Crypto / bitcoin
        "bitcoin":      "cryptocurrency ETF",
        "crypto":       "cryptocurrency ETF",
        "btc":          "cryptocurrency ETF",
        "ethereum":     "cryptocurrency ETF",
        "web3":         "blockchain ETF",
        "nft":          "blockchain ETF",
        # AI / tech
        "robots":           "robotics ETF",
        "ai":               "artificial intelligence ETF",
        "chatgpt":          "artificial intelligence ETF",
        "llm":              "artificial intelligence ETF",
        "genai":            "artificial intelligence ETF",
        "machine learning": "artificial intelligence ETF",
        "deep learning":    "artificial intelligence ETF",
        "self driving":     "autonomous vehicles ETF",
        "self-driving":     "autonomous vehicles ETF",
        "drones":           "drone ETF",
        # Quantum computing
        "quantum":          "quantum computing ETF",
        "quantum computers":"quantum computing ETF",
        "quantum computer": "quantum computing ETF",
        "quantum computing":"quantum computing ETF",
        "qubit":            "quantum computing ETF",
        "qubits":           "quantum computing ETF",
        "quantum tech":     "quantum computing ETF",
        "quantum hardware": "quantum computing ETF",
        # Energy
        "solar":        "solar energy ETF",
        "wind":         "wind energy ETF",
        "oil":          "oil gas ETF",
        "gas":          "oil gas ETF",
        "fossil":       "oil gas ETF",
        "nuclear":      "nuclear energy ETF",
        "hydrogen":     "hydrogen ETF",
        "green":        "clean energy ETF",
        "clean energy": "clean energy ETF",
        # Finance
        "banks":        "banking ETF",
        "banking":      "banking ETF",
        "insurance":    "insurance ETF",
        "payments":     "fintech ETF",
        # Health / pharma
        "drugs":        "pharmaceutical ETF",
        "pharma":       "pharmaceutical ETF",
        "medicine":     "healthcare ETF",
        "cancer":       "oncology ETF",
        "weight loss":  "obesity pharmaceutical ETF",
        "ozempic":      "obesity pharmaceutical ETF",
        # Consumer
        "food":         "food beverage ETF",
        "drinks":       "beverage ETF",
        "alcohol":      "alcohol beverage ETF",
        "beer":         "alcohol beverage ETF",
        "coffee":       "beverage ETF",
        "retail":       "retail ETF",
        "shopping":     "retail ETF",
        "gaming":       "video games ETF",
        "games":        "video games ETF",
        "movies":       "entertainment ETF",
        "streaming":    "streaming ETF",
        "music":        "music ETF",
        # Materials / commodities
        "gold":         "gold ETF",
        "silver":       "silver ETF",
        "mining":       "mining ETF",
        "copper":       "copper ETF",
        "steel":        "steel ETF",
        "lithium":      "lithium ETF",
        "water":        "water ETF",
        "housing":      "real estate ETF",
        "construction": "infrastructure ETF",
        # Tech
        "chips":        "semiconductor ETF",
        "5g":           "5G ETF",
        "internet":     "internet ETF",
        "cloud":        "cloud computing ETF",
        "cybersecurity":"cybersecurity ETF",
        "hacking":      "cybersecurity ETF",
        "space":        "space ETF",
    }

    def _resolve_query(self, query: str) -> str:
        """Translate slang/colloquial terms to proper Yahoo Finance search queries."""
        q = query.strip().lower()
        # Remove filler words
        for filler in (" stocks", " shares", " industry", " sector", " companies",
                       " etf", " fund", " funds", " investing", " investment"):
            q = q.replace(filler, "")
        q = q.strip()
        # Check for exact alias match first
        if q in self._QUERY_ALIASES:
            return self._QUERY_ALIASES[q]
        # Check every alias key — if ANY word in the query matches any word in an alias key, use it
        q_words = set(q.split())
        for alias, replacement in self._QUERY_ALIASES.items():
            alias_words = set(alias.split())
            if alias_words & q_words:   # word-level intersection
                return replacement
        # No alias — append "ETF" so Yahoo Finance returns funds for this theme
        cleaned = query.strip()
        for filler in (" stocks", " shares", " industry", " sector", " companies",
                       " etf", " fund", " funds", " investing", " investment"):
            cleaned = cleaned.replace(filler, "")
        return cleaned.strip() + " ETF"

    def _yf_search_etfs(self, query: str) -> list:
        """Search Yahoo Finance for ETFs matching query. Returns list of (symbol, name)."""
        import requests

        us_exchanges = {
            "NMS", "NYQ", "NGM", "NCM", "PCX", "ASE", "BTS",
            "NAS", "NASDAQ", "NYSE", "ARCA", "OQX", "OQB", "PNK",
        }

        def _search(q):
            try:
                r = requests.get(
                    "https://query2.finance.yahoo.com/v1/finance/search",
                    params={"q": q, "quotesCount": 10, "newsCount": 0, "listsCount": 0},
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=8,
                )
                quotes = r.json().get("quotes", [])
                results = [
                    (qt["symbol"], qt.get("shortname") or qt.get("longname") or qt["symbol"], qt.get("quoteType"))
                    for qt in quotes
                    if qt.get("quoteType") in ("ETF", "EQUITY")
                    and qt.get("exchange") in us_exchanges
                    and "." not in qt.get("symbol", ".")
                ]
                # Prefer ETFs first
                results.sort(key=lambda x: 0 if x[2] == "ETF" else 1)
                return [(sym, name) for sym, name, _ in results[:6]]
            except Exception:
                return []

        results = _search(query)
        # If nothing found and query ends with "ETF", retry without it
        if not results and query.lower().endswith(" etf"):
            results = _search(query[:-4].strip())
        return results

    def _get_etf_holdings(self, symbol: str) -> list:
        """Return list of ticker strings from ETF top holdings. Falls back to empty list."""
        import yfinance as yf
        try:
            t = yf.Ticker(symbol)
            df = t.funds_data.top_holdings
            if df is not None and not df.empty:
                return list(df.index[:15])
        except Exception:
            pass
        return []

    def _fetch_ticker_price(self, ticker: str) -> dict:
        import yfinance as yf
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if hist is None or hist.empty:
                return {"ticker": ticker, "price": None, "change_pct": None}
            price = round(float(hist["Close"].iloc[-1]), 2)
            change_pct = None
            if len(hist) >= 2:
                prev = float(hist["Close"].iloc[-2])
                if prev > 0:
                    change_pct = round((price - prev) / prev * 100, 2)
            return {"ticker": ticker, "price": price, "change_pct": change_pct}
        except Exception:
            return {"ticker": ticker, "price": None, "change_pct": None}

    def _industry_search_worker(self, query: str):
        import concurrent.futures

        q = query.strip().lower()
        is_trending = not q or "trending" in q

        if is_trending:
            # Trending path: use sector ETFs ranked by today's performance
            themes = []
            etf_symbols = [sym for _, sym in self._SECTOR_ETFS_FOR_TRENDING]
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                etf_prices = {sym: r for sym, r in zip(
                    etf_symbols, ex.map(self._fetch_ticker_price, etf_symbols))}

            sorted_sectors = sorted(
                self._SECTOR_ETFS_FOR_TRENDING,
                key=lambda x: -(etf_prices[x[1]].get("change_pct") or -999),
            )

            def fetch_sector(item):
                name, sym = item
                holdings = self._get_etf_holdings(sym)
                return name, sym, holdings

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                sector_holdings = list(ex.map(fetch_sector, sorted_sectors))

            all_tickers = list({t for _, _, h in sector_holdings for t in h})
            price_map = {}
            if all_tickers:
                with concurrent.futures.ThreadPoolExecutor(
                        max_workers=min(15, len(all_tickers))) as ex:
                    price_map = {r["ticker"]: r
                                 for r in ex.map(self._fetch_ticker_price, all_tickers)}

            for name, sym, holdings in sector_holdings:
                chg = etf_prices[sym].get("change_pct")
                chg_str = (f"+{chg:.2f}%" if chg >= 0 else f"{chg:.2f}%") if chg is not None else ""
                label = f"{name}  ({sym} {chg_str})" if chg_str else f"{name}  ({sym})"
                stocks = [price_map.get(t, {"ticker": t, "name": t, "price": None, "change_pct": None})
                          for t in holdings]
                themes.append({"name": label, "stocks": stocks})

        else:
            # Google-style multi-signal search
            themes = google_style_stock_search(query)

        if not themes:
            self.after(0, lambda: self._industry_show_no_results(query))
            return

        self.after(0, lambda: self._industry_show_results(themes, is_trending))

    def _industry_show_no_results(self, query: str):
        self._industry_status_lbl.config(
            text=f'No results for "{query}". Try a different sector.',
            fg=RED_C,
        )

    def _industry_show_results(self, themes: list, is_trending: bool):
        total_stocks = sum(len(theme.get("stocks") or theme.get("tickers") or []) for theme in themes)
        label = (
            f"All sectors ranked by today's performance — {total_stocks} stocks — double-click to analyze."
            if is_trending
            else f"{len(themes)} sector group(s) found — {total_stocks} stocks — double-click to analyze."
        )
        self._industry_status_lbl.config(text=label, fg=DIM)

        tv = self._sector_tree
        tv.delete(*tv.get_children())

        rank = 0
        for theme in themes:
            name = theme["name"]
            stocks = theme.get("stocks") or theme.get("tickers") or []
            if not stocks:
                continue
            # Sort stocks within theme: hottest (highest 1d %) first
            stocks_sorted = sorted(
                stocks,
                key=lambda s: s.get("change_pct") if s.get("change_pct") is not None else -999,
                reverse=True,
            )
            for s in stocks_sorted:
                rank += 1
                ticker = s["ticker"]
                price = s.get("price")
                chg = s.get("change_pct")
                price_str = f"${price:.2f}" if price is not None else "—"
                chg_str = (f"+{chg:.2f}%" if chg >= 0 else f"{chg:.2f}%") if chg is not None else "—"
                is_jump = chg is not None and chg >= PRICE_JUMP_THRESHOLD_PCT
                badge = "⚡⚡⚡ HUGE" if (chg and chg >= 100) else "⚡⚡ BIG" if (chg and chg >= 50) else "⚡ JUMP" if is_jump else ""
                if is_jump:
                    tag = "jump"
                elif chg and chg > 0:
                    tag = "bull"
                elif chg and chg < 0:
                    tag = "bear"
                else:
                    tag = "flat"
                try:
                    n = int(s.get("volume") or 0)
                    vol_str = "{:.1f}M".format(n/1e6) if n >= 1_000_000 else "{:.0f}K".format(n/1e3) if n >= 1_000 else (str(n) if n > 0 else "—")
                except (TypeError, ValueError):
                    vol_str = "—"
                tv.insert("", "end", tags=(tag,), values=(
                    rank, ticker, price_str, chg_str, vol_str, name, badge,
                ))

    def _build_alerts_dialog(self):
        """Market-moving headlines — separate window (not a main tab)."""
        win = tk.Toplevel(self)
        win.title("Market news")
        win.geometry("920x640")
        win.configure(bg=BG)
        win.withdraw()
        win.protocol("WM_DELETE_WINDOW", lambda: win.withdraw())
        self._alerts_win = win
        f = tk.Frame(win, bg=BG)
        f.pack(fill="both", expand=True, padx=8, pady=8)
        self._news_feed_headlines: List[market_news.MarketHeadline] = []

        _, hdr = _make_card(f, title=None, border_color=ORANGE_C, padx=16, pady=10, margin_y=(8, 4))
        tk.Label(hdr, text="Market-Moving News", font=FONT_H2, bg=BG_CARD, fg=ORANGE_C).pack(side="left")
        tk.Label(hdr, text="Headlines that move the market — sorted by recency and relevance.",
                 font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(12, 0))
        self._news_refresh_btn = tk.Button(
            hdr, text="Refresh", font=FONT_SM, bg=ACCENT, fg="#000",
            relief="flat", padx=12, cursor="hand2", command=self._refresh_news_feed)
        self._news_refresh_btn.pack(side="right")

        # Recommendation card: invest / short / avoid based on headlines
        _, rec_card = _make_card(f, title="Based on current headlines", border_color=ACCENT, padx=16, pady=10, margin_y=(4, 8))
        self._news_recommendation_inner = tk.Frame(rec_card, bg=BG_CARD)
        self._news_recommendation_inner.pack(fill="x")
        tk.Label(
            self._news_recommendation_inner,
            text="Load headlines to see recommendations.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
        ).pack(anchor="w")

        # Scrollable area for loading skeleton / setup message / error / news cards
        _, scroll_card = _make_card(f, title=None, padx=0, pady=0, fill="both", expand=True, margin_x=12, margin_y=(4, 4))
        canvas = tk.Canvas(scroll_card, bg=BG_CARD, highlightthickness=0)
        vsb = ttk.Scrollbar(scroll_card, orient="vertical", command=canvas.yview)
        self._news_feed_inner = tk.Frame(canvas, bg=BG_CARD)
        self._news_feed_inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=self._news_feed_inner, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        def _on_canvas_configure(_):
            canvas.itemconfig(win_id, width=canvas.winfo_width())
        canvas.bind("<Configure>", _on_canvas_configure)

        self._show_news_feed_loading()
        self.after(400, lambda: threading.Thread(target=self._news_feed_worker, daemon=True).start())

    def _show_news_feed_loading(self):
        """Show loading skeleton in the news feed area."""
        for w in self._news_feed_inner.winfo_children():
            w.destroy()
        for _ in range(5):
            _, card = _make_card(self._news_feed_inner, title=None, padx=16, pady=12, margin_x=12, margin_y=(6, 6))
            tk.Label(card, text="Loading...", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")
            tk.Label(card, text="", font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800).pack(anchor="w", pady=(2, 0))

    def _show_news_feed_setup_message(self):
        """Show instructions when NEWS_API_KEY is not configured."""
        for w in self._news_feed_inner.winfo_children():
            w.destroy()
        _, card = _make_card(self._news_feed_inner, title=None, padx=16, pady=16, margin_x=12, margin_y=(12, 12))
        tk.Label(card, text="News API key not configured", font=FONT_H2, bg=BG_CARD, fg=ORANGE_C).pack(anchor="w")
        tk.Label(
            card,
            text="To show market-moving headlines, set your NewsAPI.org key in the environment:\n\n"
                 "  Windows (PowerShell):  $env:NEWS_API_KEY=\"your-api-key\"\n"
                 "  Linux/macOS:           export NEWS_API_KEY=your-api-key\n\n"
                 "Replace your-api-key with your key from https://newsapi.org/register\n"
                 "Then restart the app (or run it from the same terminal).",
            font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=700, justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def _show_news_feed_error(self, message: str):
        """Show error state (network/API limit) in the news feed area."""
        for w in self._news_feed_inner.winfo_children():
            w.destroy()
        _, card = _make_card(self._news_feed_inner, title=None, padx=16, pady=16, margin_x=12, margin_y=(12, 12))
        tk.Label(card, text="Could not load headlines", font=FONT_H2, bg=BG_CARD, fg=RED_C).pack(anchor="w")
        tk.Label(card, text=message, font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=700, justify="left").pack(anchor="w", pady=(8, 0))

    def _update_news_recommendation_ui(self, headlines: Optional[List[market_news.MarketHeadline]]):
        """Update the 'invest / short / avoid' card from current headlines."""
        inner = getattr(self, "_news_recommendation_inner", None)
        if not inner:
            return
        for w in inner.winfo_children():
            w.destroy()
        if not headlines:
            tk.Label(
                inner, text="Load headlines to see recommendations.",
                font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=850, justify="left",
            ).pack(anchor="w")
            return
        rec = market_news.get_news_based_recommendations(headlines)
        tk.Label(inner, text=rec.summary, font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=850, justify="left").pack(anchor="w")
        row = tk.Frame(inner, bg=BG_CARD)
        row.pack(fill="x", pady=(8, 0))
        if rec.consider_invest:
            tk.Label(row, text="\u2713 Consider invest: ", font=FONT_SM, bg=BG_CARD, fg=GREEN_C).pack(side="left")
            tk.Label(row, text=", ".join(rec.consider_invest), font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=800).pack(side="left")
        if rec.consider_short:
            r2 = tk.Frame(inner, bg=BG_CARD)
            r2.pack(fill="x", pady=(4, 0))
            tk.Label(r2, text="\u2717 Consider short: ", font=FONT_SM, bg=BG_CARD, fg=RED_C).pack(side="left")
            tk.Label(r2, text=", ".join(rec.consider_short), font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=800).pack(side="left")
        if rec.avoid:
            r3 = tk.Frame(inner, bg=BG_CARD)
            r3.pack(fill="x", pady=(4, 0))
            tk.Label(r3, text="\u26a0 Avoid / mixed: ", font=FONT_SM, bg=BG_CARD, fg=ORANGE_C).pack(side="left")
            tk.Label(r3, text=", ".join(rec.avoid), font=FONT_SM, bg=BG_CARD, fg=FG, wraplength=800).pack(side="left")

    def _update_news_feed_ui(self, headlines_or_error):
        """
        Update news feed area. headlines_or_error: None = no API key;
        list (possibly empty) = success; 'error: message' = failure.
        """
        if getattr(self, "_news_refresh_btn", None):
            self._news_refresh_btn.config(state="normal", text="Refresh")
        if headlines_or_error is None:
            self._show_news_feed_setup_message()
            self._update_news_recommendation_ui(None)
            return
        if isinstance(headlines_or_error, str) and headlines_or_error.startswith("error:"):
            self._show_news_feed_error(headlines_or_error[6:].strip())
            self._update_news_recommendation_ui(None)
            return
        headlines = headlines_or_error if isinstance(headlines_or_error, list) else []
        self._news_feed_headlines = headlines
        self._update_news_recommendation_ui(headlines)
        for w in self._news_feed_inner.winfo_children():
            w.destroy()
        if not headlines:
            _, card = _make_card(self._news_feed_inner, title=None, padx=16, pady=16, margin_x=12, margin_y=(12, 12))
            tk.Label(card, text="No headlines right now", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")
            return
        for h in headlines:
            if h.impact == "bearish":
                impact_display = "\U0001f534 Bearish"
                impact_fg = RED_C
            elif h.impact == "bullish":
                impact_display = "\U0001f7e2 Bullish"
                impact_fg = GREEN_C
            else:
                impact_display = "\U0001f7e1 Neutral"
                impact_fg = ORANGE_C
            time_ago = market_news._format_time_ago(h.published_at)
            _, card = _make_card(self._news_feed_inner, title=None, padx=16, pady=12, margin_x=12, margin_y=(6, 6))
            tk.Label(card, text=h.title, font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=FG, wraplength=800, justify="left").pack(anchor="w")
            tk.Label(card, text=h.summary, font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=800, justify="left").pack(anchor="w", pady=(4, 2))
            row1 = tk.Frame(card, bg=BG_CARD)
            row1.pack(fill="x", pady=(4, 0))
            tk.Label(row1, text=impact_display, font=FONT_SM, bg=BG_CARD, fg=impact_fg).pack(side="left")
            tk.Label(row1, text=f"  •  {h.tickers_sectors}  •  {time_ago}  •  {h.source}",
                     font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")
            url = h.url
            if url:
                link_btn = tk.Button(
                    card, text="Read Article →", font=FONT_SM, bg=BG_CARD, fg=ACCENT,
                    relief="flat", cursor="hand2", anchor="w",
                    command=(lambda u=url: webbrowser.open(u, new=2)))
                link_btn.pack(anchor="w", pady=(6, 0))

    def _refresh_news_feed(self):
        """Manually refresh the news feed."""
        if getattr(self, "_news_refresh_btn", None):
            self._news_refresh_btn.config(state="disabled", text="Loading...")
        self._show_news_feed_loading()
        threading.Thread(target=self._news_feed_worker, daemon=True).start()

    def _news_feed_worker(self):
        """Background: fetch market headlines and update UI."""
        err_msg = None
        try:
            result = market_news.fetch_market_headlines()
            if result is None:
                self.after(0, lambda: self._update_news_feed_ui(None))
                return
            self.after(0, lambda: self._update_news_feed_ui(result))
        except Exception as exc:
            logger.warning("News feed worker failed: %s", exc)
            err_msg = str(exc) or "Network or server error"
            self.after(0, lambda: self._update_news_feed_ui("error: " + err_msg))
        finally:
            if err_msg is None and getattr(self, "_news_refresh_btn", None):
                self.after(0, lambda: self._news_refresh_btn.config(state="normal", text="Refresh"))

    # ── Screener row interaction ─────────────────────────────────────
    @staticmethod
    def _screener_ticker_from_row_values(vals) -> str:
        """Parse plain ticker from screener tree row values (Ticker column may be '▲ AAPL')."""
        if not vals or len(vals) < 4:
            return ""
        ticker_cell = str(vals[3])
        if not ticker_cell.strip():
            return ""
        return ticker_cell.split(None, 1)[-1].strip().upper()

    def _screener_tree_context_menu(self, event):
        """Right-click (or Ctrl+click on macOS): select row under cursor and open watchlist/analyze menu."""
        tv = getattr(self, "_screen_tree", None)
        if not tv:
            return
        rid = tv.identify_row(event.y)
        if not rid:
            return
        if rid not in tv.selection():
            tv.selection_set(rid)
        try:
            tv.focus(rid)
        except tk.TclError:
            pass
        self._on_screener_select()
        menu = tk.Menu(self, tearoff=0, bg=BG_SECTION, fg=FG,
                       activebackground=ACCENT, activeforeground="#000")
        menu.add_command(
            label="Add selected row(s) to watchlist",
            command=self._watchlist_add_selected_screener,
        )
        menu.add_command(
            label="Analyze on Overview (first selected row)",
            command=self._analyze_selected_stock,
        )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                menu.grab_release()
            except tk.TclError:
                pass

    def _on_screener_select(self, event=None):
        """Click / selection change: show selection info (supports multi-select for batch watchlist add)."""
        sel = self._screen_tree.selection()
        if not sel:
            return
        tickers: List[str] = []
        for iid in sel:
            t = self._screener_ticker_from_row_values(self._screen_tree.item(iid, "values"))
            if t:
                tickers.append(t)
        if not tickers:
            return
        ticker = tickers[0]
        self._selected_screener_ticker = ticker

        vals = self._screen_tree.item(sel[0], "values")
        if len(vals) < 7:
            return
        signal = str(vals[1])
        price = str(vals[6])
        score = str(vals[12]) if len(vals) > 12 else ""
        company = str(vals[4]) if len(vals) > 4 else ""

        if len(sel) == 1:
            self._screen_sel_label.config(
                text=f"Selected:  {ticker}  {company}  {price}  Signal: {signal}  Score: {score}",
                fg=ACCENT,
            )
        else:
            preview = ", ".join(tickers[:5]) + ("…" if len(tickers) > 5 else "")
            self._screen_sel_label.config(
                text=f"{len(tickers)} selected: {preview}  — Add to watchlist adds all · Analyze uses {ticker}",
                fg=ACCENT,
            )

        # Show Analyze + Add to watchlist; show jump buttons only if already analyzed (first row ticker)
        self._sel_analyze_btn.pack(side="left", padx=2)
        self._sel_watchlist_btn.pack(side="left", padx=2)
        if self._analyzed_from_screener == ticker:
            for b in (self._sel_dash_btn, self._sel_details_btn):
                b.pack(side="left", padx=2)

    def _on_screener_double_click(self, event=None):
        """Double-click: immediately analyze the stock and jump to Overview."""
        sel = self._screen_tree.selection()
        if not sel:
            return
        ticker = self._screener_ticker_from_row_values(self._screen_tree.item(sel[0], "values"))
        if not ticker:
            return
        self._selected_screener_ticker = ticker
        self._analyze_selected_stock()

    def _analyze_selected_stock(self):
        """Run full analysis on the screener-selected stock and switch to Overview."""
        ticker = self._selected_screener_ticker
        if not ticker:
            return
        if getattr(self, "_analysis_in_progress", False):
            self._set_status(
                "Analysis already in progress — wait for it to finish before analyzing another symbol.")
            try:
                self._screen_sel_label.config(
                    text=f"Selected: {ticker}  |  Wait for current analysis to finish",
                    fg=ORANGE_C,
                )
            except tk.TclError:
                pass
            return

        # Store screener's fair value for this ticker so dashboard can show it if run_valuation fails
        self._screener_fair_value_cache = None
        for r in getattr(self, "_live_results", []) or []:
            if getattr(r, "ticker", "") == ticker and getattr(r, "fair_value", None) is not None:
                self._screener_fair_value_cache = (
                    ticker, r.fair_value, getattr(r, "last_price", 0) or 0,
                    getattr(r, "valuation_verdict", "N/A"))
                break

        # Set the ticker in the main entry box
        self._ticker_var.set(ticker)
        self._ticker = ticker

        # Update selection bar
        self._screen_sel_label.config(
            text=f"Analyzing {ticker}... (will switch to Overview when ready)",
            fg=ORANGE_C)

        # Run the full analysis (same as clicking "Search & Analyze")
        if not self._run_analysis():
            try:
                self._screen_sel_label.config(
                    text=f"Selected: {ticker}  |  Analysis busy — try again when current run finishes",
                    fg=ORANGE_C,
                )
            except tk.TclError:
                pass
            return

        # Mark that we want to jump to Overview when analysis completes
        self._jump_after_analysis = True
        self._analyzed_from_screener = ticker

    def _jump_to_tab(self, tab_index: int):
        """Switch tab: 0=Overview, 1=Screener."""
        try:
            self._nb.select(tab_index)
        except Exception:
            pass

    # ── Incremental screener refresh (auto-refresh only) ───────────────
    def _refresh_screener_results(self):
        """Lightweight re-scan: only re-scan tickers from the last results."""
        tickers = [r.ticker for r in self._live_results]
        if not tickers:
            return
        self._screener_running = True
        self._last_screener_start = time.time()
        threading.Thread(
            target=self._screener_worker, args=(tickers,), daemon=True).start()

    # ── Launch recommendations (top 20; background; 10 min refresh) ──
    def _schedule_launch_recommendations(self):
        if getattr(self, "_launch_rec_running", False):
            return
        threading.Thread(target=self._launch_recommendations_worker, daemon=True).start()

    def _manual_refresh_launch_recommendations(self):
        """Run a new recommendation scan immediately (cancels the next scheduled auto-refresh timer)."""
        if getattr(self, "_launch_rec_running", False):
            st = getattr(self, "_launch_rec_status", None)
            if st:
                st.config(
                    text="A recommendation scan is already running — wait for it to finish, then try Refresh again.",
                    fg=ORANGE_C,
                )
            return
        if self._launch_rec_after_id:
            try:
                self.after_cancel(self._launch_rec_after_id)
            except Exception:
                pass
            self._launch_rec_after_id = None
        threading.Thread(target=self._launch_recommendations_worker, daemon=True).start()

    def _launch_recommendations_worker(self):
        self._launch_rec_running = True
        self._launch_rec_gen += 1
        gen = self._launch_rec_gen

        def bump(msg):
            if getattr(self, "_launch_rec_status", None):
                self.after(0, lambda m=msg: self._launch_rec_status.config(text=m))

        bump("Scanning index subset for top picks… (may take a few minutes)")
        try:
            u = list(self._current_universe or [])
            k = min(LAUNCH_REC_POOL_SIZE, len(u))
            pool = random.sample(u, k) if k < len(u) else u[:k]
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(screen_single_stock, t) for t in pool]
                try:
                    for fut in concurrent.futures.as_completed(futs, timeout=720):
                        if gen != self._launch_rec_gen:
                            return
                        try:
                            r = fut.result(timeout=120)
                            if r and (r.asset_type or "stock") == "stock":
                                results.append(r)
                        except Exception:
                            pass
                except (concurrent.futures.TimeoutError, TimeoutError):
                    logger.warning("Launch recommendations: batch timeout, using partial results")
            results.sort(key=lambda x: (-(getattr(x, "tactical_score", 0) or 0), -_launch_pick_score(x)))
            top = results[:LAUNCH_REC_TOP_N]
            self.after(0, lambda: self._paint_launch_recommendations(top, gen))
        except Exception as exc:
            logger.warning("Launch recommendations: %s", exc)
            self.after(0, lambda g=gen: self._launch_rec_status.config(
                text=f"Recommendations unavailable: {exc}") if g == self._launch_rec_gen and getattr(self, "_launch_rec_status", None) else None)
        finally:
            self._launch_rec_running = False

    def _launch_rec_refresh_headers(self) -> None:
        """Update Recommended picks column titles with sort direction (lower→higher / higher→lower)."""
        tree = getattr(self, "_launch_rec_tree", None)
        labels = getattr(self, "_launch_rec_head_labels", None)
        cols = getattr(self, "_launch_rec_cols", None)
        if not tree or not labels or not cols:
            return
        col = self._launch_rec_sort_col
        desc = self._launch_rec_sort_desc
        for c in cols:
            base = labels.get(c, c)
            if col == c:
                # ▲ = lower→higher (asc), ▼ = higher→lower (desc)
                arrow = " ▼" if desc else " ▲"
                tree.heading(c, text=f"{base}{arrow}")
            else:
                tree.heading(c, text=base)

    def _launch_rec_live_sort_val(self, r: ScreenerResult) -> float:
        t = (getattr(r, "ticker", None) or "").strip().upper()
        lp = self._live_prices.get(t) if t else None
        if lp:
            return float(lp[0])
        lp0 = getattr(r, "last_price", None)
        if lp0 is not None:
            try:
                v = float(lp0)
                if v > 0:
                    return v
            except (TypeError, ValueError):
                pass
        return float("-inf")

    def _launch_rec_day_sort_val(self, r: ScreenerResult) -> float:
        t = (getattr(r, "ticker", None) or "").strip().upper()
        lp = self._live_prices.get(t) if t else None
        if lp:
            return float(lp[1])
        d1 = getattr(r, "return_1d_pct", None)
        if d1 is not None:
            try:
                return float(d1)
            except (TypeError, ValueError):
                pass
        return float("-inf")

    def _launch_rec_sort_key(
        self,
        col: str,
        r: ScreenerResult,
        source_index: Dict[str, int],
    ) -> Any:
        """Return a sortable key for Recommended picks (consistent types per column)."""
        if col == "rank":
            return source_index.get((r.ticker or "").strip().upper(), 10**9)
        if col == "ticker":
            return (r.ticker or "").strip().upper()
        if col == "combined":
            return float(r.combined_score)
        if col == "signal":
            return (r.signal or "").strip().lower()
        if col == "w12":
            return batch_strategy_for_screener_row(r).strip().lower()
        if col == "action":
            return _recommended_action_for_pick(r).strip().lower()
        if col == "tac":
            return float(getattr(r, "tactical_score", 0.0))
        if col == "live":
            return self._launch_rec_live_sort_val(r)
        if col == "day":
            return self._launch_rec_day_sort_val(r)
        return (r.ticker or "").strip().upper()

    def _launch_rec_sorted_rows(self) -> List[ScreenerResult]:
        rows = list(self._launch_rec_rows_source)
        col = self._launch_rec_sort_col
        if not rows or not col:
            return rows
        idx = {rr.ticker.upper(): i for i, rr in enumerate(self._launch_rec_rows_source)}
        try:
            return sorted(
                rows,
                key=lambda r: self._launch_rec_sort_key(col, r, idx),
                reverse=self._launch_rec_sort_desc,
            )
        except Exception:
            return rows

    def _launch_rec_sort_by(self, col: str) -> None:
        """Toggle sort: first click lower→higher, second click higher→lower on same column."""
        if self._launch_rec_sort_col == col:
            self._launch_rec_sort_desc = not self._launch_rec_sort_desc
        else:
            self._launch_rec_sort_col = col
            self._launch_rec_sort_desc = False
        self._launch_rec_refresh_headers()
        self._launch_rec_fill_tree(self._launch_rec_gen)

    def _launch_rec_fill_tree(self, gen: int) -> None:
        if gen != self._launch_rec_gen:
            return
        tree = getattr(self, "_launch_rec_tree", None)
        if not tree:
            return
        rows = self._launch_rec_sorted_rows()
        for iid in tree.get_children():
            tree.delete(iid)
        ts = dt.datetime.now().strftime("%H:%M:%S")
        st = getattr(self, "_launch_rec_status", None)
        if st:
            st.config(
                text=(
                    f"Top {len(rows)} from {LAUNCH_REC_POOL_SIZE}-ticker sample  |  Updated {ts}  |  "
                    f"Live $ / Day % refresh with the app’s live feed (~2s). * = scan price until first live tick.  "
                    f"Column headers: sort lower→higher / higher→lower.  "
                    f"Not financial advice."
                ),
                fg=DIM)
        self._launch_rec_tickers = [getattr(x, "ticker", "") for x in rows if getattr(x, "ticker", "")]
        for i, r in enumerate(rows, 1):
            t = getattr(r, "ticker", "") or ""
            live_str = "—"
            day_str = "—"
            is_jump = False
            lp = self._live_prices.get(t)
            if lp:
                price, pct, _ts = lp
                live_str = f"${price:,.2f}"
                ds = "+" if pct >= 0 else ""
                is_jump = pct >= PRICE_JUMP_THRESHOLD_PCT
                day_str = f"⚡ {ds}{pct:.2f}%" if is_jump else f"{ds}{pct:.2f}%"
            elif getattr(r, "last_price", None) is not None and float(r.last_price) > 0:
                live_str = f"${float(r.last_price):,.2f}*"
                raw_1d = getattr(r, "return_1d_pct", None)
                is_jump = (raw_1d or 0) >= PRICE_JUMP_THRESHOLD_PCT
                if raw_1d is not None:
                    ds = "+" if raw_1d >= 0 else ""
                    day_str = f"⚡ {ds}{raw_1d:.2f}%" if is_jump else f"{ds}{raw_1d:.2f}%"
            tags = ("price_jump",) if is_jump else ()
            tree.insert("", "end", tags=tags, values=(
                i,
                f"⚡ {r.ticker}" if is_jump else r.ticker,
                f"{r.combined_score:.1f}",
                r.signal,
                batch_strategy_for_screener_row(r),
                _recommended_action_for_pick(r),
                f"{getattr(r, 'tactical_score', 0):.0f}",
                live_str,
                day_str,
            ))
        if self._launch_rec_after_id:
            try:
                self.after_cancel(self._launch_rec_after_id)
            except Exception:
                pass
        self._launch_rec_after_id = self.after(LAUNCH_REC_REFRESH_MS, self._schedule_launch_recommendations)

    def _paint_launch_recommendations(self, rows: list, gen: int):
        if gen != self._launch_rec_gen:
            return
        tree = getattr(self, "_launch_rec_tree", None)
        if not tree:
            return
        self._launch_rec_rows_source = list(rows)
        self._launch_rec_fill_tree(gen)

    def _watchlist_add_selected_launch_rec(self):
        """Add selected Recommended picks row(s) to the watchlist (no Overview jump)."""
        tree = getattr(self, "_launch_rec_tree", None)
        if not tree:
            return
        sel = tree.selection()
        if not sel:
            self._set_status("Select one or more rows in Recommended picks, then click Add to watchlist.")
            return
        existing = {((r.get("ticker") or "").strip().upper()) for r in self._watchlist}
        added: List[str] = []
        dup: List[str] = []
        bad: List[str] = []
        for iid in sel:
            vals = tree.item(iid, "values")
            if len(vals) < 2:
                bad.append(str(iid))
                continue
            t = str(vals[1]).strip().upper()
            if not t:
                bad.append("?")
                continue
            if t in existing:
                dup.append(t)
                continue
            self._watchlist.append({"ticker": t, "note": ""})
            existing.add(t)
            added.append(t)
        if added:
            self._save_watchlist()
            self._refresh_watchlist_ui(select_ticker=added[-1])
        if bad and not added and not dup:
            self._set_status("Could not read ticker from the selected row(s).")
            return
        if added and dup:
            self._set_status(
                f"Added {', '.join(added)} to watchlist. "
                f"Skipped (already listed): {', '.join(sorted(set(dup)))}.")
        elif added:
            self._set_status(f"Added {', '.join(added)} to watchlist.")
        elif dup:
            self._set_status(
                f"No new tickers — already on watchlist: {', '.join(sorted(set(dup)))}.")
        else:
            self._set_status("Nothing to add.")

    def _watchlist_add_selected_screener(self):
        """Add selected insider screener row(s) to the watchlist (no Overview jump)."""
        tree = getattr(self, "_screen_tree", None)
        if not tree:
            return
        sel = tree.selection()
        if not sel:
            self._set_status("Select one or more rows in the screener, then click Add to watchlist.")
            return
        existing = {((r.get("ticker") or "").strip().upper()) for r in self._watchlist}
        added: List[str] = []
        dup: List[str] = []
        bad: List[str] = []
        for iid in sel:
            vals = tree.item(iid, "values")
            t = self._screener_ticker_from_row_values(vals)
            if not t:
                bad.append(str(iid))
                continue
            if t in existing:
                dup.append(t)
                continue
            self._watchlist.append({"ticker": t, "note": ""})
            existing.add(t)
            added.append(t)
        if added:
            self._save_watchlist()
            self._refresh_watchlist_ui(select_ticker=added[-1])
        if bad and not added and not dup:
            self._set_status("Could not read ticker from the selected row(s).")
            return
        if added and dup:
            self._set_status(
                f"Added {', '.join(added)} to watchlist. "
                f"Skipped (already listed): {', '.join(sorted(set(dup)))}.")
        elif added:
            self._set_status(f"Added {', '.join(added)} to watchlist.")
        elif dup:
            self._set_status(
                f"No new tickers — already on watchlist: {', '.join(sorted(set(dup)))}.")
        else:
            self._set_status("Nothing to add.")

    def _on_launch_rec_double_click(self, event):
        tree = getattr(self, "_launch_rec_tree", None)
        if not tree:
            return
        sel = tree.selection()
        if not sel:
            return
        vals = tree.item(sel[0], "values")
        if len(vals) < 2:
            return
        tick = str(vals[1]).strip().upper()
        if not tick:
            return
        self._ticker_var.set(tick)
        if not self._run_analysis():
            return
        self._jump_after_analysis = True

    # ── Screener execution (live tracking) ─────────────────────────────
    def _manual_refresh_screener(self):
        """Re-run the insider screener with current settings (same as Scan when idle)."""
        if getattr(self, "_screener_running", False):
            try:
                self._screen_progress_label.config(
                    text="A scan is already running — use Stop to interrupt, then tap Refresh scan.",
                    fg=ORANGE_C,
                )
            except tk.TclError:
                pass
            self._set_status("Insider screener is already running.")
            return
        self._set_status("Starting insider screener refresh…")
        self._run_screener()

    def _run_screener(self):
        """Start the screener scan in a background thread.
        First discovers ALL stocks with insider activity, then analyzes them all.
        Old results remain on screen until the new scan finishes."""
        if self._screener_running:
            return  # Already running
        custom = self._custom_tickers_var.get().strip()

        self._screener_running = True
        self._screener_stop_flag = False
        self._last_screener_start = time.time()
        self._screen_btn.config(state="disabled", text="Loading...")
        self._screen_stop_btn.pack(side="right", padx=(0, 8))
        self._screen_progress_label.config(text="Loading...")

        # Custom tickers get prepended; discovery adds all others
        custom_list = []
        if custom:
            custom_list = [t.strip().upper() for t in custom.replace(";", ",").split(",") if t.strip()]

        # Run discovery + scanning in background thread
        threading.Thread(
            target=self._screener_discover_and_scan,
            args=(custom_list,), daemon=True).start()

    def _screener_discover_and_scan(self, custom_list: list):
        """Background thread: use index universe (S&P 500 + Dow 30 + Nasdaq 100) or discover tickers, then scan."""
        def progress_cb(msg):
            self.after(0, lambda m=msg: self._screen_progress_label.config(text=f"{m}"))

        # When no custom tickers, use pre-loaded index universe (S&P 500 + Dow 30 + Nasdaq 100)
        if not custom_list and getattr(self, "_current_universe", None) and len(self._current_universe) > 0:
            discovered = list(self._current_universe)
            if progress_cb:
                progress_cb(f"Loading 0/{len(discovered)}  |  0 insider trading signals found")
        else:
            try:
                discovered = discover_insider_tickers(
                    lookback_days=SCREENER_LOOKBACK_DAYS, progress_cb=progress_cb)
            except Exception as exc:
                logger.warning("Discovery failed, falling back to seed + Dow + NASDAQ: %s", exc)
                discovered = list(
                    set(SCREENER_SEED) | set(DOW_JONES_30) | set(NASDAQ_100)
                    | set(CRYPTO_SEED) | set(FOREX_SEED) | set(COMMODITIES_SEED)
                    | set(ETF_SEED) | set(BONDS_SEED) | set(CD_SEED)
                )

        # Prepend custom tickers, deduplicate
        seen = set()
        universe = []
        for t in custom_list + discovered:
            if t not in seen:
                seen.add(t)
                universe.append(t)

        total = len(universe)
        self.after(0, lambda tot=total:
                   self._screen_progress_label.config(
                       text=f"Loading 0/{tot}  |  0 insider trading signals found"))
        self.after(0, lambda: self._screen_btn.config(text="Loading..."))

        self._current_universe = universe

        # ── Phase 2: Scan every single stock ─────────────────────────
        self._screener_worker(universe)

    def _stop_screener(self):
        """Signal the screener worker to stop after the current stock."""
        self._screener_stop_flag = True
        self._screen_progress_label.config(text="Stopping after current stock...")

    def _screener_worker(self, universe: list):
        """Background worker: scans stocks in parallel, then swaps table atomically."""
        results: List[ScreenerResult] = []
        total = len(universe)
        failed: List[str] = []
        start_time = time.time()
        max_workers = min(8, total)
        results_lock = threading.Lock()

        def scan_one(ticker: str):
            try:
                return (ticker, screen_single_stock(ticker))
            except Exception as exc:
                logger.debug("Screener skip %s: %s", ticker, exc)
                return (ticker, None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(scan_one, t): t for t in universe}
            for fut in concurrent.futures.as_completed(futures):
                if self._screener_stop_flag:
                    for f in futures:
                        f.cancel()
                    failed.extend(futures[f] for f in futures if not f.done())
                    break
                ticker = futures[fut]
                try:
                    t, result = fut.result()
                    if result is not None:
                        with results_lock:
                            results.append(result)
                    else:
                        failed.append(ticker)
                except Exception:
                    failed.append(ticker)
                completed = sum(1 for f in futures if f.done())
                with results_lock:
                    total_flags = sum(r.flags for r in results)
                self.after(0, lambda c=completed, tot=total, tf=total_flags:
                           self._screen_progress_label.config(
                               text=f"Loading {c}/{tot}  |  "
                                    f"{tf} insider trading signals found"))

        # Sort in memory: primary = signal group, secondary = volume option or score
        _SIGNAL_GROUP_ORDER = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
        volume_sort = (self._screener_volume_sort_var.get() or "No filter").strip()
        if volume_sort == "No filter":
            results.sort(key=lambda r: (_SIGNAL_GROUP_ORDER.get(r.signal, 2), -r.combined_score))
        elif volume_sort == "Tactical score (high first)":
            results.sort(
                key=lambda r: (
                    _SIGNAL_GROUP_ORDER.get(r.signal, 2),
                    -(getattr(r, "tactical_score", 0) or 0),
                    -r.combined_score,
                ),
            )
        elif volume_sort == "Lowest to highest":
            results.sort(key=lambda r: (_SIGNAL_GROUP_ORDER.get(r.signal, 2), r.trade_frequency_adv, -r.combined_score))
        else:
            results.sort(key=lambda r: (_SIGNAL_GROUP_ORDER.get(r.signal, 2), -r.trade_frequency_adv, -r.combined_score))
        self._live_results = results

        elapsed_total = time.time() - start_time
        self.after(0, lambda: self._finalize_screener(results, failed, total, elapsed_total))

    def _default_screener_sort(self, results: list):
        """Buy → Mixed → Sell groups, then highest combined score first."""
        _SG = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
        return sorted(results, key=lambda r: (_SG.get(r.signal, 2), -r.combined_score))

    def _screener_sort_key_tuple(self, col: str, r: "ScreenerResult") -> tuple:
        """Sort key for one row; tuple compares consistently with reverse=."""
        _SG = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
        _VAL_ORD = {"undervalued": 0, "fair": 1, "overvalued": 2}
        _FREQ_ORD = {"up": 2, "flat": 1, "down": 0}
        _TIER_ORD = {"a": 0, "b": 1, "c": 2, "d": 3}
        z = (r.ticker or "").lower()

        def _nf(v):
            """Missing floats sort after present values (asc and desc)."""
            if v is None:
                return (1, 0.0)
            try:
                return (0, float(v))
            except (TypeError, ValueError):
                return (1, 0.0)

        def _div_y():
            try:
                y = getattr(r, "dividend_yield", 0) or 0
                return (0, float(y))
            except (TypeError, ValueError):
                return (1, 0.0)

        if col in ("Rank", "Score"):
            return (float(r.combined_score), z)
        if col == "Signal":
            return (_SG.get(r.signal, 2), (r.signal or "").lower(), z)
        if col == "1-2w":
            return (batch_strategy_for_screener_row(r).lower(), z)
        if col == "Ticker":
            return (z,)
        if col == "Company":
            return ((r.company_name or "").lower(), z)
        if col == "Sector":
            return ((r.sector or "").lower(), z)
        if col == "Price":
            return (float(r.last_price or 0), z)
        if col == "Div Yield":
            return _div_y() + (z,)
        if col == "Day %":
            return _nf(getattr(r, "return_1d_pct", None)) + (z,)
        if col == "1w %":
            return _nf(getattr(r, "return_1w_pct", None)) + (z,)
        if col == "1m %":
            return _nf(getattr(r, "return_1m_pct", None)) + (z,)
        if col == "1y %":
            return _nf(getattr(r, "return_1y_pct", None)) + (z,)
        if col == "Insider":
            return (float(r.insider_score or 0), z)
        if col == "ML %":
            return (float(r.ml_bullish_pct or 0), z)
        if col == "Buys":
            return (int(r.total_buys or 0), z)
        if col == "Sells":
            return (int(r.total_sells or 0), z)
        if col == "Net":
            return (int(r.net_insider or 0), z)
        if col == "Key Insiders":
            return ((r.notable_insiders or "").lower(), z)
        if col == "Last Trade":
            s = (r.most_recent_trade or "").strip()
            if not s or s.upper() == "N/A":
                return (1, "", z)
            try:
                ts = pd.to_datetime(s).timestamp()
                return (0, ts, z)
            except Exception:
                return (0, s.lower(), z)
        if col == "Since Buy %":
            return (float(r.price_change_since or 0), z)
        if col == "Vol":
            return (float(r.trade_frequency_adv or 0), z)
        if col == "Freq Δ":
            ft = (r.volume_trend or "—").strip().lower()
            return (_FREQ_ORD.get(ft, -1), ft, z)
        if col == "Valuation":
            vv = (r.valuation_verdict or "N/A").strip().lower()
            return (_VAL_ORD.get(vv, 9), vv, z)
        if col == "Fair $":
            return _nf(getattr(r, "fair_value", None)) + (z,)
        if col == "10d":
            st = (getattr(r, "short_term_verdict", "") or "N/A").strip().lower()
            return (st, z)
        if col == "ST Fair $":
            return _nf(getattr(r, "short_term_fv", None)) + (z,)
        if col == "Tac":
            return (float(getattr(r, "tactical_score", 0) or 0), z)
        if col == "Tr":
            tr = (getattr(r, "tactical_tier", "—") or "—").strip().lower()
            return (_TIER_ORD.get(tr, 9), tr, z)
        if col == "ATR%":
            return (float(getattr(r, "atr_pct", 0) or 0), z)
        if col == "RVOL":
            return (float(getattr(r, "rvol", 0) or 0), z)
        if col == "$ADV":
            return (float(getattr(r, "dollar_adv_millions", 0) or 0), z)
        if col == "Alerts":
            return (int(r.flags or 0), z)
        if col == "Type":
            return ((getattr(r, "asset_type", "stock") or "stock").lower(), z)
        return (float(r.combined_score), z)

    def _apply_screener_column_sort(self, results: list, col: str, desc: bool) -> list:
        return sorted(results, key=lambda r: self._screener_sort_key_tuple(col, r), reverse=desc)

    def _ordered_screener_results_for_display(self, results: list) -> list:
        """Apply optional column sort; preserve filter-pipeline order when no column is active."""
        col = getattr(self, "_screener_sort_column", None)
        desc = getattr(self, "_screener_sort_desc", False)
        if not col:
            return list(results)
        return self._apply_screener_column_sort(list(results), col, desc)

    def _update_screener_heading_sort_indicators(self):
        tree = getattr(self, "_screen_tree", None)
        cols = getattr(self, "_screener_scr_cols", None)
        if not tree or not cols:
            return
        active = getattr(self, "_screener_sort_column", None)
        desc = getattr(self, "_screener_sort_desc", False)
        arrow = " ▼" if desc else " ▲"
        for c in cols:
            label = c + (arrow if c == active else "")
            try:
                tree.heading(
                    c, text=label,
                    command=lambda col=c: self._screener_open_column_sort_menu(col),
                )
            except tk.TclError:
                pass

    def _screener_open_column_sort_menu(self, col: str):
        menu = tk.Menu(self, tearoff=0, bg=BG_SECTION, fg=FG,
                       activebackground=ACCENT, activeforeground="#000")
        menu.add_command(
            label="Smallest → largest (ascending)",
            command=lambda: self._set_screener_column_sort(col, False),
        )
        menu.add_command(
            label="Largest → smallest (descending)",
            command=lambda: self._set_screener_column_sort(col, True),
        )
        menu.add_separator()
        menu.add_command(
            label="Clear sort (default scan order)",
            command=self._clear_screener_column_sort,
        )
        try:
            menu.tk_popup(self.winfo_pointerx(), self.winfo_pointery())
        finally:
            try:
                menu.grab_release()
            except tk.TclError:
                pass

    def _set_screener_column_sort(self, col: str, desc: bool):
        self._screener_sort_column = col
        self._screener_sort_desc = desc
        self._update_screener_heading_sort_indicators()
        self._apply_screener_show_limit()

    def _clear_screener_column_sort(self):
        self._screener_sort_column = None
        self._screener_sort_desc = False
        self._update_screener_heading_sort_indicators()
        self._apply_screener_show_limit()

    def _populate_screener_table(self, results_to_show: list):
        """Fill the screener tree with the given list of results (already limited by show count)."""
        for row in self._screen_tree.get_children():
            self._screen_tree.delete(row)
        for rank, r in enumerate(results_to_show, 1):
            # Determine insider activity tag based on pure buy/sell direction
            total_buys = r.total_buys
            total_sells = r.total_sells
            if total_buys > 0 and total_sells == 0:
                base_tag = "buying"    # pure buyers → green
            elif total_sells > 0 and total_buys == 0:
                base_tag = "selling"   # pure sellers → red
            elif total_buys > 0 and total_sells > 0:
                base_tag = "mixed"     # both → no highlight
            else:
                base_tag = "hold"      # fallback → white

            # Day % — use live price if available, else return_1d_pct
            live_data = self._live_prices.get(r.ticker)
            if live_data:
                _, day_pct, _ = live_data
                day_sign = "+" if day_pct >= 0 else ""
                is_jump = day_pct >= PRICE_JUMP_THRESHOLD_PCT
                day_str = f"⚡ {day_sign}{day_pct:.2f}%" if is_jump else f"{day_sign}{day_pct:.2f}%"
            else:
                raw_1d = getattr(r, "return_1d_pct", None)
                is_jump = (raw_1d or 0) >= PRICE_JUMP_THRESHOLD_PCT
                if raw_1d is not None:
                    day_str = f"⚡ {'+' if raw_1d >= 0 else ''}{raw_1d:.2f}%" if is_jump else f"{'+' if raw_1d >= 0 else ''}{raw_1d:.2f}%"
                else:
                    day_str = "—"

            tags = (base_tag, "price_jump") if is_jump else (base_tag,)

            # Ticker display — ⚡ prefix if price jump
            ticker_display = f"⚡ {r.ticker}" if is_jump else r.ticker

            # Insiders column — human-readable list
            insiders_str = r.notable_insiders if r.notable_insiders and r.notable_insiders != "N/A" else "—"

            # Activity column — readable description
            flags = r.flags
            if total_buys > 0 and total_sells == 0:
                activity = f"Buying — {total_buys} purchase{'s' if total_buys > 1 else ''} (pure buy)"
            elif total_sells > 0 and total_buys == 0:
                activity = f"Selling — {total_sells} sale{'s' if total_sells > 1 else ''}"
            elif total_buys > 0 and total_sells > 0:
                net_word = "net buy" if net > 0 else "net sell"
                activity = f"Mixed — {total_buys}B / {total_sells}S ({net_word})"
            else:
                activity = "No recent trades"
            if flags > 0:
                activity += f"  ⚑ {flags} flag{'s' if flags > 1 else ''}"

            # Since Buy %
            sign = "+" if r.price_change_since >= 0 else ""
            since_str = f"{sign}{r.price_change_since:.1f}%"

            self._screen_tree.insert("", "end", values=(
                rank,
                ticker_display,
                r.company_name[:25],
                r.sector[:18],
                f"${r.last_price:,.2f}",
                day_str,
                f"{r.insider_score:.0f}",
                insiders_str,
                activity,
                r.most_recent_trade,
                since_str,
            ), tags=tags)
            self._screener_base_prices[r.ticker] = r.last_price

    def _sort_screener_by_volume(self, results: list) -> list:
        """Sort results: primary = signal group (Buy → Mixed → Sell), secondary = volume or score."""
        _SG = {"STRONG BUY": 0, "BUY": 1, "NEUTRAL": 2, "SELL": 3, "STRONG SELL": 4}
        mode = (self._screener_volume_sort_var.get() or "No filter").strip()
        if mode == "Tactical score (high first)":
            return sorted(
                results,
                key=lambda r: (_SG.get(r.signal, 2), -(getattr(r, "tactical_score", 0) or 0), -r.combined_score),
            )
        if mode == "No filter":
            return sorted(results, key=lambda r: (_SG.get(r.signal, 2), -r.combined_score))
        if mode == "Lowest to highest":
            return sorted(results, key=lambda r: (_SG.get(r.signal, 2), r.trade_frequency_adv, -r.combined_score))
        return sorted(results, key=lambda r: (_SG.get(r.signal, 2), -r.trade_frequency_adv, -r.combined_score))

    def _sort_screener_by_tac_rating(self, results: list) -> list:
        """Sort by TAC score when user selects TAC sort mode."""
        mode = (self._screener_tac_sort_var.get() or "No filter").strip()
        if mode == "Highest to lowest":
            return sorted(results, key=lambda r: (-(getattr(r, "tactical_score", 0) or 0), -r.combined_score))
        if mode == "Lowest to highest":
            return sorted(results, key=lambda r: ((getattr(r, "tactical_score", 0) or 0), -r.combined_score))
        return list(results)

    def _on_volume_sort_change(self):
        """User changed volume sort dropdown; re-sort and redraw table."""
        self._apply_screener_show_limit()

    def _on_screener_sort_or_filter_change(self):
        """User changed price sort or fair value filter; re-apply and redraw table."""
        self._apply_screener_show_limit()

    def _apply_screener_show_limit(self):
        """When user changes Show N or filters — redraw insider screener table."""
        if not getattr(self, "_live_results", None):
            return
        try:
            show_limit = int(self._screen_show_count_var.get() or 100)
        except (ValueError, TypeError):
            show_limit = 100
        show_limit = max(1, show_limit)
        def _insider_sort_key(r):
            if r.total_buys > 0 and r.total_sells == 0:
                group = 0
            elif r.total_sells > 0 and r.total_buys == 0:
                group = 1
            elif r.total_buys > 0 and r.total_sells > 0:
                group = 2
            else:
                group = 3
            return (group, -r.insider_score)
        filtered = [r for r in sorted(self._live_results, key=_insider_sort_key)
                    if r.total_buys + r.total_sells > 0]
        # Min insider score filter
        score_filter = (self._screener_insider_score_var.get() or "Any").strip()
        score_min = {"30+": 30, "50+": 50, "70+": 70, "90+": 90}.get(score_filter, 0)
        if score_min > 0:
            filtered = [r for r in filtered if r.insider_score >= score_min]
        # Activity filter
        activity_filter = (self._screener_activity_var.get() or "All").strip()
        if activity_filter == "Buying only":
            filtered = [r for r in filtered if r.net_insider > 0]
        elif activity_filter == "Selling only":
            filtered = [r for r in filtered if r.net_insider < 0]
        elif activity_filter == "Mixed":
            filtered = [r for r in filtered if r.total_buys > 0 and r.total_sells > 0]
        # Sector filter
        sec_filter = (self._screener_sector_filter_var.get() or "All").strip()
        if sec_filter != "All":
            filtered = [r for r in filtered if (r.sector or "").strip() == sec_filter]
        # Sort by insider score descending
        filtered.sort(key=lambda r: -r.insider_score)
        ordered = self._ordered_screener_results_for_display(filtered)
        self._populate_screener_table(ordered[:show_limit])

    def _finalize_screener(self, results: list, failed: list, total: int, elapsed: float):
        """
        Final pass: re-rank the table, compute change deltas, update detail panel.
        Called once all stocks have been scanned.
        """
        self._screener_running = False
        self._screener_scan_count += 1
        self._screen_btn.config(state="normal", text="  Scan for Insider Signals")
        self._screen_stop_btn.pack_forget()

        timestamp = dt.datetime.now().strftime("%H:%M:%S")
        total_flags = sum(r.flags for r in results)
        self._screen_progress_label.config(
            text=f"Loaded {len(results)} stocks  |  "
                 f"{total_flags} insider trading signals found  |  "
                 f"{int(elapsed)}s  |  {timestamp}")

        # Re-build table: insider-focused filters only
        try:
            show_limit = int(self._screen_show_count_var.get() or 100)
        except (ValueError, TypeError):
            show_limit = 100
        show_limit = max(1, show_limit)
        def _insider_sort_key(r):
            # Pure buyers first, pure sellers second, mixed third, no activity last
            if r.total_buys > 0 and r.total_sells == 0:
                group = 0
            elif r.total_sells > 0 and r.total_buys == 0:
                group = 1
            elif r.total_buys > 0 and r.total_sells > 0:
                group = 2
            else:
                group = 3
            return (group, -r.insider_score)
        sorted_results = sorted(results, key=_insider_sort_key)
        # Only show stocks with actual recorded insider transactions
        filtered = [r for r in sorted_results if r.total_buys + r.total_sells > 0]
        score_filter = (self._screener_insider_score_var.get() or "Any").strip()
        score_min = {"30+": 30, "50+": 50, "70+": 70, "90+": 90}.get(score_filter, 0)
        if score_min > 0:
            filtered = [r for r in filtered if r.insider_score >= score_min]
        activity_filter = (self._screener_activity_var.get() or "All").strip()
        if activity_filter == "Buying only":
            filtered = [r for r in filtered if r.net_insider > 0]
        elif activity_filter == "Selling only":
            filtered = [r for r in filtered if r.net_insider < 0]
        elif activity_filter == "Mixed":
            filtered = [r for r in filtered if r.total_buys > 0 and r.total_sells > 0]
        sec_filter = (self._screener_sector_filter_var.get() or "All").strip()
        if sec_filter != "All":
            filtered = [r for r in filtered if (r.sector or "").strip() == sec_filter]
        ordered_for_table = self._ordered_screener_results_for_display(filtered)
        results_to_show = ordered_for_table[:show_limit]
        self._populate_screener_table(results_to_show)
        self._update_screener_heading_sort_indicators()
        # Populate sector dropdown with sectors from this scan
        sectors = sorted({(r.sector or "").strip() for r in results if (r.sector or "").strip()})
        self._scr_sector_cb["values"] = ["All"] + sectors

        # Save current results as "previous" for next scan's change tracking
        self._prev_screener = {r.ticker: r for r in results}

        # Register all scanned tickers for live price polling
        self._live_tracked_tickers = [r.ticker for r in results]

        # Build detail summary
        self._screen_detail.delete("1.0", "end")
        vol_mode = (self._screener_volume_sort_var.get() or "No filter").strip()
        rank_desc = {
            "No filter": "RANKED BY COMBINED SCORE ONLY",
            "Lowest to highest": "RANKED BY VOLUME (lowest first), THEN COMBINED SCORE",
            "Highest to lowest": "RANKED BY VOLUME (highest first), THEN COMBINED SCORE",
            "Tactical score (high first)": "RANKED BY TACTICAL SCORE (RVOL/ATR/liquidity), THEN COMBINED SCORE",
        }.get(vol_mode, "RANKED BY COMBINED SCORE ONLY")
        tac_sort_mode = (self._screener_tac_sort_var.get() or "No filter").strip()
        if tac_sort_mode == "Highest to lowest":
            rank_desc += " + FINAL SORT: TAC RATING (highest first)"
        elif tac_sort_mode == "Lowest to highest":
            rank_desc += " + FINAL SORT: TAC RATING (lowest first)"
        sc_col = getattr(self, "_screener_sort_column", None)
        sc_desc = getattr(self, "_screener_sort_desc", False)
        if sc_col:
            rank_desc += (
                f"  |  TABLE: {sc_col} "
                f"({'largest→smallest' if sc_desc else 'smallest→largest'})"
            )
        lines = [
            "=" * 75,
            f"  INSIDER SCREENER — SCAN #{self._screener_scan_count} at {timestamp}",
            f"  {rank_desc}",
            "=" * 75,
            "",
            f"  Scanned: {total} stocks  |  Analyzed: {len(results)}  |  "
            f"Skipped: {len(failed)}  |  Time: {int(elapsed)}s",
            f"  Lookback: {SCREENER_LOOKBACK_DAYS} days  |  "
            f"Scoring: 55% insider + 45% ML",
        ]
        lines += [
            "",
            "  -- TOP PICKS (highest probability of upward movement) --",
            "",
        ]

        for i, r in enumerate(sorted_results[:10], 1):
            insider_detail = f"Buys:{r.total_buys} Sells:{r.total_sells} Net:{r.net_insider:+d}"
            prev = self._prev_screener.get(r.ticker)
            delta = ""
            if self._screener_scan_count > 1 and r.ticker in self._prev_screener:
                old = self._prev_screener[r.ticker]
                if abs(r.combined_score - old.combined_score) > 0.5:
                    delta = f"  (was {old.combined_score:.0f})"
            verdict = _signal_to_action_verdict(r.signal)
            lines.append(
                f"  #{i:2d}  {verdict:<22s}  {r.ticker:<7s}  "
                f"Score:{r.combined_score:5.1f}{delta}  Insider:{r.insider_score:5.1f}  "
                f"ML:{r.ml_bullish_pct:5.1f}%  {insider_detail}"
            )
            if r.notable_insiders and r.notable_insiders != "Various insiders":
                lines.append(f"       Key insiders: {r.notable_insiders}")
            fv_str = f"${r.fair_value:,.2f}" if getattr(r, "fair_value", None) is not None else "—"
            st_fv_str = f"${r.short_term_fv:,.2f}" if getattr(r, "short_term_fv", None) is not None else "—"
            st_verdict = (getattr(r, "short_term_verdict", "") or "N/A").replace(" short-term average", "")
            lines.append(f"       Last trade: {r.most_recent_trade}  |  "
                         f"Price since buy: {r.price_change_since:+.1f}%  |  "
                         f"Alerts: {r.flags}")
            lines.append(f"       Fair value: {fv_str}  |  Short-term (10d): {st_fv_str}  ({st_verdict})")
            tac_t = getattr(r, "tactical_tier", "—")
            tac_s = getattr(r, "tactical_score", 0) or 0
            trvol = getattr(r, "rvol", 0) or 0
            tatr = getattr(r, "atr_pct", 0) or 0
            lines.append(f"       Tactical: tier {tac_t}  score {tac_s:.0f}  |  RVOL {trvol:.2f}  |  ATR% {tatr:.1f}")
            lines.append("")

        if len(sorted_results) > 10:
            lines.append(f"  ... and {len(sorted_results) - 10} more stocks (see table above)")

        if len(sorted_results) > 3:
            lines += ["", "  -- LOWEST RANKED --", ""]
            for r in sorted_results[-3:]:
                verdict = _signal_to_action_verdict(r.signal)
                lines.append(
                    f"  {verdict:<22s}  {r.ticker:<7s}  "
                    f"Score:{r.combined_score:5.1f}  Insider:{r.insider_score:5.1f}  "
                    f"ML:{r.ml_bullish_pct:5.1f}%"
                )

        lines += [
            "", "",
            "  METHODOLOGY:",
            f"  - Insider lookback: {SCREENER_LOOKBACK_DAYS} days  "
            "(Wharton: 50% of returns in 1st month, predictive to 4 months)",
            "  - Purchases weighted ~2x over sales (Lakonishok & Lee)",
            "  - C-suite / board trades weighted highest (Seyhun 1986)",
            "  - Cluster buying (multiple insiders) = strongest signal",
            "  - ML: Gradient Boosting on 30+ technical + insider features",
            "  - [NEW] = first appearance  [+N] / [-N] = score change vs prior scan",
            "",
            "  WARNING: Educational / research only. Not financial advice.",
            "=" * 75,
        ]
        self._screen_detail.insert("1.0", "\n".join(lines))
        self.after_idle(self._screener_refresh_scrollregion)

    # ── Single-stock analysis pipeline ───────────────────────────────
    def _clear_stock(self):
        """Clear the current stock selection and reset the dashboard to blank state."""
        self._ticker = ""
        self._ticker_var.set("")
        self._last_info = {}
        self._price_df = None
        self._news_items = []
        self._valuation_result = None
        self._live_dash_ticker = ""
        self._chat_messages = []
        self._pred_label.config(text="Search for a stock to begin analysis.", fg=DIM)
        if getattr(self, "_pred_conf_sub", None):
            self._pred_conf_sub.config(
                text="After analysis: investment confidence (whole-app agreement) vs ML model certainty (class probability).",
                fg=DIM)
        self._chat_update_context_label()
        self._set_status("Stock cleared — enter a ticker to begin.")

    def _run_analysis(self):
        """Start full single-ticker analysis in a background thread. Returns True if started, False if busy."""
        if getattr(self, "_analysis_in_progress", False):
            self._set_status("Analysis already in progress — wait for it to finish.")
            return False
        self._analysis_in_progress = True
        ticker = self._ticker_var.get().strip().upper()
        if not ticker:
            self._analysis_in_progress = False
            self._set_status("Enter a ticker symbol to analyze.")
            return False
        self._ticker = ticker
        self._last_combined_score = None
        self._run_btn.config(state="disabled", text="Running...")
        self._progress.start(12)
        self._status_var.set(f"Fetching data for {ticker}...")
        threading.Thread(target=self._worker, daemon=True).start()
        return True

    def _worker(self):
        try:
            ticker = self._ticker
            period = self._period_var.get()
            horizon = self._horizon_var.get()
            self._analysis_seq = int(getattr(self, "_analysis_seq", 0)) + 1
            analysis_seq = self._analysis_seq

            self._set_status(f"Fetching data for {ticker} (price, info, insider, holdings)...")
            fetcher = self._data_fetcher
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                fut_price = ex.submit(fetcher.fetch_stock_data, ticker, period)
                fut_info = ex.submit(fetcher.fetch_company_info, ticker)
                fut_insider = ex.submit(fetcher.fetch_all_insider_data, ticker)
                fut_holdings = ex.submit(fetch_holdings_and_investments, ticker)
                fut_equity = ex.submit(fetch_employee_equity_signals, ticker)
                try:
                    price_df = fut_price.result(timeout=60)
                except Exception:
                    raise
                try:
                    info = fut_info.result(timeout=30)
                except Exception:
                    info = {
                        "name": ticker,
                        "long_name": ticker,
                        "sector": "N/A",
                        "industry": "N/A",
                        "long_business_summary": "",
                        "quote_type": "",
                        "website": "",
                        "category": "",
                        "market_cap": 0,
                        "dividend_yield": 0,
                        "exchange": "NASDAQ",
                    }
                try:
                    insider_df = fut_insider.result(timeout=45)
                except Exception:
                    insider_df = _empty_insider_df()
                try:
                    holdings_snap = fut_holdings.result(timeout=30)
                except Exception as exc:
                    logger.debug("Holdings snapshot failed for %s: %s", ticker, exc)
                    holdings_snap = {"notes": [f"fetch error: {exc}"]}
                try:
                    equity_snap = fut_equity.result(timeout=30)
                except Exception as exc:
                    logger.debug("Employee equity snapshot failed for %s: %s", ticker, exc)
                    equity_snap = {"notes": [f"fetch error: {exc}"]}
            self._price_df = price_df
            self._insider_df = insider_df
            if isinstance(info, dict):
                info["holdings_snapshot"] = holdings_snap
                info["employee_equity_snapshot"] = equity_snap

            self._set_status("Analyzing insider trading patterns...")
            flags = analyze_insider_activity(insider_df, price_df)
            self._flags = flags

            self._set_status("Engineering features...")
            feature_df = self._ml_pipeline.build_features(price_df, insider_df, target_horizon=horizon)
            self._feature_df = feature_df

            last_close = float(price_df["Close"].iloc[-1]) if price_df is not None and len(price_df) > 0 else None

            def _fetch_news_task():
                try:
                    return self._data_fetcher.fetch_news(ticker, info.get("name", ticker))
                except Exception:
                    return []

            def _fetch_intel_task():
                try:
                    return fetch_overview_intel_rss(ticker, info.get("name", ticker))
                except Exception as exc:
                    logger.warning("Overview intel fetch failed for %s: %s", ticker, exc)
                    return {"prediction": [], "niche": []}

            def _run_valuation_task():
                try:
                    return run_valuation(ticker, info, current_price_override=last_close)
                except Exception as exc:
                    logger.warning("Valuation analysis failed: %s", exc)
                    return None

            # ML + news + valuation + overview intel (Google News RSS for Prediction / Niche summaries).
            self._set_status("Training ML + news + valuation + web intel (parallel)...")
            intel_pack: Dict[str, List[dict]] = {"prediction": [], "niche": []}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                fut_main = pool.submit(
                    lambda: self._ml_pipeline.train_and_predict(feature_df, fast=True),
                )
                fut_news = pool.submit(_fetch_news_task)
                fut_val = pool.submit(_run_valuation_task)
                fut_intel = pool.submit(_fetch_intel_task)
                concurrent.futures.wait(
                    [fut_news, fut_val, fut_intel], timeout=45,
                    return_when=concurrent.futures.ALL_COMPLETED,
                )
                if fut_news.done():
                    try:
                        news_items = fut_news.result(timeout=0)
                    except Exception:
                        news_items = []
                else:
                    try:
                        news_items = fut_news.result(timeout=18)
                    except Exception:
                        logger.debug("News fetch timed out or failed for %s", ticker)
                        news_items = []
                if fut_val.done():
                    try:
                        valuation = fut_val.result(timeout=0)
                    except Exception:
                        valuation = None
                else:
                    try:
                        valuation = fut_val.result(timeout=35)
                    except Exception:
                        logger.debug("Valuation timed out or failed for %s", ticker)
                        valuation = None
                if fut_intel.done():
                    try:
                        intel_pack = fut_intel.result(timeout=0)
                    except Exception:
                        intel_pack = {"prediction": [], "niche": []}
                else:
                    try:
                        intel_pack = fut_intel.result(timeout=22)
                    except Exception:
                        logger.debug("Intel RSS timed out or failed for %s", ticker)
                        intel_pack = {"prediction": [], "niche": []}

            self.after(
                0,
                lambda ti=ticker, inf=info, pdf=price_df, idf=insider_df, fl=flags,
                hz=horizon, ni=list(news_items or []), val=valuation,
                ip=intel_pack: self._paint_fundamentals_early(
                    ti, inf, pdf, idf, fl, hz, ni, val, ip,
                ),
            )

            results, best_name, direction, confidence = fut_main.result(timeout=120)
            self._model_results = results
            self._last_flags = flags
            confidence = float(confidence)
            self._last_combined_score = round(
                confidence * 100 if direction == 1 else (1.0 - confidence) * 100, 1)
            self._real_scores[ticker] = self._last_combined_score
            self._news_items = news_items

            self._multi_horizon_pending = True

            def _multi_bg():
                multi_local = None
                try:
                    multi_local = self._ml_pipeline.multi_horizon_predict(
                        price_df,
                        insider_df,
                        prebuilt_feature_df=feature_df,
                        prebuilt_horizon=horizon,
                        fast=True,
                    )
                except Exception as mh_exc:
                    logger.warning("Multi-horizon predict failed: %s", mh_exc)

                def _apply_mh():
                    if int(getattr(self, "_analysis_seq", 0)) != int(analysis_seq):
                        return  # user started a newer analysis; do not repaint stale horizons
                    self._multi_horizon_pending = False
                    self._apply_multi_horizon_cards(multi_local, price_df)

                self.after(0, _apply_mh)

            threading.Thread(target=_multi_bg, daemon=True, name="multi-horizon").start()

            self.after(
                0,
                lambda ip=intel_pack: self._update_ui(
                    ticker,
                    info,
                    price_df,
                    insider_df,
                    feature_df,
                    results,
                    flags,
                    best_name,
                    direction,
                    confidence,
                    horizon,
                    news_items,
                    None,
                    valuation,
                    ip,
                ),
            )

        except Exception as exc:
            logger.exception("Analysis failed")
            err_msg = str(exc)
            self.after(0, lambda m=err_msg: self._on_error(m))

    def _apply_multi_horizon_cards(self, multi_horizon_preds, price_df):
        """Fill the 1W / 2W / 1M return prediction row (main thread only)."""
        for w in self._pred_row_frame.winfo_children():
            w.destroy()
        if not multi_horizon_preds:
            tk.Label(
                self._pred_row_frame,
                text="Return predictions unavailable for this run",
                font=FONT_SM,
                bg=BG_CARD,
                fg=DIM,
            ).pack(pady=8)
            return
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
            h_color = GREEN_C if h_dir == 1 else RED_C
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

    def _sync_dashboard_fundamentals(
        self,
        ticker: str,
        info: Dict[str, Any],
        price_df,
        insider_df,
        flags,
        horizon: int,
        news_items,
        valuation,
        ml_direction: int,
        ml_confidence: float,
        ml_ready: bool = True,
    ):
        """
        Company overview, fair value, short-term/tactical, news stance, buy/sell targets.
        Returns values needed for stats / summary / quant analyst blocks.
        """
        # ── Company/Asset overview (extended dossier) ─────────────────
        qt_raw = (info.get("quote_type") or "").strip().upper()
        qt_disp = _COMPANY_OVERVIEW_QUOTE_TYPE_LABELS.get(
            qt_raw, (info.get("quote_type") or "").strip() or "Security"
        )
        display_name = (info.get("long_name") or info.get("name") or ticker).strip()
        web = (info.get("website") or "").strip()
        sub_line = f"{display_name}  ·  Type: {qt_disp}"
        if web:
            sub_line += f"  ·  Website: {web}"
        if getattr(self, "_company_overview_sub", None):
            self._company_overview_sub.config(text=sub_line, fg=FG)
        news_list = list(news_items or [])
        self._asset_news_items = news_list
        self._asset_news_ticker = ticker
        if getattr(self, "_dash_view_all_news_btn", None):
            self._dash_view_all_news_btn.config(state="normal")
        dossier, overview_action = _format_extended_company_overview(
            info,
            ticker,
            price_df=price_df,
            valuation=valuation,
            news_items=news_list,
            ml_direction=int(ml_direction),
            ml_confidence=float(ml_confidence),
            insider_alert_count=len(flags or []),
            ml_ready=ml_ready,
        )
        if getattr(self, "_company_overview_text", None):
            _set_readonly_scrolledtext(self._company_overview_text, dossier)
        if getattr(self, "_company_overview_action_label", None):
            self._company_overview_action_label.config(text=overview_action, fg=ACCENT)
        links_fr = getattr(self, "_company_overview_links", None)
        if links_fr:
            for w in links_fr.winfo_children():
                w.destroy()
            ext = _external_diligence_urls(display_name, ticker)
            btn_labels = [
                ("Glassdoor", "Glassdoor (workplace reviews)"),
                ("Indeed", "Indeed (company / employer)"),
                ("BBB", "BBB (business / complaints)"),
                ("SEC EDGAR", "SEC EDGAR (filings & disclosures)"),
                ("Google News", "Google News (ticker)"),
            ]
            for short, key in btn_labels:
                url = ext.get(key)
                if not url:
                    continue
                tk.Button(
                    links_fr,
                    text=short,
                    font=FONT_XS,
                    bg=BG_SECTION,
                    fg=ACCENT,
                    relief="flat",
                    padx=8,
                    pady=4,
                    cursor="hand2",
                    command=lambda u=url: webbrowser.open(u, new=2),
                ).pack(side="left", padx=3, pady=2)

        valuation_undervalued, valuation_overvalued = False, False
        screener_fv = None
        last_price = float(price_df["Close"].iloc[-1]) if price_df is not None and len(price_df) > 0 else 0.0
        if getattr(self, "_screener_fair_value_cache", None) and self._screener_fair_value_cache[0] == ticker and self._screener_fair_value_cache[1] is not None:
            screener_fv = self._screener_fair_value_cache
        if valuation and getattr(valuation, "composite_fair_value", None) and valuation.composite_fair_value and valuation.composite_fair_value > 0:
            v = valuation
            curr, fv = v.current_price, v.composite_fair_value
            prem = v.composite_premium_pct or 0
            data_limited = getattr(v, "composite_verdict", "") == "DATA LIMITED"
            if data_limited:
                fv_verdict = "Current price (limited data)"
                fv_color = DIM
                self._fair_value_verdict.config(
                    text=f"{ticker}  →  {fv_verdict}", fg=fv_color)
                self._fair_value_big.config(
                    text=f"Current price: ${v.current_price:,.2f}", fg=ACCENT)
                self._live_price_big.config(text=f"Last Close: ${last_price:,.2f}", fg=FG)
                self._fv_live_frame.pack(anchor="w", pady=(6, 0))
                self._fair_value_detail.config(
                    text=(
                        "Composite fair value unavailable (limited Yahoo data). "
                        "Current price shown; check Short-term (10d) and Detailed Valuation below."
                    ),
                    fg=DIM)
            elif curr > 0 and fv > 0:
                valuation_undervalued = curr < fv * 0.90
                valuation_overvalued = curr > fv * 1.10
                if valuation_undervalued:
                    fv_verdict = "UNDERPRICED — trading below estimated fair value"
                    fv_color = GREEN_C
                elif valuation_overvalued:
                    fv_verdict = "OVERPRICED — trading above estimated fair value"
                    fv_color = RED_C
                else:
                    fv_verdict = "FAIRLY VALUED — near estimated fair value"
                    fv_color = ACCENT
                prem_sign = "+" if prem >= 0 else ""
                self._fair_value_verdict.config(
                    text=f"{ticker}  →  {fv_verdict}", fg=fv_color)
                self._fair_value_big.config(
                    text=f"Fair Value: ${v.composite_fair_value:,.2f}", fg=fv_color)
                self._live_price_big.config(text=f"Last Close: ${last_price:,.2f}", fg=FG)
                self._fv_live_frame.pack(anchor="w", pady=(6, 0))
                _mu = v.methods_used
                _mu_color = GREEN_C if _mu >= 5 else (ORANGE_C if _mu < 3 else FG)
                _mu_warn = "  ⚠ Low data quality" if _mu < 3 else ""
                self._fair_value_detail.config(
                    text=(f"Current: ${v.current_price:,.2f}   "
                          f"Premium: {prem_sign}{prem:.1f}%   "
                          f"Fair Value based on {_mu}/7 methods{_mu_warn}"),
                    fg=_mu_color)
            else:
                fv_verdict = "FAIRLY VALUED — near estimated fair value"
                fv_color = ACCENT
                prem_sign = "+" if prem >= 0 else ""
                self._fair_value_verdict.config(
                    text=f"{ticker}  →  {fv_verdict}", fg=fv_color)
                self._fair_value_big.config(
                    text=f"Fair Value: ${v.composite_fair_value:,.2f}", fg=fv_color)
                self._live_price_big.config(text=f"Last Close: ${last_price:,.2f}", fg=FG)
                self._fv_live_frame.pack(anchor="w", pady=(6, 0))
                _mu = v.methods_used
                _mu_color = GREEN_C if _mu >= 5 else (ORANGE_C if _mu < 3 else FG)
                _mu_warn = "  ⚠ Low data quality" if _mu < 3 else ""
                self._fair_value_detail.config(
                    text=(f"Current: ${v.current_price:,.2f}   "
                          f"Premium: {prem_sign}{prem:.1f}%   "
                          f"Fair Value based on {_mu}/7 methods{_mu_warn}"),
                    fg=_mu_color)
        elif screener_fv:
            _, fv, last_p, verdict = screener_fv
            self._fair_value_verdict.config(
                text=f"{ticker}  →  {verdict} (from screener)", fg=ACCENT)
            self._fair_value_big.config(
                text=f"Fair Value: ${fv:,.2f}", fg=ACCENT)
            self._live_price_big.config(text=f"Last Close: ${last_p:,.2f}", fg=FG)
            self._fv_live_frame.pack(anchor="w", pady=(6, 0))
            self._fair_value_detail.config(
                text=f"Current: ${last_p:,.2f}   From screener scan (full valuation unavailable during analysis).",
                fg=DIM)
            self._screener_fair_value_cache = None
        else:
            price_to_show = None
            if valuation and getattr(valuation, "current_price", None) and valuation.current_price > 0:
                price_to_show = valuation.current_price
            elif last_price and last_price > 0:
                price_to_show = last_price
            if price_to_show and price_to_show > 0:
                self._fair_value_verdict.config(
                    text=f"{ticker}  →  Current price (valuation data limited)", fg=DIM)
                self._fair_value_big.config(
                    text=f"Current price: ${price_to_show:,.2f}", fg=ACCENT)
                self._live_price_big.config(text=f"Last Close: ${last_price:,.2f}", fg=FG)
                self._fv_live_frame.pack(anchor="w", pady=(6, 0))
                self._fair_value_detail.config(
                    text=(
                        "Composite unavailable (limited data). Current price shown; "
                        "see Short-term (10d) or Detailed Valuation."
                    ),
                    fg=DIM)
            else:
                self._fair_value_verdict.config(
                    text="Fair value not available (run analysis to see price)", fg=DIM)
                self._fv_live_frame.pack_forget()
                self._fair_value_big.config(text="")
                self._live_price_big.config(text="")
                self._fair_value_detail.config(text="", fg=DIM)

        st = _short_term_fair_value(price_df, window=10)
        tac_d = None
        vm: Dict[str, Any] = {}
        if price_df is not None and len(price_df) > 0:
            vm = _compute_trade_frequency(price_df)
            tac_d = compute_tactical_metrics(
                price_df,
                float(last_price),
                short_term_premium_pct=st.get("premium_pct") if st.get("ok") else None,
                volume_trend=vm.get("trend", "—"),
                adv=vm.get("adv", 0.0),
            )
        if tac_d is None:
            tac_d = {
                "tactical_score": 0.0,
                "tactical_tier": "—",
                "rvol": 1.0,
                "atr_pct": 0.0,
                "dollar_adv_millions": 0.0,
                "range_pct_20d": 0.0,
            }
        insider_dict = _score_insider_activity(
            insider_df if insider_df is not None else pd.DataFrame(),
            price_df if price_df is not None else pd.DataFrame(),
        )
        if getattr(self, "_short_term_fv_frame", None):
            if st["ok"]:
                sign = "+" if (st["premium_pct"] or 0) >= 0 else ""
                self._short_term_fv_label.config(
                    text=f"10 day average: ${st['short_term_fv']:,.2f}  —  {st['verdict']}",
                    fg=GREEN_C if (st["premium_pct"] or 0) < -3 else (RED_C if (st["premium_pct"] or 0) > 3 else DIM))
                self._short_term_fv_detail.config(
                    text=f"Current price is {sign}{st['premium_pct']:.1f}% vs 10-day average. Use for short-term mean reversion context.",
                    fg=DIM)
                self._short_term_fv_frame.pack(anchor="w", pady=(10, 0))
            else:
                self._short_term_fv_label.config(text=f"Short-term: {st['verdict']}", fg=DIM)
                self._short_term_fv_detail.config(text="", fg=DIM)
                self._short_term_fv_frame.pack(anchor="w", pady=(10, 0))

        if getattr(self, "_tactical_dash_frame", None) and price_df is not None:
            self._tactical_dash_label.config(
                text=f"Tactical: {tac_d['tactical_tier']}  ({tac_d['tactical_score']:.0f}/100)  —  "
                     f"RVOL {tac_d['rvol']:.2f}  |  ATR {tac_d['atr_pct']:.1f}%  |  "
                     f"20d range {tac_d['range_pct_20d']:.1f}%  |  ~${tac_d['dollar_adv_millions']:.1f}M/day",
                fg=ACCENT if tac_d["tactical_score"] >= 58 else DIM)
            self._tactical_dash_detail.config(
                text="Tactical score = liquidity + volatility + volume vs average (how ‘active’ the tape is). "
                     "It does not predict up vs down — use ML direction & investment confidence for bias.",
                fg=DIM)
            self._tactical_dash_frame.pack(anchor="w", pady=(10, 0))
        elif getattr(self, "_tactical_dash_frame", None):
            self._tactical_dash_frame.pack_forget()
            self._tactical_dash_label.config(text="", fg=DIM)
            self._tactical_dash_detail.config(text="", fg=DIM)

        stance, stance_summary = _news_stance_and_summary(news_items or [])
        if stance == "BULLISH":
            stance_color = GREEN_C
            stance_text = f"News is BULLISH about {ticker}"
        elif stance == "BEARISH":
            stance_color = RED_C
            stance_text = f"News is BEARISH about {ticker}"
        else:
            stance_color = ORANGE_C
            stance_text = f"News is NEUTRAL on {ticker}"
        self._news_stance_label.config(text=stance_text, fg=stance_color)
        self._news_stance_summary.config(text=stance_summary, fg=FG)

        fundamentals_bs = {}
        if valuation and getattr(valuation, "composite_fair_value", None) and valuation.composite_fair_value > 0:
            fundamentals_bs["composite_fair_value"] = valuation.composite_fair_value
        if info.get("targetPrice") is not None:
            fundamentals_bs["targetPrice"] = info.get("targetPrice")
        if info.get("targetMeanPrice") is not None:
            fundamentals_bs["targetMeanPrice"] = info.get("targetMeanPrice")
        targets = buy_sell_targets.get_buy_sell_targets(ticker, last_price, price_df, fundamentals_bs)
        self._paint_buy_sell_targets(targets)

        return (
            last_price,
            vm,
            st,
            tac_d,
            insider_dict,
            valuation_undervalued,
            valuation_overvalued,
            news_list,
            stance,
        )

    def _paint_fundamentals_early(
        self,
        ticker: str,
        info: Dict[str, Any],
        price_df,
        insider_df,
        flags,
        horizon: int,
        news_items,
        valuation,
        intel_pack: Optional[Dict[str, List[dict]]] = None,
    ):
        """Stage A: show fundamentals while ML is still training (no progress bar / run button changes)."""
        self._live_dash_ticker = ticker
        self._last_dash_price = price_df["Close"].iloc[-1]
        if ticker not in self._live_tracked_tickers:
            self._live_tracked_tickers.append(ticker)

        self._pred_label.config(
            text=f"{ticker}  —  Training main ML model…",
            fg=DIM,
        )
        lp = float(price_df["Close"].iloc[-1]) if price_df is not None and len(price_df) > 0 else 0.0
        self._pred_detail.config(
            text=(
                f"Company: {info.get('name', ticker)}  |  Sector: {info.get('sector','N/A')}  |  "
                f"Industry: {info.get('industry','N/A')}\n"
                f"Last Close: ${lp:,.2f}  |  Horizon: {horizon} days  |  "
                f"Fair value, news & targets below refresh now; ML headline updates when training finishes."
            ),
            fg=DIM,
        )

        self._sync_dashboard_fundamentals(
            ticker,
            info,
            price_df,
            insider_df,
            flags,
            horizon,
            news_items,
            valuation,
            ml_direction=0,
            ml_confidence=0.0,
            ml_ready=False,
        )
        _idict_early = _score_insider_activity(
            insider_df if insider_df is not None else pd.DataFrame(),
            price_df if price_df is not None else pd.DataFrame(),
        )
        self._paint_insider_takeaway(insider_df, price_df, flags, _idict_early)

        for w in self._stats_frame.winfo_children():
            w.destroy()
        _make_stat_box(
            self._stats_frame,
            "…",
            "ML metrics (loading)",
            color=DIM,
            bg=BG_CARD,
            border_color=BG_CARD_BORDER,
        )

        for w in self._pred_row_frame.winfo_children():
            w.destroy()
        tk.Label(
            self._pred_row_frame,
            text="Computing 1W / 2W / 1M forecasts after the main model finishes…",
            font=FONT_SM,
            bg=BG_CARD,
            fg=DIM,
        ).pack(pady=8)

        self._update_dashboard_google_finance_link(
            ticker, info.get("name", ticker), info.get("exchange", "NASDAQ")
        )
        self._request_dashboard_market_intel(
            ticker, info.get("sector", "N/A"), info.get("name", "") or ""
        )

        ip = intel_pack or {"prediction": [], "niche": []}
        if getattr(self, "_niche_summary_text", None):
            ns_body = compose_niche_summary_text(
                ticker=ticker,
                display_name=(info.get("name") or info.get("long_name") or ticker).strip(),
                info=info,
                intel_items=ip.get("niche") or [],
                news_items=news_items or [],
            )
            self._last_niche_summary_text = ns_body
            _set_readonly_scrolledtext(self._niche_summary_text, ns_body)
        if getattr(self, "_prediction_summary_text", None):
            _ps_loading = (
                "Prediction summary: waiting for the main ML model and full analyst line to finish.\n\n"
                "Insider scores and news stance above refresh now; this box updates when training completes."
            )
            self._last_prediction_summary_text = _ps_loading
            _set_readonly_scrolledtext(self._prediction_summary_text, _ps_loading)

    def _update_bottom_line(self, direction, confidence, valuation, insider_dict, news_items, price_df):
        """Populate BOTTOM LINE card, SIGNAL BREAKDOWN table, and TRADE SETUP box."""
        conf_pct = confidence * 100

        # ── Derive per-signal readings ────────────────────────────────
        # ML / Momentum indicator
        ml_bull = direction == 1 and conf_pct >= 55
        ml_bear = direction == 0 and conf_pct >= 55
        ml_reading = "BULLISH" if ml_bull else ("BEARISH" if ml_bear else "LOW CONFIDENCE")
        ml_color = GREEN_C if ml_bull else (RED_C if ml_bear else ORANGE_C)
        ml_meaning = (
            "The ML model sees a bullish setup — confidence above 55%, worth monitoring."
            if ml_bull else
            "The ML model leans bearish — wait for a better entry or skip this one."
            if ml_bear else
            "The ML model isn't confident enough to trust. Look for other confirming signals."
        )

        # Valuation indicator
        val_verdict = getattr(valuation, "composite_verdict", "") or ""
        if any(k in val_verdict.upper() for k in ("UNDERVALUED", "FAIRLY")):
            val_reading, val_color = "CHEAP / FAIR", GREEN_C
            val_meaning = "Stock is near or below estimated fair value — valuation isn't a headwind."
        elif "OVERVALUED" in val_verdict.upper():
            val_reading, val_color = "EXPENSIVE", RED_C
            val_meaning = "Stock is trading above estimated fair value — requires a strong catalyst to justify the price."
        else:
            val_reading, val_color = "UNKNOWN", ORANGE_C
            val_meaning = "Valuation data is limited — treat the fair value estimate with caution."

        # Insider indicator
        ins = insider_dict or {}
        ins_signal = ins.get("signal", "") if isinstance(ins, dict) else ""
        if "BULLISH" in str(ins_signal).upper():
            ins_reading, ins_color = "BUYING", GREEN_C
            ins_meaning = "Insiders are buying open-market — historically a meaningful bullish signal."
        elif "BEARISH" in str(ins_signal).upper():
            ins_reading, ins_color = "SELLING", RED_C
            ins_meaning = "Insiders are selling open-market — not necessarily bearish, but worth noting."
        else:
            ins_reading, ins_color = "NO SIGNAL", ORANGE_C
            ins_meaning = "No significant open-market insider activity in the last 90 days — neutral signal."

        # News indicator
        news_list = list(news_items or [])
        pos_n = sum(1 for n in news_list if _simple_sentiment(
            n.get("title", "") + " " + n.get("summary", "")) == "POSITIVE")
        neg_n = sum(1 for n in news_list if _simple_sentiment(
            n.get("title", "") + " " + n.get("summary", "")) == "NEGATIVE")
        if pos_n > neg_n + 1:
            news_reading, news_color = "POSITIVE", GREEN_C
            news_meaning = "News flow is mostly bullish — sentiment tailwind supporting the trade."
        elif neg_n > pos_n + 1:
            news_reading, news_color = "NEGATIVE", RED_C
            news_meaning = "News flow is mostly bearish — headline risk present, check recent catalysts."
        else:
            news_reading, news_color = "NEUTRAL", ORANGE_C
            news_meaning = "News is mixed or thin — no strong sentiment signal from the headlines."

        # ── BOTTOM LINE verdict ───────────────────────────────────────
        bull_count = sum([ml_bull, val_reading in ("CHEAP / FAIR",), ins_reading == "BUYING",
                          news_reading == "POSITIVE"])
        bear_count = sum([ml_bear, val_reading == "EXPENSIVE", ins_reading == "SELLING",
                          news_reading == "NEGATIVE"])

        if bull_count >= 3:
            bl_text = "Strong setup — signals align bullishly, consider buying."
            bl_color = GREEN_C
            mom_dot = val_dot = ins_dot = GREEN_C
        elif bull_count >= 2 and bear_count == 0:
            bl_text = "Setup looks okay — some signals are positive, but wait for confirmation."
            bl_color = ORANGE_C
            mom_dot = GREEN_C; val_dot = ORANGE_C; ins_dot = ORANGE_C
        elif bear_count >= 3:
            bl_text = "Avoid — signals are mostly negative, not a good entry right now."
            bl_color = RED_C
            mom_dot = val_dot = ins_dot = RED_C
        elif bear_count >= 2:
            bl_text = "Setup is weak — wait for a better entry or look elsewhere."
            bl_color = RED_C
            mom_dot = RED_C; val_dot = ORANGE_C; ins_dot = ORANGE_C
        else:
            bl_text = "Signals are conflicting — no clear edge. Skip or watch and wait."
            bl_color = ORANGE_C
            mom_dot = ORANGE_C; val_dot = ORANGE_C; ins_dot = ORANGE_C

        # Two-sentence plain-English summary
        val_sent = (f"Valuation looks {val_reading.lower()}."
                    if val_reading != "UNKNOWN" else "Valuation data is limited.")
        ins_sent = (f"Insiders are {ins_reading.lower().replace('no signal', 'not active open-market')}."
                    if ins_reading != "NO SIGNAL" else "No insider signal in 90 days.")
        ml_sent = f"ML model reads {'bullish' if ml_bull else 'bearish' if ml_bear else 'inconclusive'} at {conf_pct:.0f}% confidence."
        news_sent = f"News tone is {news_reading.lower()}."
        bl_summary = f"{ml_sent} {val_sent} {ins_sent} {news_sent}"

        self._bl_verdict_lbl.config(text=bl_text, fg=bl_color)
        self._bl_summary_lbl.config(text=bl_summary, fg=FG)
        self._bl_mom_dot.config(fg=GREEN_C if ml_bull else (RED_C if ml_bear else ORANGE_C))
        self._bl_val_dot.config(fg=GREEN_C if val_reading in ("CHEAP / FAIR",) else (RED_C if val_reading == "EXPENSIVE" else ORANGE_C))
        self._bl_ins_dot.config(fg=GREEN_C if ins_reading == "BUYING" else (RED_C if ins_reading == "SELLING" else ORANGE_C))

        # ── SIGNAL BREAKDOWN rows ─────────────────────────────────────
        sb_data = {
            "Momentum":  (ml_reading,   ml_color,   ml_meaning),
            "Valuation": (val_reading,  val_color,  val_meaning),
            "ML Model":  (ml_reading,   ml_color,   ml_meaning),
            "Insiders":  (ins_reading,  ins_color,  ins_meaning),
            "News":      (news_reading, news_color, news_meaning),
        }
        for sig_name, (reading_lbl, meaning_lbl) in self._sb_rows.items():
            reading, clr, meaning = sb_data.get(sig_name, ("—", DIM, ""))
            reading_lbl.config(text=reading, fg=clr)
            meaning_lbl.config(text=meaning, fg=FG)

        # ── TRADE SETUP box ───────────────────────────────────────────
        show_setup = ml_bull or (direction == 1 and conf_pct >= 50)
        if show_setup and price_df is not None and not price_df.empty:
            entry = float(price_df["Close"].iloc[-1])
            stop = round(entry * 0.96, 2)
            target = round(entry * 1.08, 2)
            profit_per_share = target - entry
            shares_for_100 = max(1, int(100 / profit_per_share)) if profit_per_share > 0 else 0
            risk_per_share = entry - stop
            total_risk = round(shares_for_100 * risk_per_share, 2)
            self._ts_entry_lbl.config(text=f"${entry:,.2f}", fg=FG)
            self._ts_stop_lbl.config(text=f"${stop:,.2f}", fg=RED_C)
            self._ts_target_lbl.config(text=f"${target:,.2f}", fg=GREEN_C)
            self._ts_detail_lbl.config(
                text=(f"To make $100 profit: buy {shares_for_100} shares  |  "
                      f"Max loss if stop hit: ${total_risk:.2f}  |  "
                      f"Max loss per share: ${risk_per_share:.2f}  |  "
                      f"Target profit per share: ${profit_per_share:.2f}"),
                fg=DIM)
            self._ts_rr_lbl.config(text="Risk / Reward:  1 : 2  (fixed — risking 4%, targeting 8%)", fg=ACCENT)
            self._trade_setup_outer.pack(fill="x", padx=16, pady=(2, 4))
        else:
            self._trade_setup_outer.pack_forget()

    def _update_ui(self, ticker, info, price_df, insider_df, feature_df,
                   results, flags, best_name, direction, confidence, horizon,
                   news_items=None, multi_horizon_preds=None, valuation=None,
                   intel_pack: Optional[Dict[str, List[dict]]] = None):
        self._analysis_in_progress = False
        self._progress.stop()
        self._run_btn.config(state="normal", text="  Search & Analyze")

        # Start live price tracking for this ticker
        self._live_dash_ticker = ticker
        self._last_dash_price = price_df["Close"].iloc[-1]
        if ticker not in self._live_tracked_tickers:
            self._live_tracked_tickers.append(ticker)

        # ── Fix 4: Data freshness warning ──────────────────────────────
        try:
            import numpy as _np_stale
            _last_dt = price_df.index[-1]
            if hasattr(_last_dt, "date"):
                _last_dt = _last_dt.date()
            _today = dt.date.today()
            _bdays = int(_np_stale.busday_count(_last_dt, _today))
            if _bdays > 2:
                self._stale_banner.config(
                    text=f"  ⚠ Price data may be stale — last update: {_last_dt}")
                self._stale_banner.pack(fill="x")
            else:
                self._stale_banner.pack_forget()
        except Exception:
            self._stale_banner.pack_forget()

        arrow = "BULLISH (UP)" if direction == 1 else "BEARISH (DOWN)"
        color = GREEN_C if direction == 1 else RED_C
        self._pred_label.config(text=f"{ticker}  →  {arrow}", fg=color)
        last_price = price_df["Close"].iloc[-1]
        self._pred_detail.config(text=(
            f"Company: {info.get('name', ticker)}  |  Sector: {info.get('sector','N/A')}  |  "
            f"Industry: {info.get('industry','N/A')}\n"
            f"Last Close: ${last_price:,.2f}  |  Horizon: {horizon} days  |  "
            f"Best Model: {best_name} (F1={results[best_name].f1:.3f})\n"
            f"Insider Alerts: {len(flags)}  |  Data: {len(price_df)} days  |  Features: {feature_df.shape[1]}"))
        # CV accuracy from time-series cross-validation
        _cv_scores = getattr(results.get(best_name), "cv_scores", None)
        if _cv_scores is not None and len(_cv_scores) > 0:
            import numpy as _np
            _cv_mean = float(_np.mean(_cv_scores)) * 100
            if _cv_mean >= 65:
                _cv_color = GREEN_C
                _cv_warn = ""
            elif _cv_mean >= 55:
                _cv_color = FG
                _cv_warn = ""
            else:
                _cv_color = ORANGE_C
                _cv_warn = "  ⚠ Low confidence — model not reliable on this ticker"
            self._cv_acc_lbl.config(
                text=f"ML Model Reliability: {_cv_mean:.1f}%  ({len(_cv_scores)}-fold time-series CV){_cv_warn}",
                fg=_cv_color)
        else:
            self._cv_acc_lbl.config(text="", fg=DIM)

        (
            last_price,
            vm,
            st,
            tac_d,
            insider_dict,
            valuation_undervalued,
            valuation_overvalued,
            news_list,
            stance,
        ) = self._sync_dashboard_fundamentals(
            ticker,
            info,
            price_df,
            insider_df,
            flags,
            horizon,
            news_items,
            valuation,
            int(direction),
            float(confidence),
        )
        news_items = news_list

        # Stat cards with individual borders
        for w in self._stats_frame.winfo_children():
            w.destroy()
        ret_1d = price_df["Close"].pct_change().iloc[-1] * 100

        # Trade frequency (volume) for single-stock view (Quick Stats only)
        vol_metrics = vm if vm else _compute_trade_frequency(price_df)
        trade_freq_val = f"{vol_metrics['level']} ({vol_metrics['adv_display']})"
        vol_trend_val = {"Up": "▲▲  UP", "Down": "▼▼  DOWN", "Flat": "──  FLAT"}.get(vol_metrics["trend"], "—")
        vol_trend_color = GREEN_C if vol_metrics["trend"] == "Up" else RED_C if vol_metrics["trend"] == "Down" else DIM

        # News sentiment summary
        if news_items:
            pos_n = sum(1 for n in news_items if _simple_sentiment(
                n["title"] + " " + n.get("summary", "")) == "POSITIVE")
            neg_n = sum(1 for n in news_items if _simple_sentiment(
                n["title"] + " " + n.get("summary", "")) == "NEGATIVE")
            news_label = f"{pos_n}▲ {neg_n}▼"
            news_color = GREEN_C if pos_n > neg_n else RED_C if neg_n > pos_n else ORANGE_C
        else:
            news_label = "N/A"
            news_color = DIM

        # Dividend yield from company info or valuation (when applicable)
        div_yield = info.get("dividend_yield") or (getattr(valuation, "dividend_yield", None) if valuation else None)
        try:
            div_pct = float(div_yield) if div_yield is not None else None
        except (TypeError, ValueError):
            div_pct = None
        div_display = f"{div_pct:.2f}%" if div_pct and div_pct > 0 else "—"
        _dy_hi = div_pct and (
            div_pct >= 1.0 or (0 < div_pct < 1 and div_pct >= 0.02)
        )
        div_color = GREEN_C if _dy_hi else (ACCENT if div_pct else DIM)

        # Trade frequency trend uses larger font so ▲▲/▼▼/── are more obvious
        VOL_TREND_FONT = ("Segoe UI", 16, "bold")
        # Piotroski F-Score + Altman Z from valuation result
        _val_for_stats = valuation
        _p_score = getattr(_val_for_stats, "piotroski_score", None)
        _a_zone = getattr(_val_for_stats, "altman_zone", None) or "N/A"
        _a_score = getattr(_val_for_stats, "altman_z_score", None)
        _p_display = f"{_p_score}/8" if _p_score is not None else "N/A"
        _p_color = (GREEN_C if _p_score and _p_score >= 7 else
                    ORANGE_C if _p_score and _p_score >= 5 else
                    RED_C if _p_score is not None else DIM)
        _a_display = f"{_a_score:.1f} ({_a_zone})" if _a_score else _a_zone
        _a_color = (GREEN_C if _a_zone == "Safe" else
                    ORANGE_C if _a_zone == "Grey" else
                    RED_C if _a_zone == "Distress" else DIM)

        _combined_score = round(
            confidence * 100 if direction == 1 else (1.0 - confidence) * 100, 1
        )
        _signal = _classify_signal(_combined_score)
        _score_color = (GREEN_C if _combined_score >= 68 else
                        RED_C if _combined_score < 40 else ORANGE_C)

        stats = [
            (f"{_combined_score:.1f}", "Combined Score", _score_color, None),
            (f"${last_price:,.2f}", "Last Close", FG, None),
            (f"{ret_1d:+.2f}%", "1-Day Return", GREEN_C if ret_1d >= 0 else RED_C, None),
            (div_display, "Div Yield", div_color, None),
            (_p_display, "Financial Health (0-8)", _p_color, None),
            (_a_display, "Bankruptcy Risk Score", _a_color, None),
            (trade_freq_val, "Trade Freq", ACCENT, None),
            (vol_trend_val, "Trade Freq Trend", vol_trend_color, VOL_TREND_FONT),
            (news_label, "News Sentiment", news_color, None),
            (f"{results[best_name].accuracy*100:.1f}%", "ML Accuracy", ACCENT, None),
            (f"{results[best_name].roc_auc:.3f}", "ROC AUC", ACCENT, None),
            (f"{len(flags)}", "Insider Alerts", ORANGE_C if flags else GREEN_C, None),
        ]
        _STAT_TIPS = {
            "Financial Health (0-8)": "Rates financial health 0-8. Above 6 = strong fundamentals. Below 3 = weak.",
            "Bankruptcy Risk Score": "Bankruptcy risk indicator. Above 3 = safe. Below 1.8 = distress.",
            "ML Accuracy": "How often the ML model predicted correctly on held-out test data.",
            "ROC AUC": "Model quality 0-1. Above 0.6 = useful. Above 0.7 = strong discrimination.",
            "Combined Score": "Blended signal 0-100. Above 68 = BUY zone. Below 40 = SELL zone.",
            "News Sentiment": "Ratio of bullish to bearish headlines in the current news feed.",
            "Insider Alerts": "Number of unusual insider trading patterns detected in recent filings.",
        }
        for item in stats:
            val, label, clr = item[0], item[1], item[2]
            value_font = item[3] if len(item) > 3 else None
            _, _val_lbl, _lbl_lbl = _make_stat_box(
                self._stats_frame, val, label, color=clr,
                bg=BG_CARD, border_color=BG_CARD_BORDER, value_font=value_font)
            if label in _STAT_TIPS:
                _tip(_val_lbl, _STAT_TIPS[label])
                _tip(_lbl_lbl, _STAT_TIPS[label])

        # ── Populate Return Predictions row (multi-horizon may finish later on a background thread)
        if multi_horizon_preds:
            self._apply_multi_horizon_cards(multi_horizon_preds, price_df)
        elif getattr(self, "_multi_horizon_pending", False):
            for w in self._pred_row_frame.winfo_children():
                w.destroy()
            tk.Label(
                self._pred_row_frame,
                text="Computing 1W / 2W / 1M return forecasts…",
                font=FONT_SM,
                bg=BG_CARD,
                fg=DIM,
            ).pack(pady=8)
        else:
            for w in self._pred_row_frame.winfo_children():
                w.destroy()
            tk.Label(
                self._pred_row_frame,
                text="Run an analysis to see return predictions",
                font=FONT_SM,
                bg=BG_CARD,
                fg=DIM,
            ).pack(pady=8)

        # ── BOTTOM LINE + SIGNAL BREAKDOWN + TRADE SETUP update ─────────
        self._update_bottom_line(
            direction, confidence, valuation, insider_dict, news_items, price_df)

        # Summary — show key reasoning directly on dashboard
        self._summary_text.delete("1.0", "end")

        # Quick bull/bear summary
        bull_factors = []
        bear_factors = []

        # News
        if news_items:
            cats = [_categorize_news(n["title"], n.get("summary", "")) for n in news_items]
            pos_n = sum(1 for c in cats if c["sentiment"] == "POSITIVE")
            neg_n = sum(1 for c in cats if c["sentiment"] == "NEGATIVE")
            hi_pos = [c for c in cats if c["sentiment"] == "POSITIVE" and c["impact_weight"] >= 1.5]
            hi_neg = [c for c in cats if c["sentiment"] == "NEGATIVE" and c["impact_weight"] >= 1.5]
            if pos_n > neg_n:
                bull_factors.append(f"Positive news flow ({pos_n} bullish vs {neg_n} bearish)")
            elif neg_n > pos_n:
                bear_factors.append(f"Negative news flow ({neg_n} bearish vs {pos_n} bullish)")
            if hi_pos:
                cat_names = set()
                for c in hi_pos:
                    cat_names.update(c["categories"])
                bull_factors.append(f"High-impact catalysts: {', '.join(cat_names)}")
            if hi_neg:
                cat_names = set()
                for c in hi_neg:
                    cat_names.update(c["categories"])
                bear_factors.append(f"High-impact risks: {', '.join(cat_names)}")

        # Insider patterns
        insider_pats = _explain_insider_pattern(insider_df, price_df) if insider_df is not None else []
        for pat in insider_pats:
            if "BULLISH" in pat["signal"]:
                bull_factors.append(pat["title"])
            else:
                bear_factors.append(pat["title"])

        # News × Insider connections
        connections = _connect_news_and_insiders(news_items, insider_df, price_df)

        # Technicals
        tech_data = add_technical_indicators(price_df)
        rsi_s = tech_data.get("RSI_14")
        if rsi_s is not None and not rsi_s.dropna().empty:
            lr = rsi_s.dropna().iloc[-1]
            if lr < 30:
                bull_factors.append(f"RSI oversold ({lr:.1f})")
            elif lr > 70:
                bear_factors.append(f"RSI overbought ({lr:.1f})")
        sma20_s = tech_data.get("SMA_20")
        sma50_s = tech_data.get("SMA_50")
        if sma20_s is not None and sma50_s is not None:
            s20 = sma20_s.dropna().iloc[-1] if not sma20_s.dropna().empty else 0
            s50 = sma50_s.dropna().iloc[-1] if not sma50_s.dropna().empty else 0
            if s20 and s50:
                if s20 > s50:
                    bull_factors.append("Golden cross (SMA20 > SMA50)")
                else:
                    bear_factors.append("Death cross (SMA20 < SMA50)")

        pct5 = (price_df["Close"].iloc[-1] / price_df["Close"].iloc[-6] - 1) * 100 if len(price_df) > 5 else 0
        if pct5 > 3:
            bull_factors.append(f"Strong 5-day momentum ({pct5:+.1f}%)")
        elif pct5 < -3:
            bear_factors.append(f"Weak 5-day momentum ({pct5:+.1f}%)")

        if confidence > 0.7:
            (bull_factors if direction == 1 else bear_factors).append(
                f"Strong ML model certainty ({confidence*100:.1f}% on predicted class)")

        # Piotroski F-Score quality signal
        _pf = getattr(valuation, "piotroski_score", None)
        if _pf is not None:
            if _pf >= 7:
                bull_factors.append(f"Piotroski F-Score {_pf}/8 — strong fundamentals (8-signal quality test)")
            elif _pf >= 5:
                bull_factors.append(f"Piotroski F-Score {_pf}/8 — decent quality")
            elif _pf <= 2:
                bear_factors.append(f"Piotroski F-Score {_pf}/8 — fundamentals failing on most signals")
            elif _pf <= 3:
                bear_factors.append(f"Piotroski F-Score {_pf}/8 — below-average quality")

        # Altman Z-Score distress check
        _az = getattr(valuation, "altman_zone", None)
        _azs = getattr(valuation, "altman_z_score", None)
        if _az == "Distress":
            bear_factors.append(f"Altman Z-Score {_azs:.2f} — Distress zone (bankruptcy risk elevated)")
        elif _az == "Grey":
            bear_factors.append(f"Altman Z-Score {_azs:.2f} — Grey zone (moderate financial stress)")
        elif _az == "Safe":
            bull_factors.append(f"Altman Z-Score {_azs:.2f} — Safe zone (low distress risk)")

        strength = len(bull_factors) - len(bear_factors)
        # Broader conviction bands: more analyses get HIGH so BUY/SHORT is more common
        if abs(strength) >= 3:
            conviction = "VERY HIGH"
        elif abs(strength) >= 1:
            conviction = "HIGH"
        else:
            conviction = "LOW (mixed signals)"  # tie; verdict still follows ML direction

        # ── Action headline = simple app tag (BUY / SELL / SHORT / HOLD); detail adds Yahoo context ───
        expert_signal, expert_detail = self._data_fetcher.fetch_analyst_signal(ticker)
        av_text = expert_signal if expert_signal else "No analyst rating"
        av_detail = expert_detail if expert_detail else "Analyst consensus not available (e.g. Yahoo Finance)."
        app_verb, app_why = _simple_trade_verdict(int(direction), float(confidence), valuation)
        if app_verb == "BUY":
            av_color = GREEN_C
        elif app_verb in ("SELL", "SHORT"):
            av_color = RED_C
        else:
            av_color = ORANGE_C
        cache = getattr(self, "_dashboard_verdict_cache", None)
        if cache is not None:
            cache[ticker] = (
                "BUY" if app_verb == "BUY" else ("SHORT" if app_verb in ("SHORT", "SELL") else "IGNORE")
            )
        self._action_verdict_label.config(text=f"{ticker}  →  {app_verb}", fg=av_color)
        self._action_verdict_detail.config(
            text=f"{app_why}  ·  Analysts (Yahoo): {av_text} — {av_detail}",
            fg=FG,
        )
        hold_period_text = _suggested_hold_period_from_analyst(av_text)
        self._action_hold_period_label.config(text=hold_period_text, fg=ACCENT)
        self._action_hold_period_label.pack(anchor="w", pady=(6, 0))
        source_text = "Source: Analyst consensus (Yahoo Finance). Not investment advice."
        self._action_holding_label.config(text=source_text, fg=DIM)
        self._action_holding_label.pack(anchor="w", pady=(2, 0))

        # ── Quant verdict first (Prediction Summary text needs conflicts + recommendation confidence) ───
        qv = compute_quant_verdict(
            ticker=ticker,
            valuation=valuation,
            tac_d=tac_d,
            short_term=st,
            ml_direction=int(direction),
            ml_confidence=float(confidence),
            insider=insider_dict,
            news_stance=stance,
            news_items=news_items or [],
            insider_alert_count=len(flags),
            analyst_consensus=av_text,
        )
        vlim_rec = _valuation_data_limited_for_rec(valuation)
        rec_conf = compute_recommendation_confidence(
            ml_direction=int(direction),
            ml_confidence=float(confidence),
            news_stance=stance,
            valuation_undervalued=valuation_undervalued,
            valuation_overvalued=valuation_overvalued,
            valuation_limited=vlim_rec,
            insider_score=float(insider_dict.get("insider_score") or 0),
            net_insider=int(insider_dict.get("net_insider") or 0),
            quant_conflicts=list(qv.conflicts or []),
            factor_conviction=conviction,
        )
        # ── Long-term investment rating (0-100) ──────────────────────
        # Blend: valuation (35%) + analyst signal (20%) + insider score (15%)
        #        + financial health/Altman Z (15%) + combined score (15%)
        _lt_score = 50.0  # neutral start

        # Valuation component (35 pts)
        _val_verdict = (valuation or {}).get("verdict", "") if valuation else ""
        _val_component = {
            "Undervalued": 35, "Fairly Valued": 22, "Slightly Overvalued": 14,
            "Overvalued": 5, "Highly Overvalued": 0,
        }.get(_val_verdict, 17)

        # Analyst signal component (20 pts)
        _analyst_component = {
            "Strong Buy": 20, "Buy": 16, "Hold": 10, "Sell": 4, "Strong Sell": 0,
        }.get(av_text or "", 10)

        # Insider score component (15 pts) — insider_score is -100 to +100
        _ins_raw = float(insider_dict.get("insider_score") or 0)
        _insider_component = max(0, min(15, (_ins_raw + 100) / 200 * 15))

        # Financial health component (15 pts) — Altman Z zone
        _az_zone = (valuation or {}).get("altman_z_zone", "") if valuation else ""
        _health_component = {"Safe": 15, "Grey": 8, "Distress": 0}.get(_az_zone, 8)

        # Combined score component (15 pts)
        _cs_component = max(0, min(15, _combined_score / 100 * 15))

        _lt_score = _val_component + _analyst_component + _insider_component + _health_component + _cs_component
        _lt_score = max(0, min(100, round(_lt_score)))

        _lt_label_text = (
            "Excellent" if _lt_score >= 80 else
            "Good" if _lt_score >= 65 else
            "Fair" if _lt_score >= 45 else
            "Weak" if _lt_score >= 25 else "Poor"
        )
        _lt_color = (
            GREEN_C if _lt_score >= 65 else
            ACCENT if _lt_score >= 45 else
            ORANGE_C if _lt_score >= 25 else RED_C
        )

        if getattr(self, "_pred_conf_sub", None):
            self._pred_conf_sub.config(
                text=(
                    f"Combined Score: {_combined_score:.0f}  |  "
                    f"Investment confidence: {rec_conf.pct:.0f}% ({rec_conf.tier}) — "
                    f"agreement across ML, news, valuation & insiders  |  "
                    f"ML model certainty: {rec_conf.ml_certainty_pct:.0f}% (class probability only)"
                ),
                fg=DIM,
            )
        if getattr(self, "_app_rec_confidence_label", None):
            self._app_rec_confidence_label.config(
                text=(
                    f"Investment confidence: {rec_conf.pct:.0f}% ({rec_conf.tier}) — {rec_conf.summary_line}"
                ),
                fg=GREEN_C if rec_conf.tier == "HIGH" else (ACCENT if rec_conf.tier == "MEDIUM" else DIM),
            )
        if getattr(self, "_lt_rating_label", None):
            self._lt_rating_label.config(
                text=f"Long-term investment rating: {_lt_score}/100 — {_lt_label_text}",
                fg=_lt_color,
            )

        # ── Prediction Summary + Niche Summary (Google News RSS + optional DDG) ───
        ip = intel_pack or {"prediction": [], "niche": []}
        if getattr(self, "_prediction_summary_text", None):
            ps_body = compose_prediction_summary_text(
                ticker=ticker,
                display_name=(info.get("name") or info.get("long_name") or ticker).strip(),
                info=info,
                insider_dict=insider_dict,
                flags=flags,
                news_stance=stance,
                ml_direction=int(direction),
                ml_confidence=float(confidence),
                analyst_signal=expert_signal,
                analyst_detail=av_detail,
                app_verb=app_verb,
                app_why=app_why,
                intel_items=ip.get("prediction") or [],
                ml_ready=True,
                news_items=news_items or [],
                valuation=valuation,
                last_price=float(last_price) if last_price is not None else None,
                prediction_horizon_days=int(horizon),
                recommendation_confidence=rec_conf,
                quant_conflicts=list(qv.conflicts or []),
            )
            self._last_prediction_summary_text = ps_body
            _set_readonly_scrolledtext(self._prediction_summary_text, ps_body)
        if getattr(self, "_niche_summary_text", None):
            ns_body = compose_niche_summary_text(
                ticker=ticker,
                display_name=(info.get("name") or info.get("long_name") or ticker).strip(),
                info=info,
                intel_items=ip.get("niche") or [],
                news_items=news_items or [],
            )
            self._last_niche_summary_text = ns_body
            _set_readonly_scrolledtext(self._niche_summary_text, ns_body)

        # ── Related Companies & Business Partners ────────────────────────
        # Only load on first analysis for this ticker; use Refresh button to reload.
        if getattr(self, "_rel_frame", None) and getattr(self, "_rel_loaded_ticker", None) != ticker:
            self._rel_loaded_ticker = ticker
            self._load_related_companies(ticker)

        # ── Quantitative Analyst (unified synthesis; educational only) ───
        if getattr(self, "_qa_headline", None):
            self._qa_headline.config(text=qv.headline, fg=ACCENT)
            self._qa_long_label.config(
                text=f"Long-term view: {qv.long_term}", fg=FG)
            self._qa_short_label.config(
                text=f"Short-term view: {qv.short_term}", fg=FG)
            st_ver = ""
            if st and isinstance(st, dict) and st.get("ok"):
                st_ver = str(st.get("verdict", "") or "")
            try:
                dbatch = batch_strategy_from_dashboard(
                    analyst_consensus=av_text,
                    valuation_undervalued=valuation_undervalued,
                    valuation_overvalued=valuation_overvalued,
                    tactical_score=float(tac_d.get("tactical_score", 0) or 0),
                    rvol=float(tac_d.get("rvol", 1) or 1),
                    ml_direction=int(direction),
                    ml_confidence=float(confidence),
                    short_term_verdict=st_ver,
                )
            except Exception:
                dbatch = "Mixed — no clear 1–2w edge"
            if getattr(self, "_qa_batch_1_2w_label", None):
                self._qa_batch_1_2w_label.config(
                    text=f"~1–2 week batch style (educational, not advice): {dbatch}",
                    fg=DIM)
            _st_fg = ACCENT
            if any(x in qv.stance for x in ("ACCUMULATE", "OPPORTUNITY", "LONG-TERM")):
                _st_fg = GREEN_C
            elif any(x in qv.stance for x in ("AVOID", "TRIM", "DEFENSIVE")):
                _st_fg = RED_C
            elif "SPECULATIVE" in qv.stance:
                _st_fg = ORANGE_C
            _qpc = getattr(qv, "plain_command", None) or ""
            _qdt = getattr(qv, "data_trust_line", None) or ""
            self._qa_stance_label.config(
                text=(
                    f"What to do: {_qpc}  |  {_qdt}  |  "
                    f"Investment confidence: {rec_conf.pct:.0f}% ({rec_conf.tier})"
                ),
                fg=_st_fg)
            self._qa_materiality.config(text=qv.news_materiality_line, fg=DIM)
            self._qa_bullets.config(state="normal")
            self._qa_bullets.delete("1.0", "end")
            self._qa_bullets.insert("1.0", "\n".join(f"• {b}" for b in qv.bullets))
            self._qa_bullets.config(state="disabled")
            if qv.conflicts:
                self._qa_conflicts.config(
                    text="Heads-up (signals disagree):\n" + "\n".join(
                        f"  • {c}" for c in qv.conflicts),
                    fg=ORANGE_C)
            else:
                self._qa_conflicts.config(
                    text="No big disagreements between signals (still verify your own thesis).",
                    fg=DIM)

        holding_line = f"{hold_period_text}\n  {source_text}"
        lines = [
            format_verdict_for_summary(qv),
            "",
            f"{'='*70}",
            f"  APP ACTION (educational):  {app_verb}  —  {app_why}",
            f"{'='*70}",
            f"  ANALYST CONSENSUS (Yahoo):  {av_text}  —  {av_detail}",
            f"{'='*70}",
        ]
        if holding_line:
            lines.append(f"  {holding_line}")
        lines += [
            "",
            f"  WHY {ticker} IS PREDICTED {'BULLISH (UP)' if direction == 1 else 'BEARISH (DOWN)'}",
            f"  {info.get('name', ticker)}  |  ${last_price:,.2f}  |  "
            f"Investment confidence: {rec_conf.pct:.1f}% ({rec_conf.tier})  |  "
            f"ML model certainty: {rec_conf.ml_certainty_pct:.1f}%  |  Horizon: {horizon} days",
            f"  Signal Strength: {conviction} "
            f"({len(bull_factors)} bull vs {len(bear_factors)} bear factors)",
            f"  Trade frequency: {vol_metrics['level']} ({vol_metrics['adv_display']} avg vol); "
            f"trend: {vol_metrics['trend']} over last 5 days.",
            f"  Updated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"{'='*70}",
            "",
            "  REASONS IT COULD GO UP:",
        ]
        if bull_factors:
            for i, bf in enumerate(bull_factors, 1):
                lines.append(f"    {i}. ▲ {bf}")
        else:
            lines.append("    (No strong bullish factors)")
        lines.append("")
        lines.append("  REASONS IT COULD GO DOWN:")
        if bear_factors:
            for i, bf in enumerate(bear_factors, 1):
                lines.append(f"    {i}. ▼ {bf}")
        else:
            lines.append("    (No strong bearish factors)")
        lines.append("")

        if connections:
            lines.append("  KEY INSIGHT (News × Insider):")
            for conn in connections[:2]:
                lines.append(f"    ⚡ {conn[:75]}")
            lines.append("")

        lines += [
            f"  Best Model: {best_name} (F1={results[best_name].f1:.3f}  "
            f"AUC={results[best_name].roc_auc:.3f})",
            f"  Data: {price_df.index[0].strftime('%Y-%m-%d')} → "
            f"{price_df.index[-1].strftime('%Y-%m-%d')} ({len(price_df):,} days)  |  "
            f"Features: {feature_df.shape[1]}",
            "",
            "  → Use 'Why? → Market news' for headlines; this page shows news affecting this stock.",
            "",
            "  ⚠ For educational purposes only. Not financial advice.",
            f"{'='*70}",
        ]
        self._summary_text.insert("1.0", "\n".join(lines))

        # Dashboard: Google Finance graph link (exchange needed so URL opens the asset's page)
        self._update_dashboard_google_finance_link(
            ticker, info.get("name", ticker), info.get("exchange", "NASDAQ"))
        # Insider report
        self._insider_text.delete("1.0", "end")
        self._insider_text.insert("1.0", generate_insider_report(flags))
        self._paint_insider_takeaway(insider_df, price_df, flags, insider_dict)
        # Model table
        self._models_placeholder.pack_forget()
        for row in self._model_tree.get_children():
            self._model_tree.delete(row)
        for n, r in results.items():
            self._model_tree.insert("", "end", values=(
                n, f"{r.accuracy:.4f}", f"{r.precision:.4f}", f"{r.recall:.4f}",
                f"{r.f1:.4f}", f"{r.roc_auc:.4f}", f"{r.cv_scores.mean():.4f}"))
        self._draw_feature_importance(results)

        # Detailed valuation section (Overview)
        self._valuation_result = valuation
        self._draw_valuation(valuation)

        # Store analysis context for Dashboard / valuation
        if news_items is None:
            news_items = []
        self._last_info = info
        self._last_news_data = {
            "info": info, "price_df": price_df, "insider_df": insider_df,
            "flags": flags, "direction": direction, "confidence": confidence,
            "results": results, "feature_df": feature_df, "horizon": horizon,
        }
        narrative = generate_analysis_narrative(
            ticker, info, price_df, insider_df, flags, news_items,
            direction, confidence, results, feature_df, horizon,
            recommendation_confidence=rec_conf,
        )

        # Load News Affecting [TICKER] for this asset
        self._request_dashboard_market_intel(
            ticker, info.get("sector", "N/A"), info.get("name", "") or ""
        )

        # ── Momentum panel (async, fires after main UI is painted) ───
        self.after(200, lambda: self._momentum_panel_update(ticker, price_df, info))

        self._set_status(
            f"Analysis complete for {ticker}  |  "
            f"Last updated: {dt.datetime.now().strftime('%H:%M:%S')}")

        self._chat_update_context_label()

        # ── Investor recommendations popup ────────────────────────────
        self.after(800, lambda t=ticker: self._show_investor_recommendations(t))

        # ── Switch to Overview so user sees the stock analysis page ──
        # Don't redirect if user is actively in the Chat tab (index 5)
        if self._nb.index(self._nb.select()) not in (5, 6):
            self._nb.select(0)  # 0 = Overview

        # ── Auto-jump to Overview if triggered from screener ────────
        if self._jump_after_analysis:
            self._jump_after_analysis = False
            self._nb.select(0)
            # Update screener selection bar with jump buttons
            self._screen_sel_label.config(
                text=f"Viewing: {ticker}  |  Overview tab or Screener tab",
                fg=GREEN_C)
            for b in (self._sel_dash_btn, self._sel_details_btn):
                b.pack(side="left", padx=2)

        # ── Launch Quant Brain analysis (additive — runs after main UI is painted) ──
        threading.Thread(
            target=lambda t=ticker, p=price_df, i=info: self._run_quant_brain_async(t, p, i),
            daemon=True,
        ).start()


    # ─────────────────────────────────────────────────────────────────────────
    # QUANT BRAIN — card builder + async methods
    # ─────────────────────────────────────────────────────────────────────────

    def _toggle_section(self, header_lbl, content_frame, arrow_var):
        """Toggle a collapsible section: show/hide content_frame."""
        visible = arrow_var.get()
        if visible:
            content_frame.pack_forget()
            header_lbl.config(text=header_lbl.cget("text").replace("▼", "▶"))
            arrow_var.set(False)
        else:
            content_frame.pack(fill="x", pady=(0, 4))
            header_lbl.config(text=header_lbl.cget("text").replace("▶", "▼"))
            arrow_var.set(True)

    def _build_quant_brain_card(self, f):
        """Build the Quant Brain collapsible card in the Overview tab."""
        _, qb_card = _make_card(
            f, title="⚡ QUANT BRAIN",
            border_color=BLUE_C, padx=16, pady=12,
            margin_x=16, margin_y=(4, 4))

        placeholder = "Run Search & Analyze to populate."

        def _make_section(parent, title):
            """Create a collapsible section. Returns (header_lbl, content_frame, arrow_var)."""
            arrow_var = tk.BooleanVar(value=False)
            hdr_frame = tk.Frame(parent, bg=BG_CARD)
            hdr_frame.pack(fill="x", pady=(4, 0))
            hdr_lbl = tk.Label(
                hdr_frame, text=f"▶ {title}",
                font=("Segoe UI", 9, "bold"), bg=BG_CARD, fg=ACCENT,
                cursor="hand2", anchor="w")
            hdr_lbl.pack(side="left")
            content = tk.Frame(parent, bg=BG_CARD)
            # bind toggle
            hdr_lbl.bind("<Button-1>", lambda e, h=hdr_lbl, c=content, a=arrow_var:
                         self._toggle_section(h, c, a))
            return hdr_lbl, content, arrow_var

        # ── MOMENTUM FORECAST section (top of card, expanded by default) ──
        mf_hdr, mf_content, mf_arrow = _make_section(qb_card, "MOMENTUM FORECAST (5-DAY)")
        self._qb_mf_dir_lbl = tk.Label(
            mf_content, text="Computing forecast…",
            font=FONT_H2, bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_mf_dir_lbl.pack(anchor="w", pady=(2, 0))
        self._qb_mf_ci_lbl = tk.Label(
            mf_content, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_mf_ci_lbl.pack(anchor="w")
        self._qb_mf_vol_lbl = tk.Label(
            mf_content, text="",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_mf_vol_lbl.pack(anchor="w", pady=(2, 0))
        self._qb_mf_phase_lbl = tk.Label(
            mf_content, text="",
            font=FONT_H3, bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_mf_phase_lbl.pack(anchor="w", pady=(2, 0))
        self._qb_mf_score_lbl = tk.Label(
            mf_content, text="",
            font=("Consolas", 9), bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_mf_score_lbl.pack(anchor="w", pady=(0, 4))
        # Expand by default
        self.after(50, lambda: self._toggle_section(mf_hdr, mf_content, mf_arrow))

        sep_mf = tk.Frame(qb_card, bg=BG_CARD_BORDER, height=1)
        sep_mf.pack(fill="x", pady=(0, 6))

        # Section 1: Statistical Edge
        _make_section(qb_card, "STATISTICAL EDGE")
        self._qb_edge_lbl = tk.Label(
            qb_card, text=placeholder, font=FONT_SM, bg=BG_CARD, fg=DIM,
            wraplength=900, justify="left", anchor="w")
        self._qb_edge_lbl.pack(anchor="w", pady=(0, 2))

        # Section 2: Risk & Sizing
        _make_section(qb_card, "RISK & SIZING")
        risk_frame = tk.Frame(qb_card, bg=BG_CARD)
        risk_frame.pack(fill="x", pady=(0, 2))
        self._qb_sharpe_lbl = tk.Label(risk_frame, text="Sharpe: —", font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._qb_sharpe_lbl.pack(side="left", padx=(0, 16))
        self._qb_sortino_lbl = tk.Label(risk_frame, text="Sortino: —", font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._qb_sortino_lbl.pack(side="left", padx=(0, 16))
        self._qb_maxdd_lbl = tk.Label(risk_frame, text="MaxDD: —", font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._qb_maxdd_lbl.pack(side="left", padx=(0, 16))
        self._qb_calmar_lbl = tk.Label(risk_frame, text="Calmar: —", font=FONT_SM, bg=BG_CARD, fg=DIM)
        self._qb_calmar_lbl.pack(side="left")
        acct_row = tk.Frame(qb_card, bg=BG_CARD)
        acct_row.pack(fill="x", pady=(2, 0))
        tk.Label(acct_row, text="Account size $:", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")
        self._qb_acct_var = tk.StringVar(value=str(int(load_account_size())))
        tk.Entry(acct_row, textvariable=self._qb_acct_var, width=10,
                 bg=BG_SECTION, fg=FG, insertbackground=FG, relief="flat",
                 font=FONT_SM).pack(side="left", padx=(4, 8))
        tk.Button(
            acct_row, text="Save", font=FONT_SM,
            bg=BG_SECTION, fg=ACCENT, relief="flat", padx=6, pady=1,
            cursor="hand2",
            command=lambda: save_account_size(float(self._qb_acct_var.get() or 5000))
        ).pack(side="left")
        self._qb_sizing_lbl = tk.Label(
            qb_card, text="", font=FONT_SM, bg=BG_CARD, fg=FG,
            wraplength=900, justify="left", anchor="w")
        self._qb_sizing_lbl.pack(anchor="w", pady=(2, 2))

        # Section 3: Factor Scores
        _make_section(qb_card, "FACTOR SCORES")
        self._qb_factors_frame = tk.Frame(qb_card, bg=BG_CARD)
        self._qb_factors_frame.pack(fill="x", pady=(0, 2))
        tk.Label(self._qb_factors_frame, text=placeholder,
                 font=FONT_SM, bg=BG_CARD, fg=DIM).pack(anchor="w")

        # Section 4: Smart Money
        _make_section(qb_card, "SMART MONEY")
        self._qb_smart_lbl = tk.Label(
            qb_card, text=placeholder, font=FONT_SM, bg=BG_CARD, fg=DIM,
            wraplength=900, justify="left", anchor="w")
        self._qb_smart_lbl.pack(anchor="w", pady=(0, 2))

        # Always-visible labels below sections
        sep = tk.Frame(qb_card, bg=BG_CARD_BORDER, height=1)
        sep.pack(fill="x", pady=(8, 4))

        self._qb_regime_lbl = tk.Label(
            qb_card, text=placeholder, font=FONT_SM, bg=BG_CARD, fg=DIM,
            anchor="w", wraplength=900, justify="left")
        self._qb_regime_lbl.pack(anchor="w")

        self._qb_sykes_lbl = tk.Label(
            qb_card, text="", font=FONT_SM, bg=BG_CARD, fg=ORANGE_C,
            anchor="w", wraplength=900, justify="left")
        # Hidden until small-cap detected

        self._qb_macro_lbl = tk.Label(
            qb_card, text=placeholder, font=FONT_SM, bg=BG_CARD, fg=DIM,
            wraplength=900, justify="left", anchor="w")
        self._qb_macro_lbl.pack(anchor="w", pady=(4, 0))

        self._qb_verdict_lbl = tk.Label(
            qb_card, text="", font=FONT_H2, bg=BG_CARD, fg=DIM, anchor="w")
        self._qb_verdict_lbl.pack(anchor="w", pady=(6, 0))

        self._qb_position_lbl = tk.Label(
            qb_card, text="", font=FONT_SM, bg=BG_CARD, fg=FG, anchor="w")
        self._qb_position_lbl.pack(anchor="w", pady=(2, 0))

    def _run_quant_brain_async(self, ticker, price_df, info):
        """Launch background thread to run quant brain analysis."""
        self.after(0, lambda: self._qb_regime_lbl.config(
            text="⚡ Computing quant metrics...", fg=DIM))
        self.after(0, lambda: self._qb_mf_dir_lbl.config(
            text="Computing forecast…", fg=DIM))

        def _worker():
            # ── Phase 1: fast quant metrics (< 3s) ───────────────────
            qb = {}
            inst = {}
            sykes = None
            try:
                qb = run_quant_brain(ticker, price_df, info)
            except Exception:
                logger.exception("[QB] run_quant_brain failed for %s", ticker)
            try:
                inst = run_institutional_analysis(ticker, price_df, info)
            except Exception:
                logger.exception("[QB] run_institutional_analysis failed for %s", ticker)
            try:
                sykes = run_sykes_scan(ticker, price_df, info)
            except Exception:
                logger.debug("[QB] run_sykes_scan failed for %s", ticker)

            def _safe_update(q, i, s):
                try:
                    self._update_quant_brain_ui(q, i, s)
                except Exception:
                    logger.exception("[QB] _update_quant_brain_ui failed for %s", ticker)

            self.after(0, lambda q=qb, i=inst, s=sykes: _safe_update(q, i, s))

            # ── Phase 2: macro (slow network) ────────────────────────
            try:
                macro = run_macro_framework(ticker, info)
            except Exception:
                macro = {"error": "Macro analysis failed."}
            self.after(0, lambda m=macro: self._update_quant_macro_ui(m))

            # ── Phase 3: ARIMA + GARCH forecast (15–30s, updates forecast section only)
            try:
                from momentum_predictor import run_momentum_forecast
                mf = run_momentum_forecast(ticker, price_df)
                if mf:
                    self.after(0, lambda f=mf: self._update_momentum_forecast_ui(f))
            except Exception:
                logger.exception("[QB] run_momentum_forecast failed for %s", ticker)

        threading.Thread(target=_worker, daemon=True, name=f"qb-{ticker}").start()

    def _update_quant_brain_ui(self, qb, inst, sykes):
        """Update Quant Brain card labels with computed results."""
        if not qb:
            try:
                self._qb_regime_lbl.config(
                    text="Insufficient price history for quant analysis (need 30+ days).", fg=DIM)
            except Exception:
                pass
            return

        # ── Statistical Edge
        edge = qb.get("statistical_edge", {})
        self._qb_edge_lbl.config(
            text=edge.get("summary", "No edge data."),
            fg=FG if edge.get("occurrences", 0) > 0 else DIM)

        # ── Risk metrics
        risk = qb.get("risk_metrics", {})
        sharpe = risk.get("sharpe", 0)
        sortino = risk.get("sortino", 0)
        maxdd = risk.get("max_drawdown", 0)
        calmar = risk.get("calmar", 0)
        self._qb_sharpe_lbl.config(
            text=f"Sharpe: {sharpe:.2f}",
            fg=GREEN_C if sharpe > 1 else (ORANGE_C if sharpe > 0 else RED_C))
        self._qb_sortino_lbl.config(
            text=f"Sortino: {sortino:.2f}",
            fg=GREEN_C if sortino > 1.5 else (ORANGE_C if sortino > 0 else RED_C))
        self._qb_maxdd_lbl.config(
            text=f"MaxDD: {maxdd:.1f}%",
            fg=RED_C if maxdd < -20 else (ORANGE_C if maxdd < -10 else GREEN_C))
        self._qb_calmar_lbl.config(
            text=f"Calmar: {calmar:.2f}",
            fg=GREEN_C if calmar > 1 else (ORANGE_C if calmar > 0 else RED_C))

        # ── Kelly sizing
        kelly = qb.get("kelly", {})
        half_kelly = kelly.get("half_kelly", 0)
        try:
            acct = float(self._qb_acct_var.get() or 5000)
        except Exception:
            acct = 5000.0
        # Try to get last price for share count
        try:
            last_price = self._last_dash_price or 100.0
        except Exception:
            last_price = 100.0
        pos_dollars = half_kelly * acct
        pos_shares = int(pos_dollars / last_price) if last_price > 0 else 0
        if half_kelly > 0:
            self._qb_sizing_lbl.config(
                text=(f"Suggested position: ${pos_dollars:,.0f} ({pos_shares} shares) "
                      f"based on half-Kelly={half_kelly:.1%} and ${acct:,.0f} account."),
                fg=FG)
        else:
            self._qb_sizing_lbl.config(
                text="Kelly criterion: no edge — skip or size very small.", fg=ORANGE_C)

        self._qb_position_lbl.config(
            text=(f"Half-Kelly fraction: {half_kelly:.1%}  |  "
                  f"Full Kelly: {kelly.get('kelly_fraction', 0):.1%}  |  "
                  f"Account: ${acct:,.0f}"),
            fg=DIM)

        # ── Factor scores bar chart
        factors = qb.get("factors", {})
        for w in self._qb_factors_frame.winfo_children():
            w.destroy()
        factor_keys = [("momentum", "Momentum"), ("quality", "Quality"),
                       ("value", "Value"), ("low_vol", "Low Vol"), ("size", "Size")]
        composite = factors.get("composite", 5)
        for key, label in factor_keys:
            score = int(factors.get(key, 5))
            bar = "▓" * score + "░" * (10 - score)
            clr = GREEN_C if score >= 7 else (ORANGE_C if score >= 4 else RED_C)
            row = tk.Frame(self._qb_factors_frame, bg=BG_CARD)
            row.pack(fill="x")
            tk.Label(row, text=f"{label:<12}", font=("Courier New", 8),
                     bg=BG_CARD, fg=DIM, width=12, anchor="w").pack(side="left")
            tk.Label(row, text=bar, font=("Courier New", 9),
                     bg=BG_CARD, fg=clr).pack(side="left")
            tk.Label(row, text=f"  {score}/10", font=FONT_XS,
                     bg=BG_CARD, fg=clr).pack(side="left")
        comp_row = tk.Frame(self._qb_factors_frame, bg=BG_CARD)
        comp_row.pack(fill="x", pady=(2, 0))
        tk.Label(comp_row, text=f"{'COMPOSITE':<12}", font=("Courier New", 8, "bold"),
                 bg=BG_CARD, fg=FG, width=12, anchor="w").pack(side="left")
        comp_bar_len = int(round(composite))
        comp_bar = "▓" * comp_bar_len + "░" * (10 - comp_bar_len)
        comp_clr = GREEN_C if composite >= 7 else (ORANGE_C if composite >= 4 else RED_C)
        tk.Label(comp_row, text=comp_bar, font=("Courier New", 9, "bold"),
                 bg=BG_CARD, fg=comp_clr).pack(side="left")
        tk.Label(comp_row, text=f"  {composite:.1f}/10", font=("Segoe UI", 8, "bold"),
                 bg=BG_CARD, fg=comp_clr).pack(side="left")

        # ── Smart money
        if inst:
            smf = inst.get("smart_money_flow", {})
            dp = inst.get("dark_pool_proxy", {})
            sr = inst.get("sector_rotation", {})
            hf = inst.get("hedge_fund_holders", {})
            smart_text = (
                f"Institutional: {smf.get('signal', '—')} | "
                f"{smf.get('description', '')}\n"
                f"Dark pool: {dp.get('signal', '—')}\n"
                f"Sector rotation: {sr.get('description', '—')}\n"
                f"Funds: {hf.get('signal', '—')}"
            )
            self._qb_smart_lbl.config(text=smart_text, fg=FG)

        # ── Regime
        regime_d = qb.get("regime", {})
        regime = regime_d.get("regime", "Unknown")
        regime_clr = (GREEN_C if regime == "Trending Up" else
                      RED_C if regime == "Trending Down" else
                      ORANGE_C if regime == "High Volatility" else DIM)
        self._qb_regime_lbl.config(
            text=f"Market Regime: {regime} — {regime_d.get('description', '')}",
            fg=regime_clr)

        # ── Sykes
        if sykes is not None:
            self._qb_sykes_lbl.config(
                text=(f"Sykes Setup: {sykes['setup']} "
                      f"[{sykes['score']}/{sykes['max_score']}] — "
                      f"{', '.join(sykes['signals']) or 'No triggers'}"),
                fg=ORANGE_C)
            self._qb_sykes_lbl.pack(anchor="w", pady=(2, 0))
        else:
            self._qb_sykes_lbl.pack_forget()

        # ── Quant verdict
        ev = edge.get("expected_value", 0)
        favorable = regime_d.get("momentum_favorable", False)
        if ev > 0 and composite >= 6 and favorable:
            verdict = "STRONG QUANT BUY"
            v_clr = GREEN_C
        elif ev <= 0 or regime == "Trending Down":
            verdict = "QUANT PASS"
            v_clr = RED_C
        else:
            verdict = "QUANT NEUTRAL — wait for better setup"
            v_clr = ORANGE_C
        self._qb_verdict_lbl.config(text=verdict, fg=v_clr)

    def _update_momentum_forecast_ui(self, mf: dict):
        """Update only the Momentum Forecast widgets. Called ~15-30s after main QB update."""
        if not mf:
            return
        try:
            arima  = mf.get("arima", {})
            garch  = mf.get("garch", {})
            phase  = mf.get("momentum_phase", "—")
            mscore = mf.get("momentum_score", 0)
            adx_v  = mf.get("adx", 0.0)

            arima_dir = arima.get("direction", "N/A")
            arima_pct = arima.get("point_chg_pct", 0.0)
            ci80l     = arima.get("ci_80_low", 0.0)
            ci80h     = arima.get("ci_80_high", 0.0)
            arima_err = arima.get("error")

            garch_vol  = garch.get("vol_5d_annualised")
            vol_regime = garch.get("vol_regime", "—")

            dir_sym = "▲" if arima_dir == "Up" else ("▼" if arima_dir == "Down" else "→")
            dir_clr = GREEN_C if arima_dir == "Up" else (RED_C if arima_dir == "Down" else ORANGE_C)
            dir_label = (f"{dir_sym} UP {arima_pct:+.2f}%"   if arima_dir == "Up" else
                         f"{dir_sym} DOWN {arima_pct:+.2f}%" if arima_dir == "Down" else
                         f"{dir_sym} NEUTRAL")

            self._qb_mf_dir_lbl.config(
                text=dir_label if not arima_err else f"ARIMA: {arima_err}", fg=dir_clr)
            self._qb_mf_ci_lbl.config(
                text=f"ARIMA 80% confidence range: {ci80l:+.1f}% to {ci80h:+.1f}%"
                     if not arima_err else "", fg=DIM)

            vol_clr = (GREEN_C  if vol_regime == "Normal" else
                       DIM      if vol_regime == "Low" else
                       ORANGE_C if vol_regime == "Elevated" else RED_C)
            vol_txt  = f"{garch_vol:.0f}% annualized ({vol_regime})" if garch_vol else "—"
            self._qb_mf_vol_lbl.config(
                text=f"Volatility: {vol_txt}   |   ADX: {adx_v:.0f}"
                     f"{'  ✓ Trending' if adx_v >= 25 else '  (no clear trend)'}",
                fg=vol_clr)

            phase_clr = (GREEN_C  if phase == "Accelerating" else
                         ORANGE_C if phase in ("Decelerating", "Bottoming") else
                         RED_C    if phase == "Topping" else DIM)
            score_bar = "▓" * mscore + "░" * (10 - mscore)
            score_clr = GREEN_C if mscore >= 7 else (ORANGE_C if mscore >= 4 else RED_C)
            self._qb_mf_phase_lbl.config(text=phase.upper(), fg=phase_clr)
            self._qb_mf_score_lbl.config(
                text=f"Momentum Score  {score_bar}  {mscore}/10", fg=score_clr)

            # FORECAST dot on Bottom Line card
            forecast_up   = arima_dir == "Up"
            forecast_down = arima_dir == "Down"
            if forecast_up and phase in ("Accelerating", "Decelerating"):
                fc_dot_clr = GREEN_C
            elif forecast_down or phase == "Topping":
                fc_dot_clr = RED_C
            else:
                fc_dot_clr = ORANGE_C
            try:
                self._bl_forecast_dot.config(fg=fc_dot_clr)
            except Exception:
                pass

            # Signal Breakdown — Forecast row
            if forecast_up:
                fc_reading, fc_clr = "BULLISH", GREEN_C
                fc_meaning = (f"ARIMA model projects {arima_pct:+.1f}% over 5 days"
                              f" with {phase.lower()} momentum — supports the trade.")
            elif forecast_down:
                fc_reading, fc_clr = "BEARISH", RED_C
                fc_meaning = (f"Model projects a down move ({arima_pct:+.1f}%) over 5 days"
                              " — wait for reversal before entering.")
            else:
                fc_reading, fc_clr = "NEUTRAL", ORANGE_C
                fc_meaning = "No clear directional signal from the forecast model."
            try:
                r_lbl, m_lbl = self._sb_rows["Forecast"]
                r_lbl.config(text=fc_reading, fg=fc_clr)
                m_lbl.config(text=fc_meaning, fg=FG)
            except Exception:
                pass
        except Exception:
            logger.exception("[QB] _update_momentum_forecast_ui failed")

    def _update_quant_macro_ui(self, macro):
        """Update the macro framework labels in the Quant Brain card."""
        if not macro:
            return
        if "error" in macro:
            self._qb_macro_lbl.config(
                text=f"Macro analysis unavailable: {macro['error']}", fg=DIM)
            return
        macro_text = (
            f"Secular Trend: {macro.get('secular_trend', '—')}\n"
            f"Macro Risk: {macro.get('macro_risk', '—')}\n"
            f"Conviction: {macro.get('conviction', '—')}  |  "
            f"Horizon: {macro.get('horizon', '—')}\n"
            f"Verdict: {macro.get('verdict', '—')}"
        )
        self._qb_macro_lbl.config(text=macro_text, fg=FG)
        # Refresh verdict color based on conviction
        conviction = (macro.get("conviction") or "").upper()
        cur_verdict = self._qb_verdict_lbl.cget("text")
        if conviction == "HIGH" and "PASS" not in cur_verdict:
            self._qb_verdict_lbl.config(fg=GREEN_C)
        elif conviction == "LOW":
            self._qb_verdict_lbl.config(fg=RED_C)

    # ── Momentum screener Quant Mode toggle ──────────────────────────────────

    def _ms_toggle_quant_mode(self):
        """Toggle Quant Mode on the Momentum screener."""
        val = not self._ms_quant_mode.get()
        self._ms_quant_mode.set(val)
        if val:
            self._ms_quant_btn.config(bg=BLUE_C, fg="#fff")
            # Re-filter cached results if available
            if getattr(self, "_ms_mom_results", None):
                filtered = self._ms_apply_quant_filter(self._ms_mom_results)
                self.after(0, lambda r=filtered: self._ms_repopulate_quant(r))
        else:
            self._ms_quant_btn.config(bg=BG_SECTION, fg=DIM)
            # Restore original if available
            if getattr(self, "_ms_mom_results", None):
                self.after(0, lambda r=self._ms_mom_results: self._ms_repopulate_quant(r))

    def _ms_apply_quant_filter(self, mom_results):
        """Filter momentum results using quant brain criteria."""
        if not self._ms_quant_mode.get():
            return mom_results
        filtered = []
        for r in (mom_results or []):
            try:
                tkr = r.get("ticker", "")
                qb = run_quant_brain(tkr, None, {})
                ev = qb.get("statistical_edge", {}).get("expected_value", 0)
                composite = qb.get("factors", {}).get("composite", 0)
                regime = qb.get("regime", {}).get("regime", "")
                if ev > 0 and composite > 6 and regime != "Trending Down":
                    r2 = dict(r)
                    r2["_qb"] = qb
                    filtered.append(r2)
            except Exception:
                pass
        filtered.sort(key=lambda x: x.get("_qb", {}).get(
            "statistical_edge", {}).get("expected_value", 0), reverse=True)
        return filtered

    def _ms_repopulate_quant(self, results):
        """Re-populate the momentum tree with quant-filtered or restored results."""
        try:
            if not hasattr(self, "_ms_mom_tree"):
                return
            for row in self._ms_mom_tree.get_children():
                self._ms_mom_tree.delete(row)
            for r in (results or []):
                ticker = r.get("ticker", "")
                score = r.get("score", 0)
                reason = r.get("reason", "")
                tags = r.get("tags", "")
                qb_tag = ""
                if "_qb" in r:
                    ev = r["_qb"].get("statistical_edge", {}).get("expected_value", 0)
                    qb_tag = f" [EV:{ev:+.1f}%]"
                self._ms_mom_tree.insert("", "end", values=(ticker, score, reason + qb_tag, tags))
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # MOMENTUM SCREENER  — new tab
    # ─────────────────────────────────────────────────────────────────────────

    def _build_momentum_screener(self):
        """Build the Momentum Screener tab with shortlist, post-earnings, RS, and gap sections."""
        ms_canvas = tk.Canvas(self._tab_momentum, bg=BG, highlightthickness=0)
        ms_scroll = ttk.Scrollbar(self._tab_momentum, orient="vertical", command=ms_canvas.yview)
        self._ms_inner = tk.Frame(ms_canvas, bg=BG)
        self._ms_inner.bind(
            "<Configure>",
            lambda e: ms_canvas.configure(scrollregion=ms_canvas.bbox("all")),
        )
        ms_canvas.create_window((0, 0), window=self._ms_inner, anchor="nw", tags="inner")
        ms_canvas.configure(yscrollcommand=ms_scroll.set)
        ms_canvas.pack(side="left", fill="both", expand=True)
        ms_scroll.pack(side="right", fill="y")
        ms_canvas.bind("<Configure>", lambda e: ms_canvas.itemconfig("inner", width=e.width))

        def _ms_wheel(e):
            ms_canvas.yview_scroll(int(-1 * (e.delta / 120)) if getattr(e, "delta", 0) else 0, "units")
            return "break"
        def _ms_wheel_up(_e): ms_canvas.yview_scroll(-1, "units"); return "break"
        def _ms_wheel_dn(_e): ms_canvas.yview_scroll(1, "units"); return "break"
        def _bind_ms_wheel(w):
            cls = w.winfo_class() if hasattr(w, "winfo_class") else ""
            if cls not in ("TScrollbar", "Scrollbar", "Treeview", "Text", "Entry", "TEntry", "Spinbox"):
                w.bind("<MouseWheel>", _ms_wheel)
                w.bind("<Button-4>", _ms_wheel_up)
                w.bind("<Button-5>", _ms_wheel_dn)
            for ch in w.winfo_children():
                _bind_ms_wheel(ch)
        ms_canvas.bind("<MouseWheel>", _ms_wheel)
        ms_canvas.bind("<Button-4>", _ms_wheel_up)
        ms_canvas.bind("<Button-5>", _ms_wheel_dn)
        self._bind_ms_wheel = _bind_ms_wheel

        f = self._ms_inner
        self._ms_running = False
        self._ms_stop_flag = False
        self._ms_cached_universe = None  # expanded universe, built once per session
        # track results per sub-screener for shortlist aggregation
        self._ms_pe_results = []    # post-earnings
        self._ms_rs_results = []    # relative strength
        self._ms_gap_results = []   # gap scanner
        self._ms_mom_results = []   # original momentum screener
        # heat map + filter state
        self._hm_sector_data = []
        self._hm_top3_sectors = set()
        self._ms_active_sectors = {"All"}
        self._ms_qf_vars = {}
        self._ms_qf_btns = {}
        self._ms_sector_btns = {}
        self._ms_sort_var = tk.StringVar(value="Momentum Score")

        # ── SECTOR HEAT MAP ANNOUNCEMENT BOARD ───────────────────────
        self._hm_outer, hm_card = _make_card(
            f, title="WHERE MOMENTUM IS THIS WEEK",
            border_color=ACCENT, padx=14, pady=12,
            margin_x=12, margin_y=(8, 4))
        hm_top = tk.Frame(hm_card, bg=BG_CARD)
        hm_top.pack(fill="x")
        self._hm_status_lbl = tk.Label(
            hm_top, text="Loading sector heat map...",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
        self._hm_status_lbl.pack(side="left", fill="x", expand=True)
        self._hm_retry_btn = tk.Button(
            hm_top, text="Retry news", font=FONT_XS, bg=BG_SECTION, fg=DIM,
            relief="flat", padx=8, pady=1, cursor="hand2",
            command=self._sector_heatmap_retry_news)
        # Hidden until needed
        self._hm_retry_btn.pack(side="right", padx=(0, 6))
        self._hm_retry_btn.pack_forget()
        tk.Button(
            hm_top, text="Refresh", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
            relief="flat", padx=10, pady=2, cursor="hand2",
            command=self._sector_heatmap_refresh).pack(side="right")
        # Horizontal scrollable area for sector cards
        hm_scroll_outer = tk.Frame(hm_card, bg=BG_CARD)
        hm_scroll_outer.pack(fill="x", pady=(8, 0))
        hm_canvas = tk.Canvas(hm_scroll_outer, bg=BG_CARD, highlightthickness=0, height=150)
        hm_xscroll = ttk.Scrollbar(hm_scroll_outer, orient="horizontal", command=hm_canvas.xview)
        self._hm_cards_frame = tk.Frame(hm_canvas, bg=BG_CARD)
        self._hm_cards_frame.bind(
            "<Configure>",
            lambda e: hm_canvas.configure(scrollregion=hm_canvas.bbox("all")))
        hm_canvas.create_window((0, 0), window=self._hm_cards_frame, anchor="nw")
        hm_canvas.configure(xscrollcommand=hm_xscroll.set)
        hm_canvas.pack(fill="x", expand=True)
        hm_xscroll.pack(fill="x")
        # Auto-load on app open
        self.after(800, self._sector_heatmap_refresh)
        # Pre-build the expanded universe in the background so count shows before first scan
        self.after(1200, lambda: threading.Thread(
            target=self._ms_prefetch_universe, daemon=True).start())

        # ── Launch-screen prompt (shown until first scan runs) ─────────
        self._ms_launch_outer, lp_card = _make_card(
            f, title=None, border_color=ORANGE_C, padx=24, pady=20,
            margin_x=12, margin_y=(12, 4))
        tk.Label(lp_card, text="Find This Week's Best Momentum Trades",
                 font=FONT_H1, bg=BG_CARD, fg=ORANGE_C).pack(anchor="w")
        tk.Label(lp_card,
                 text="Run the screener to find stocks with strong momentum, recent gaps, "
                      "and insider activity — then get Claude's entry, stop, and target for each.",
                 font=FONT_SM, bg=BG_CARD, fg=DIM, wraplength=900, justify="left").pack(
                      anchor="w", pady=(6, 0))
        tk.Button(
            lp_card, text="  Run Momentum Scan  →", font=("Segoe UI", 11, "bold"),
            bg=ORANGE_C, fg="#000", activebackground="#e59400",
            relief="flat", padx=18, pady=6, cursor="hand2",
            command=self._run_momentum_screener).pack(anchor="w", pady=(14, 0))

        # ── Control card ──────────────────────────────────────────────
        _, ctrl = _make_card(f, title=None, border_color=ORANGE_C,
                             padx=16, pady=12, margin_x=12, margin_y=(8, 4))
        ctrl_top = tk.Frame(ctrl, bg=BG_CARD)
        ctrl_top.pack(fill="x")
        tk.Label(ctrl_top, text="Momentum Screener Suite  (Claude AI + Web Search)",
                 font=FONT_H2, bg=BG_CARD, fg=ORANGE_C).pack(side="left")

        self._ms_scan_btn = tk.Button(
            ctrl_top, text="  Run All Screeners", font=("Segoe UI", 10, "bold"),
            bg=ORANGE_C, fg="#000", activebackground="#e59400",
            relief="flat", padx=14, pady=3, cursor="hand2",
            command=self._run_momentum_screener)
        self._ms_scan_btn.pack(side="right")

        self._ms_stop_btn = tk.Button(
            ctrl_top, text="Stop", font=FONT_SM, bg=RED_C, fg="#fff",
            activebackground="#ee5a24", relief="flat", padx=10, pady=2,
            cursor="hand2", command=self._stop_momentum_screener)
        self._ms_stop_btn.pack(side="right", padx=(0, 8))
        self._ms_stop_btn.pack_forget()

        self._ms_quant_mode = tk.BooleanVar(value=False)
        self._ms_quant_btn = tk.Button(
            ctrl_top, text="⚡ Quant Mode", font=FONT_SM,
            bg=BG_SECTION, fg=DIM, relief="flat", padx=10, pady=2,
            cursor="hand2", command=self._ms_toggle_quant_mode)
        self._ms_quant_btn.pack(side="right", padx=(0, 8))

        tk.Label(ctrl, wraplength=1100, justify="left",
                 font=FONT_SM, bg=BG_CARD, fg=DIM,
                 text=(
                     "Runs four screeners in parallel: Momentum (RSI/SMA/vol), "
                     "Post-Earnings Gap, Relative Strength vs sector ETF, Gap Scanner.\n"
                     "Stocks appearing in 2+ screeners are elevated to the Weekly Trade Shortlist "
                     "and evaluated by Claude with live web search."
                 )).pack(anchor="w", pady=(6, 0))

        opts_row = tk.Frame(ctrl, bg=BG_CARD)
        opts_row.pack(fill="x", pady=(8, 0))
        tk.Label(opts_row, text="Tickers (comma-sep, blank = S&P 500 + Nasdaq 100 + Dow 30):",
                 font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left")
        self._ms_tickers_var = tk.StringVar()
        tk.Entry(opts_row, textvariable=self._ms_tickers_var,
                 font=FONT_MONO_SM, width=50, bg=BG_SECTION, fg=FG,
                 insertbackground=FG, relief="flat").pack(side="left", padx=(6, 0))

        self._ms_universe_lbl = tk.Label(
            ctrl, text="Universe: building... (S&P 500 + Nasdaq 100 + Dow 30, deduplicated)",
            font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_universe_lbl.pack(anchor="w", pady=(2, 0))

        self._ms_progress_lbl = tk.Label(
            ctrl, text="Click 'Run All Screeners' to begin.",
            font=FONT_SM, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_progress_lbl.pack(anchor="w", pady=(6, 0))

        self._ms_progress_bar = ttk.Progressbar(
            ctrl, orient="horizontal", mode="determinate", length=600)
        # Hidden until scan starts

        self._ms_last_scan_lbl = tk.Label(
            ctrl, text="", font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_last_scan_lbl.pack(anchor="w")

        # scan result cache
        self._ms_scan_cache = None       # dict with results + timestamp
        self._ms_scan_cache_time = None  # datetime of last completed scan

        # ── Weekly Trade Shortlist ────────────────────────────────────
        self._ms_shortlist_outer, sl_card = _make_card(
            f, title="This Week's Trades  (2+ screener hits  +  Claude verdict)",
            border_color=GREEN_C, padx=12, pady=10, margin_x=12, margin_y=(4, 4))
        sl_hdr = tk.Frame(sl_card, bg=BG_CARD)
        sl_hdr.pack(fill="x")
        tk.Label(sl_hdr, font=FONT_SM, bg=BG_CARD, fg=DIM,
                 text="Stocks appearing in 2+ screeners below. Claude adds catalyst, entry, stop, target.").pack(side="left")
        tk.Button(sl_hdr, text="⛶ Full Screen", font=FONT_XS, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=8, pady=2, cursor="hand2",
                  command=lambda: self._ms_open_fullscreen(
                      self._ms_sl_tree, "This Week's Trades — Full Screen")).pack(side="right")
        sl_cols = ("ticker", "verdict", "catalyst", "entry", "stop", "target", "screeners")
        self._ms_sl_tree = ttk.Treeview(sl_card, columns=sl_cols,
                                        show="headings", height=6, selectmode="browse")
        sl_heads = {"ticker": "Ticker", "verdict": "Verdict", "catalyst": "Catalyst",
                    "entry": "Entry", "stop": "Stop (-4%)", "target": "Target (+8%)",
                    "screeners": "In Screeners"}
        sl_widths = {"ticker": 72, "verdict": 72, "catalyst": 420,
                     "entry": 70, "stop": 80, "target": 80, "screeners": 150}
        for c in sl_cols:
            self._ms_sl_tree.heading(c, text=sl_heads[c])
            self._ms_sl_tree.column(c, width=sl_widths[c],
                                    anchor="w" if c in ("catalyst", "screeners") else "center")
        self._ms_sl_tree.tag_configure("buy",  foreground=GREEN_C, background="#0d2e1f")
        self._ms_sl_tree.tag_configure("wait", foreground=ORANGE_C)
        self._ms_sl_tree.tag_configure("pass_", foreground=DIM)
        sl_vsb = ttk.Scrollbar(sl_card, orient="vertical", command=self._ms_sl_tree.yview)
        sl_hsb = ttk.Scrollbar(sl_card, orient="horizontal", command=self._ms_sl_tree.xview)
        self._ms_sl_tree.configure(yscrollcommand=sl_vsb.set, xscrollcommand=sl_hsb.set)
        sl_f = tk.Frame(sl_card, bg=BG_CARD)
        sl_f.pack(fill="both", expand=True, pady=(6, 0))
        self._ms_sl_tree.grid(row=0, column=0, sticky="nsew", in_=sl_f)
        sl_vsb.grid(row=0, column=1, sticky="ns", in_=sl_f)
        sl_hsb.grid(row=1, column=0, sticky="ew", in_=sl_f)
        sl_f.grid_rowconfigure(0, weight=1)
        sl_f.grid_columnconfigure(0, weight=1)
        self._ms_sl_tree.bind("<Double-1>", self._ms_on_double_click_sl)

        # ── Post-Earnings Momentum ────────────────────────────────────
        _, pe_card = _make_card(f, title="Post-Earnings Momentum  (gapped up 3%+ on earnings, holding)",
                                border_color=BLUE_C, padx=12, pady=8,
                                margin_x=12, margin_y=(4, 4))
        pe_hdr = tk.Frame(pe_card, bg=BG_CARD)
        pe_hdr.pack(fill="x")
        tk.Label(pe_hdr, font=FONT_XS, bg=BG_CARD, fg=DIM,
                 text="Earnings in past 5 days  |  Gap 3%+  |  Volume 2x+  |  Price still above gap open  |  RSI 45-80").pack(side="left")
        tk.Button(pe_hdr, text="⛶ Full Screen", font=FONT_XS, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=8, pady=2, cursor="hand2",
                  command=lambda: self._ms_open_fullscreen(
                      self._ms_pe_tree, "Post-Earnings Momentum — Full Screen")).pack(side="right")
        pe_cols = ("ticker", "gap_pct", "vol_ratio", "rsi", "days_since", "price", "sma20")
        pe_f = tk.Frame(pe_card, bg=BG_CARD)
        pe_f.pack(fill="both", expand=True, pady=(4, 0))
        pe_f.grid_rowconfigure(0, weight=1)
        pe_f.grid_columnconfigure(0, weight=1)
        self._ms_pe_tree = ttk.Treeview(pe_f, columns=pe_cols,
                                        show="headings", height=8, selectmode="browse")
        pe_heads = {"ticker": "Ticker", "gap_pct": "Gap %", "vol_ratio": "Vol Ratio",
                    "rsi": "RSI", "days_since": "Days Ago", "price": "Price", "sma20": "> SMA20"}
        pe_widths = {"ticker": 72, "gap_pct": 70, "vol_ratio": 80,
                     "rsi": 60, "days_since": 80, "price": 80, "sma20": 70}
        for c in pe_cols:
            self._ms_pe_tree.heading(c, text=pe_heads[c])
            self._ms_pe_tree.column(c, width=pe_widths[c], anchor="center")
        self._ms_pe_tree.tag_configure("yes", foreground=GREEN_C)
        pe_vsb = ttk.Scrollbar(pe_f, orient="vertical", command=self._ms_pe_tree.yview)
        self._ms_pe_tree.configure(yscrollcommand=pe_vsb.set)
        self._ms_pe_tree.grid(row=0, column=0, sticky="nsew")
        pe_vsb.grid(row=0, column=1, sticky="ns")
        self._ms_pe_tree.bind("<Double-1>", self._ms_on_double_click_generic)
        self._ms_pe_status_lbl = tk.Label(pe_card, text="⏳ Waiting...", font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_pe_status_lbl.pack(anchor="w", pady=(2, 0))

        # ── Relative Strength Ranker ──────────────────────────────────
        _, rs_card = _make_card(f, title="Relative Strength vs Sector ETF",
                                border_color=ACCENT, padx=12, pady=8,
                                margin_x=12, margin_y=(4, 4))
        rs_hdr = tk.Frame(rs_card, bg=BG_CARD)
        rs_hdr.pack(fill="x")
        tk.Label(rs_hdr, font=FONT_XS, bg=BG_CARD, fg=DIM,
                 text="RS = stock return minus sector ETF return for each period. Sorted by composite score descending.").pack(side="left")
        tk.Button(rs_hdr, text="⛶ Full Screen", font=FONT_XS, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=8, pady=2, cursor="hand2",
                  command=lambda: self._ms_open_fullscreen(
                      self._ms_rs_tree, "Relative Strength — Full Screen")).pack(side="right")
        rs_cols = ("ticker", "sector", "rs_5d", "rs_10d", "rs_20d", "score")
        rs_f = tk.Frame(rs_card, bg=BG_CARD)
        rs_f.pack(fill="both", expand=True, pady=(4, 0))
        rs_f.grid_rowconfigure(0, weight=1)
        rs_f.grid_columnconfigure(0, weight=1)
        self._ms_rs_tree = ttk.Treeview(rs_f, columns=rs_cols,
                                        show="headings", height=10, selectmode="browse")
        rs_heads = {"ticker": "Ticker", "sector": "Sector",
                    "rs_5d": "RS 5D", "rs_10d": "RS 10D", "rs_20d": "RS 20D", "score": "Score"}
        rs_widths = {"ticker": 72, "sector": 140, "rs_5d": 70, "rs_10d": 70, "rs_20d": 70, "score": 70}
        for c in rs_cols:
            self._ms_rs_tree.heading(c, text=rs_heads[c])
            self._ms_rs_tree.column(c, width=rs_widths[c],
                                    anchor="w" if c == "sector" else "center")
        self._ms_rs_tree.tag_configure("strong", foreground=GREEN_C)
        self._ms_rs_tree.tag_configure("weak",   foreground=RED_C)
        rs_vsb = ttk.Scrollbar(rs_f, orient="vertical", command=self._ms_rs_tree.yview)
        self._ms_rs_tree.configure(yscrollcommand=rs_vsb.set)
        self._ms_rs_tree.grid(row=0, column=0, sticky="nsew")
        rs_vsb.grid(row=0, column=1, sticky="ns")
        self._ms_rs_tree.bind("<Double-1>", self._ms_on_double_click_generic)
        self._ms_rs_status_lbl = tk.Label(rs_card, text="⏳ Waiting...", font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_rs_status_lbl.pack(anchor="w", pady=(2, 0))

        # ── Gap Scanner ───────────────────────────────────────────────
        _, gap_card = _make_card(f, title="Gap Scanner  (gapped up this week, still holding)",
                                 border_color=ORANGE_C, padx=12, pady=8,
                                 margin_x=12, margin_y=(4, 4))
        gap_hdr = tk.Frame(gap_card, bg=BG_CARD)
        gap_hdr.pack(fill="x")
        tk.Label(gap_hdr, font=FONT_XS, bg=BG_CARD, fg=DIM,
                 text="Gap 3%+  |  Volume 1.5x+ 20-day avg  |  Current price >= gap open").pack(side="left")
        tk.Button(gap_hdr, text="⛶ Full Screen", font=FONT_XS, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=8, pady=2, cursor="hand2",
                  command=lambda: self._ms_open_fullscreen(
                      self._ms_gap_tree, "Gap Scanner — Full Screen")).pack(side="right")
        gap_cols = ("ticker", "gap_pct", "gap_date", "vol_ratio", "holding", "price")
        gap_f = tk.Frame(gap_card, bg=BG_CARD)
        gap_f.pack(fill="both", expand=True, pady=(4, 0))
        gap_f.grid_rowconfigure(0, weight=1)
        gap_f.grid_columnconfigure(0, weight=1)
        self._ms_gap_tree = ttk.Treeview(gap_f, columns=gap_cols,
                                         show="headings", height=8, selectmode="browse")
        gap_heads = {"ticker": "Ticker", "gap_pct": "Gap %", "gap_date": "Date",
                     "vol_ratio": "Vol Ratio", "holding": "Gap Holding", "price": "Price"}
        gap_widths = {"ticker": 72, "gap_pct": 70, "gap_date": 90,
                      "vol_ratio": 80, "holding": 90, "price": 80}
        for c in gap_cols:
            self._ms_gap_tree.heading(c, text=gap_heads[c])
            self._ms_gap_tree.column(c, width=gap_widths[c], anchor="center")
        self._ms_gap_tree.tag_configure("holding",     foreground=GREEN_C)
        self._ms_gap_tree.tag_configure("not_holding", foreground=DIM)
        gap_vsb = ttk.Scrollbar(gap_f, orient="vertical", command=self._ms_gap_tree.yview)
        self._ms_gap_tree.configure(yscrollcommand=gap_vsb.set)
        self._ms_gap_tree.grid(row=0, column=0, sticky="nsew")
        gap_vsb.grid(row=0, column=1, sticky="ns")
        self._ms_gap_tree.bind("<Double-1>", self._ms_on_double_click_generic)
        self._ms_gap_status_lbl = tk.Label(gap_card, text="⏳ Waiting...", font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_gap_status_lbl.pack(anchor="w", pady=(2, 0))

        # ── Original Momentum Screener results ────────────────────────
        _, res_card = _make_card(f, title="Momentum Filter  (10d chg -5–60%, RSI 30–85, vol ≥0.7x)",
                                 border_color=BG_CARD_BORDER,
                                 padx=12, pady=8, margin_x=12, margin_y=(4, 4))

        # ── Filter bar ────────────────────────────────────────────────
        filter_outer = tk.Frame(res_card, bg=BG_CARD)
        filter_outer.pack(fill="x", pady=(0, 8))

        # Row 1: Sector toggle buttons
        sec_row = tk.Frame(filter_outer, bg=BG_CARD)
        sec_row.pack(fill="x", pady=(0, 3))
        tk.Label(sec_row, text="Sector:", font=FONT_XS, bg=BG_CARD,
                 fg=DIM, width=7, anchor="w").pack(side="left")
        _sectors_list = ["All", "Technology", "Financials", "Healthcare", "Energy",
                         "Industrials", "Cons. Disc", "Cons. Staples", "Utilities",
                         "Real Estate", "Communications", "Materials"]
        for _sec in _sectors_list:
            _s = _sec
            _btn = tk.Button(
                sec_row, text=_sec, font=FONT_XS,
                bg=ACCENT if _sec == "All" else BG_SECTION,
                fg="#000" if _sec == "All" else DIM,
                relief="flat", padx=5, pady=1, cursor="hand2",
                command=lambda s=_s: self._ms_toggle_sector(s))
            _btn.pack(side="left", padx=(0, 2))
            self._ms_sector_btns[_sec] = _btn

        # Row 2: Quick filters
        qf_row = tk.Frame(filter_outer, bg=BG_CARD)
        qf_row.pack(fill="x", pady=(0, 3))
        tk.Label(qf_row, text="Quick:", font=FONT_XS, bg=BG_CARD,
                 fg=DIM, width=7, anchor="w").pack(side="left")
        for _key, _label in (
            ("hot_sectors",   "🔥 Hot Sectors Only"),
            ("post_earnings", "📈 Post-Earnings Only"),
            ("gap_hold",      "⚡ Gap & Hold Only"),
            ("top_rs",        "💪 Top RS Only"),
        ):
            _k = _key
            _var = tk.BooleanVar(value=False)
            self._ms_qf_vars[_key] = _var
            _btn = tk.Button(
                qf_row, text=_label, font=FONT_XS,
                bg=BG_SECTION, fg=DIM,
                relief="flat", padx=6, pady=1, cursor="hand2",
                command=lambda k=_k: self._ms_toggle_qf(k))
            _btn.pack(side="left", padx=(0, 4))
            self._ms_qf_btns[_key] = _btn

        # Row 3: Sort by
        sort_row = tk.Frame(filter_outer, bg=BG_CARD)
        sort_row.pack(fill="x")
        tk.Label(sort_row, text="Sort by:", font=FONT_XS, bg=BG_CARD,
                 fg=DIM, width=7, anchor="w").pack(side="left")
        _sort_cb = ttk.Combobox(sort_row, textvariable=self._ms_sort_var,
                                values=["Momentum Score", "10-Day Change", "RSI",
                                        "Volume Ratio", "Relative Strength"],
                                state="readonly", width=20)
        _sort_cb.pack(side="left")
        _sort_cb.bind("<<ComboboxSelected>>", lambda e: self._ms_apply_filters())
        tk.Button(sort_row, text="⛶ Full Screen", font=FONT_XS, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=8, pady=1, cursor="hand2",
                  command=lambda: self._ms_open_fullscreen(
                      self._ms_tree, "Momentum Filter — Full Screen")).pack(side="right")

        ms_cols = ("rank", "ticker", "sector", "industry", "verdict", "score", "chg10d", "rsi", "vol_ratio", "catalyst")
        _ms_style = ttk.Style()
        _ms_style.configure("MS.Treeview", background=BG_CARD, foreground=FG,
                            fieldbackground=BG_CARD, rowheight=24, font=FONT_XS)
        _ms_style.configure("MS.Treeview.Heading", background=BG_SECTION, foreground=ACCENT, font=FONT_XS)
        _ms_style.map("MS.Treeview", background=[("selected", BG_CARD_ALT)])
        ms_tree_f = tk.Frame(res_card, bg=BG_CARD)
        ms_tree_f.pack(fill="both", expand=True)
        ms_tree_f.grid_rowconfigure(0, weight=1)
        ms_tree_f.grid_columnconfigure(0, weight=1)
        self._ms_tree = ttk.Treeview(ms_tree_f, columns=ms_cols, style="MS.Treeview",
                                     show="headings", height=10, selectmode="browse")
        ms_heads = {"rank": "#", "ticker": "Ticker", "sector": "Sector", "industry": "Industry",
                    "verdict": "Verdict", "score": "Score", "chg10d": "10d %", "rsi": "RSI",
                    "vol_ratio": "Vol Ratio", "catalyst": "Catalyst / Rationale"}
        ms_widths = {"rank": 36, "ticker": 72, "sector": 120, "industry": 160,
                     "verdict": 72, "score": 60, "chg10d": 70, "rsi": 60, "vol_ratio": 80, "catalyst": 400}
        for c in ms_cols:
            self._ms_tree.heading(c, text=ms_heads[c])
            self._ms_tree.column(c, width=ms_widths[c],
                                 anchor="w" if c in ("catalyst", "sector", "industry") else "center")
        self._ms_tree.tag_configure("buy",   foreground=GREEN_C, background="#0d2e1f")
        self._ms_tree.tag_configure("wait",  foreground=ORANGE_C)
        self._ms_tree.tag_configure("pass_", foreground=DIM)
        ms_vsb = ttk.Scrollbar(ms_tree_f, orient="vertical", command=self._ms_tree.yview)
        ms_hsb = ttk.Scrollbar(ms_tree_f, orient="horizontal", command=self._ms_tree.xview)
        self._ms_tree.configure(yscrollcommand=ms_vsb.set, xscrollcommand=ms_hsb.set)
        self._ms_tree.grid(row=0, column=0, sticky="nsew")
        ms_vsb.grid(row=0, column=1, sticky="ns")
        ms_hsb.grid(row=1, column=0, sticky="ew")
        self._ms_tree.bind("<Double-1>", self._ms_on_double_click)
        self._ms_mom_status_lbl = tk.Label(res_card, text="⏳ Waiting...", font=FONT_XS, bg=BG_CARD, fg=DIM, anchor="w")
        self._ms_mom_status_lbl.pack(anchor="w", pady=(2, 0))

        # ── Claude Analysis Detail ────────────────────────────────────
        _, det_card = _make_card(f, title="Claude Analysis Detail",
                                 padx=8, pady=8, fill="both", expand=True,
                                 margin_x=12, margin_y=(2, 8))
        self._ms_detail = scrolledtext.ScrolledText(
            det_card, font=FONT_MONO_SM, bg=BG_SECTION, fg=FG,
            insertbackground=FG, relief="flat", wrap="word", height=12,
            highlightthickness=1, highlightbackground=BG_CARD_BORDER,
            highlightcolor=BG_CARD_BORDER)
        self._ms_detail.pack(fill="both", expand=True)
        self._ms_detail.insert("1.0",
            "Click 'Run All Screeners' to begin.\n\n"
            "Four screeners run in parallel:\n"
            "  1. Momentum Filter  — 10d change -5–60%, RSI 30–85, vol ≥0.7x\n"
            "  2. Post-Earnings    — gapped up 3%+ on earnings day, volume 2x+, still holding\n"
            "  3. Relative Strength — outperforming sector ETF over 5/10/20 days\n"
            "  4. Gap Scanner      — gapped up this week, gap still intact\n\n"
            "Stocks in 2+ screeners go to the Weekly Trade Shortlist with Claude entry/stop/target.\n"
            "Double-click any row to analyze it in the Overview tab.")
        self._bind_ms_wheel(self._ms_inner)

    # ── Sector Heat Map ────────────────────────────────────────────────

    def _sector_heatmap_refresh(self):
        if getattr(self, "_hm_status_lbl", None):
            self._hm_status_lbl.config(text="Fetching sector data...", fg=DIM)
        threading.Thread(target=self._sector_heatmap_worker, daemon=True).start()

    def _sector_heatmap_retry_news(self):
        """Re-run only the news catalyst API calls without re-fetching ETF/earnings data."""
        sd_ref = getattr(self, "_hm_sector_data", None)
        if not sd_ref:
            return
        self._hm_status_lbl.config(text="Retrying news catalysts...", fg=DIM)
        self._hm_retry_btn.pack_forget()
        # Reset any previously added s4 scores and catalysts before retrying
        for _sd in sd_ref:
            _sd["catalyst"] = "Fetching news catalysts..."

        import concurrent.futures as _cf2

        _CLAUDE_MAP = {
            "Technology": "Technology", "Financials": "Financials",
            "Healthcare": "Healthcare", "Energy": "Energy",
            "Industrials": "Industrials",
            "Consumer Discretionary": "Cons. Disc",
            "Consumer Staples": "Cons. Staples",
            "Utilities": "Utilities", "Real Estate": "Real Estate",
            "Communications": "Communications", "Materials": "Materials",
        }
        _BATCH_A = ("Technology", "Financials", "Healthcare", "Energy",
                    "Industrials", "Consumer Discretionary")
        _BATCH_B = ("Consumer Staples", "Utilities", "Real Estate",
                    "Communications", "Materials")
        _today = dt.date.today()

        def _retry_worker():
            def _call_batch(sector_names):
                _sec_list = ", ".join(sector_names)
                _prompt = (
                    f"Today is {_today.strftime('%Y-%m-%d')}. Search for the most important sector-moving news "
                    f"from the past 5 days. For each of these sectors return a news score 0-2 "
                    f"and one sentence catalyst: {_sec_list}. "
                    f"Format each line exactly as: SECTOR|SCORE|CATALYST"
                )
                return _llm_call(_prompt, max_tokens=400, use_web_search=True)

            news_scores = {}
            news_catalysts = {}
            any_partial = False
            with _cf2.ThreadPoolExecutor(max_workers=2) as _pool:
                _fut_a = _pool.submit(_call_batch, _BATCH_A)
                _fut_b = _pool.submit(_call_batch, _BATCH_B)
                for _fut, _batch in ((_fut_a, _BATCH_A), (_fut_b, _BATCH_B)):
                    try:
                        _text = _fut.result(timeout=120)
                        for _line in _text.splitlines():
                            _parts = _line.strip().split("|")
                            if len(_parts) >= 3:
                                _m = _CLAUDE_MAP.get(_parts[0].strip(), "")
                                if _m:
                                    try:
                                        news_scores[_m] = max(0, min(2, int(_parts[1].strip())))
                                    except ValueError:
                                        pass
                                    news_catalysts[_m] = _parts[2].strip()
                    except Exception:
                        any_partial = True
                        for _sn in _batch:
                            _m = _CLAUDE_MAP.get(_sn, "")
                            if _m and _m not in news_catalysts:
                                news_catalysts[_m] = "Unavailable"

            for _sd in sd_ref:
                _sn = _sd["name"]
                _sd["composite"] = _sd["composite"] + news_scores.get(_sn, 0)
                _sd["catalyst"] = news_catalysts.get(_sn, "")
            sd_ref.sort(key=lambda x: x["composite"], reverse=True)
            self.after(0, lambda d=list(sd_ref): self._sector_heatmap_paint(d))
            if any_partial:
                self.after(0, lambda: (
                    self._hm_status_lbl.config(text="⚠ Some news data unavailable", fg=ORANGE_C),
                    self._hm_retry_btn.pack(side="right", padx=(0, 6)),
                ))
            else:
                self.after(0, lambda: (
                    self._hm_status_lbl.config(text="", fg=DIM),
                    self._hm_retry_btn.pack_forget(),
                ))

        threading.Thread(target=_retry_worker, daemon=True).start()

    def _sector_heatmap_worker(self):
        import concurrent.futures as _cf
        SECTOR_ETFS = {
            "Technology": "XLK", "Financials": "XLF", "Healthcare": "XLV",
            "Energy": "XLE", "Industrials": "XLI", "Cons. Disc": "XLY",
            "Cons. Staples": "XLP", "Utilities": "XLU", "Real Estate": "XLRE",
            "Communications": "XLC", "Materials": "XLB",
        }
        SUB_ETFS = {
            "Technology":    ["SOXX", "IGV", "HACK", "SKYY"],
            "Financials":    ["KRE", "KBE", "IAI"],
            "Healthcare":    ["IBB", "XBI", "IHI"],
            "Energy":        ["XOP", "OIH", "AMLP"],
            "Industrials":   ["ITA", "XTN", "PAVE"],
            "Cons. Disc":    ["XRT", "JETS"],
            "Communications":["FONE", "SOCL"],
            "Materials":     ["SLX", "COPX", "GDX"],
            "Utilities":     ["UTG", "FUTY"],
            "Real Estate":   ["MORT", "REZ"],
            "Cons. Staples": ["PBJ", "PSCC"],
        }
        SECTOR_YF_MAP = {
            "Technology": ["Technology"],
            "Financials": ["Financial Services", "Financial"],
            "Healthcare": ["Healthcare"],
            "Energy": ["Energy"],
            "Industrials": ["Industrials"],
            "Cons. Disc": ["Consumer Cyclical", "Consumer Discretionary"],
            "Cons. Staples": ["Consumer Defensive", "Consumer Staples"],
            "Utilities": ["Utilities"],
            "Real Estate": ["Real Estate"],
            "Communications": ["Communication Services", "Communications"],
            "Materials": ["Basic Materials", "Materials"],
        }
        try:
            all_etfs = list(SECTOR_ETFS.values()) + ["SPY"]
            sub_etf_list = []
            for v in SUB_ETFS.values():
                sub_etf_list.extend(v)
            all_fetch = list(set(all_etfs + sub_etf_list))

            # ── Phase 1: ETF price data (fast batch download) ─────────
            raw = yf.download(all_fetch, period="1mo", interval="1d",
                              progress=False, auto_adjust=True)
            if isinstance(raw.columns, pd.MultiIndex):
                closes = raw["Close"]
                volumes = raw["Volume"]
            else:
                closes = raw[["Close"]].rename(columns={"Close": all_fetch[0]})
                volumes = raw[["Volume"]].rename(columns={"Volume": all_fetch[0]})

            spy_close = closes["SPY"].dropna() if "SPY" in closes.columns else pd.Series(dtype=float)
            spy_5d = float((spy_close.iloc[-1] / spy_close.iloc[-6] - 1) * 100) if len(spy_close) >= 6 else 0.0

            # ── Earnings cluster — parallel fetch (replaces sequential loop) ──
            from scanner import SP500_FALLBACK
            _sp_sample = SP500_FALLBACK[:200] if SP500_FALLBACK else []
            sector_earnings = {s: 0 for s in SECTOR_ETFS}
            _today = dt.date.today()
            _earnings_lock = threading.Lock()

            def _fetch_earnings(_t):
                try:
                    _info = yf.Ticker(_t).fast_info
                    # fast_info doesn't have earnings; fall back to a light info call
                    _full = yf.Ticker(_t).get_info()
                    _sector_yf = (_full.get("sector") or "")
                    _next_e = _full.get("earningsTimestamp") or _full.get("earningsDate")
                    if _next_e:
                        if isinstance(_next_e, (int, float)):
                            _next_d = dt.date.fromtimestamp(_next_e)
                        elif hasattr(_next_e, "date"):
                            _next_d = _next_e.date()
                        else:
                            return
                        if 0 <= (_next_d - _today).days <= 7:
                            for _sn, _yf_names in SECTOR_YF_MAP.items():
                                if any(_sector_yf.lower() in yn.lower() or yn.lower() in _sector_yf.lower()
                                       for yn in _yf_names):
                                    with _earnings_lock:
                                        sector_earnings[_sn] += 1
                                    break
                except Exception:
                    pass

            with _cf.ThreadPoolExecutor(max_workers=20) as _ep:
                _efuts = [_ep.submit(_fetch_earnings, t) for t in _sp_sample]
                try:
                    for _ef in _cf.as_completed(_efuts, timeout=30):
                        try:
                            _ef.result(timeout=5)
                        except Exception:
                            pass
                except Exception:
                    pass  # TimeoutError: proceed with partial earnings data

            # ── Build sector_data with price/earnings signals (no Anthropic yet) ──
            sector_data = []
            for sec_name, etf in SECTOR_ETFS.items():
                try:
                    etf_close = closes[etf].dropna() if etf in closes.columns else pd.Series(dtype=float)
                    etf_vol = volumes[etf].dropna() if etf in volumes.columns else pd.Series(dtype=float)
                    if len(etf_close) < 11:
                        continue
                    chg_5d  = float((etf_close.iloc[-1] / etf_close.iloc[-6]  - 1) * 100)
                    chg_10d = float((etf_close.iloc[-1] / etf_close.iloc[-11] - 1) * 100)
                    vol_ratio = 1.0
                    if len(etf_vol) >= 21:
                        avg20 = float(etf_vol.iloc[-21:-1].mean())
                        if avg20 > 0:
                            vol_ratio = float(etf_vol.iloc[-1]) / avg20

                    s1 = (2 if chg_5d > 3 else (1 if chg_5d > 1 else 0))
                    s1 += (2 if vol_ratio > 1.5 else (1 if vol_ratio > 1.2 else 0))
                    rs = chg_5d - spy_5d
                    s2 = 3 if rs > 2 else (2 if rs > 1 else (1 if rs > 0 else 0))
                    ec = sector_earnings.get(sec_name, 0)
                    s3 = 2 if ec >= 5 else (1 if ec >= 2 else 0)
                    composite = s1 + s2 + s3  # s4 (news) added after Anthropic

                    sub_data = []
                    for sub_etf in SUB_ETFS.get(sec_name, []):
                        try:
                            if sub_etf in closes.columns:
                                _sc = closes[sub_etf].dropna()
                                if len(_sc) >= 6:
                                    sub_data.append((sub_etf, float((_sc.iloc[-1] / _sc.iloc[-6] - 1) * 100)))
                        except Exception:
                            pass
                    sub_data.sort(key=lambda x: x[1], reverse=True)

                    sector_data.append({
                        "name": sec_name, "etf": etf,
                        "chg_5d": chg_5d, "chg_10d": chg_10d, "vol_ratio": vol_ratio,
                        "rs_vs_spy": rs, "earnings_count": ec,
                        "composite": composite,
                        "catalyst": "Fetching news catalysts...",
                        "sub_etfs": sub_data[:2],
                    })
                except Exception:
                    continue

            sector_data.sort(key=lambda x: x["composite"], reverse=True)
            # Paint immediately with price/earnings data — no waiting for Anthropic
            self.after(0, lambda d=sector_data: self._sector_heatmap_paint(d))
            if getattr(self, "_hm_status_lbl", None):
                self.after(0, lambda: self._hm_status_lbl.config(
                    text="Fetching news catalysts...", fg=DIM))

            # ── Phase 2: Anthropic API (deferred, 30s timeout) ───────────
            # Store sector_data on self so the retry button can reach it
            self._hm_sector_data = sector_data

            def _fetch_catalysts(sd_ref=None):
                """Fetch news for all 11 sectors via two parallel API calls."""
                import concurrent.futures as _cf2
                if sd_ref is None:
                    sd_ref = self._hm_sector_data

                _CLAUDE_MAP = {
                    "Technology": "Technology", "Financials": "Financials",
                    "Healthcare": "Healthcare", "Energy": "Energy",
                    "Industrials": "Industrials",
                    "Consumer Discretionary": "Cons. Disc",
                    "Consumer Staples": "Cons. Staples",
                    "Utilities": "Utilities", "Real Estate": "Real Estate",
                    "Communications": "Communications", "Materials": "Materials",
                }

                _BATCH_A = ("Technology", "Financials", "Healthcare", "Energy",
                            "Industrials", "Consumer Discretionary")
                _BATCH_B = ("Consumer Staples", "Utilities", "Real Estate",
                            "Communications", "Materials")

                def _call_batch(sector_names):
                    _today_str = _today.strftime("%Y-%m-%d")
                    _sec_list = ", ".join(sector_names)
                    _prompt = (
                        f"Today is {_today_str}. Search for the most important sector-moving news "
                        f"from the past 5 days. For each of these sectors return a news score 0-2 "
                        f"and one sentence catalyst: {_sec_list}. "
                        f"Format each line exactly as: SECTOR|SCORE|CATALYST"
                    )
                    return _llm_call(_prompt, max_tokens=400, use_web_search=True)

                news_scores = {s: 0 for s in SECTOR_ETFS}
                news_catalysts = {s: "" for s in SECTOR_ETFS}
                any_partial = False

                with _cf2.ThreadPoolExecutor(max_workers=2) as _pool:
                    _fut_a = _pool.submit(_call_batch, _BATCH_A)
                    _fut_b = _pool.submit(_call_batch, _BATCH_B)
                    for _fut, _batch_label in ((_fut_a, "A"), (_fut_b, "B")):
                        try:
                            _text = _fut.result(timeout=120)
                            for _line in _text.splitlines():
                                _parts = _line.strip().split("|")
                                if len(_parts) >= 3:
                                    _mapped = _CLAUDE_MAP.get(_parts[0].strip(), "")
                                    if _mapped:
                                        try:
                                            news_scores[_mapped] = max(0, min(2, int(_parts[1].strip())))
                                        except ValueError:
                                            pass
                                        news_catalysts[_mapped] = _parts[2].strip()
                        except Exception:
                            any_partial = True
                            # Mark affected sectors as unavailable for this batch
                            _batch_sectors = _BATCH_A if _batch_label == "A" else _BATCH_B
                            for _sn_raw in _batch_sectors:
                                _mapped = _CLAUDE_MAP.get(_sn_raw, "")
                                if _mapped and not news_catalysts.get(_mapped):
                                    news_catalysts[_mapped] = "Unavailable"

                # Apply results to sector_data in place and repaint
                for _sd in sd_ref:
                    _sn = _sd["name"]
                    s4 = news_scores.get(_sn, 0)
                    _sd["composite"] = _sd["composite"] + s4
                    _sd["catalyst"] = news_catalysts.get(_sn, "")
                sd_ref.sort(key=lambda x: x["composite"], reverse=True)
                self.after(0, lambda d=list(sd_ref): self._sector_heatmap_paint(d))
                if getattr(self, "_hm_status_lbl", None):
                    if any_partial:
                        self.after(0, lambda: (
                            self._hm_status_lbl.config(
                                text="⚠ Some news data unavailable", fg=ORANGE_C),
                            self._hm_retry_btn.pack(side="right", padx=(0, 6)),
                        ))
                    else:
                        self.after(0, lambda: (
                            self._hm_status_lbl.config(text="", fg=DIM),
                            self._hm_retry_btn.pack_forget(),
                        ))

            threading.Thread(target=_fetch_catalysts, daemon=True).start()

        except Exception as exc:
            self.after(0, lambda e=exc: self._hm_status_lbl.config(
                text=f"Heat map error: {e}", fg=RED_C))

    def _sector_heatmap_paint(self, sector_data: list):
        for w in self._hm_cards_frame.winfo_children():
            w.destroy()
        self._hm_sector_data = sector_data
        top3    = {d["name"] for d in sector_data[:3]}
        bottom3 = {d["name"] for d in sector_data[-3:]}
        self._hm_top3_sectors = top3

        for d in sector_data:
            score = d["composite"]
            score_color = GREEN_C if score >= 7 else (ORANGE_C if score >= 4 else DIM)
            in_top    = d["name"] in top3
            in_bottom = d["name"] in bottom3
            card_bg = "#112211" if in_top else ("#221111" if in_bottom else BG_CARD)
            border_c = GREEN_C if in_top else (RED_C if in_bottom else BG_CARD_BORDER)

            card = tk.Frame(self._hm_cards_frame, bg=card_bg,
                            highlightthickness=1, highlightbackground=border_c,
                            padx=10, pady=8)
            card.pack(side="left", padx=(0, 6), pady=2)

            tk.Label(card, text=d["name"], font=("Segoe UI", 10, "bold"),
                     bg=card_bg, fg=score_color).pack(anchor="w")
            tk.Label(card, text=f"Score: {score}/11", font=FONT_XS,
                     bg=card_bg, fg=score_color).pack(anchor="w")

            if in_top:
                tk.Label(card, text="🔥 HOT THIS WEEK", font=FONT_XS,
                         bg=card_bg, fg=GREEN_C).pack(anchor="w")
            elif in_bottom:
                tk.Label(card, text="⚠ AVOID", font=FONT_XS,
                         bg=card_bg, fg=RED_C).pack(anchor="w")

            tk.Label(card,
                     text=f"ETF: {d['chg_5d']:+.1f}%  |  RS: {d['rs_vs_spy']:+.1f}% vs SPY",
                     font=FONT_XS, bg=card_bg, fg=FG).pack(anchor="w", pady=(2, 0))

            cat = (d.get("catalyst") or "")
            if cat:
                tk.Label(card, text=cat[:72] + ("…" if len(cat) > 72 else ""),
                         font=FONT_XS, bg=card_bg, fg=DIM,
                         wraplength=170, justify="left").pack(anchor="w", pady=(2, 0))

            if in_top and d.get("sub_etfs"):
                chips = tk.Frame(card, bg=card_bg)
                chips.pack(anchor="w", pady=(4, 0))
                for sub_etf, sub_chg in d["sub_etfs"]:
                    arrow = "↑" if sub_chg >= 0 else "↓"
                    chip_fg = GREEN_C if sub_chg >= 0 else RED_C
                    tk.Label(chips, text=f"{sub_etf} {sub_chg:+.1f}% {arrow}",
                             font=FONT_XS, bg=BG_SECTION, fg=chip_fg,
                             padx=4, pady=1, relief="flat").pack(side="left", padx=(0, 3))

        self._hm_status_lbl.config(
            text=(f"Updated {dt.datetime.now().strftime('%H:%M')}  |  "
                  f"Hot: {', '.join(d['name'] for d in sector_data[:3])}  |  "
                  f"Avoid: {', '.join(d['name'] for d in sector_data[-3:])}"),
            fg=DIM)

    # ── Sector / Quick Filters ─────────────────────────────────────────

    def _ms_toggle_sector(self, sector: str):
        if sector == "All":
            self._ms_active_sectors = {"All"}
            for s, btn in self._ms_sector_btns.items():
                btn.config(bg=ACCENT if s == "All" else BG_SECTION,
                           fg="#000" if s == "All" else DIM)
        else:
            self._ms_active_sectors.discard("All")
            self._ms_sector_btns["All"].config(bg=BG_SECTION, fg=DIM)
            if sector in self._ms_active_sectors:
                self._ms_active_sectors.discard(sector)
                self._ms_sector_btns[sector].config(bg=BG_SECTION, fg=DIM)
            else:
                self._ms_active_sectors.add(sector)
                self._ms_sector_btns[sector].config(bg=ACCENT, fg="#000")
            if not self._ms_active_sectors:
                self._ms_active_sectors = {"All"}
                self._ms_sector_btns["All"].config(bg=ACCENT, fg="#000")
        self._ms_apply_filters()

    def _ms_toggle_qf(self, key: str):
        var = self._ms_qf_vars.get(key)
        if var is None:
            return
        new_val = not var.get()
        var.set(new_val)
        btn = self._ms_qf_btns.get(key)
        if btn:
            btn.config(bg=ACCENT if new_val else BG_SECTION,
                       fg="#000" if new_val else DIM)
        self._ms_apply_filters()

    def _ms_apply_filters(self):
        rows = getattr(self, "_ms_mom_results", [])
        if not rows:
            return
        SECTOR_DISPLAY_MAP = {
            "Technology":    ["Technology"],
            "Financials":    ["Financial Services", "Financial"],
            "Healthcare":    ["Healthcare", "Health"],
            "Energy":        ["Energy"],
            "Industrials":   ["Industrials"],
            "Cons. Disc":    ["Consumer Cyclical", "Consumer Discretionary"],
            "Cons. Staples": ["Consumer Defensive", "Consumer Staples"],
            "Utilities":     ["Utilities"],
            "Real Estate":   ["Real Estate"],
            "Communications":["Communication Services", "Communication"],
            "Materials":     ["Basic Materials", "Materials"],
        }
        active_sectors = getattr(self, "_ms_active_sectors", {"All"})
        qf_vars       = getattr(self, "_ms_qf_vars", {})
        sort_key      = getattr(self, "_ms_sort_var", None)
        sort_key      = sort_key.get() if sort_key else "Momentum Score"

        hot_only = qf_vars.get("hot_sectors",   tk.BooleanVar()).get()
        pe_only  = qf_vars.get("post_earnings",  tk.BooleanVar()).get()
        gap_only = qf_vars.get("gap_hold",       tk.BooleanVar()).get()
        rs_only  = qf_vars.get("top_rs",         tk.BooleanVar()).get()

        pe_tickers  = {r["ticker"] for r in getattr(self, "_ms_pe_results",  [])}
        gap_tickers = {r["ticker"] for r in getattr(self, "_ms_gap_results", [])}
        rs_tickers  = {r["ticker"] for r in getattr(self, "_ms_rs_results",  [])}
        top3_sectors = getattr(self, "_hm_top3_sectors", set())

        def _sector_matches(ticker_sector: str, sel_sectors) -> bool:
            for sel in sel_sectors:
                for yf_name in SECTOR_DISPLAY_MAP.get(sel, [sel]):
                    if yf_name.lower() in ticker_sector.lower():
                        return True
            return False

        filtered = []
        for r in rows:
            sigs = r.get("sigs", {})
            ticker = r["ticker"]
            ticker_sector = sigs.get("sector", "")

            if "All" not in active_sectors:
                if not _sector_matches(ticker_sector, active_sectors):
                    continue
            if hot_only and top3_sectors:
                if not _sector_matches(ticker_sector, top3_sectors):
                    continue
            if pe_only  and ticker not in pe_tickers:  continue
            if gap_only and ticker not in gap_tickers: continue
            if rs_only  and ticker not in rs_tickers:  continue

            filtered.append(r)

        def _sort_fn(r):
            sigs = r.get("sigs", {})
            if sort_key == "10-Day Change":     return sigs.get("chg10d",    0)
            if sort_key == "RSI":               return sigs.get("rsi",       0)
            if sort_key == "Volume Ratio":      return sigs.get("vol_ratio", 0)
            if sort_key == "Relative Strength":
                for rs_r in getattr(self, "_ms_rs_results", []):
                    if rs_r["ticker"] == r["ticker"]:
                        return rs_r.get("composite_rs_score", 0) or 0
                return 0
            return r.get("score", 0)  # Momentum Score (default)

        filtered.sort(key=_sort_fn, reverse=True)

        if hasattr(self, "_ms_progress_lbl"):
            self._ms_progress_lbl.config(
                text=f"{len(filtered)} of {len(rows)} stocks passed filters")

        for row in self._ms_tree.get_children():
            self._ms_tree.delete(row)
        for rank, r in enumerate(filtered, 1):
            sigs = r["sigs"]
            tag = "buy" if r["verdict"] == "BUY" else ("wait" if r["verdict"] == "WAIT" else "pass_")
            self._ms_tree.insert("", "end", tags=(tag,), values=(
                rank, r["ticker"],
                sigs.get("sector", ""),
                sigs.get("industry", ""),
                r["verdict"],
                f"{r['score']}/10",
                f"{sigs.get('chg10d', 0):+.1f}%",
                f"{sigs.get('rsi', 0):.1f}",
                f"{sigs.get('vol_ratio', 0):.1f}x",
                (r["catalyst"] or "")[:120],
            ))

    def _ms_prefetch_universe(self):
        """Pre-build the expanded universe label without running the screener."""
        if self._ms_cached_universe:
            return
        try:
            from scanner import load_expanded_universe
            raw = load_expanded_universe()
        except Exception:
            from scanner import SP500_FALLBACK, MOMENTUM_EXTRAS
            raw = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))
        self.after(0, lambda n=len(raw): self._ms_universe_lbl.config(
            text=f"Universe: ~{n} tickers before liquidity filter (S&P 500 + Nasdaq 100 + Dow 30, deduplicated)",
            fg=DIM))

    def _ms_build_and_run_universe(self):
        """Background: fetch expanded universe, apply liquidity filter, cache, then run screener."""
        try:
            from scanner import load_expanded_universe
            raw_universe = load_expanded_universe()
        except Exception:
            from scanner import SP500_FALLBACK, MOMENTUM_EXTRAS
            raw_universe = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))

        self.after(0, lambda n=len(raw_universe): self._ms_universe_lbl.config(
            text=f"Universe: filtering {n} tickers for liquidity (parallel)...", fg=DIM))

        # Liquidity filter — parallel with ThreadPoolExecutor + 5s timeout per ticker
        _liq_lock = threading.Lock()
        liquid = []

        def _check_liquidity(t):
            try:
                info = yf.Ticker(t).fast_info  # fast_info is lighter than .info
                mcap   = getattr(info, "market_cap", None) or 0
                avgvol = getattr(info, "three_month_average_volume", None) or 0
                return t if (mcap >= 500_000_000 and avgvol >= 1_000_000) else None
            except Exception:
                return t  # include on error

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            futs = {ex.submit(_check_liquidity, t): t for t in raw_universe}
            for fut in concurrent.futures.as_completed(futs):
                if self._ms_stop_flag:
                    break
                try:
                    result = fut.result(timeout=5)
                    if result:
                        with _liq_lock:
                            liquid.append(result)
                except Exception:
                    with _liq_lock:
                        liquid.append(futs[fut])  # include on timeout

        liquid = sorted(liquid) if liquid else raw_universe

        self._ms_cached_universe = liquid
        self.after(0, lambda n=len(liquid): self._ms_universe_lbl.config(
            text=f"Universe: {n} tickers (S&P 500 + Nasdaq 100 + Dow 30, deduplicated)", fg=DIM))
        self._momentum_screener_worker(liquid)

    def _stop_momentum_screener(self):
        self._ms_stop_flag = True
        self._ms_progress_lbl.config(text="Stopping...")

    def _run_momentum_screener(self):
        if self._ms_running:
            return
        # Cache freshness check: if results < 15 min old, ask user
        cache_time = getattr(self, "_ms_scan_cache_time", None)
        if cache_time and (dt.datetime.now() - cache_time).total_seconds() < 900:
            age_min = int((dt.datetime.now() - cache_time).total_seconds() // 60)
            age_str = cache_time.strftime("%H:%M")
            dlg = tk.Toplevel(self)
            dlg.title("Use Cached Results?")
            dlg.configure(bg=BG_CARD)
            dlg.resizable(False, False)
            tk.Label(dlg, text=f"Results from {age_str} are cached ({age_min}m ago).",
                     font=FONT_SM, bg=BG_CARD, fg=FG).pack(padx=20, pady=(16, 6))
            tk.Label(dlg, text="Re-scan (slow) or restore from cache (instant)?",
                     font=FONT_XS, bg=BG_CARD, fg=DIM).pack(padx=20, pady=(0, 12))
            btn_row = tk.Frame(dlg, bg=BG_CARD)
            btn_row.pack(pady=(0, 16))
            def _use_cache():
                dlg.destroy()
                self._ms_restore_from_cache()
            def _rescan():
                dlg.destroy()
                self._run_momentum_screener_now()
            tk.Button(btn_row, text="Use Cached", font=FONT_SM, bg=ACCENT, fg="#000",
                      relief="flat", padx=12, pady=4, cursor="hand2",
                      command=_use_cache).pack(side="left", padx=6)
            tk.Button(btn_row, text="Re-scan", font=FONT_SM, bg=BG_SECTION, fg=FG,
                      relief="flat", padx=12, pady=4, cursor="hand2",
                      command=_rescan).pack(side="left", padx=6)
            dlg.transient(self)
            dlg.grab_set()
            return
        self._run_momentum_screener_now()

    def _ms_restore_from_cache(self):
        cache = getattr(self, "_ms_scan_cache", None)
        if not cache:
            return
        for tree in (self._ms_tree, self._ms_pe_tree, self._ms_rs_tree,
                     self._ms_gap_tree, self._ms_sl_tree):
            for row in tree.get_children():
                tree.delete(row)
        self._ms_pe_results  = cache.get("pe", [])
        self._ms_rs_results  = cache.get("rs", [])
        self._ms_gap_results = cache.get("gap", [])
        self._ms_mom_results = cache.get("mom", [])
        self._ms_populate_pe(self._ms_pe_results)
        self._ms_populate_rs(self._ms_rs_results)
        self._ms_populate_gap(self._ms_gap_results)
        for r in self._ms_mom_results:
            self._ms_insert_row(r)
        self._ms_progress_lbl.config(
            text=f"Restored from cache ({self._ms_scan_cache_time.strftime('%H:%M')}). "
                 f"Click 'Run All Screeners' to refresh.")

    def _run_momentum_screener_now(self):
        try:
            from scanner import clear_session_cache
            clear_session_cache()
        except Exception:
            pass
        self._ms_running = True
        self._ms_stop_flag = False
        self._ms_scan_btn.config(state="disabled", text="Scanning...")
        self._ms_stop_btn.pack(side="right", padx=(0, 8))
        # Show and reset progress bar
        if getattr(self, "_ms_progress_bar", None):
            self._ms_progress_bar["value"] = 0
            self._ms_progress_bar["maximum"] = 100
            self._ms_progress_bar.pack(anchor="w", pady=(4, 0))
        for tree in (self._ms_tree, self._ms_pe_tree, self._ms_rs_tree,
                     self._ms_gap_tree, self._ms_sl_tree):
            for row in tree.get_children():
                tree.delete(row)
        self._ms_pe_results.clear()
        self._ms_rs_results.clear()
        self._ms_gap_results.clear()
        self._ms_mom_results.clear()
        self._ms_detail.config(state="normal")
        self._ms_detail.delete("1.0", "end")
        self._ms_detail.insert("1.0", "Running all screeners...\n")
        self._ms_detail.config(state="disabled")

        raw = self._ms_tickers_var.get().strip()
        if raw:
            universe = [t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()]
            threading.Thread(target=self._momentum_screener_worker,
                             args=(universe,), daemon=True).start()
        else:
            # Use cached expanded universe, or build it now
            if getattr(self, "_ms_cached_universe", None):
                threading.Thread(target=self._momentum_screener_worker,
                                 args=(self._ms_cached_universe,), daemon=True).start()
            else:
                self._ms_progress_lbl.config(text="Building universe (S&P 500 + Nasdaq 100 + Dow 30)...")
                threading.Thread(target=self._ms_build_and_run_universe, daemon=True).start()

    def _momentum_screener_worker(self, universe: list):
        """Launch 4 fully independent screener threads; each updates its own status label."""
        import concurrent.futures as _cf
        from scanner import (scan_post_earnings_momentum,
                             scan_relative_strength, scan_gaps)

        # Grab API key once from UI field (anthropic provider)
        _ant_api_key = getattr(self, "_ai_apikey_var", None)
        _ant_api_key = _ant_api_key.get().strip() if _ant_api_key else ""
        if not _ant_api_key:
            _ant_api_key = os.environ.get("ANTHROPIC_API_KEY", "")

        # Shared state for coordinating shortlist build
        _results_lock = threading.Lock()
        _completed = {"pe": None, "rs": None, "gap": None, "mom": None}

        def _check_all_done():
            with _results_lock:
                if all(v is not None for v in _completed.values()):
                    pe = _completed["pe"]
                    rs = _completed["rs"]
                    gap = _completed["gap"]
                    mom = _completed["mom"]
                    self._ms_scan_cache = {"pe": pe, "rs": rs, "gap": gap, "mom": mom}
                    self._ms_scan_cache_time = dt.datetime.now()
                    _ts = self._ms_scan_cache_time.strftime("%H:%M:%S")
                    self.after(0, lambda ts=_ts: (
                        self._ms_last_scan_lbl.config(text=f"Last scanned: {ts}", fg=DIM),
                        self._ms_progress_bar.pack_forget()
                        if getattr(self, "_ms_progress_bar", None) else None,
                        self._ms_progress_lbl.config(text="Building shortlist..."),
                    ))
                    self._ms_build_shortlist_async(pe, rs, gap, mom)

        def _run_pe():
            t0 = dt.datetime.now()
            self.after(0, lambda: self._ms_pe_status_lbl.config(
                text="🔄 Scanning...", fg=ORANGE_C))
            try:
                res = []
                fut = _cf.ThreadPoolExecutor(max_workers=1).submit(
                    scan_post_earnings_momentum, universe,
                    days_back=7, min_vol_ratio=1.5, workers=30)
                res = fut.result(timeout=240)
                elapsed = (dt.datetime.now() - t0).seconds
                self._ms_pe_results = res
                self.after(0, lambda r=res, e=elapsed: (
                    self._ms_populate_pe(r),
                    self._ms_pe_status_lbl.config(
                        text=f"✓ {len(r)} result(s) — {e}s", fg=GREEN_C),
                ))
            except _cf.TimeoutError:
                self.after(0, lambda: self._ms_pe_status_lbl.config(
                    text="⚠ Timed out after 240s — click Run to retry", fg=RED_C))
                res = []
            except Exception as exc:
                self.after(0, lambda e=exc: self._ms_pe_status_lbl.config(
                    text=f"⚠ Error: {e}", fg=RED_C))
                res = []
            with _results_lock:
                _completed["pe"] = res
            _check_all_done()

        def _run_rs():
            t0 = dt.datetime.now()
            self.after(0, lambda: self._ms_rs_status_lbl.config(
                text="🔄 Scanning...", fg=ORANGE_C))
            try:
                fut = _cf.ThreadPoolExecutor(max_workers=1).submit(
                    scan_relative_strength, universe, workers=20)
                res = fut.result(timeout=180)
                elapsed = (dt.datetime.now() - t0).seconds
                self._ms_rs_results = res
                self.after(0, lambda r=res, e=elapsed: (
                    self._ms_populate_rs(r),
                    self._ms_rs_status_lbl.config(
                        text=f"✓ {len(r)} result(s) — {e}s", fg=GREEN_C),
                ))
            except _cf.TimeoutError:
                self.after(0, lambda: self._ms_rs_status_lbl.config(
                    text="⚠ Timed out after 180s — click Run to retry", fg=RED_C))
                res = []
            except Exception as exc:
                self.after(0, lambda e=exc: self._ms_rs_status_lbl.config(
                    text=f"⚠ Error: {e}", fg=RED_C))
                res = []
            with _results_lock:
                _completed["rs"] = res
            _check_all_done()

        def _run_gap():
            t0 = dt.datetime.now()
            self.after(0, lambda: self._ms_gap_status_lbl.config(
                text="🔄 Scanning...", fg=ORANGE_C))
            try:
                fut = _cf.ThreadPoolExecutor(max_workers=1).submit(
                    scan_gaps, universe, workers=20)
                res = fut.result(timeout=180)
                elapsed = (dt.datetime.now() - t0).seconds
                self._ms_gap_results = res
                self.after(0, lambda r=res, e=elapsed: (
                    self._ms_populate_gap(r),
                    self._ms_gap_status_lbl.config(
                        text=f"✓ {len(r)} result(s) — {e}s", fg=GREEN_C),
                ))
            except _cf.TimeoutError:
                self.after(0, lambda: self._ms_gap_status_lbl.config(
                    text="⚠ Timed out after 180s — click Run to retry", fg=RED_C))
                res = []
            except Exception as exc:
                self.after(0, lambda e=exc: self._ms_gap_status_lbl.config(
                    text=f"⚠ Error: {e}", fg=RED_C))
                res = []
            with _results_lock:
                _completed["gap"] = res
            _check_all_done()

        def _run_mom():
            t0 = dt.datetime.now()
            total = len(universe)
            _timed_out = [False]
            # Show cache stats before download starts
            try:
                from price_cache import get_cache_stats
                _stats = get_cache_stats(universe)
                _cache_txt = (f"Cache: {_stats['fresh']} fresh, "
                              f"{_stats['stale']} stale, {_stats['missing']} missing")
            except Exception:
                _cache_txt = ""
            self.after(0, lambda ct=_cache_txt, n=total: (
                self._ms_mom_status_lbl.config(text="🔄 Downloading price data...", fg=ORANGE_C),
                self._ms_progress_lbl.config(text=f"Downloading price data for {n} tickers..."),
                self._ms_universe_lbl.config(
                    text=self._ms_universe_lbl.cget("text").split(" | Cache:")[0]
                         + (f" | {ct}" if ct else ""),
                    fg=DIM,
                ) if ct and getattr(self, "_ms_universe_lbl", None) else None,
                (self._ms_progress_bar.config(maximum=n),
                 self._ms_progress_bar.config(value=0))
                if getattr(self, "_ms_progress_bar", None) else None,
            ))
            try:
                from price_cache import bulk_cache_universe
                _bulk_data = bulk_cache_universe(universe, period="90d")
            except Exception:
                _bulk_data = None
                try:
                    _raw_fallback = yf.download(
                        " ".join(universe), period="90d",
                        group_by="ticker", auto_adjust=True,
                        threads=True, progress=False)
                    from price_cache import _split_batch
                    _bulk_data = _split_batch(_raw_fallback, universe)
                except Exception:
                    _bulk_data = {}

            _with_data = sum(1 for t in universe if _bulk_data and _bulk_data.get(t) is not None and not _bulk_data.get(t).empty)
            _with_enough = sum(1 for t in universe if _bulk_data and _bulk_data.get(t) is not None and len(_bulk_data.get(t)) >= 55)
            print(f"[MOM] universe={len(universe)} tickers_with_data={_with_data} tickers_with_55+rows={_with_enough}")

            _done_count = [0]
            _done_lock = threading.Lock()
            passing = []
            _pass_lock = threading.Lock()

            def _fetch_one_mom(ticker):
                try:
                    price_df = None
                    if _bulk_data:
                        df_c = _bulk_data.get(ticker)
                        if df_c is not None and not df_c.empty:
                            price_df = df_c.copy()
                    return _compute_momentum_signals(ticker, price_df=price_df)
                except Exception:
                    return None

            # 90-second hard deadline for the entire momentum scan
            _deadline = dt.datetime.now() + dt.timedelta(seconds=90)
            try:
                with _cf.ThreadPoolExecutor(max_workers=20) as ex:
                    futs = {ex.submit(_fetch_one_mom, t): t for t in universe}
                    remaining = max(1.0, (_deadline - dt.datetime.now()).total_seconds())
                    for fut in _cf.as_completed(futs, timeout=remaining):
                        if self._ms_stop_flag or dt.datetime.now() > _deadline:
                            _timed_out[0] = True
                            break
                        ticker = futs[fut]
                        try:
                            sigs = fut.result(timeout=8)
                            if sigs is not None:
                                with _pass_lock:
                                    passing.append((ticker, sigs))
                        except Exception:
                            pass
                        with _done_lock:
                            _done_count[0] += 1
                            done = _done_count[0]
                        if done % 10 == 0:
                            self.after(0, lambda d=done, t=total, p=len(passing): (
                                self._ms_progress_lbl.config(
                                    text=f"Scanning {d}/{t}  |  {p} passing"),
                                self._ms_progress_bar.config(value=d)
                                if getattr(self, "_ms_progress_bar", None) else None,
                            ))
            except _cf.TimeoutError:
                _timed_out[0] = True

            if _timed_out[0]:
                self.after(0, lambda: self._ms_mom_status_lbl.config(
                    text="⚠ Scan timed out — showing partial results", fg=ORANGE_C))

            # Fetch sector/name for the small set of passing tickers only (cached, 7-day TTL)
            if passing:
                from price_cache import get_sector_info
                _sinfo = get_sector_info([t for t, _ in passing])
                passing = [(t, {**sigs,
                                "sector":   _sinfo.get(t, {}).get("sector", "Unknown"),
                                "name":     _sinfo.get(t, {}).get("name", t),
                                "industry": _sinfo.get(t, {}).get("industry", "")})
                           for t, sigs in passing]

            mom_results = []
            for rank, (ticker, sigs) in enumerate(passing, 1):
                if self._ms_stop_flag:
                    break
                self.after(0, lambda r=rank, t=ticker, tot=len(passing):
                           self._ms_progress_lbl.config(
                               text=f"Claude: momentum {r}/{tot}: {t}"))
                try:
                    verdict, score, catalyst, rationale, risk = _call_claude_momentum(
                        ticker, sigs, company_name=sigs.get("name", ticker), api_key=_ant_api_key)
                except Exception as exc:
                    verdict, score, catalyst, rationale, risk = "PASS", 5, "n/a", str(exc)[:80], "n/a"
                row = {"rank": rank, "ticker": ticker, "verdict": verdict,
                       "score": score, "sigs": sigs,
                       "catalyst": catalyst, "rationale": rationale, "risk": risk}
                mom_results.append(row)
                self.after(0, lambda r=dict(row): self._ms_insert_row(r))

            self._ms_mom_results = mom_results
            elapsed = (dt.datetime.now() - t0).seconds
            self.after(0, self._ms_apply_filters)
            if not mom_results:
                def _no_results_msg():
                    self._ms_detail.config(state="normal")
                    self._ms_detail.delete("1.0", "end")
                    self._ms_detail.insert("end",
                        "Scan complete. No stocks passed the momentum filter.\n"
                        "Market may be in a low-momentum period.\n"
                        "RS and Gap screeners may still have results above.\n")
                    self._ms_detail.config(state="disabled")
                self.after(0, _no_results_msg)
            if not _timed_out[0]:
                self.after(0, lambda r=mom_results, e=elapsed: self._ms_mom_status_lbl.config(
                    text=f"✓ {len(r)} result(s) — {e}s", fg=GREEN_C))
            with _results_lock:
                _completed["mom"] = mom_results
            _check_all_done()

        self.after(0, lambda: self._ms_progress_lbl.config(
            text="Running screeners (4 independent threads)..."))

        threading.Thread(target=_run_pe,  daemon=True).start()
        threading.Thread(target=_run_rs,  daemon=True).start()
        threading.Thread(target=_run_gap, daemon=True).start()
        threading.Thread(target=_run_mom, daemon=True).start()

    def _ms_populate_pe(self, results: list):
        for r in results:
            tag = "yes" if r.get("above_sma20") else ""
            self._ms_pe_tree.insert("", "end", tags=(tag,), values=(
                r["ticker"],
                f"{r['gap_pct']:+.1f}%",
                f"{r['volume_ratio']:.1f}x",
                f"{r['rsi']:.1f}",
                r["days_since_earnings"],
                f"${r['current_price']:.2f}",
                "Yes" if r.get("above_sma20") else "No",
            ))

    def _ms_populate_rs(self, results: list):
        for r in results[:50]:  # top 50 by composite score
            score = r.get("composite_rs_score")
            tag = "strong" if (score or 0) > 3 else ("weak" if (score or 0) < -3 else "")
            self._ms_rs_tree.insert("", "end", tags=(tag,), values=(
                r["ticker"],
                r.get("sector", ""),
                f"{r.get('rs_5d') or 0:+.2f}%",
                f"{r.get('rs_10d') or 0:+.2f}%",
                f"{r.get('rs_20d') or 0:+.2f}%",
                f"{score or 0:+.2f}",
            ))

    def _ms_populate_gap(self, results: list):
        for r in results:
            tag = "holding" if r.get("gap_holding") else "not_holding"
            self._ms_gap_tree.insert("", "end", tags=(tag,), values=(
                r["ticker"],
                f"{r['gap_pct']:+.1f}%",
                r["gap_date"],
                f"{r['vol_ratio']:.1f}x",
                "Yes" if r.get("gap_holding") else "No",
                f"${r['current_price']:.2f}",
            ))

    def _ms_open_fullscreen(self, tree: "ttk.Treeview", title: str) -> None:
        """Open a maximized Toplevel showing a snapshot of the given Treeview."""
        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=BG)
        try:
            win.state("zoomed")
        except tk.TclError:
            try:
                win.attributes("-zoomed", True)
            except tk.TclError:
                win.geometry("1400x860")

        bar = tk.Frame(win, bg=BG_CARD_ALT, highlightthickness=1,
                       highlightbackground=BG_CARD_BORDER)
        bar.pack(fill="x")
        tk.Label(bar, text=title, font=FONT_SM, bg=BG_CARD_ALT, fg=ACCENT).pack(
            side="left", padx=12, pady=8)
        tk.Button(bar, text="Close  (Esc)", font=FONT_SM, bg=BG_SECTION, fg=ACCENT,
                  relief="flat", padx=14, pady=4, cursor="hand2",
                  command=win.destroy).pack(side="right", padx=10, pady=6)
        win.bind("<Escape>", lambda _: win.destroy())
        win.protocol("WM_DELETE_WINDOW", win.destroy)

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=10)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        cols = tree["columns"]
        vsb = ttk.Scrollbar(body, orient="vertical")
        hsb = ttk.Scrollbar(body, orient="horizontal")
        pop = ttk.Treeview(body, columns=cols, show="headings",
                           selectmode="browse", yscrollcommand=vsb.set,
                           xscrollcommand=hsb.set)
        vsb.config(command=pop.yview)
        hsb.config(command=pop.xview)
        pop.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")

        for col in cols:
            try:
                heading = tree.heading(col)["text"]
                width   = tree.column(col)["width"]
                anchor  = tree.column(col)["anchor"]
            except tk.TclError:
                heading, width, anchor = col, 100, "center"
            pop.heading(col, text=heading)
            pop.column(col, width=width, anchor=anchor)

        for iid in tree.get_children():
            vals = tree.item(iid, "values")
            tags = tree.item(iid, "tags")
            pop.insert("", "end", values=vals, tags=tags)

        for tag in ("buy", "wait", "pass_", "strong", "weak",
                    "holding", "not_holding", "yes"):
            try:
                cfg = tree.tag_configure(tag)
                if cfg:
                    pop.tag_configure(tag, **{k: v for k, v in cfg.items() if v})
            except tk.TclError:
                pass

        pop.bind("<Double-1>", self._ms_on_double_click_generic)

    def _ms_build_shortlist_async(self, pe, rs, gap, mom):
        def _worker():
            from collections import defaultdict
            counts = defaultdict(list)
            pe_tickers  = {r["ticker"] for r in pe}
            rs_tickers  = {r["ticker"] for r in rs[:20]}  # top 20 RS only
            gap_tickers = {r["ticker"] for r in gap if r.get("gap_holding")}
            mom_tickers = {r["ticker"] for r in mom if r.get("verdict") == "BUY"}
            for t in pe_tickers:
                counts[t].append("Post-Earnings")
            for t in rs_tickers:
                counts[t].append("Rel Strength")
            for t in gap_tickers:
                counts[t].append("Gap")
            for t in mom_tickers:
                counts[t].append("Momentum")
            shortlist = [(t, screeners) for t, screeners in counts.items()
                         if len(screeners) >= 2]
            shortlist.sort(key=lambda x: len(x[1]), reverse=True)

            for ticker, screeners in shortlist[:10]:
                if self._ms_stop_flag:
                    break
                self.after(0, lambda t=ticker: self._ms_progress_lbl.config(
                    text=f"Claude shortlist: {t}..."))
                try:
                    import yfinance as _yf
                    hist = _yf.download(ticker, period="1mo", interval="1d",
                                       progress=False, auto_adjust=True)
                    entry = float(hist["Close"].squeeze().iloc[-1]) if hist is not None and len(hist) > 0 else 0.0
                except Exception:
                    entry = 0.0
                stop   = round(entry * 0.96, 2) if entry else 0.0
                target = round(entry * 1.08, 2) if entry else 0.0
                sigs_stub = {"chg10d": 0, "rsi": 60, "vol_ratio": 1.5,
                             "above_sma20": True, "above_sma50": True,
                             "last_price": entry, "name": ticker, "sector": ""}
                try:
                    verdict, _, catalyst, rationale, _ = _call_claude_shortlist(
                        ticker, entry, stop, target, screeners, api_key=_ant_api_key)
                except Exception as exc:
                    verdict, catalyst, rationale = "WAIT", "n/a", str(exc)[:80]
                self.after(0, lambda t=ticker, v=verdict, cat=catalyst,
                           e=entry, s=stop, tgt=target, scr=screeners:
                           self._ms_insert_shortlist(t, v, cat, e, s, tgt, scr))

            self._ms_running = False
            self.after(0, lambda: (
                self._ms_scan_btn.config(state="normal", text="  Run All Screeners"),
                self._ms_stop_btn.pack_forget(),
                self._ms_progress_lbl.config(text="All screeners complete. Shortlist updated."),
            ))
        threading.Thread(target=_worker, daemon=True).start()

    def _ms_insert_shortlist(self, ticker, verdict, catalyst, entry, stop, target, screeners):
        tag = "buy" if verdict == "BUY" else ("wait" if verdict == "WAIT" else "pass_")
        cat_short = (catalyst or "")[:100]
        scr_str = " + ".join(screeners)
        self._ms_sl_tree.insert("", "end", tags=(tag,), values=(
            ticker, verdict, cat_short,
            f"${entry:.2f}" if entry else "--",
            f"${stop:.2f}"  if stop   else "--",
            f"${target:.2f}" if target else "--",
            scr_str,
        ))
        # Hide the launch prompt once any result is inserted
        if getattr(self, "_ms_launch_outer", None):
            self.after(0, lambda: self._ms_launch_outer.pack_forget())

    def _ms_insert_row(self, r: dict):
        sigs = r["sigs"]
        tag = "buy" if r["verdict"] == "BUY" else ("wait" if r["verdict"] == "WAIT" else "pass_")
        catalyst_short = (r["catalyst"] or "")[:120]
        self._ms_tree.insert("", "end", tags=(tag,), values=(
            r["rank"], r["ticker"],
            sigs.get("sector", ""),
            sigs.get("industry", ""),
            r["verdict"],
            f"{r['score']}/10",
            f"{sigs.get('chg10d', 0):+.1f}%",
            f"{sigs.get('rsi', 0):.1f}",
            f"{sigs.get('vol_ratio', 0):.1f}x",
            catalyst_short,
        ))
        full = (
            f"{'='*60}\n"
            f"  {r['ticker']}  |  VERDICT: {r['verdict']}  |  SCORE: {r['score']}/10\n"
            f"{'='*60}\n"
            f"  10d change : {sigs.get('chg10d', 0):+.1f}%\n"
            f"  RSI(14)    : {sigs.get('rsi', 0):.1f}\n"
            f"  Vol ratio  : {sigs.get('vol_ratio', 0):.1f}x 20-day avg\n"
            f"  Price vs SMA20: {'above' if sigs.get('above_sma20') else 'below'}\n"
            f"  Price vs SMA50: {'above' if sigs.get('above_sma50') else 'below'}\n"
            f"\n  CATALYST   : {r['catalyst']}\n"
            f"\n  RATIONALE  : {r['rationale']}\n"
            f"\n  KEY RISK   : {r['risk']}\n\n"
        )
        self._ms_detail.config(state="normal")
        self._ms_detail.insert("end", full)
        self._ms_detail.config(state="disabled")

    def _ms_on_double_click(self, event):
        sel = self._ms_tree.selection()
        if not sel:
            return
        vals = self._ms_tree.item(sel[0], "values")
        if not vals:
            return
        ticker = str(vals[1])
        self._ticker_var.set(ticker)
        self._nb.select(0)
        self.after(100, self._run_analysis)

    def _ms_on_double_click_sl(self, event):
        sel = self._ms_sl_tree.selection()
        if not sel:
            return
        vals = self._ms_sl_tree.item(sel[0], "values")
        if not vals:
            return
        ticker = str(vals[0])
        self._ticker_var.set(ticker)
        self._nb.select(0)
        self.after(100, self._run_analysis)

    def _ms_on_double_click_generic(self, event):
        widget = event.widget
        sel = widget.selection()
        if not sel:
            return
        vals = widget.item(sel[0], "values")
        if not vals:
            return
        ticker = str(vals[0])
        self._ticker_var.set(ticker)
        self._nb.select(0)
        self.after(100, self._run_analysis)

    # ─────────────────────────────────────────────────────────────────────────
    # MOMENTUM PANEL — Overview tab helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _momentum_panel_refresh(self):
        ticker = getattr(self, "_live_dash_ticker", None)
        if not ticker:
            return
        price_df = getattr(self, "_last_dash_price_df", None)
        info = getattr(self, "_last_info", {})
        if price_df is None:
            self._mom_status_lbl.config(text="No data yet — run Search & Analyze first.", fg=DIM)
            return
        self._momentum_panel_update(ticker, price_df, info)

    def _momentum_panel_update(self, ticker: str, price_df, info: dict):
        self._last_dash_price_df = price_df
        self._mom_status_lbl.config(text=f"Computing momentum signals for {ticker}...", fg=DIM)
        self._mom_verdict_lbl.config(text="VERDICT: --", fg=DIM)
        self._mom_score_lbl.config(text="SCORE: --/10", fg=DIM)
        self._mom_catalyst_lbl.config(text="CATALYST: --", fg=DIM)
        self._mom_rationale_lbl.config(text="RATIONALE: --", fg=DIM)
        self._mom_risk_lbl.config(text="KEY RISK: --", fg=DIM)
        if getattr(self, "_mom_trade_lbl", None):
            self._mom_trade_lbl.config(text="", fg=DIM)
        for _v in getattr(self, "_mom_metrics_rows", {}).values():
            _v.config(text="—", fg=DIM)

        def _worker():
            try:
                metrics = _compute_raw_momentum_metrics(ticker, price_df=price_df, info=info)
                if metrics is None:
                    self.after(0, lambda: self._mom_status_lbl.config(
                        text="Insufficient price data to compute momentum signals.", fg=DIM))
                    return
                self.after(0, lambda m=metrics: self._momentum_panel_paint_metrics(m))
                if not metrics.get("passes_screener"):
                    self.after(0, lambda: self._mom_status_lbl.config(
                        text=f"{ticker} does not pass the momentum screener — metrics shown above.", fg=ORANGE_C))
                    return
                sigs = {k: v for k, v in metrics.items() if k != "passes_screener"}
                entry  = round(sigs["last_price"], 2)
                stop   = round(entry * 0.96, 2)
                target = round(entry * 1.08, 2)
                risk_per_share = entry - stop
                shares_for_100 = int(100 / risk_per_share) if risk_per_share > 0 else 0
                _key = getattr(self, "_ai_apikey_var", None)
                _key = _key.get().strip() if _key else os.environ.get("ANTHROPIC_API_KEY", "")
                verdict, score, catalyst, rationale, risk = _call_claude_momentum(
                    ticker, sigs, company_name=info.get("name", ticker), api_key=_key)
                self.after(0, lambda: self._momentum_panel_paint(
                    ticker, verdict, score, catalyst, rationale, risk,
                    entry, stop, target, shares_for_100))
            except Exception as exc:
                self.after(0, lambda e=exc: self._mom_status_lbl.config(
                    text=f"Error: {e}", fg=RED_C))

        threading.Thread(target=_worker, daemon=True).start()

    def _momentum_panel_paint_metrics(self, m: dict):
        rows = getattr(self, "_mom_metrics_rows", {})
        if not rows:
            return

        chg = m.get("chg10d")
        if chg is not None:
            chg_str = f"{chg:+.1f}%"
            chg_color = GREEN_C if chg >= 5 else (RED_C if chg < 0 else ORANGE_C)
            rows["chg10d"].config(text=chg_str, fg=chg_color)

        rsi = m.get("rsi")
        if rsi is not None:
            rsi_str = f"{rsi:.1f}"
            rsi_color = GREEN_C if 55 <= rsi <= 75 else (RED_C if rsi > 80 or rsi < 40 else ORANGE_C)
            rows["rsi"].config(text=rsi_str, fg=rsi_color)

        a20 = m.get("above_sma20")
        a50 = m.get("above_sma50")
        if a20 is not None and a50 is not None:
            sma_str = f"{'Above' if a20 else 'Below'} / {'Above' if a50 else 'Below'}"
            sma_color = GREEN_C if (a20 and a50) else (RED_C if (not a20 and not a50) else ORANGE_C)
            rows["sma_status"].config(text=sma_str, fg=sma_color)

        vr = m.get("vol_ratio")
        if vr is not None:
            vr_str = f"{vr:.1f}×"
            vr_color = GREEN_C if vr >= 1.5 else (ORANGE_C if vr >= 1.0 else RED_C)
            rows["vol_ratio"].config(text=vr_str, fg=vr_color)

        passes = m.get("passes_screener", False)
        rows["screener"].config(
            text="✓ Passes" if passes else "✗ Does not pass",
            fg=GREEN_C if passes else RED_C)

    def _momentum_panel_paint(self, ticker, verdict, score, catalyst, rationale, risk,
                               entry=None, stop=None, target=None, shares=0):
        v_color = GREEN_C if verdict == "BUY" else (ORANGE_C if verdict == "WAIT" else DIM)
        self._mom_verdict_lbl.config(text=f"VERDICT: {verdict}", fg=v_color)
        self._mom_score_lbl.config(
            text=f"SCORE: {score}/10",
            fg=GREEN_C if score >= 7 else (ORANGE_C if score >= 5 else DIM))
        self._mom_catalyst_lbl.config(text=f"CATALYST: {catalyst}", fg=FG)
        self._mom_rationale_lbl.config(text=f"RATIONALE: {rationale}", fg=DIM)
        self._mom_risk_lbl.config(text=f"KEY RISK: {risk}", fg=RED_C)
        if getattr(self, "_mom_trade_lbl", None) and entry:
            self._mom_trade_lbl.config(
                text=(f"Entry: ${entry:.2f}  |  Stop: ${stop:.2f} (-4%)  |  "
                      f"Target: ${target:.2f} (+8%)  |  "
                      f"Shares for $100 profit: {shares}"),
                fg=ORANGE_C)
        self._mom_status_lbl.config(
            text=f"Momentum analysis complete for {ticker}  |  Click Refresh to re-run.",
            fg=DIM)

    def _show_investor_recommendations(self, ticker: str):
        """
        After a stock loads, check saved investors' 13F holdings for this ticker.
        Shows a popup only if at least one saved investor holds the stock.
        """
        investors = investor_tracker.load_all_investors()
        if not investors:
            return

        matches = []
        ticker_upper = ticker.upper()
        for inv in investors:
            holdings = inv.get("holdings", [])
            for h in holdings:
                h_ticker = (h.get("ticker") or "").upper().strip()
                h_company = (h.get("company") or "").upper()
                # Match by ticker or by company name containing ticker
                if h_ticker == ticker_upper or (len(ticker_upper) >= 3 and ticker_upper in h_company):
                    matches.append({
                        "name": inv.get("name", "Unknown"),
                        "fund": inv.get("fund_name", ""),
                        "pct": h.get("pct_portfolio", 0.0),
                        "value_usd": h.get("value_usd", 0),
                        "shares": h.get("shares", 0),
                        "thesis": inv.get("thesis", ""),
                        "strategy": inv.get("strategy_summary", ""),
                    })
                    break  # one match per investor is enough

        if not matches:
            return

        win = tk.Toplevel(self)
        win.title(f"Investor Insights — {ticker}")
        win.configure(bg=BG)
        win.resizable(True, True)
        win.attributes("-topmost", True)
        win.after(200, lambda: win.attributes("-topmost", False))

        # Header
        hdr = tk.Frame(win, bg=ACCENT, pady=8, padx=16)
        hdr.pack(fill="x")
        tk.Label(hdr, text=f"  Investor Insights for {ticker}",
                 font=("Segoe UI", 13, "bold"), bg=ACCENT, fg="#000").pack(side="left")
        tk.Button(hdr, text="✕", font=FONT_SM, bg=ACCENT, fg="#000",
                  relief="flat", padx=8, cursor="hand2",
                  command=win.destroy).pack(side="right")

        body = tk.Frame(win, bg=BG, padx=16, pady=12)
        body.pack(fill="both", expand=True)

        tk.Label(body,
                 text=f"{len(matches)} saved investor(s) hold {ticker} in their 13F portfolio:",
                 font=FONT_SM, bg=BG, fg=DIM, anchor="w").pack(fill="x", pady=(0, 8))

        for m in matches:
            card = tk.Frame(body, bg=BG_CARD, padx=12, pady=10,
                            highlightthickness=1, highlightbackground=BG_CARD_BORDER)
            card.pack(fill="x", pady=4)

            # Name + fund
            name_line = m["name"]
            if m["fund"] and m["fund"] != m["name"]:
                name_line += f"  ({m['fund']})"
            tk.Label(card, text=name_line, font=("Segoe UI", 11, "bold"),
                     bg=BG_CARD, fg=ACCENT, anchor="w").pack(fill="x")

            # Position size
            val = m["value_usd"]
            val_str = f"${val/1e9:.2f}B" if val >= 1e9 else f"${val/1e6:.1f}M" if val >= 1e6 else f"${val:,.0f}"
            shares_str = f"{m['shares']:,}" if m["shares"] else "—"
            pos_text = f"Position: {val_str}  ({m['pct']:.1f}% of portfolio)  |  Shares: {shares_str}"
            tk.Label(card, text=pos_text, font=FONT_SM, bg=BG_CARD, fg=FG, anchor="w").pack(fill="x", pady=(2, 4))

            # Stance — derive from pct and thesis keywords
            stance, stance_color = _investor_stance_for_ticker(ticker, m["pct"], m["thesis"], m["strategy"])
            tk.Label(card, text=f"Stance:  {stance}", font=("Segoe UI", 10, "bold"),
                     bg=BG_CARD, fg=stance_color, anchor="w").pack(fill="x")

            # One-line thesis excerpt if available
            thesis = m["thesis"]
            if thesis:
                # Show first sentence only
                first = thesis.split(".")[0].strip()
                if first:
                    tk.Label(card, text=f'"{first}."', font=FONT_XS,
                             bg=BG_CARD, fg=DIM, anchor="w", wraplength=480,
                             justify="left").pack(fill="x", pady=(4, 0))

        # Footer buttons
        foot = tk.Frame(win, bg=BG, padx=16, pady=8)
        foot.pack(fill="x")
        tk.Button(foot, text="View Investors Tab", font=FONT_SM,
                  bg=BG_SECTION, fg=ACCENT, relief="flat", padx=10, pady=4,
                  cursor="hand2",
                  command=lambda: (win.destroy(), self._nb.select(6))).pack(side="left")
        tk.Button(foot, text="Dismiss", font=FONT_SM,
                  bg=BG_SECTION, fg=DIM, relief="flat", padx=10, pady=4,
                  cursor="hand2", command=win.destroy).pack(side="right")

        # Size and position near top-right of main window
        win.update_idletasks()
        w, h = 520, min(160 + len(matches) * 160, 600)
        mx, my = self.winfo_x(), self.winfo_y()
        mw = self.winfo_width()
        win.geometry(f"{w}x{h}+{mx + mw - w - 20}+{my + 60}")

    def _on_error(self, msg):
        self._analysis_in_progress = False
        self._progress.stop()
        self._run_btn.config(state="normal", text="  Search & Analyze")
        if self._jump_after_analysis:
            self._jump_after_analysis = False
            self._screen_sel_label.config(
                text=f"Analysis failed for {self._selected_screener_ticker}: {msg[:60]}",
                fg=RED_C)
        self._set_status(f"Error: {msg}")
        messagebox.showerror("Analysis Error", f"Something went wrong:\n\n{msg}")

    def _set_status(self, text):
        self._status_var.set(text)
        self.update_idletasks()

    def _draw_charts(self, price_df, insider_df):
        if not getattr(self, "_chart_fig", None):
            return
        fig = self._chart_fig
        fig.clear()
        fig.set_facecolor(BG)
        ax1 = fig.add_subplot(3, 1, 1)
        ax2 = fig.add_subplot(3, 1, 2, sharex=ax1)
        ax3 = fig.add_subplot(3, 1, 3, sharex=ax1)
        axes = (ax1, ax2, ax3)
        for ax in axes:
            ax.set_facecolor(BG_CARD)
            ax.tick_params(colors=DIM, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#2d3040")

        dates = price_df.index
        tech = add_technical_indicators(price_df)
        dates_num = mdates.date2num(dates)

        # ── 1. Price & Indicators ────────────────────────────────────
        ax1.plot(dates, price_df["Close"], color=ACCENT, lw=1.2, label="Close")
        if "SMA_20" in tech:
            ax1.plot(dates, tech["SMA_20"], color=ORANGE_C, lw=0.8, alpha=0.7,
                     label="SMA 20")
        if "SMA_50" in tech:
            ax1.plot(dates, tech["SMA_50"], color="#e056fd", lw=0.8, alpha=0.7,
                     label="SMA 50")
        if "BB_upper" in tech:
            ax1.fill_between(dates, tech["BB_upper"], tech["BB_lower"],
                             color=ACCENT, alpha=0.06)

        # Key price annotations (last, high, low)
        last_price = price_df["Close"].iloc[-1]
        last_date = dates[-1]
        ax1.annotate(f"${last_price:,.2f}",
                     xy=(last_date, last_price), fontsize=8, color=ACCENT,
                     fontweight="bold", ha="left", va="bottom",
                     xytext=(8, 6), textcoords="offset points",
                     bbox=dict(boxstyle="round,pad=0.3", fc=BG_CARD,
                               ec=ACCENT, alpha=0.9))
        min_idx = price_df["Close"].idxmin()
        max_idx = price_df["Close"].idxmax()
        ax1.annotate(f"Low ${price_df['Close'].loc[min_idx]:,.2f}",
                     xy=(min_idx, price_df["Close"].loc[min_idx]),
                     fontsize=7, color=RED_C, ha="center", va="top",
                     xytext=(0, -12), textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color=RED_C, lw=0.6),
                     bbox=dict(boxstyle="round,pad=0.2", fc=BG_CARD,
                               ec=RED_C, alpha=0.8))
        ax1.annotate(f"High ${price_df['Close'].loc[max_idx]:,.2f}",
                     xy=(max_idx, price_df["Close"].loc[max_idx]),
                     fontsize=7, color=GREEN_C, ha="center", va="bottom",
                     xytext=(0, 10), textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color=GREEN_C, lw=0.6),
                     bbox=dict(boxstyle="round,pad=0.2", fc=BG_CARD,
                               ec=GREEN_C, alpha=0.8))

        # Insider trade markers
        if insider_df is not None and not insider_df.empty:
            annots = []
            for _, row in insider_df.iterrows():
                d = pd.to_datetime(row.get("date"))
                if d is pd.NaT or d > dates[-1]:
                    continue
                i = dates.searchsorted(d, side="right") - 1
                if i < 0:
                    continue
                nearest = dates[i]
                p = price_df.loc[nearest, "Close"]
                ib = _is_buy(row)
                ax1.scatter(nearest, p, color=GREEN_C if ib else RED_C,
                            s=30, zorder=5, marker="^" if ib else "v", alpha=0.7)
                annots.append((nearest, p, ib, row))
            annots.sort(key=lambda x: x[0], reverse=True)
            for d, p, ib, row in annots[:5]:
                name = str(row.get("insider_name", ""))[:15]
                val = row.get("value", 0)
                lbl = f"{'BUY' if ib else 'SELL'} ${val:,.0f}" if val else (
                    "BUY" if ib else "SELL")
                ax1.annotate(f"{name}\n{lbl}",
                             xy=(d, p), fontsize=6,
                             color=GREEN_C if ib else RED_C,
                             ha="center", va="bottom" if ib else "top",
                             xytext=(0, 14 if ib else -14),
                             textcoords="offset points",
                             bbox=dict(boxstyle="round,pad=0.2", fc=BG_CARD,
                                       ec=GREEN_C if ib else RED_C, alpha=0.85),
                             arrowprops=dict(arrowstyle="-", lw=0.4,
                                             color=GREEN_C if ib else RED_C))

        ax1.set_title(f"{self._ticker} — Price & Indicators", color=FG,
                      fontsize=11, pad=8)
        ax1.legend(loc="upper left", fontsize=7, facecolor=BG_CARD,
                   edgecolor="#2d3040", labelcolor=FG)
        ax1.set_ylabel("Price ($)", color=DIM, fontsize=9)

        # ── 2. RSI ───────────────────────────────────────────────────
        rsi_series = tech.get("RSI_14")
        if rsi_series is not None:
            ax2.plot(dates, rsi_series, color="#74b9ff", lw=0.9)
            ax2.axhline(70, color=RED_C, lw=0.6, ls="--", alpha=0.5)
            ax2.axhline(30, color=GREEN_C, lw=0.6, ls="--", alpha=0.5)
            ax2.fill_between(dates, 30, 70, color="#2d3040", alpha=0.3)
            ax2.text(dates[min(2, len(dates) - 1)], 75, "Overbought",
                     fontsize=7, color=RED_C, alpha=0.7)
            ax2.text(dates[min(2, len(dates) - 1)], 22, "Oversold",
                     fontsize=7, color=GREEN_C, alpha=0.7)
            last_rsi = rsi_series.dropna().iloc[-1] if not rsi_series.dropna().empty else None
            if last_rsi is not None:
                rc = RED_C if last_rsi > 70 else (GREEN_C if last_rsi < 30 else "#74b9ff")
                ax2.annotate(f"RSI: {last_rsi:.1f}",
                             xy=(dates[-1], last_rsi), fontsize=8, color=rc,
                             fontweight="bold", ha="left", va="bottom",
                             xytext=(8, 4), textcoords="offset points",
                             bbox=dict(boxstyle="round,pad=0.3", fc=BG_CARD,
                                       ec=rc, alpha=0.9))
        ax2.set_ylabel("RSI (14)", color=DIM, fontsize=9)
        ax2.set_ylim(0, 100)

        # ── 3. Volume ────────────────────────────────────────────────
        vol_colors = [GREEN_C if price_df["Close"].iloc[i] >=
                      price_df["Close"].iloc[max(i - 1, 0)]
                      else RED_C for i in range(len(price_df))]
        ax3.bar(dates, price_df["Volume"], color=vol_colors, alpha=0.6, width=0.8)
        avg_vol = price_df["Volume"].mean()
        ax3.axhline(avg_vol, color=ORANGE_C, lw=0.7, ls="--", alpha=0.6)
        ax3.text(dates[min(2, len(dates) - 1)], avg_vol * 1.05,
                 f"Avg: {avg_vol:,.0f}", fontsize=7, color=ORANGE_C, alpha=0.8)
        last_vol = price_df["Volume"].iloc[-1]
        ax3.annotate(f"{last_vol:,.0f}",
                     xy=(dates[-1], last_vol), fontsize=7, color=FG,
                     ha="left", va="bottom", xytext=(8, 4),
                     textcoords="offset points",
                     bbox=dict(boxstyle="round,pad=0.2", fc=BG_CARD,
                               ec="#555", alpha=0.9))
        peak_idx = price_df["Volume"].idxmax()
        peak_vol = price_df["Volume"].loc[peak_idx]
        ax3.annotate(f"Peak: {peak_vol:,.0f}",
                     xy=(peak_idx, peak_vol), fontsize=7, color="#ffd43b",
                     ha="center", va="bottom", xytext=(0, 8),
                     textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color="#ffd43b", lw=0.5),
                     bbox=dict(boxstyle="round,pad=0.2", fc=BG_CARD,
                               ec="#ffd43b", alpha=0.8))
        ax3.set_ylabel("Volume", color=DIM, fontsize=9)

        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout(pad=1.5)

        # ── Interactive crosshair + per-chart value readouts ─────────
        self._chart_hover_data = {
            "price_df": price_df, "tech": tech,
            "dates_num": dates_num,
            "axes": axes,
        }

        # Vertical crosshair lines (one per axis, using Line2D directly)
        self._ch_vlines = []
        for ax in axes:
            ln, = ax.plot([dates_num[0], dates_num[0]], ax.get_ylim(),
                          color="#aaaaaa", lw=0.6, ls=":", alpha=0, zorder=10)
            self._ch_vlines.append(ln)

        # Horizontal crosshair (only on hovered axis)
        self._ch_hline, = ax1.plot(ax1.get_xlim(), [last_price, last_price],
                                   color="#aaaaaa", lw=0.6, ls=":", alpha=0,
                                   zorder=10)
        self._ch_hline_ax = ax1  # track which axis owns it

        # Per-chart readout boxes — one per axis
        readout_kw = dict(fontsize=8, color=FG, fontfamily="monospace",
                          bbox=dict(boxstyle="round,pad=0.4", fc="#1a1d2e",
                                    ec=ACCENT, alpha=0.95),
                          zorder=20, visible=False,
                          xycoords="data", textcoords="offset points")
        self._ch_readout1 = ax1.annotate("", xy=(0, 0), xytext=(15, 15),
                                         **readout_kw)
        readout_kw["bbox"] = dict(boxstyle="round,pad=0.4", fc="#1a1d2e",
                                  ec="#74b9ff", alpha=0.95)
        self._ch_readout2 = ax2.annotate("", xy=(0, 0), xytext=(15, 15),
                                         **readout_kw)
        readout_kw["bbox"] = dict(boxstyle="round,pad=0.4", fc="#1a1d2e",
                                  ec=ORANGE_C, alpha=0.95)
        self._ch_readout3 = ax3.annotate("", xy=(0, 0), xytext=(15, 15),
                                         **readout_kw)

        # Y-axis edge labels (price/RSI/vol shown on right edge)
        self._ch_ylabel1 = ax1.text(1.0, 0.5, "", transform=ax1.transAxes,
                                    fontsize=8, color=ACCENT, fontweight="bold",
                                    ha="right", va="center",
                                    bbox=dict(boxstyle="round,pad=0.2",
                                              fc=BG_CARD, ec=ACCENT, alpha=0.9),
                                    visible=False, zorder=20)
        self._ch_ylabel2 = ax2.text(1.0, 0.5, "", transform=ax2.transAxes,
                                    fontsize=8, color="#74b9ff", fontweight="bold",
                                    ha="right", va="center",
                                    bbox=dict(boxstyle="round,pad=0.2",
                                              fc=BG_CARD, ec="#74b9ff", alpha=0.9),
                                    visible=False, zorder=20)
        self._ch_ylabel3 = ax3.text(1.0, 0.5, "", transform=ax3.transAxes,
                                    fontsize=8, color=ORANGE_C, fontweight="bold",
                                    ha="right", va="center",
                                    bbox=dict(boxstyle="round,pad=0.2",
                                              fc=BG_CARD, ec=ORANGE_C, alpha=0.9),
                                    visible=False, zorder=20)

        # Connect mouse events
        for attr in ("_ch_motion_cid", "_ch_leave_cid"):
            try:
                self._chart_canvas.mpl_disconnect(getattr(self, attr))
            except (AttributeError, ValueError):
                pass
        self._ch_motion_cid = self._chart_canvas.mpl_connect(
            "motion_notify_event", self._on_chart_hover)
        self._ch_leave_cid = self._chart_canvas.mpl_connect(
            "axes_leave_event", self._on_chart_leave)

        self._chart_canvas.draw()
        # Cache background for blitting
        self._chart_bg = self._chart_canvas.copy_from_bbox(fig.bbox)

    # ── Chart hover handlers ─────────────────────────────────────────

    def _on_chart_leave(self, event):
        """Hide all crosshair elements when mouse leaves any axis."""
        self._hide_chart_crosshair()

    def _hide_chart_crosshair(self):
        """Turn off all hover elements and restore cached background."""
        changed = False
        for vl in getattr(self, "_ch_vlines", []):
            if vl.get_alpha() > 0:
                vl.set_alpha(0)
                changed = True
        for obj in ("_ch_hline",):
            ln = getattr(self, obj, None)
            if ln and ln.get_alpha() > 0:
                ln.set_alpha(0)
                changed = True
        for obj in ("_ch_readout1", "_ch_readout2", "_ch_readout3",
                    "_ch_ylabel1", "_ch_ylabel2", "_ch_ylabel3"):
            ann = getattr(self, obj, None)
            if ann and ann.get_visible():
                ann.set_visible(False)
                changed = True
        if changed:
            self._chart_canvas.draw_idle()

    def _on_chart_hover(self, event):
        """Show crosshair + value readouts on all three charts."""
        cd = getattr(self, "_chart_hover_data", None)
        if cd is None or event.inaxes is None or event.xdata is None:
            self._hide_chart_crosshair()
            return

        price_df = cd["price_df"]
        tech = cd["tech"]
        dates_num = cd["dates_num"]
        ax1, ax2, ax3 = cd["axes"]

        # ── Snap to nearest data point ───────────────────────────────
        x_num = event.xdata
        idx = int(np.searchsorted(dates_num, x_num, side="right")) - 1
        idx = max(0, min(idx, len(price_df) - 1))

        dn = dates_num[idx]
        d = price_df.index[idx]
        close = price_df["Close"].iloc[idx]
        opn = price_df["Open"].iloc[idx]
        high = price_df["High"].iloc[idx]
        low = price_df["Low"].iloc[idx]
        vol = price_df["Volume"].iloc[idx]

        # RSI value
        rsi_val = np.nan
        rsi_s = tech.get("RSI_14")
        if rsi_s is not None and idx < len(rsi_s):
            rsi_val = rsi_s.iloc[idx]

        # SMA values
        sma20 = np.nan
        sma50 = np.nan
        if "SMA_20" in tech and idx < len(tech["SMA_20"]):
            sma20 = tech["SMA_20"].iloc[idx]
        if "SMA_50" in tech and idx < len(tech["SMA_50"]):
            sma50 = tech["SMA_50"].iloc[idx]

        # ── Decide annotation side (flip when near right edge) ───────
        x_frac = ((x_num - dates_num[0])
                  / max(dates_num[-1] - dates_num[0], 1))
        offset_x = -150 if x_frac > 0.65 else 15

        # ── Vertical crosshair on all axes ───────────────────────────
        for vl in self._ch_vlines:
            vl.set_xdata([dn, dn])
            vl.set_alpha(0.5)

        # ── Horizontal crosshair on hovered axis only ────────────────
        self._ch_hline.set_alpha(0)  # hide previous
        if event.inaxes is ax1:
            self._ch_hline.set_data(ax1.get_xlim(), [close, close])
            self._ch_hline.set_alpha(0.35)
            if self._ch_hline_ax is not ax1:
                self._ch_hline.remove()
                self._ch_hline, = ax1.plot(ax1.get_xlim(), [close, close],
                                           color="#aaa", lw=0.6, ls=":",
                                           alpha=0.35, zorder=10)
                self._ch_hline_ax = ax1
        elif event.inaxes is ax2 and not np.isnan(rsi_val):
            self._ch_hline.remove()
            self._ch_hline, = ax2.plot(ax2.get_xlim(), [rsi_val, rsi_val],
                                       color="#74b9ff", lw=0.6, ls=":",
                                       alpha=0.35, zorder=10)
            self._ch_hline_ax = ax2
        elif event.inaxes is ax3:
            self._ch_hline.remove()
            self._ch_hline, = ax3.plot(ax3.get_xlim(), [vol, vol],
                                       color=ORANGE_C, lw=0.6, ls=":",
                                       alpha=0.35, zorder=10)
            self._ch_hline_ax = ax3

        # ── Readout 1: Price panel ───────────────────────────────────
        date_str = d.strftime("%b %d, %Y")
        p_lines = [f"  {date_str}  ",
                    f"  O ${opn:,.2f}   H ${high:,.2f}",
                    f"  L ${low:,.2f}   C ${close:,.2f}"]
        if not np.isnan(sma20):
            p_lines.append(f"  SMA20 ${sma20:,.2f}")
        if not np.isnan(sma50):
            p_lines.append(f"  SMA50 ${sma50:,.2f}")
        chg = close - opn
        chg_pct = (chg / opn * 100) if opn else 0
        p_lines.append(f"  Chg: {'+' if chg >= 0 else ''}{chg:,.2f}"
                        f" ({'+' if chg_pct >= 0 else ''}{chg_pct:.2f}%)")
        self._ch_readout1.xy = (dn, close)
        self._ch_readout1.set_text("\n".join(p_lines))
        self._ch_readout1.set_visible(True)
        self._ch_readout1.set_position((offset_x, 15))

        # ── Readout 2: RSI panel ─────────────────────────────────────
        if not np.isnan(rsi_val):
            zone = ("OVERBOUGHT" if rsi_val > 70
                    else "OVERSOLD" if rsi_val < 30 else "NEUTRAL")
            r_lines = [f"  RSI(14): {rsi_val:.1f}  ",
                        f"  Zone: {zone}  "]
            self._ch_readout2.xy = (dn, rsi_val)
            self._ch_readout2.set_text("\n".join(r_lines))
            self._ch_readout2.set_visible(True)
            self._ch_readout2.set_position((offset_x, 10))
        else:
            self._ch_readout2.set_visible(False)

        # ── Readout 3: Volume panel ──────────────────────────────────
        avg_vol = price_df["Volume"].mean()
        vol_ratio = (vol / avg_vol) if avg_vol else 0
        v_lines = [f"  Vol: {vol:,.0f}  ",
                    f"  Avg: {avg_vol:,.0f}  ",
                    f"  {vol_ratio:.1f}x avg  "]
        self._ch_readout3.xy = (dn, vol)
        self._ch_readout3.set_text("\n".join(v_lines))
        self._ch_readout3.set_visible(True)
        self._ch_readout3.set_position((offset_x, 10))

        # ── Right-edge value badges ──────────────────────────────────
        # Transform data y → axes y for positioning
        try:
            inv1 = ax1.transData + ax1.transAxes.inverted()
            y1_ax = inv1.transform((0, close))[1]
            self._ch_ylabel1.set_position((1.0, np.clip(y1_ax, 0.05, 0.95)))
            self._ch_ylabel1.set_text(f" ${close:,.2f} ")
            self._ch_ylabel1.set_visible(True)
        except Exception:
            self._ch_ylabel1.set_visible(False)

        if not np.isnan(rsi_val):
            try:
                inv2 = ax2.transData + ax2.transAxes.inverted()
                y2_ax = inv2.transform((0, rsi_val))[1]
                self._ch_ylabel2.set_position((1.0, np.clip(y2_ax, 0.05, 0.95)))
                self._ch_ylabel2.set_text(f" {rsi_val:.1f} ")
                self._ch_ylabel2.set_visible(True)
            except Exception:
                self._ch_ylabel2.set_visible(False)
        else:
            self._ch_ylabel2.set_visible(False)

        try:
            inv3 = ax3.transData + ax3.transAxes.inverted()
            y3_ax = inv3.transform((0, vol))[1]
            self._ch_ylabel3.set_position((1.0, np.clip(y3_ax, 0.05, 0.95)))
            self._ch_ylabel3.set_text(f" {vol:,.0f} ")
            self._ch_ylabel3.set_visible(True)
        except Exception:
            self._ch_ylabel3.set_visible(False)

        self._chart_canvas.draw_idle()


    # ================================================================
    #  DETAILED VALUATION (on Overview, below insiders)
    # ================================================================
    def _build_valuation(self, parent):
        """Five-method valuation report — scrolls on Overview."""
        f = parent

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
            "\n\n    Run Search & Analyze (or Screener double-click)"
            " to populate this section.\n\n"
            "    This block shows whether the stock is:\n"
            "      OVERPRICED    — trading above estimated fair value\n"
            "      FAIRLY VALUED — near estimated fair value\n"
            "      UNDERPRICED   — trading below estimated fair value\n\n"
            "    Five methods combined:\n"
            "      1. P/E Ratio Analysis   (25% weight)\n"
            "      2. DCF Fair Value        (25% weight)\n"
            "      3. PEG Ratio Analysis   (20% weight)\n"
            "      4. Price/Book Ratio     (15% weight)\n"
            "      5. Graham Number        (15% weight)\n")

    def _draw_valuation(self, result):
        """Populate the detailed valuation section on Overview."""
        if result is None:
            self._val_verdict_label.config(
                text="Valuation unavailable (insufficient fundamental data)",
                fg="#555")
            self._val_price_label.config(text="")
            return

        v = result
        prem = v.composite_premium_pct
        # Verdict from direct comparison so "overvalued" only when current > fair value
        curr, fv = v.current_price, v.composite_fair_value
        if getattr(v, "composite_verdict", "") == "DATA LIMITED":
            display_verdict = "DATA LIMITED (price only)"
            verdict_color = "#888"
        elif curr > 0 and fv and fv > 0:
            if curr < fv * 0.90:
                display_verdict = "UNDERVALUED"
                verdict_color = GREEN_C
            elif curr > fv * 1.10:
                display_verdict = "OVERVALUED"
                verdict_color = RED_C
            else:
                display_verdict = "FAIRLY VALUED"
                verdict_color = ACCENT
        else:
            display_verdict = v.composite_verdict
        # Keep _valuation_result verdict in sync with what the UI displays so the
        # chatbot always reports the same verdict the user sees.
        try:
            v.composite_verdict = display_verdict
        except Exception:
            pass
        if prem is None:        verdict_color = "#888"
        elif prem > 15:         verdict_color = RED_C
        elif prem > 5:          verdict_color = ORANGE_C
        elif prem >= -5:        verdict_color = ACCENT
        elif prem >= -15:       verdict_color = "#7bed9f"
        else:                   verdict_color = GREEN_C

        self._val_verdict_label.config(
            text=f"{v.ticker}  ->  {display_verdict}",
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
                    f"  ({v.methods_used}/7 methods)"
                ), fg=FG)
        elif v.composite_fair_value and getattr(v, "composite_verdict", "") == "DATA LIMITED":
            self._val_price_label.config(
                text=(
                    f"Current: ${v.current_price:,.2f}   "
                    "Composite not available (limited fundamentals). See method breakdown below."
                ),
                fg=FG)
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
        if getattr(v, "ev_ebitda", None):
            stat_items.append((f"{v.ev_ebitda:.1f}x", "Valuation Multiple (EV/EBITDA)", ACCENT))
        if getattr(v, "pfcf", None):
            stat_items.append((f"{v.pfcf:.1f}x", "P/FCF", ACCENT))
        if v.pb_ratio:
            stat_items.append((f"{v.pb_ratio:.1f}x", "Price/Book", FG))
        if v.eps:
            stat_items.append((f"${v.eps:.2f}", "EPS (TTM)", FG))
        # Piotroski F-Score quality signal
        p_score = getattr(v, "piotroski_score", None)
        if p_score is not None:
            p_color = GREEN_C if p_score >= 7 else (ORANGE_C if p_score >= 5 else RED_C)
            p_label = "Strong" if p_score >= 7 else ("OK" if p_score >= 5 else "Weak")
            stat_items.append((f"{p_score}/8 ({p_label})", "Financial Health (0-8)", p_color))
        # Altman Z-Score distress signal
        a_zone = getattr(v, "altman_zone", None)
        a_score = getattr(v, "altman_z_score", None)
        if a_zone and a_zone != "N/A":
            a_color = GREEN_C if a_zone == "Safe" else (ORANGE_C if a_zone == "Grey" else RED_C)
            a_text = f"{a_score:.2f} ({a_zone})" if a_score else a_zone
            stat_items.append((a_text, "Bankruptcy Risk Score", a_color))
        dy = getattr(v, "dividend_yield", None)
        if dy is not None and float(dy) > 0:
            stat_items.append((f"{float(dy):.2f}%", "Dividend Yield", FG))
        _VAL_STAT_TIPS = {
            "Valuation Multiple (EV/EBITDA)": "How expensive the company is vs its earnings. Lower = cheaper. Compare to sector average.",
            "Financial Health (0-8)": "Rates financial health 0-8. Above 6 = strong fundamentals. Below 3 = weak.",
            "Bankruptcy Risk Score": "Bankruptcy risk indicator. Above 3 = safe. Below 1.8 = distress.",
            "P/E Ratio": "Price divided by earnings per share. Lower = cheaper relative to earnings.",
            "PEG Ratio": "P/E adjusted for growth. Below 1 = potentially undervalued vs growth rate.",
            "Price/Book": "Price vs book value of assets. Below 1 = trading below asset value.",
            "P/FCF": "Price vs free cash flow. Lower = more cash generated per dollar of stock price.",
        }
        for val, label, clr in stat_items[:9]:
            _, _vl, _ll = _make_stat_box(self._val_stats_frame, val, label, color=clr,
                                         bg=BG_CARD_ALT, border_color="#2d1f4a")
            if label in _VAL_STAT_TIPS:
                _tip(_vl, _VAL_STAT_TIPS[label])
                _tip(_ll, _VAL_STAT_TIPS[label])

        # Seven-method breakdown cards
        for w in self._val_methods_frame.winfo_children():
            w.destroy()
        methods = [
            ("P/E (15%)",        v.pe_analysis),
            ("DCF (25%)",        v.dcf_analysis),
            ("EV/EBITDA (20%)",  getattr(v, "ev_ebitda_analysis", None)),
            ("PEG (12%)",        v.peg_analysis),
            ("P/FCF (10%)",      getattr(v, "pfcf_analysis", None)),
            ("P/B (10%)",        v.pb_analysis),
            ("Graham (8%)",      v.graham_analysis),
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
        lines_list = self._val_text.get("1.0", "end").split("\n")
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
                 f" {v.methods_used}/7 methods)",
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
            info = getattr(self, "_last_info", None) or {}
            price_override = None
            if getattr(self, "_price_df", None) is not None and len(self._price_df) > 0:
                price_override = float(self._price_df["Close"].iloc[-1])
            elif getattr(self, "_last_dash_price", None) is not None:
                price_override = float(self._last_dash_price)
            result = run_valuation(self._ticker, company_info=info, current_price_override=price_override)
            self._valuation_result = result
            if result is not None:
                _valuation_verdict_snapshot[self._ticker.strip().upper()] = result.composite_verdict
                _dv = getattr(result, "composite_verdict", "") or ""
                if _dv not in ("DATA LIMITED", "INSUFFICIENT DATA"):
                    _valuation_cache[self._ticker.strip().upper()] = (result, time.time())
            self.after(0, lambda r=result: self._draw_valuation(r))
        except Exception as exc:
            logger.warning("Valuation refresh failed: %s", exc)
            self.after(0, lambda: self._val_title_label.config(
                text=f"Valuation failed: {str(exc)[:60]}", fg=RED_C))

    def _draw_feature_importance(self, results):
        fig = self._fi_fig
        fig.clear()
        fig.set_facecolor(BG)
        fi = None
        src = ""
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
        for spine in ax.spines.values():
            spine.set_color("#2d3040")
        colors = [ORANGE_C if "insider" in f.lower() else ACCENT for f in top.index]
        bars = ax.barh(range(len(top)), top.values[::-1], color=colors[::-1], height=0.7)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index[::-1], fontsize=8, color=FG)
        ax.set_xlabel("Importance", color=DIM, fontsize=9)
        ax.set_title(f"Top 20 Features ({src})", color=FG, fontsize=11, pad=8)

        # Add value labels on each bar
        max_val = top.values.max() if len(top) > 0 else 1
        for bar_rect in bars:
            w = bar_rect.get_width()
            y = bar_rect.get_y() + bar_rect.get_height() / 2
            # Place label inside bar if wide enough, otherwise outside
            if w > max_val * 0.15:
                ax.text(w - max_val * 0.01, y, f"{w:.4f}",
                        va="center", ha="right", fontsize=7,
                        color="#000", fontweight="bold")
            else:
                ax.text(w + max_val * 0.01, y, f"{w:.4f}",
                        va="center", ha="left", fontsize=7, color=FG)

        fig.tight_layout(pad=1.5)
        self._fi_canvas.draw()


    # ═══════════════════════════════════════════════════════════════════
    #  STOCK EXPLORER TAB
    # ═══════════════════════════════════════════════════════════════════

    def _build_stock_explorer(self):
        """Build the Stock Explorer tab — full-universe screener with filters."""
        import csv as _csv_mod
        import datetime as _dt_mod

        self._se_fund_cache: dict = {}
        self._se_raw_results: list = []
        self._se_filtered_results: list = []
        self._se_sort_col = "ticker"
        self._se_sort_asc = True
        self._se_stop_flag = False
        self._se_scanning = False

        f = self._tab_explorer

        # ── Header ──────────────────────────────────────────────────────
        hdr = tk.Frame(f, bg=BG)
        hdr.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(hdr, text="Stock Explorer", font=FONT_H2, bg=BG, fg=ACCENT).pack(side="left")
        tk.Label(hdr, text="  Full S&P 500 + Nasdaq 100 + Dow 30 universe  ·  set filters and hit Search",
                 font=FONT_SM, bg=BG, fg=DIM).pack(side="left")

        # ── Filter card ─────────────────────────────────────────────────
        _, fc = _make_card(f, title="FILTERS", margin_x=16, margin_y=(8, 4))

        # Row 1
        row1 = tk.Frame(fc, bg=BG_CARD)
        row1.pack(fill="x", pady=(0, 6))

        def _lbl(parent, text):
            tk.Label(parent, text=text, font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))

        def _combo(parent, var, values, width=16):
            cb = ttk.Combobox(parent, textvariable=var, values=values,
                              state="readonly", width=width, font=FONT_SM)
            cb.pack(side="left", padx=(0, 14))
            return cb

        def _entry(parent, var, width=7):
            e = tk.Entry(parent, textvariable=var, width=width, font=FONT_SM,
                         bg=BG_SECTION, fg=FG, insertbackground=ACCENT,
                         relief="flat", highlightthickness=1,
                         highlightcolor=ACCENT, highlightbackground=BG_CARD_BORDER)
            e.pack(side="left", padx=(0, 4))
            return e

        self._se_mktcap_var = tk.StringVar(value="Any")
        _lbl(row1, "Market Cap:")
        _combo(row1, self._se_mktcap_var, [
            "Any", "Mega ($200B+)", "Large ($10B–200B)",
            "Mid ($2B–10B)", "Small ($300M–2B)", "Micro (<$300M)"], width=18)

        self._se_sector_var = tk.StringVar(value="Any")
        _lbl(row1, "Sector:")
        _combo(row1, self._se_sector_var, [
            "Any", "Technology", "Financials", "Healthcare", "Energy",
            "Industrials", "Consumer Discretionary", "Consumer Staples",
            "Utilities", "Real Estate", "Communications", "Materials"], width=22)

        self._se_industry_var = tk.StringVar(value="")
        _lbl(row1, "Industry:")
        tk.Entry(row1, textvariable=self._se_industry_var, width=18, font=FONT_SM,
                 bg=BG_SECTION, fg=FG, insertbackground=ACCENT, relief="flat",
                 highlightthickness=1, highlightcolor=ACCENT,
                 highlightbackground=BG_CARD_BORDER).pack(side="left", padx=(0, 14))

        self._se_price_min_var = tk.StringVar(value="")
        self._se_price_max_var = tk.StringVar(value="")
        _lbl(row1, "Price $:")
        _entry(row1, self._se_price_min_var)
        tk.Label(row1, text="–", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        _entry(row1, self._se_price_max_var)

        # Row 2
        row2 = tk.Frame(fc, bg=BG_CARD)
        row2.pack(fill="x", pady=(0, 6))

        self._se_pe_min_var = tk.StringVar(value="")
        self._se_pe_max_var = tk.StringVar(value="")
        _lbl(row2, "P/E:")
        _entry(row2, self._se_pe_min_var)
        tk.Label(row2, text="–", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        _entry(row2, self._se_pe_max_var)

        self._se_div_min_var = tk.StringVar(value="")
        self._se_div_max_var = tk.StringVar(value="")
        _lbl(row2, "  Div Yield %:")
        _entry(row2, self._se_div_min_var)
        tk.Label(row2, text="–", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        _entry(row2, self._se_div_max_var)

        self._se_w52_var = tk.StringVar(value="Any")
        _lbl(row2, "  52W Performance:")
        _combo(row2, self._se_w52_var, [
            "Any", "Up YTD", "Down YTD",
            "Near 52W High (within 10%)", "Near 52W Low (within 10%)",
            "New 52W High This Week"], width=24)

        self._se_volume_var = tk.StringVar(value="Any")
        _lbl(row2, "Volume:")
        _combo(row2, self._se_volume_var, [
            "Any", "High (>2x avg)", "Normal", "Low (<0.5x avg)"], width=16)

        self._se_analyst_var = tk.StringVar(value="Any")
        _lbl(row2, "Analyst Rating:")
        _combo(row2, self._se_analyst_var, [
            "Any", "Strong Buy", "Buy", "Hold", "Sell"], width=14)

        # Row 3 — Momentum filters
        row3 = tk.Frame(fc, bg=BG_CARD)
        row3.pack(fill="x", pady=(0, 4))

        self._se_rsi_min_var = tk.StringVar(value="")
        self._se_rsi_max_var = tk.StringVar(value="")
        _lbl(row3, "RSI:")
        _entry(row3, self._se_rsi_min_var)
        tk.Label(row3, text="–", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        _entry(row3, self._se_rsi_max_var)

        self._se_chg_min_var = tk.StringVar(value="")
        self._se_chg_max_var = tk.StringVar(value="")
        _lbl(row3, "  10D Change %:")
        _entry(row3, self._se_chg_min_var)
        tk.Label(row3, text="–", font=FONT_SM, bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 4))
        _entry(row3, self._se_chg_max_var)

        self._se_sma20_var = tk.BooleanVar(value=False)
        self._se_sma50_var = tk.BooleanVar(value=False)
        self._se_elvol_var = tk.BooleanVar(value=False)
        tk.Label(row3, text="  ", bg=BG_CARD).pack(side="left")
        tk.Checkbutton(row3, text="Above SMA20", variable=self._se_sma20_var,
                       font=FONT_SM, bg=BG_CARD, fg=FG, selectcolor=BG_SECTION,
                       activebackground=BG_CARD).pack(side="left", padx=(0, 8))
        tk.Checkbutton(row3, text="Above SMA50", variable=self._se_sma50_var,
                       font=FONT_SM, bg=BG_CARD, fg=FG, selectcolor=BG_SECTION,
                       activebackground=BG_CARD).pack(side="left", padx=(0, 8))
        tk.Checkbutton(row3, text="Elevated Volume (1.2x+)", variable=self._se_elvol_var,
                       font=FONT_SM, bg=BG_CARD, fg=FG, selectcolor=BG_SECTION,
                       activebackground=BG_CARD).pack(side="left", padx=(0, 8))

        # Action row
        act_row = tk.Frame(fc, bg=BG_CARD)
        act_row.pack(fill="x", pady=(8, 0))

        self._se_search_btn = tk.Button(
            act_row, text="  Search  ",
            font=("Segoe UI", 10, "bold"), bg=ACCENT, fg="#000",
            activebackground="#00b894", relief="flat", padx=14, pady=4,
            cursor="hand2", command=self._se_run_scan)
        self._se_search_btn.pack(side="left", padx=(0, 8))

        tk.Button(
            act_row, text="Reset Filters",
            font=FONT_SM, bg=BG_CARD, fg=DIM,
            activebackground=BG_SECTION, relief="flat", padx=10, pady=4,
            cursor="hand2", command=self._se_reset_filters).pack(side="left", padx=(0, 24))

        tk.Label(act_row, text="Search by ticker / company:", font=FONT_SM,
                 bg=BG_CARD, fg=DIM).pack(side="left", padx=(0, 6))
        self._se_text_var = tk.StringVar(value="")
        self._se_text_var.trace_add("write", self._se_apply_text_filter)
        tk.Entry(act_row, textvariable=self._se_text_var, width=22, font=FONT_SM,
                 bg=BG_SECTION, fg=FG, insertbackground=ACCENT, relief="flat",
                 highlightthickness=1, highlightcolor=ACCENT,
                 highlightbackground=BG_CARD_BORDER).pack(side="left")

        # ── Progress row ─────────────────────────────────────────────────
        prog_row = tk.Frame(f, bg=BG)
        prog_row.pack(fill="x", padx=16, pady=(4, 0))
        self._se_status_lbl = tk.Label(prog_row, text="", font=FONT_SM, bg=BG, fg=DIM)
        self._se_status_lbl.pack(side="left")
        self._se_progress = ttk.Progressbar(prog_row, mode="determinate", length=300)

        # ── Results Treeview ─────────────────────────────────────────────
        tree_frame = tk.Frame(f, bg=BG)
        tree_frame.pack(fill="both", expand=True, padx=16, pady=(8, 4))

        _se_cols = ("ticker", "company", "sector", "price", "mktcap",
                    "pe", "divyld", "rsi", "chg10d", "vol_ratio", "wk52hi_pct", "analyst")
        _se_labels = {
            "ticker": "Ticker", "company": "Company", "sector": "Sector",
            "price": "Price", "mktcap": "Mkt Cap", "pe": "P/E",
            "divyld": "Div%", "rsi": "RSI", "chg10d": "10D Chg%",
            "vol_ratio": "Vol Ratio", "wk52hi_pct": "52W Hi%", "analyst": "Rating",
        }
        _se_widths = {
            "ticker": 65, "company": 185, "sector": 150,
            "price": 70, "mktcap": 90, "pe": 60,
            "divyld": 55, "rsi": 55, "chg10d": 75,
            "vol_ratio": 75, "wk52hi_pct": 75, "analyst": 90,
        }
        _se_anchor = {c: ("w" if c in ("company", "sector") else "center") for c in _se_cols}

        _tstyle = ttk.Style()
        _tstyle.configure("SE.Treeview", background=BG_CARD, foreground=FG,
                          fieldbackground=BG_CARD, rowheight=26, font=FONT_SM)
        _tstyle.configure("SE.Treeview.Heading", background=BG_SECTION,
                          foreground=ACCENT, font=("Segoe UI", 9, "bold"), relief="flat")
        _tstyle.map("SE.Treeview", background=[("selected", BG_CARD_ALT)])

        self._se_tree = ttk.Treeview(tree_frame, columns=_se_cols, show="headings",
                                     style="SE.Treeview", selectmode="browse")
        for c in _se_cols:
            self._se_tree.heading(c, text=_se_labels[c],
                                  command=lambda _c=c: self._se_sort_by(_c))
            self._se_tree.column(c, width=_se_widths[c], anchor=_se_anchor[c],
                                 stretch=(c in ("company", "sector")))

        _se_sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self._se_tree.yview)
        self._se_tree.configure(yscrollcommand=_se_sb.set)
        self._se_tree.pack(side="left", fill="both", expand=True)
        _se_sb.pack(side="right", fill="y")

        self._se_tree.tag_configure("pos",      foreground=GREEN_C)
        self._se_tree.tag_configure("neg",      foreground=RED_C)
        self._se_tree.tag_configure("rsi_good", foreground=GREEN_C)
        self._se_tree.tag_configure("rsi_hot",  foreground=RED_C)
        self._se_tree.tag_configure("rsi_low",  foreground=ORANGE_C)

        self._se_tree.bind("<ButtonRelease-1>", self._se_on_row_click)

        # ── Bottom bar ───────────────────────────────────────────────────
        bot = tk.Frame(f, bg=BG)
        bot.pack(fill="x", padx=16, pady=(0, 8))
        self._se_count_lbl = tk.Label(bot, text="No results yet — click Search to scan",
                                      font=FONT_SM, bg=BG, fg=DIM)
        self._se_count_lbl.pack(side="left")
        tk.Button(bot, text="Export to CSV", font=FONT_XS, bg=BG_CARD, fg=DIM,
                  relief="flat", padx=8, pady=2, cursor="hand2",
                  command=self._se_export_csv).pack(side="right")

    # ── Stock Explorer: scan ─────────────────────────────────────────────

    def _se_run_scan(self):
        if self._se_scanning:
            self._se_stop_flag = True
            return
        universe = list(getattr(self, "_current_universe", None) or [])
        if not universe:
            try:
                from scanner import SP500_FALLBACK, MOMENTUM_EXTRAS
                universe = sorted(set(SP500_FALLBACK + MOMENTUM_EXTRAS))
            except Exception:
                universe = []
        if not universe:
            self._se_status_lbl.config(text="No universe loaded.", fg=RED_C)
            return
        self._se_stop_flag = False
        self._se_scanning = True
        self._se_search_btn.config(text="  Stop  ", bg=RED_C, fg="#fff")
        self._se_status_lbl.config(text=f"Starting scan of {len(universe)} tickers…", fg=DIM)
        self._se_progress.config(maximum=len(universe), value=0)
        self._se_progress.pack(side="left", padx=(12, 0))
        threading.Thread(target=self._se_worker, args=(universe,), daemon=True).start()

    def _se_worker(self, universe: list):
        import yfinance as _yf
        import numpy as _np
        from concurrent.futures import ThreadPoolExecutor, as_completed

        BATCH_SIZE = 50
        PERIOD = "20d"
        total = len(universe)
        batches = [universe[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
        n_batches = len(batches)

        self._se_raw_results = []

        def _fetch_info(ticker):
            try:
                info = _yf.Ticker(ticker).get_info()
                return ticker, (info or {})
            except Exception:
                return ticker, {}

        def _compute_row(ticker, price_df, info):
            rsi = _np.nan
            chg10d = _np.nan
            vol_ratio = _np.nan
            above_sma20 = False
            above_sma50 = False
            wk52hi_pct = _np.nan
            price = _np.nan

            if price_df is not None and not price_df.empty and "Close" in price_df.columns:
                try:
                    closes = price_df["Close"].dropna()
                    if len(closes) >= 2:
                        price = float(closes.iloc[-1])
                    if len(closes) >= 11:
                        chg10d = round(float((closes.iloc[-1] / closes.iloc[-11] - 1) * 100), 2)
                    if len(closes) >= 20:
                        sma20 = float(closes.iloc[-20:].mean())
                        above_sma20 = price > sma20
                    if len(closes) >= 50:
                        sma50 = float(closes.iloc[-50:].mean())
                        above_sma50 = price > sma50
                    if len(closes) >= 252:
                        hi52 = float(closes.iloc[-252:].max())
                        if hi52 > 0:
                            wk52hi_pct = round(float((closes.iloc[-1] / hi52 - 1) * 100), 1)
                    elif len(closes) >= 2:
                        hi52 = float(closes.max())
                        if hi52 > 0:
                            wk52hi_pct = round(float((closes.iloc[-1] / hi52 - 1) * 100), 1)
                    if len(closes) >= 15:
                        delta = closes.diff().dropna()
                        gain = delta.clip(lower=0)
                        loss = (-delta).clip(lower=0)
                        avg_gain = gain.ewm(com=13, adjust=False).mean().iloc[-1]
                        avg_loss = loss.ewm(com=13, adjust=False).mean().iloc[-1]
                        if avg_loss > 0:
                            rs = avg_gain / avg_loss
                            rsi = round(float(100 - 100 / (1 + rs)), 1)
                        else:
                            rsi = 100.0
                    if "Volume" in price_df.columns:
                        vols = price_df["Volume"].dropna()
                        if len(vols) >= 21:
                            avg20 = float(vols.iloc[-21:-1].mean())
                            if avg20 > 0:
                                vol_ratio = round(float(vols.iloc[-1]) / avg20, 2)
                except Exception:
                    pass

            mktcap = info.get("marketCap")
            pe = info.get("trailingPE") or info.get("forwardPE")
            div_yield = info.get("dividendYield")
            if div_yield:
                div_yield = round(float(div_yield) * 100, 2)
            sector = info.get("sector") or ""
            industry = info.get("industry") or ""
            company = info.get("shortName") or info.get("longName") or ticker
            analyst_raw = info.get("recommendationKey") or ""
            analyst_map = {
                "strong_buy": "Strong Buy", "strongBuy": "Strong Buy",
                "buy": "Buy", "hold": "Hold",
                "sell": "Sell", "underperform": "Sell",
                "strong_sell": "Sell",
            }
            analyst = analyst_map.get(analyst_raw, analyst_raw.title() if analyst_raw else "—")

            if _np.isnan(price):
                cp = info.get("currentPrice") or info.get("regularMarketPrice")
                if cp:
                    price = float(cp)

            return {
                "ticker": ticker, "company": company,
                "sector": sector, "industry": industry,
                "price": price, "mktcap": mktcap,
                "pe": pe, "divyld": div_yield,
                "rsi": rsi, "chg10d": chg10d,
                "vol_ratio": vol_ratio, "wk52hi_pct": wk52hi_pct,
                "above_sma20": above_sma20, "above_sma50": above_sma50,
                "analyst": analyst, "analyst_raw": analyst_raw,
            }

        for batch_idx, batch in enumerate(batches, 1):
            if self._se_stop_flag:
                break

            self.after(0, lambda bi=batch_idx, nb=n_batches, pv=(batch_idx - 1) * BATCH_SIZE: (
                self._se_status_lbl.config(
                    text=f"Batch {bi}/{nb} — downloading prices…", fg=DIM),
                self._se_progress.config(value=pv),
            ))

            # Price data for this batch
            batch_price: dict = {}
            try:
                from price_cache import bulk_cache_universe
                batch_price = bulk_cache_universe(batch, period=PERIOD)
            except Exception:
                try:
                    from price_cache import _split_batch
                    _raw = _yf.download(
                        " ".join(batch), period=PERIOD,
                        group_by="ticker", auto_adjust=True,
                        threads=True, progress=False)
                    batch_price = _split_batch(_raw, batch)
                except Exception:
                    batch_price = {}

            if self._se_stop_flag:
                break

            # Fundamentals for uncached tickers
            to_fetch = [t for t in batch if t not in self._se_fund_cache]
            if to_fetch:
                self.after(0, lambda bi=batch_idx, nb=n_batches, nf=len(to_fetch):
                    self._se_status_lbl.config(
                        text=f"Batch {bi}/{nb} — fetching {nf} fundamentals…", fg=DIM))
                with ThreadPoolExecutor(max_workers=20) as ex:
                    futs = {ex.submit(_fetch_info, t): t for t in to_fetch}
                    try:
                        for fut in as_completed(futs, timeout=60):
                            if self._se_stop_flag:
                                break
                            try:
                                t, info = fut.result(timeout=10)
                                self._se_fund_cache[t] = info
                            except Exception:
                                pass
                    except Exception:
                        pass

            if self._se_stop_flag:
                break

            # Compute signals and append rows
            batch_rows = []
            for ticker in batch:
                if self._se_stop_flag:
                    break
                batch_rows.append(_compute_row(
                    ticker,
                    batch_price.get(ticker),
                    self._se_fund_cache.get(ticker, {}),
                ))
            self._se_raw_results.extend(batch_rows)

            processed_so_far = min(batch_idx * BATCH_SIZE, total)
            found = len(self._se_raw_results)
            self.after(0, lambda bi=batch_idx, nb=n_batches, f=found, pv=processed_so_far: (
                self._se_status_lbl.config(
                    text=f"Batch {bi}/{nb} complete — {f} stocks processed so far…", fg=DIM),
                self._se_progress.config(value=pv),
            ))
            self.after(0, self._se_apply_filters)

        self.after(0, self._se_apply_filters)
        self._se_done()

    def _se_done(self):
        self._se_scanning = False
        self._se_stop_flag = False
        self.after(0, lambda: (
            self._se_search_btn.config(text="  Search  ", bg=ACCENT, fg="#000"),
            self._se_progress.pack_forget(),
        ))

    # ── Stock Explorer: filtering + display ──────────────────────────────

    def _se_apply_filters(self, *_):
        import math

        def _flt(var):
            v = var.get().strip()
            return float(v) if v else None

        mc_opt = self._se_mktcap_var.get()
        sec_opt = self._se_sector_var.get()
        ind_kw = self._se_industry_var.get().strip().lower()
        price_min = _flt(self._se_price_min_var)
        price_max = _flt(self._se_price_max_var)
        pe_min = _flt(self._se_pe_min_var)
        pe_max = _flt(self._se_pe_max_var)
        div_min = _flt(self._se_div_min_var)
        div_max = _flt(self._se_div_max_var)
        w52_opt = self._se_w52_var.get()
        vol_opt = self._se_volume_var.get()
        analyst_opt = self._se_analyst_var.get()
        rsi_min = _flt(self._se_rsi_min_var)
        rsi_max = _flt(self._se_rsi_max_var)
        chg_min = _flt(self._se_chg_min_var)
        chg_max = _flt(self._se_chg_max_var)
        need_sma20 = self._se_sma20_var.get()
        need_sma50 = self._se_sma50_var.get()
        need_elvol = self._se_elvol_var.get()

        mc_ranges = {
            "Mega ($200B+)":      (200e9, None),
            "Large ($10B–200B)":  (10e9,  200e9),
            "Mid ($2B–10B)":      (2e9,   10e9),
            "Small ($300M–2B)":   (300e6, 2e9),
            "Micro (<$300M)":     (None,  300e6),
        }

        analyst_keys = {
            "Strong Buy": {"strong_buy", "strongBuy"},
            "Buy":        {"buy"},
            "Hold":       {"hold", "neutral"},
            "Sell":       {"sell", "underperform", "strong_sell"},
        }

        filtered = []
        for r in list(self._se_raw_results):
            mc = r.get("mktcap")
            price = r.get("price")
            pe = r.get("pe")
            div = r.get("divyld")
            rsi = r.get("rsi")
            chg10d = r.get("chg10d")
            vr = r.get("vol_ratio")
            wk52 = r.get("wk52hi_pct")

            # Market cap
            if mc_opt != "Any" and mc_opt in mc_ranges:
                lo, hi = mc_ranges[mc_opt]
                if mc is None:
                    continue
                if lo and mc < lo:
                    continue
                if hi and mc >= hi:
                    continue

            # Sector
            if sec_opt != "Any":
                if sec_opt.lower() not in (r.get("sector") or "").lower():
                    continue

            # Industry keyword
            if ind_kw and ind_kw not in (r.get("industry") or "").lower():
                continue

            # Price
            if price is None or (isinstance(price, float) and math.isnan(price)):
                price_ok = price_min is None and price_max is None
                if not price_ok:
                    continue
            else:
                if price_min is not None and price < price_min:
                    continue
                if price_max is not None and price > price_max:
                    continue

            # P/E
            if pe_min is not None or pe_max is not None:
                if pe is None:
                    continue
                if pe_min is not None and pe < pe_min:
                    continue
                if pe_max is not None and pe > pe_max:
                    continue

            # Dividend yield
            if div_min is not None or div_max is not None:
                if div is None:
                    continue
                if div_min is not None and div < div_min:
                    continue
                if div_max is not None and div > div_max:
                    continue

            # 52W performance
            if w52_opt != "Any" and wk52 is not None and not (isinstance(wk52, float) and math.isnan(wk52)):
                if w52_opt == "Up YTD" and wk52 <= 0:
                    continue
                elif w52_opt == "Down YTD" and wk52 >= 0:
                    continue
                elif w52_opt == "Near 52W High (within 10%)" and wk52 < -10:
                    continue
                elif w52_opt == "Near 52W Low (within 10%)" and wk52 > -90:
                    continue
                elif w52_opt == "New 52W High This Week" and wk52 < -1:
                    continue

            # Volume
            if vol_opt != "Any" and vr is not None:
                if vol_opt == "High (>2x avg)" and vr < 2.0:
                    continue
                elif vol_opt == "Low (<0.5x avg)" and vr > 0.5:
                    continue
                elif vol_opt == "Normal" and (vr < 0.5 or vr > 2.0):
                    continue

            # Analyst rating
            if analyst_opt != "Any":
                keys = analyst_keys.get(analyst_opt, set())
                if r.get("analyst_raw") not in keys:
                    continue

            # RSI
            if rsi_min is not None or rsi_max is not None:
                if rsi is None or (isinstance(rsi, float) and math.isnan(rsi)):
                    continue
                if rsi_min is not None and rsi < rsi_min:
                    continue
                if rsi_max is not None and rsi > rsi_max:
                    continue

            # 10D change
            if chg_min is not None or chg_max is not None:
                if chg10d is None or (isinstance(chg10d, float) and math.isnan(chg10d)):
                    continue
                if chg_min is not None and chg10d < chg_min:
                    continue
                if chg_max is not None and chg10d > chg_max:
                    continue

            # Momentum checkboxes
            if need_sma20 and not r.get("above_sma20"):
                continue
            if need_sma50 and not r.get("above_sma50"):
                continue
            if need_elvol and (vr is None or vr < 1.2):
                continue

            filtered.append(r)

        self._se_filtered_results = filtered
        self._se_sort_and_populate()

    def _se_apply_text_filter(self, *_):
        kw = self._se_text_var.get().strip().lower()
        if not kw:
            self._se_sort_and_populate()
            return
        visible = [r for r in self._se_filtered_results
                   if kw in r["ticker"].lower() or kw in r["company"].lower()]
        self._se_populate_tree(visible)
        self._se_count_lbl.config(
            text=f"Showing {len(visible)} of {len(self._se_raw_results)} stocks"
                 f"  ({len(self._se_filtered_results)} matched filters)")

    def _se_sort_by(self, col: str):
        if self._se_sort_col == col:
            self._se_sort_asc = not self._se_sort_asc
        else:
            self._se_sort_col = col
            self._se_sort_asc = True
        self._se_sort_and_populate()

    def _se_sort_and_populate(self):
        import math

        col = self._se_sort_col
        asc = self._se_sort_asc

        def _key(r):
            v = r.get(col)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return (1, "")
            if isinstance(v, (int, float)):
                return (0, v)
            return (0, str(v).lower())

        sorted_rows = sorted(self._se_filtered_results, key=_key, reverse=not asc)
        kw = self._se_text_var.get().strip().lower()
        visible = ([r for r in sorted_rows
                    if kw in r["ticker"].lower() or kw in r["company"].lower()]
                   if kw else sorted_rows)
        self._se_populate_tree(visible)
        total = len(self._se_raw_results)
        self._se_count_lbl.config(
            text=f"Showing {len(visible)} of {total} stocks"
                 + (f"  ({len(self._se_filtered_results)} matched filters)"
                    if len(visible) != len(self._se_filtered_results) else ""))

    def _se_populate_tree(self, rows: list):
        import math

        self._se_tree.delete(*self._se_tree.get_children())
        for r in rows:
            def _fmt(v, decimals=2, suffix=""):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return "—"
                return f"{v:.{decimals}f}{suffix}"

            def _fmt_mc(v):
                if v is None:
                    return "—"
                if v >= 1e12:
                    return f"${v/1e12:.1f}T"
                if v >= 1e9:
                    return f"${v/1e9:.1f}B"
                if v >= 1e6:
                    return f"${v/1e6:.1f}M"
                return f"${v:,.0f}"

            price_str = _fmt(r.get("price"), 2)
            chg = r.get("chg10d")
            rsi_v = r.get("rsi")

            chg_str = _fmt(chg, 2, "%")
            rsi_str = _fmt(rsi_v, 1)

            # Determine row tag based on chg10d and RSI
            if chg is not None and not (isinstance(chg, float) and math.isnan(chg)):
                row_tag = "pos" if chg > 0 else "neg"
            else:
                row_tag = ""
            # RSI coloring overrides if RSI is notable
            if rsi_v is not None and not (isinstance(rsi_v, float) and math.isnan(rsi_v)):
                if rsi_v > 80:
                    row_tag = "rsi_hot"
                elif 55 <= rsi_v <= 75:
                    row_tag = "rsi_good"
                elif rsi_v < 45:
                    row_tag = "rsi_low"

            self._se_tree.insert("", "end", tags=(row_tag,) if row_tag else (), values=(
                r["ticker"],
                r["company"],
                r.get("sector") or "—",
                price_str,
                _fmt_mc(r.get("mktcap")),
                _fmt(r.get("pe"), 1),
                _fmt(r.get("divyld"), 2, "%"),
                rsi_str,
                chg_str,
                _fmt(r.get("vol_ratio"), 2, "x"),
                _fmt(r.get("wk52hi_pct"), 1, "%"),
                r.get("analyst") or "—",
            ))

    def _se_on_row_click(self, event):
        item = self._se_tree.identify_row(event.y)
        if not item:
            return
        vals = self._se_tree.item(item, "values")
        if not vals:
            return
        ticker = vals[0]
        self._ticker_var.set(ticker)
        self._nb.select(self._tab_dash)
        self._run_analysis()

    def _se_reset_filters(self):
        self._se_mktcap_var.set("Any")
        self._se_sector_var.set("Any")
        self._se_industry_var.set("")
        self._se_price_min_var.set("")
        self._se_price_max_var.set("")
        self._se_pe_min_var.set("")
        self._se_pe_max_var.set("")
        self._se_div_min_var.set("")
        self._se_div_max_var.set("")
        self._se_w52_var.set("Any")
        self._se_volume_var.set("Any")
        self._se_analyst_var.set("Any")
        self._se_rsi_min_var.set("")
        self._se_rsi_max_var.set("")
        self._se_chg_min_var.set("")
        self._se_chg_max_var.set("")
        self._se_sma20_var.set(False)
        self._se_sma50_var.set(False)
        self._se_elvol_var.set(False)
        self._se_text_var.set("")
        if self._se_raw_results:
            self._se_apply_filters()

    def _se_export_csv(self):
        import csv as _csv_mod
        import datetime as _dt_mod
        kw = self._se_text_var.get().strip().lower()
        rows = ([r for r in self._se_filtered_results
                 if kw in r["ticker"].lower() or kw in r["company"].lower()]
                if kw else list(self._se_filtered_results))
        if not rows:
            return
        fname = os.path.join(
            os.path.expanduser("~"),
            f"stock_explorer_{_dt_mod.date.today().isoformat()}.csv")
        try:
            with open(fname, "w", newline="", encoding="utf-8") as fh:
                writer = _csv_mod.DictWriter(fh, fieldnames=[
                    "ticker", "company", "sector", "industry",
                    "price", "mktcap", "pe", "divyld",
                    "rsi", "chg10d", "vol_ratio", "wk52hi_pct",
                    "above_sma20", "above_sma50", "analyst"])
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r.get(k, "") for k in writer.fieldnames})
            self._se_count_lbl.config(
                text=f"Exported {len(rows)} rows → {fname}", fg=GREEN_C)
        except Exception as exc:
            self._se_count_lbl.config(text=f"Export failed: {exc}", fg=RED_C)


# ╔════════════════════════════════════════════════════════════════════╗
# ║  ENTRY POINT — just run this file!                                 ║
# ╚════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    try:
        logger.info("=" * 55)
        logger.info("  Stock Market Prediction App -- starting up")
        logger.info("=" * 55)
        app = StockPredictorApp()
        app.mainloop()
    except Exception as exc:
        import traceback
        err_msg = traceback.format_exc()
        # Log to file so you can see the error even if the window never appears
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "startup_error.log")
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(err_msg)
        except Exception:
            pass
        # Try to show a message box (tk may already be partially initialized)
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Stock Predictor — Startup Error", str(exc))
            root.destroy()
        except Exception:
            print(err_msg, file=sys.stderr)
        sys.exit(1)