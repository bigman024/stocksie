"""
gov_contracts.py — USASpending.gov contract alert module.

Fetches recent federal contract awards, matches recipients to stock tickers,
and filters to small/mid-cap companies.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import requests
import yfinance as yf

from data_fetcher import fetch_company_info

logger = logging.getLogger(__name__)

USASPENDING_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"

HEADERS = {"Content-Type": "application/json", "User-Agent": "StockPredictor/1.0"}


@dataclass
class ContractAlert:
    ticker: str
    company_name: str
    award_amount: float
    description: str
    date: str
    market_cap: float
    # unique key used for new-result detection
    award_id: str = ""
    awarding_agency: str = ""

    @property
    def award_amount_fmt(self) -> str:
        v = self.award_amount
        if v >= 1_000_000_000:
            return f"${v / 1_000_000_000:.1f}B"
        if v >= 1_000_000:
            return f"${v / 1_000_000:.0f}M"
        return f"${v:,.0f}"

    @property
    def market_cap_fmt(self) -> str:
        v = self.market_cap
        if v >= 1_000_000_000:
            return f"${v / 1_000_000_000:.1f}B"
        if v >= 1_000_000:
            return f"${v / 1_000_000:.0f}M"
        return "N/A"


def fetch_recent_contracts(
    min_award_usd: float = 10_000_000,
    days_back: int = 3,
    max_results: int = 200,
) -> list[dict]:
    """Call USASpending API and return raw award dicts."""
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=days_back)

    payload = {
        "filters": {
            "award_type_codes": ["A", "B", "C", "D"],  # contract types
            "time_period": [
                {"start_date": str(start_date), "end_date": str(end_date)}
            ],
            "award_amounts": [
                {"lower_bound": min_award_usd}
            ],
        },
        "fields": [
            "Award ID",
            "Recipient Name",
            "Award Amount",
            "Description",
            "Start Date",
            "Awarding Agency",
        ],
        "page": 1,
        "limit": max_results,
        "sort": "Award Amount",
        "order": "desc",
        "subawards": False,
    }

    try:
        resp = requests.post(USASPENDING_URL, json=payload, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", [])
    except Exception as exc:
        logger.warning("USASpending fetch failed: %s", exc)
        return []


def match_ticker(recipient_name: str) -> Optional[str]:
    """Fuzzy-match a company name to a stock ticker via yfinance search."""
    if not recipient_name:
        return None
    try:
        results = yf.Search(recipient_name, max_results=3).quotes
        for q in results:
            t = q.get("symbol", "")
            # Skip ETFs, indices, non-equity
            q_type = q.get("quoteType", "")
            if t and q_type in ("EQUITY", ""):
                return t.upper()
    except Exception as exc:
        logger.debug("Ticker match failed for '%s': %s", recipient_name, exc)
    return None


def is_small_mid_cap(ticker: str, max_cap: float = 10_000_000_000) -> bool:
    """Return True if ticker market cap is below max_cap."""
    try:
        info = fetch_company_info(ticker)
        cap = info.get("market_cap", 0) or 0
        return 0 < cap <= max_cap
    except Exception:
        return False


def get_contract_alerts(
    min_award_usd: float = 10_000_000,
    days_back: int = 3,
) -> list[ContractAlert]:
    """
    Fetch recent government contracts and return all of them.
    Ticker matching is best-effort — contracts are never skipped because a
    ticker could not be found.  Sorted by award amount descending.
    """
    raw = fetch_recent_contracts(min_award_usd=min_award_usd, days_back=days_back,
                                 max_results=100)
    alerts: list[ContractAlert] = []
    seen_names: set[str] = set()

    for item in raw:
        name = (item.get("Recipient Name") or "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)

        amount = float(item.get("Award Amount") or 0)
        desc = (item.get("Description") or "").strip()
        date = (item.get("Start Date") or "").strip()
        agency = (item.get("Awarding Agency") or "").strip()
        award_id = str(item.get("Award ID") or f"{name}_{date}_{amount}")

        # Ticker is optional — try to match but never skip if it fails
        ticker = match_ticker(name) or ""
        cap = 0
        if ticker:
            try:
                cap = fetch_company_info(ticker).get("market_cap", 0) or 0
            except Exception:
                cap = 0

        alerts.append(
            ContractAlert(
                ticker=ticker,
                company_name=name,
                award_amount=amount,
                description=desc,
                date=date,
                market_cap=cap,
                award_id=award_id,
                awarding_agency=agency,
            )
        )

    alerts.sort(key=lambda a: a.award_amount, reverse=True)
    return alerts
