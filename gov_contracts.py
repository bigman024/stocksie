"""
gov_contracts.py — USASpending.gov award search module.

Mirrors the FY2026 database at usaspending.gov/search (all award types,
no amount floor, sorted by award amount descending).  Ticker matching is
best-effort — every award is shown regardless of whether a ticker is found.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

import requests
import yfinance as yf

from data_fetcher import fetch_company_info

logger = logging.getLogger(__name__)

USASPENDING_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
HEADERS = {"Content-Type": "application/json", "User-Agent": "StockPredictor/1.0"}

# FY2026 starts Oct 1 2025
FY2026_START = date(2025, 10, 1)


@dataclass
class ContractAlert:
    ticker: str
    company_name: str
    award_amount: float
    description: str
    date: str
    market_cap: float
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


# Award type codes per group (API requires one group per request)
_CONTRACT_CODES = ["A", "B", "C", "D"]
_IDV_CODES = ["IDV_A", "IDV_B", "IDV_B_A", "IDV_B_B", "IDV_B_C", "IDV_C", "IDV_D", "IDV_E"]

# Cursor state for pagination: maps page_number -> (last_record_unique_id, last_record_sort_value)
_cursor_cache: dict[tuple, tuple] = {}


def fetch_awards(
    start_date: date,
    end_date: date,
    min_award_usd: float = 0,
    page: int = 1,
) -> tuple[list[dict], int]:
    """
    Call USASpending API and return (results, has_more_as_int).
    Fetches contracts (A/B/C/D) + IDVs in two requests, merged and sorted.
    Uses cursor-based pagination (API no longer returns num_pages).
    Returns total_pages=2 when more pages exist, 1 when exhausted.
    """
    results: list[dict] = []
    has_next = False

    for codes in (_CONTRACT_CODES, _IDV_CODES):
        filters: dict = {
            "time_period": [{"start_date": str(start_date), "end_date": str(end_date)}],
            "award_type_codes": codes,
        }
        if min_award_usd > 0:
            filters["award_amounts"] = [{"lower_bound": min_award_usd}]

        payload: dict = {
            "filters": filters,
            "fields": [
                "Award ID",
                "Recipient Name",
                "Award Amount",
                "Description",
                "Last Modified Date",
                "Awarding Agency",
                "Award Type",
            ],
            "limit": 100,
            "sort": "Award Amount",
            "order": "desc",
            "subawards": False,
        }

        # Apply cursor for pages > 1
        cache_key = (str(start_date), str(end_date), min_award_usd, page, str(codes))
        if page > 1:
            cursor = _cursor_cache.get(cache_key)
            if cursor:
                payload["last_record_unique_id"] = cursor[0]
                payload["last_record_sort_value"] = cursor[1]
            else:
                # Can't page without cursor — skip
                continue

        try:
            resp = requests.post(USASPENDING_URL, json=payload, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            meta = data.get("page_metadata", {})
            batch = data.get("results", [])
            results.extend(batch)

            if meta.get("hasNext"):
                has_next = True
                next_key = (str(start_date), str(end_date), min_award_usd, page + 1, str(codes))
                _cursor_cache[next_key] = (
                    meta.get("last_record_unique_id"),
                    meta.get("last_record_sort_value"),
                )
        except Exception as exc:
            logger.warning("USASpending fetch failed (%s): %s", codes[0], exc)

    results.sort(key=lambda r: float(r.get("Award Amount") or 0), reverse=True)
    total_pages = 2 if has_next else 1
    return results, total_pages


# ── Ticker matching ───────────────────────────────────────────────────────────

_STOP_WORDS = {
    "inc", "llc", "ltd", "corp", "corporation", "company", "co",
    "the", "and", "of", "for", "a", "an", "group", "holdings",
    "services", "solutions", "technologies", "technology", "systems",
    "national", "federal", "government", "management", "international",
}


def _name_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if w not in _STOP_WORDS and len(w) > 2}


def _clean_name_for_search(name: str) -> str:
    cleaned = re.sub(
        r",?\s*(LLC\.?|INC\.?|CORP\.?|CORPORATION|L\.P\.?|LTD\.?|PLC\.?)$",
        "", name.strip(), flags=re.IGNORECASE,
    ).strip(" ,.")
    return cleaned.title()


def match_ticker(recipient_name: str) -> Optional[str]:
    """Best-effort match of a recipient name to a stock ticker.
    Returns None if no confident match is found."""
    if not recipient_name:
        return None
    try:
        search_name = _clean_name_for_search(recipient_name)
        results = yf.Search(search_name, max_results=5).quotes
        query_words = _name_words(recipient_name)
        for q in results:
            if q.get("quoteType") not in ("EQUITY", ""):
                continue
            t = q.get("symbol", "")
            if not t or t.startswith("^"):
                continue
            matched_name = q.get("longname") or q.get("shortname") or ""
            if not matched_name:
                continue
            matched_words = _name_words(matched_name)
            overlap = query_words & matched_words
            if len(overlap) >= max(1, len(query_words) // 3):
                return t.upper()
    except Exception as exc:
        logger.debug("Ticker match failed for '%s': %s", recipient_name, exc)
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def get_contract_alerts(
    min_award_usd: float = 0,
    days_back: int = 0,
    page: int = 1,
) -> tuple[list[ContractAlert], int]:
    """
    Fetch awards from USASpending.gov.

    - days_back=0  →  full FY2026 (Oct 1 2025 → today), same as the
                       usaspending.gov/search saved search
    - days_back>0  →  last N days only
    - Returns (alerts, total_pages) so the UI can paginate.
    """
    today = datetime.utcnow().date()
    if days_back > 0:
        start = today - timedelta(days=days_back)
    else:
        start = FY2026_START

    raw, total_pages = fetch_awards(
        start_date=start,
        end_date=today,
        min_award_usd=min_award_usd,
        page=page,
    )

    alerts: list[ContractAlert] = []
    seen_names: set[str] = set()

    for item in raw:
        name = (item.get("Recipient Name") or "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)

        amount = float(item.get("Award Amount") or 0)
        desc = (item.get("Description") or "").strip()
        award_date = (item.get("Last Modified Date") or "").strip()[:10]
        agency = (item.get("Awarding Agency") or "").strip()
        award_id = str(item.get("Award ID") or f"{name}_{award_date}_{amount}")

        ticker = match_ticker(name) or ""
        cap = 0
        if ticker:
            try:
                cap = fetch_company_info(ticker).get("market_cap", 0) or 0
            except Exception:
                cap = 0

        alerts.append(ContractAlert(
            ticker=ticker,
            company_name=name,
            award_amount=amount,
            description=desc,
            date=award_date,
            market_cap=cap,
            award_id=award_id,
            awarding_agency=agency,
        ))

    alerts.sort(key=lambda a: a.award_amount, reverse=True)
    return alerts, total_pages
