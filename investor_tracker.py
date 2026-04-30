"""
Investor Portfolio Tracker
==========================
Fetches SEC 13F filings for institutional investors, generates strategy profiles,
and persists investor data to investors.json.
"""

import json
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

INVESTORS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "investors.json")

EDGAR_COMPANY_SEARCH = (
    "https://efts.sec.gov/LATEST/search-index?q={query}&forms=13F-HR"
    "&dateRange=custom&startdt=2020-01-01"
)
EDGAR_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_ARCHIVES = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
EDGAR_COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"

SEC_HEADERS = {
    "User-Agent": "stock-predictor-app contact@example.com",
    "Accept-Encoding": "gzip, deflate",
}

# Hardcoded CIK for Situational Awareness LP (Leopold Aschenbrenner's fund)
LEOPOLD_CIK = "0002045724"
LEOPOLD_NAME = "Leopold Aschenbrenner"
LEOPOLD_FUND = "Situational Awareness LP"

# XML namespaces used in 13F-HR filings
_13F_NS = {
    "ns": "http://www.sec.gov/edgar/document/thirteenf/informationtable",
    "ns2": "http://www.sec.gov/edgar/thirteenf/informationTable",
}

# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class Holding:
    ticker: str
    company: str
    cusip: str
    value_usd: int           # value in USD as reported (some filers use dollars, others thousands)
    shares: int
    pct_portfolio: float     # computed after all holdings loaded


@dataclass
class InvestorProfile:
    name: str
    fund_name: str
    cik: str
    holdings: List[Dict]     # list of Holding dicts
    strategy_summary: str
    thesis: str
    period_of_report: str    # e.g. "2025-12-31"
    last_updated: str        # ISO timestamp
    has_13f: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "InvestorProfile":
        return cls(**d)


# ── CUSIP → Ticker Mapping ────────────────────────────────────────────────────

_cusip_to_ticker: Dict[str, str] = {}
_cusip_map_loaded = False
_cusip_map_lock = threading.Lock()


def _load_cusip_map() -> Dict[str, str]:
    """Load SEC company_tickers.json and build a CUSIP-like lookup by ticker."""
    global _cusip_to_ticker, _cusip_map_loaded
    with _cusip_map_lock:
        if _cusip_map_loaded:
            return _cusip_to_ticker
        try:
            resp = requests.get(EDGAR_COMPANY_TICKERS, headers=SEC_HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            # company_tickers.json maps index → {cik_str, ticker, title}
            # We can't directly map CUSIP from this; use ticker as fallback key
            for entry in data.values():
                ticker = entry.get("ticker", "")
                if ticker:
                    _cusip_to_ticker[ticker.upper()] = ticker.upper()
        except Exception as e:
            logger.warning("Could not load CUSIP map: %s", e)
        _cusip_map_loaded = True
    return _cusip_to_ticker


def _cusip_to_ticker_symbol(cusip: str, issuer_name: str) -> str:
    """
    Best-effort CUSIP → ticker. EDGAR 13F doesn't include tickers natively.
    We derive the ticker from the issuer name as a fallback.
    """
    # Common known mappings for frequently held stocks
    _known: Dict[str, str] = {
        "21935N107": "CORZ",   # Core Scientific
        "09075V102": "BE",     # Bloom Energy
        "21871X109": "CRWV",   # CoreWeave
        "549271104": "LUMN",   # Lumentum
        "458140100": "INTC",   # Intel
        "11135F101": "AVGO",   # Broadcom
        "92840M102": "VST",    # Vistra Energy
        "210518109": "CEG",    # Constellation Energy
        "767292107": "RIOT",   # Riot Platforms
        "44791T100": "HUT",    # Hut 8
        "17467X109": "CLSK",   # CleanSpark
        "09162X106": "BITF",   # Bitfarms
        "125269100": "CDNS",   # Cadence Design
        "67106M107": "NVDA",   # NVIDIA
        "02079K107": "GOOG",   # Alphabet
        "594918104": "MSFT",   # Microsoft
        "037833100": "AAPL",   # Apple
    }
    if cusip in _known:
        return _known[cusip]
    # Derive from issuer name — strip common words and abbreviate
    name = issuer_name.upper()
    for remove in [" INC", " CORP", " LTD", " CO ", " PLC", " LLC", " LP", ".", ","]:
        name = name.replace(remove, "")
    # Return first ~5 chars as a rough approximation
    return name.strip().split()[0][:5] if name.strip() else cusip[:6]


# ── SEC EDGAR Fetching ────────────────────────────────────────────────────────

def search_sec_for_fund(name: str) -> Optional[str]:
    """
    Search EDGAR for a fund/investor by name and return their CIK, or None if not found.
    """
    try:
        url = EDGAR_COMPANY_SEARCH.format(query=quote_plus(f'"{name}"'))
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        hits = resp.json().get("hits", {}).get("hits", [])
        for hit in hits:
            src = hit.get("_source", {})
            entity = src.get("entity_name", "")
            cik = src.get("file_num", "")
            # Try to extract CIK from _id or entity fields
            doc_id = hit.get("_id", "")
            # _id format: "0001234567-24-000001"
            if doc_id:
                cik_from_id = doc_id.split("-")[0].lstrip("0")
                if cik_from_id:
                    return cik_from_id.zfill(10)
    except Exception as e:
        logger.warning("EDGAR fund search failed for '%s': %s", name, e)
    return None


def _get_latest_13f_accession(cik: str) -> Optional[tuple]:
    """
    Return (accession_number, report_date) for the latest 13F-HR filing, or None.
    """
    try:
        cik_padded = str(cik).lstrip("0").zfill(10)
        url = EDGAR_SUBMISSIONS.format(cik=cik_padded)
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        # EDGAR uses "reportDate" not "periodOfReport" in the submissions API
        dates = recent.get("reportDate", recent.get("periodOfReport", []))
        for form, acc, date in zip(forms, accessions, dates):
            if form in ("13F-HR", "13F-HR/A"):
                return acc, date
    except Exception as e:
        logger.warning("EDGAR submissions fetch failed for CIK %s: %s", cik, e)
    return None


def _fetch_13f_xml(cik: str, accession: str) -> Optional[str]:
    """
    Fetch the information table XML from a 13F filing.
    Lists the filing directory and picks the non-primary XML file.
    """
    import re as _re
    try:
        cik_clean = str(cik).lstrip("0")
        acc_clean = accession.replace("-", "")
        dir_url = f"https://www.sec.gov/Archives/edgar/data/{cik_clean}/{acc_clean}/"
        resp = requests.get(dir_url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        # Parse all .xml hrefs from the HTML directory listing
        xml_files = _re.findall(r'href="([^"]+\.xml)"', resp.text)
        # Prefer the info table file (not primary_doc.xml / primary_doc)
        candidates = [
            f for f in xml_files
            if "primary" not in f.lower() and "doc" not in f.lower().replace("document", "")
        ]
        if not candidates:
            # fall back to any xml that isn't primary_doc.xml
            candidates = [f for f in xml_files if "primary_doc" not in f.lower()]
        if not candidates:
            candidates = xml_files

        for href in candidates:
            # href may be absolute path like /Archives/edgar/...
            if href.startswith("/"):
                xml_url = "https://www.sec.gov" + href
            else:
                xml_url = dir_url + href
            xml_resp = requests.get(xml_url, headers=SEC_HEADERS, timeout=20)
            if xml_resp.status_code == 200 and "infoTable" in xml_resp.text:
                return xml_resp.text
    except Exception as e:
        logger.warning("13F XML fetch failed for CIK %s accession %s: %s", cik, accession, e)
    return None


def _parse_13f_xml(xml_text: str) -> List[Dict]:
    """Parse 13F-HR XML information table and return list of holding dicts."""
    holdings = []
    try:
        root = ET.fromstring(xml_text)
        # Try both namespace variants
        ns = _13F_NS["ns"]
        entries = root.findall(f"{{{ns}}}infoTable")
        if not entries:
            ns = _13F_NS["ns2"]
            entries = root.findall(f"{{{ns}}}infoTable")
        if not entries:
            # No namespace
            entries = root.findall(".//infoTable")

        for entry in entries:
            def g(tag):
                el = entry.find(f"{{{ns}}}{tag}")
                if el is None:
                    el = entry.find(tag)
                return el.text.strip() if el is not None and el.text else ""

            issuer = g("nameOfIssuer")
            cusip = g("cusip")
            try:
                value = int(g("value"))
            except (ValueError, TypeError):
                value = 0
            try:
                shares_el = entry.find(f"{{{ns}}}shrsOrPrnAmt")
                if shares_el is None:
                    shares_el = entry.find("shrsOrPrnAmt")
                shares = int(shares_el.find(f"{{{ns}}}sshPrnamt").text or shares_el.find("sshPrnamt").text or 0) if shares_el is not None else 0
            except Exception:
                shares = 0

            ticker = _cusip_to_ticker_symbol(cusip, issuer)
            holdings.append({
                "ticker": ticker,
                "company": issuer,
                "cusip": cusip,
                "value_usd": value,
                "shares": shares,
                "pct_portfolio": 0.0,
            })
    except Exception as e:
        logger.warning("13F XML parse error: %s", e)

    if not holdings:
        return holdings

    total = sum(h["value_usd"] for h in holdings)
    # 13F standard = thousands, but some filers report in whole dollars.
    # Heuristic: if total > 500M (raw), assume whole dollars; otherwise multiply by 1000.
    if total < 500_000_000:
        for h in holdings:
            h["value_usd"] = h["value_usd"] * 1000

    total = sum(h["value_usd"] for h in holdings)
    if total > 0:
        for h in holdings:
            h["pct_portfolio"] = round(h["value_usd"] / total * 100, 2)

    holdings.sort(key=lambda h: h["value_usd"], reverse=True)
    return holdings


def fetch_13f_holdings(cik: str) -> tuple:
    """
    Fetch the latest 13F holdings for a given CIK.
    Returns (holdings: List[dict], period_of_report: str) or ([], "").
    """
    result = _get_latest_13f_accession(cik)
    if not result:
        return [], ""
    accession, period = result
    xml_text = _fetch_13f_xml(cik, accession)
    if not xml_text:
        return [], period
    holdings = _parse_13f_xml(xml_text)
    return holdings, period


# ── Strategy Profile Generation ───────────────────────────────────────────────

def _derive_strategy_from_holdings(name: str, holdings: List[Dict]) -> str:
    """Rule-based strategy summary derived from 13F holdings when no LLM available."""
    if not holdings:
        return f"No holdings data available for {name}."

    top5 = holdings[:5]
    total_val = sum(h["value_usd"] for h in holdings)
    top5_val = sum(h["value_usd"] for h in top5)
    concentration = top5_val / total_val * 100 if total_val > 0 else 0

    top_names = ", ".join(f"{h['ticker']} ({h['pct_portfolio']:.1f}%)" for h in top5)
    aum_m = total_val / 1_000_000
    aum_str = f"${aum_m:,.0f}M" if aum_m < 1000 else f"${aum_m/1000:,.1f}B"

    lines = [
        f"Portfolio AUM (as reported): {aum_str} across {len(holdings)} positions.",
        f"Top 5 holdings ({concentration:.0f}% of portfolio): {top_names}.",
        "",
        "Investment style analysis is not available without an LLM API key.",
        "Configure an LLM provider in settings to generate a full strategy profile.",
    ]
    return "\n".join(lines)


def generate_strategy_profile(
    name: str,
    fund_name: str,
    holdings: List[Dict],
    llm_client=None,
) -> tuple:
    """
    Generate an investment strategy profile.
    Returns (strategy_summary: str, thesis: str).
    Uses LLM if available, otherwise derives from holdings data.
    """
    if llm_client is None:
        summary = _derive_strategy_from_holdings(name, holdings)
        return summary, ""

    try:
        top_holdings = holdings[:10]
        holdings_text = "\n".join(
            f"  {h['ticker']} ({h['company']}): {h['pct_portfolio']:.1f}% of portfolio"
            for h in top_holdings
        )
        aum = sum(h["value_usd"] for h in holdings) / 1_000_000_000
        prompt = f"""You are a financial research analyst. Based on publicly available information about {name} and their fund {fund_name}, provide a comprehensive but concise investor profile.

Fund details (from SEC 13F filing):
- AUM: approximately ${aum:.2f}B
- Number of positions: {len(holdings)}
- Top holdings:
{holdings_text}

Please provide:
1. CORE THESIS (2-3 sentences): What is their central investment conviction?
2. SECTOR FOCUS: Which sectors/themes do they concentrate in and why?
3. INVESTMENT STYLE: (growth/value/thematic/macro/quantitative)
4. KEY RISKS ACCEPTED: What risks does this portfolio embrace?
5. PUBLIC STATEMENTS: Any notable quotes or documented strategy from public sources.

Be factual. Only use publicly known information."""

        response = llm_client.complete(prompt, max_tokens=600)
        # Split into thesis (first paragraph) and full summary
        lines = response.strip().split("\n")
        thesis_lines = []
        for line in lines:
            if line.strip().startswith("1.") or "CORE THESIS" in line.upper():
                # Extract just the thesis portion
                thesis_lines.append(line)
                break
        thesis = " ".join(thesis_lines).strip() if thesis_lines else lines[0] if lines else ""
        return response.strip(), thesis
    except Exception as e:
        logger.warning("LLM strategy generation failed for %s: %s", name, e)
        summary = _derive_strategy_from_holdings(name, holdings)
        return summary, ""


# ── Persistence ───────────────────────────────────────────────────────────────

def load_all_investors() -> List[Dict]:
    """Load all saved investors from investors.json."""
    try:
        if os.path.exists(INVESTORS_FILE):
            with open(INVESTORS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("investors", [])
    except Exception as e:
        logger.warning("Could not load investors.json: %s", e)
    return []


def save_investor(profile: InvestorProfile) -> None:
    """Save or update an investor profile in investors.json."""
    investors = load_all_investors()
    # Replace existing or append
    updated = False
    for i, inv in enumerate(investors):
        if inv.get("name", "").lower() == profile.name.lower():
            investors[i] = profile.to_dict()
            updated = True
            break
    if not updated:
        investors.append(profile.to_dict())
    _write_investors(investors)


def remove_investor(name: str) -> None:
    """Remove an investor by name from investors.json."""
    investors = load_all_investors()
    investors = [inv for inv in investors if inv.get("name", "").lower() != name.lower()]
    _write_investors(investors)


def _write_investors(investors: List[Dict]) -> None:
    try:
        with open(INVESTORS_FILE, "w", encoding="utf-8") as f:
            json.dump({"investors": investors}, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error("Could not write investors.json: %s", e)


# ── Leopold Aschenbrenner Pre-load ────────────────────────────────────────────

LEOPOLD_STRATEGY = """CORE THESIS
Leopold Aschenbrenner believes AGI will arrive by 2027 and superintelligence by 2028–2030. Rather than betting on the AI model developers themselves (OpenAI, Anthropic, Google), he invests in the infrastructure bottlenecks that the AGI buildout will strain: electricity generation, computing capacity, and semiconductors.

SECTOR FOCUS
- Power & Energy: Nuclear, gas, and fuel-cell generators (Constellation Energy, Vistra, Bloom Energy) because training frontier AI requires massive, reliable power that the grid cannot currently supply.
- Bitcoin Miners as AI Compute: Bitcoin miners (Core Scientific, Riot Platforms, Hut 8, CleanSpark) own data center infrastructure and can rapidly pivot GPUs to AI workloads — bought for the infrastructure, not the crypto exposure.
- AI Cloud / GPU Infrastructure: CoreWeave provides dedicated GPU cloud; positioned as a critical compute layer between hyperscalers and AI labs.
- Semiconductors & Optics: Lumentum (optical interconnects), Intel, Broadcom — components that AI data centers consume at scale.

INVESTMENT STYLE
Concentrated thematic macro. ~29 positions, top 5 stocks = ~60%+ of portfolio. High conviction, long-duration bets tied to a specific technological timeline. Willing to accept extreme concentration and volatility.

KEY RISKS ACCEPTED
- AI timeline risk: thesis collapses if AGI timeline slips significantly.
- Energy regulatory risk: power companies face permitting and grid interconnection delays.
- Crypto-adjacent risk: Bitcoin miner stocks carry correlation to BTC price even when thesis is AI infrastructure.
- Concentration risk: few positions means single stock blowups matter.

NOTABLE PUBLIC STATEMENTS
"The bottleneck won't be the model — it'll be the electricity and the compute." Aschenbrenner's 165-page manifesto 'Situational Awareness' (2024) laid out this thesis in detail, arguing for a government-scale Apollo-program-level effort on AGI. Fund AUM grew from ~$254M (Q4 2024) to ~$5.5B (Q4 2025) as AI infrastructure stocks rallied."""

LEOPOLD_THESIS = "AGI by 2027; superintelligence by 2028–2030 — therefore invest in the infrastructure bottlenecks: power generation, GPU compute, and Bitcoin miners pivoting to AI workloads."


def preload_leopold(llm_client=None) -> Optional[InvestorProfile]:
    """
    Fetch Situational Awareness LP's latest 13F and build Leopold's profile.
    Returns InvestorProfile on success, None on failure.
    """
    try:
        holdings, period = fetch_13f_holdings(LEOPOLD_CIK)
        profile = InvestorProfile(
            name=LEOPOLD_NAME,
            fund_name=LEOPOLD_FUND,
            cik=LEOPOLD_CIK,
            holdings=holdings,
            strategy_summary=LEOPOLD_STRATEGY,
            thesis=LEOPOLD_THESIS,
            period_of_report=period,
            last_updated=datetime.now().isoformat(),
            has_13f=True,
        )
        save_investor(profile)
        return profile
    except Exception as e:
        logger.error("Failed to preload Leopold Aschenbrenner: %s", e)
        return None


def lookup_investor(name: str, llm_client=None) -> tuple:
    """
    Look up an investor by name: search EDGAR for CIK, fetch latest 13F, generate profile.
    Returns (InvestorProfile | None, error_message: str).
    """
    # Check if already saved
    for inv in load_all_investors():
        if inv.get("name", "").lower() == name.lower():
            return InvestorProfile.from_dict(inv), ""

    # Search EDGAR
    cik = search_sec_for_fund(name)
    if not cik:
        return None, (
            f"No SEC 13F filings found for '{name}'.\n\n"
            "This investor either does not manage over $100M in US equities "
            "(the 13F reporting threshold), files under a different entity name, "
            "or is not a registered institutional investment manager.\n\n"
            "Only institutional managers with >$100M AUM are required to file 13F reports."
        )

    holdings, period = fetch_13f_holdings(cik)
    if not holdings:
        return None, f"Found SEC filer (CIK: {cik}) but could not retrieve 13F holdings data."

    strategy, thesis = generate_strategy_profile(name, name, holdings, llm_client)

    profile = InvestorProfile(
        name=name,
        fund_name=name,
        cik=cik,
        holdings=holdings,
        strategy_summary=strategy,
        thesis=thesis,
        period_of_report=period,
        last_updated=datetime.now().isoformat(),
        has_13f=True,
    )
    return profile, ""
