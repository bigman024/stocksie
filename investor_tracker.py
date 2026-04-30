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
EDGAR_COMPANY_BROWSE = (
    "https://www.sec.gov/cgi-bin/browse-edgar?company={query}&CIK=&type=13F-HR"
    "&dateb=&owner=include&count=10&search_text=&action=getcompany&output=atom"
)
EDGAR_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_ARCHIVES = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
EDGAR_COMPANY_TICKERS = "https://www.sec.gov/files/company_tickers.json"
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"

SEC_HEADERS = {
    "User-Agent": "stock-predictor-app alexpriedkalns@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}

# ── Well-known investor → fund name aliases ───────────────────────────────────
# Maps common names people type to the legal entity name filed with SEC.
INVESTOR_ALIASES: Dict[str, str] = {
    "warren buffett": "Berkshire Hathaway",
    "buffett": "Berkshire Hathaway",
    "berkshire": "Berkshire Hathaway",
    "bill ackman": "Pershing Square",
    "ackman": "Pershing Square",
    "david tepper": "Appaloosa",
    "tepper": "Appaloosa",
    "ray dalio": "Bridgewater",
    "dalio": "Bridgewater",
    "george soros": "Soros Fund Management",
    "soros": "Soros Fund Management",
    "ken griffin": "Citadel",
    "griffin": "Citadel",
    "steve cohen": "Point72",
    "cohen": "Point72",
    "carl icahn": "Icahn Capital",
    "icahn": "Icahn Capital",
    "stanley druckenmiller": "Duquesne",
    "druckenmiller": "Duquesne",
    "cathie wood": "ARK Investment",
    "cathie": "ARK Investment",
    "ark": "ARK Investment",
    "michael burry": "Scion Asset",
    "burry": "Scion Asset",
    "bill gates": "Cascade Investment",
    "david einhorn": "Greenlight Capital",
    "einhorn": "Greenlight Capital",
    "chase coleman": "Tiger Global",
    "tiger global": "Tiger Global",
    "dan loeb": "Third Point",
    "loeb": "Third Point",
    "paul singer": "Elliott",
    "nelson peltz": "Trian",
    "peltz": "Trian",
    "jeff yass": "Susquehanna",
    "yass": "Susquehanna",
    "jim simons": "Renaissance Technologies",
    "simons": "Renaissance",
    "renaissance": "Renaissance Technologies",
    "leon cooperman": "Omega Advisors",
    "cooperman": "Omega",
    "seth klarman": "Baupost",
    "klarman": "Baupost",
    "howard marks": "Oaktree",
    "marks": "Oaktree",
    "leopold aschenbrenner": "Situational Awareness",
    "aschenbrenner": "Situational Awareness",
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


# In-process CUSIP → ticker cache (persists for the lifetime of the process)
_cusip_ticker_cache: Dict[str, str] = {}

# Hardcoded mappings for very common stocks to avoid API calls
_CUSIP_KNOWN: Dict[str, str] = {
    # ── Situational Awareness LP (Leopold Aschenbrenner) holdings ──────
    "093712107": "BE",     # Bloom Energy
    "21873S108": "CRWV",   # CoreWeave
    "458140100": "INTC",   # Intel
    "55024U109": "LUMN",   # Lumentum Holdings
    "21874A106": "CORZ",   # Core Scientific
    "038169207": "APLD",   # Applied Digital Corp
    "80004C200": "SNDK",   # SanDisk Corp
    "17253J106": "CIFR",   # Cipher Mining
    "09173B107": "BITF",   # Bitfarms
    "09162X106": "BITF",   # Bitfarms alt
    "G11448100": "BTDR",   # Bitdeer Technologies
    "767292105": "RIOT",   # Riot Platforms (actual CUSIP in Leopold's filing)
    "767292107": "RIOT",   # Riot Platforms alt
    "44812J104": "HUT",    # Hut 8 Corp (actual CUSIP in Leopold's filing)
    "44791T100": "HUT",    # Hut 8 alt
    "18452B209": "CLSK",   # CleanSpark (actual CUSIP in Leopold's filing)
    "17467X109": "CLSK",   # CleanSpark alt
    "92840M102": "VST",    # Vistra Energy
    "210518109": "CEG",    # Constellation Energy
    "09075V102": "BE",     # Bloom Energy (alt CUSIP)
    "21871X109": "CRWV",   # CoreWeave (alt CUSIP)
    "21935N107": "CORZ",   # Core Scientific (alt CUSIP)
    "549271104": "LUMN",   # Lumentum (alt CUSIP)
    "26884L109": "EQT",    # EQT Corp
    "19247G107": "COHR",   # Coherent Corp
    "83418M103": "SEI",    # Solaris Energy Infrastructure
    "49427F108": "KRC",    # Kilroy Realty Corp
    "53115L104": "LBRT",   # Liberty Energy
    "456788108": "INFY",   # Infosys Ltd
    "74347M108": "PUMP",   # ProPetro Holding
    "05614L209": "BW",     # Babcock & Wilcox
    "Q4982L109": "IREN",   # IREN Limited (already correct)
    "73933G202": "PSIX",   # Power Solutions Intl
    "M87915274": "TSEM",   # Tower Semiconductor (Israeli CUSIP)
    # ── Mega-cap / frequently traded ───────────────────────────────────
    "67106M107": "NVDA",   # NVIDIA
    "02079K107": "GOOG",   # Alphabet C
    "02079K305": "GOOGL",  # Alphabet A
    "38259P706": "GOOG",   # Alphabet C (alt CUSIP)
    "38259P508": "GOOGL",  # Alphabet A (alt CUSIP)
    "594918104": "MSFT",   # Microsoft
    "037833100": "AAPL",   # Apple
    "023135106": "AMZN",   # Amazon
    "30303M102": "META",   # Meta
    "88160R101": "TSLA",   # Tesla
    "46625H100": "JPM",    # JPMorgan
    "172967424": "BRK-B",  # Berkshire B
    "172967101": "BRK-A",  # Berkshire A
    "084670702": "BRK-B",  # Berkshire B (alt CUSIP in some filings)
    "084670108": "BRK-A",  # Berkshire A (alt CUSIP)
    "931142103": "WMT",    # Walmart
    "38141G104": "GS",     # Goldman Sachs
    "025816109": "AXP",    # American Express
    "191216100": "KO",     # Coca-Cola
    "718172109": "PFE",    # Pfizer
    "742718109": "PG",     # Procter & Gamble
    "097023105": "BA",     # Boeing
    "035240100": "ANET",   # Arista Networks
    "20825C104": "COST",   # Costco
    "345370860": "F",      # Ford
    "369604103": "GE",     # GE Aerospace
    "531229409": "LLY",    # Eli Lilly
    "58933Y105": "MRK",    # Merck
    "437076102": "HD",     # Home Depot
    "654106103": "NKE",    # Nike
    "11135F101": "AVGO",   # Broadcom
    "22788C105": "CRWD",   # CrowdStrike
    "88339J105": "TMUS",   # T-Mobile
    "11284V105": "BABA",   # Alibaba
    "857477103": "STLA",   # Stellantis
    "68389X105": "ORCL",   # Oracle
    "46090E103": "IBM",    # IBM
    "00724F101": "ADBE",   # Adobe
    "14040H105": "CAT",    # Caterpillar
    "166764100": "CVX",    # Chevron
    "25243Q205": "DIS",    # Disney
    "29250N105": "EMR",    # Emerson Electric
    "78409V104": "S",      # SentinelOne
    "46625H100": "JPM",    # JPMorgan
    "38141G104": "GS",     # Goldman Sachs
    "17275R102": "CSCO",   # Cisco
    "44919PAB5": "HUM",    # Humana (note: bond CUSIP, may not resolve)
    "111320106": "MO",     # Altria
    "46980L405": "JNJ",    # J&J
    "110122108": "BMY",    # Bristol-Myers
    # ── Berkshire Hathaway common holdings ─────────────────────────────
    "11271J107": "BN",     # Brookfield Corp
    "113004105": "BAM",    # Brookfield Asset Management
    "570535104": "MKL",    # Markel Group
    "N00985106": "AER",    # AerCap Holdings
    "31946M103": "FCNCA",  # First Citizens BancShares
    "829933100": "SIRI",   # Sirius XM
    "254687106": "DIS",    # Disney (Walt)
    "427866108": "HSY",    # Hershey Foods
    "47233W109": "JEF",    # Jefferies Financial
    "045290255": "CMPR",   # Cimpress
    "94419L101": "W",      # Wayfair
    "031162100": "AMGN",   # Amgen
    "149123101": "CAT",    # Caterpillar (alt CUSIP)
    "31428X106": "FDX",    # FedEx
    "75513E101": "RTX",    # Raytheon Technologies
    "949746101": "WFC",    # Wells Fargo
    "08986R101": "BH",     # Biglari Holdings
    "08986R408": "BH",     # Biglari Holdings Class A
    "898202106": "TRUP",   # Trupanion
    "219350105": "GLW",    # Corning
    "67066G104": "NVDA",   # NVIDIA (alt CUSIP)
    "311900104": "FAST",   # Fastenal
    "452308109": "ITW",    # Illinois Tool Works
    "303901102": "FRFHF",  # Fairfax Financial
    "92343V104": "VZ",     # Verizon
    "91324P102": "UNH",    # UnitedHealth
    "74834L100": "DGX",    # Quest Diagnostics
    "174610105": "CFG",    # Citizens Financial Group
    "G96115103": "WFRD",   # Weatherford International / WhiteFiber
    # ── Berkshire Hathaway additional holdings ─────────────────────────
    "060505104": "BAC",     # Bank of America
    "674599105": "OXY",     # Occidental Petroleum
    "02005N100": "ALLY",    # Ally Financial
    "422806208": "HEI",     # HEICO Corp
    "531229755": "FWONK",   # Liberty Media (Formula One)
    "16119P108": "CHTR",    # Charter Communications
    "512816109": "LAMR",    # Lamar Advertising
    "047726302": "BATRK",   # Atlanta Braves Holdings
    # ── Other frequently seen holdings ─────────────────────────────────
    "055622104": "BMO",    # Bank of Montreal
    "064159109": "BNS",    # Bank of Nova Scotia
    "136375102": "CNQ",    # Canadian Natural Resources
    "22717P103": "CBRE",   # CBRE Group
    "298785101": "EW",     # Edwards Lifesciences
    "369550108": "GEV",    # GE Vernova
    "405024100": "HAL",    # Halliburton
    "418056107": "HES",    # Hess Corp
    "741503207": "PRU",    # Prudential Financial
    "766704100": "RIO",    # Rio Tinto ADR
    "81211K100": "SHAK",   # Shake Shack
    "87612E106": "TDG",    # TransDigm Group
    "892553105": "TRV",    # Travelers Companies
    "913017109": "UPS",    # United Parcel Service
    "19416Q108": "COLM",   # Columbia Sportswear
    "67103H107": "NVS",    # Novartis ADR
    "824348106": "SHW",    # Sherwin-Williams
    "679295100": "OMC",    # Omnicom Group
    "007903107": "AFL",    # Aflac
    "52854L109": "LEN",    # Lennar
    "69372R106": "PNC",    # PNC Financial
    "750556109": "RF",     # Regions Financial
    "857477103": "STLA",   # Stellantis
    "883556102": "TFC",    # Truist Financial
}


def resolve_cusips_via_openfigi(cusips: List[str]) -> Dict[str, str]:
    """
    Batch-resolve a list of CUSIPs to tickers using the free OpenFIGI API.
    Returns {cusip: ticker} for successful lookups.
    """
    result: Dict[str, str] = {}
    # Deduplicate and filter to unknown CUSIPs only
    seen: set = set()
    to_fetch = []
    for c in cusips:
        if c in seen or c in _cusip_ticker_cache or c in _CUSIP_KNOWN:
            continue
        # Basic validity: CUSIPs are 9 chars alphanumeric
        if len(c) == 9 and c.replace("/", "").isalnum():
            seen.add(c)
            to_fetch.append(c)
    if not to_fetch:
        return result

    # OpenFIGI allows 100 items per request (free tier)
    try:
        payload = [{"idType": "ID_CUSIP", "idValue": c} for c in to_fetch[:100]]
        resp = requests.post(
            OPENFIGI_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=20,
        )
        if resp.status_code == 200:
            data = resp.json()
            for cusip, item in zip(to_fetch, data):
                figi_list = item.get("data", [])
                for figi in figi_list:
                    # Prefer exchange-traded equities with a ticker
                    ticker = figi.get("ticker", "")
                    market = figi.get("marketSector", "")
                    if ticker and market == "Equity":
                        _cusip_ticker_cache[cusip] = ticker
                        result[cusip] = ticker
                        break
        else:
            logger.debug("OpenFIGI returned %s", resp.status_code)
    except Exception as e:
        logger.debug("OpenFIGI lookup failed: %s", e)

    return result


# Cache for company-name → ticker Yahoo Finance lookups
_name_ticker_cache: Dict[str, str] = {}


def _ticker_from_yahoo_search(company_name: str) -> Optional[str]:
    """Search Yahoo Finance for a ticker by company name. Returns best equity match or None."""
    key = company_name.upper().strip()
    if key in _name_ticker_cache:
        return _name_ticker_cache[key]
    try:
        url = (
            "https://query2.finance.yahoo.com/v1/finance/search"
            f"?q={quote_plus(company_name)}&quotesCount=5&newsCount=0&listsCount=0"
        )
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        if resp.status_code == 200:
            quotes = resp.json().get("quotes", [])
            for q in quotes:
                # Prefer EQUITY type on major US exchanges
                if q.get("quoteType") == "EQUITY":
                    exchange = q.get("exchange", "")
                    ticker = q.get("symbol", "")
                    # Skip ADRs, warrants, preferred (have dots or dashes in odd places)
                    if ticker and "." not in ticker and exchange in (
                        "NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS", "OQX", ""
                    ):
                        _name_ticker_cache[key] = ticker
                        return ticker
            # Fallback: take first EQUITY result regardless of exchange
            for q in quotes:
                if q.get("quoteType") == "EQUITY":
                    ticker = q.get("symbol", "")
                    if ticker:
                        _name_ticker_cache[key] = ticker
                        return ticker
    except Exception as e:
        logger.debug("Yahoo search failed for '%s': %s", company_name, e)
    return None


def _resolve_cusips_via_yahoo(holdings: List[Dict]) -> None:
    """
    For any holding still missing a good ticker (>5 chars or empty),
    search Yahoo Finance by company name. Updates holdings in place.
    """
    for h in holdings:
        cusip = h.get("cusip", "").upper()
        ticker = h.get("ticker", "")
        # Skip if already correctly resolved by the known map or cache
        if cusip in _CUSIP_KNOWN or cusip in _cusip_ticker_cache:
            continue
        # Attempt Yahoo search for unresolved ("?") or name-derived garbage (>4 chars, no dash)
        if ticker == "?" or (len(ticker) > 4 and "-" not in ticker):
            company = h.get("company", "")
            if not company:
                continue
            found = _ticker_from_yahoo_search(company)
            if found:
                h["ticker"] = found
                _cusip_ticker_cache[cusip] = found


def _cusip_to_ticker_symbol(cusip: str, issuer_name: str) -> str:
    """
    CUSIP → ticker using hardcoded map then process cache.
    Yahoo Finance name search is called as a batch after parsing via _resolve_cusips_via_yahoo.
    """
    if cusip in _CUSIP_KNOWN:
        return _CUSIP_KNOWN[cusip]
    if cusip in _cusip_ticker_cache:
        return _cusip_ticker_cache[cusip]
    # Placeholder — will be resolved by _resolve_cusips_via_yahoo after parsing
    return "?"


# ── SEC EDGAR Fetching ────────────────────────────────────────────────────────

def _resolve_search_name(name: str) -> str:
    """Map a human name to the fund's legal entity name using the alias table."""
    return INVESTOR_ALIASES.get(name.lower().strip(), name)


def _cik_from_browse(query: str) -> Optional[str]:
    """Search EDGAR company browse (returns CIK directly) for a fund name."""
    try:
        url = EDGAR_COMPANY_BROWSE.format(query=quote_plus(query))
        resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
        resp.raise_for_status()
        # Atom XML: extract CIK from <company-info><cik> or href containing CIK=
        cik_match = re.search(r'CIK=0*(\d+)', resp.text)
        if cik_match:
            return cik_match.group(1).zfill(10)
    except Exception as e:
        logger.warning("EDGAR browse failed for '%s': %s", query, e)
    return None


def search_sec_for_fund(name: str) -> Optional[str]:
    """
    Search EDGAR for a fund/investor by name and return their CIK, or None if not found.
    Applies alias resolution so common names like 'Warren Buffett' map to 'Berkshire Hathaway'.
    """
    resolved = _resolve_search_name(name)

    # Try exact full-text search first
    for search_term in ([resolved] if resolved == name else [resolved, name]):
        try:
            url = EDGAR_COMPANY_SEARCH.format(query=quote_plus(f'"{search_term}"'))
            resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
            resp.raise_for_status()
            hits = resp.json().get("hits", {}).get("hits", [])
            for hit in hits:
                doc_id = hit.get("_id", "")
                if doc_id:
                    cik_part = doc_id.split("-")[0].lstrip("0")
                    if cik_part:
                        return cik_part.zfill(10)
        except Exception as e:
            logger.warning("EDGAR full-text search failed for '%s': %s", search_term, e)

    # Fallback: EDGAR company browse (searches by company name prefix)
    for search_term in ([resolved] if resolved == name else [resolved, name]):
        cik = _cik_from_browse(search_term)
        if cik:
            return cik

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

            holdings.append({
                "ticker": "",        # filled in after OpenFIGI batch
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

    # Normalize CUSIPs to uppercase
    for h in holdings:
        h["cusip"] = h["cusip"].upper()

    # Consolidate duplicate CUSIPs (same security reported across multiple accounts/discretion types)
    merged: Dict[str, Dict] = {}
    for h in holdings:
        key = h["cusip"]
        if key in merged:
            merged[key]["value_usd"] += h["value_usd"]
            merged[key]["shares"] += h["shares"]
        else:
            merged[key] = dict(h)
    holdings = list(merged.values())

    # 13F standard = thousands, but some filers report in whole dollars.
    # Heuristic: if total > 500M (raw), assume whole dollars; otherwise multiply by 1000.
    total = sum(h["value_usd"] for h in holdings)
    if total < 500_000_000:
        for h in holdings:
            h["value_usd"] = h["value_usd"] * 1000

    # Batch-resolve CUSIPs → tickers via OpenFIGI, then fall back to name derivation
    all_cusips = [h["cusip"] for h in holdings]
    resolve_cusips_via_openfigi(all_cusips)
    for h in holdings:
        h["ticker"] = _cusip_to_ticker_symbol(h["cusip"], h["company"])

    # Fix any remaining unresolved tickers (>4 chars or "?") via Yahoo Finance name search
    _resolve_cusips_via_yahoo(holdings)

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
        name_lower = name.lower()
        if "buffett" in name_lower or "berkshire" in name_lower:
            return WARREN_BUFFETT_STRATEGY, WARREN_BUFFETT_THESIS
        if "leopold" in name_lower or "aschenbrenner" in name_lower or "situational" in name_lower:
            return LEOPOLD_STRATEGY, LEOPOLD_THESIS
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

def _fix_stale_tickers(investors: List[Dict]) -> tuple:
    """
    Re-resolve tickers for any holding whose ticker looks name-derived (>5 chars).
    Uses only the in-memory known-CUSIP map — no network calls.
    Returns (fixed_investors, any_changed: bool).
    """
    changed = False
    for inv in investors:
        for h in inv.get("holdings", []):
            cusip = (h.get("cusip") or "").upper()
            ticker = h.get("ticker", "")
            if cusip in _CUSIP_KNOWN:
                correct = _CUSIP_KNOWN[cusip]
                if ticker != correct:
                    h["ticker"] = correct
                    changed = True
            elif cusip in _cusip_ticker_cache:
                correct = _cusip_ticker_cache[cusip]
                if ticker != correct:
                    h["ticker"] = correct
                    changed = True
    return investors, changed


def load_all_investors() -> List[Dict]:
    """Load all saved investors from investors.json, fixing any stale tickers."""
    try:
        if os.path.exists(INVESTORS_FILE):
            with open(INVESTORS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            investors = data.get("investors", [])
            investors, changed = _fix_stale_tickers(investors)
            if changed:
                _write_investors(investors)
            return investors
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

WARREN_BUFFETT_STRATEGY = """CORE THESIS
Warren Buffett buys wonderful businesses at fair prices and holds them indefinitely. His approach centers on companies with durable competitive moats — strong brand loyalty, pricing power, and high returns on capital — that can compound earnings for decades without requiring constant reinvestment.

SECTOR FOCUS
- Consumer staples & brands: Coca-Cola, Kraft Heinz — businesses people buy habitually regardless of economic conditions.
- Financial services: American Express, Bank of America, Wells Fargo — companies that benefit from long-term credit expansion and consumer spending.
- Technology (selective): Apple is Berkshire's largest position, held not as a tech bet but as a consumer franchise with extraordinary brand loyalty and capital returns.
- Energy: Chevron and Occidental Petroleum reflect a view that fossil fuel demand remains durable over Buffett's investment horizon.
- Insurance float: Berkshire's wholly-owned insurance subsidiaries (GEICO, Gen Re) generate investable float — essentially interest-free capital that funds equity purchases.

INVESTMENT STYLE
Deep value with a quality bias. Buffett ignores short-term price movements and macro forecasts. He looks for businesses he can understand, managed by honest and capable people, available at a reasonable price. Concentration is intentional: the top 5 positions typically represent 60-70% of the public equity portfolio. Patience is structural — average holding period is measured in decades.

KEY RISKS ACCEPTED
- Concentration risk: heavy bets on a handful of names.
- Inflation sensitivity: consumer staples margins compress when input costs rise faster than pricing.
- Regulatory risk: large financial-sector exposure is sensitive to capital requirements and interest rate policy.
- Technology disruption: deliberately avoids most high-growth tech, accepting the risk of underperformance in secular tech bull markets.

NOTABLE PUBLIC STATEMENTS
"It's far better to buy a wonderful company at a fair price than a fair company at a wonderful price." Buffett has stated that Berkshire's goal is to own businesses with durable economic moats and to hold them as long as the moat remains intact. He has described Apple as "probably the best business I know in the world" and treats it as a consumer products company, not a technology stock."""

WARREN_BUFFETT_THESIS = "Buy wonderful businesses with durable moats at fair prices and hold indefinitely — letting compounding do the work over decades rather than trading on macro forecasts or short-term price movements."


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
    Applies alias resolution so 'Warren Buffett' finds Berkshire Hathaway's filings.
    """
    # Check if already saved (match on typed name or resolved fund name)
    resolved_fund = _resolve_search_name(name)
    for inv in load_all_investors():
        if inv.get("name", "").lower() == name.lower():
            return InvestorProfile.from_dict(inv), ""

    # Search EDGAR with alias resolution
    cik = search_sec_for_fund(name)
    if not cik:
        alias_hint = ""
        if resolved_fund.lower() != name.lower():
            alias_hint = f" (searched as '{resolved_fund}')"
        return None, (
            f"No SEC 13F filings found for '{name}'{alias_hint}.\n\n"
            "This investor either does not manage over $100M in US equities "
            "(the 13F reporting threshold), files under a different entity name, "
            "or is not a registered institutional investment manager.\n\n"
            "Only institutional managers with >$100M AUM are required to file 13F reports.\n\n"
            "Tip: Try searching by the fund name directly (e.g. 'Berkshire Hathaway' instead of 'Warren Buffett')."
        )

    # Get fund name from EDGAR submissions
    fund_name = resolved_fund if resolved_fund != name else name
    try:
        cik_padded = str(cik).lstrip("0").zfill(10)
        sub_resp = requests.get(EDGAR_SUBMISSIONS.format(cik=cik_padded), headers=SEC_HEADERS, timeout=10)
        if sub_resp.status_code == 200:
            edgar_name = sub_resp.json().get("name", "")
            if edgar_name:
                fund_name = edgar_name
    except Exception:
        pass

    holdings, period = fetch_13f_holdings(cik)
    if not holdings:
        return None, f"Found SEC filer '{fund_name}' (CIK: {cik}) but could not retrieve 13F holdings data."

    strategy, thesis = generate_strategy_profile(name, fund_name, holdings, llm_client)

    profile = InvestorProfile(
        name=name,
        fund_name=fund_name,
        cik=cik,
        holdings=holdings,
        strategy_summary=strategy,
        thesis=thesis,
        period_of_report=period,
        last_updated=datetime.now().isoformat(),
        has_13f=True,
    )
    return profile, ""
