"""
Market-moving news headlines feed.
Sources: Google News RSS (always, no key) + NewsAPI.org (optional, API key via NEWS_API_KEY).
"""

import os
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen
import re

# Load .env so NEWS_API_KEY can be set in project root (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Cache for headlines (shared by Alerts page and Dashboard); 5 min TTL
_HEADLINES_CACHE: Optional[Tuple[float, List["MarketHeadline"]]] = None
_CACHE_LOCK = threading.Lock()
CACHE_TTL_SEC = 300


@dataclass
class NewsBasedRecommendation:
    """Recommendations derived from market-moving headlines."""
    consider_invest: List[str]   # sectors / tickers / assets to consider buying
    consider_short: List[str]   # sectors / tickers to consider shorting
    avoid: List[str]            # sectors / assets to avoid or reduce exposure
    summary: str                # one-line summary

# ─── Config (env + constants) ─────────────────────────────────────────────
NEWS_API_KEY_ENV = "NEWS_API_KEY"
NEWS_QUERY = "stock market OR federal reserve OR Fed OR earnings OR oil prices OR inflation OR S&P 500 OR recession OR interest rates OR GDP OR unemployment"
NEWS_SORT = "publishedAt"
NEWS_PAGE_SIZE = 20
NEWS_REFRESH_INTERVAL_SEC = 300  # 5 minutes

# Google News RSS (finance/market queries; no API key)
GOOGLE_NEWS_RSS_QUERIES = [
    "stock market",
    "federal reserve interest rates",
    "earnings Wall Street",
    "oil prices energy",
    "inflation CPI economy",
    "S&P 500 recession",
    "GDP unemployment jobs",
    "Fed rate cut bonds treasury",
    "stock rally crash earnings report",
]
GOOGLE_NEWS_RSS_BASE = "https://news.google.com/rss/search"
GOOGLE_NEWS_RSS_PARAMS = {"hl": "en-US", "gl": "US", "ceid": "US:en"}
GOOGLE_NEWS_RSS_MAX_ITEMS = 20


@dataclass
class MarketHeadline:
    title: str
    summary: str
    impact: str  # "bearish" | "bullish" | "neutral"
    tickers_sectors: str
    published_at: str  # ISO or display string
    source: str
    url: str


def _infer_impact(title: str, description: str) -> str:
    text = (title + " " + (description or "")).lower()
    bearish = re.compile(
        r"\b(drop|fall|plunge|crash|decline|recession|layoff|miss|missed|"
        r"bearish|sell-off|selloff|loss|losses|cut|cuts|downgrade|"
        r"inflation|surge in (oil|energy)|geopolitical|conflict|war)\b"
    )
    bullish = re.compile(
        r"\b(rally|surge|gain|soar|beat|beats|growth|bullish|"
        r"record high|all-time high|fed cut|rate cut|stimulus)\b"
    )
    if bearish.search(text) and not bullish.search(text):
        return "bearish"
    if bullish.search(text):
        return "bullish"
    return "neutral"


def _sentiment_confidence(title: str, description: str) -> str:
    """Score sentiment confidence as HIGH / MED / LOW based on signal strength.

    Counts: strong-sentiment keywords, negation modifiers, finance-specific terms.
    HIGH = 3+ signals, MED = 2, LOW = 0-1.
    """
    text = (title + " " + (description or "")).lower()

    strong_positive = re.compile(
        r"\b(beat|beats|record high|all-time high|surge|soar|rally|blowout|"
        r"exceeds estimates|strong earnings|rate cut|stimulus|buyback|upgrade)\b"
    )
    strong_negative = re.compile(
        r"\b(miss|missed|plunge|crash|recession|layoff|downgrade|bankruptcy|"
        r"default|collapse|selloff|sell-off|inflation surge|rate hike)\b"
    )
    finance_specific = re.compile(
        r"\b(eps|earnings per share|revenue|guidance|forward pe|ebitda|"
        r"fed funds|cpi|gdp|unemployment|basis points|yield curve|"
        r"s&p 500|nasdaq|dow jones|ipo|merger|acquisition|dividend)\b"
    )
    negation = re.compile(r"\b(not|no |didn.t|doesn.t|won.t|fails to|missed)\b")

    signals = 0
    if strong_positive.search(text) or strong_negative.search(text):
        signals += 1
    if finance_specific.search(text):
        signals += 1
    if negation.search(text):
        signals += 1
    # Multiple strong keyword hits add another signal
    pos_hits = len(strong_positive.findall(text))
    neg_hits = len(strong_negative.findall(text))
    if pos_hits + neg_hits >= 2:
        signals += 1

    if signals >= 3:
        return "HIGH"
    if signals >= 2:
        return "MED"
    return "LOW"


def _extract_tickers_sectors(title: str) -> str:
    # Simple extraction: $TICKER patterns and common sector terms
    tickers = re.findall(r"\$[A-Z]{1,5}\b", title)
    sectors = []
    t = title.lower()
    if any(x in t for x in ["oil", "energy", "opec"]):
        sectors.append("Energy")
    if any(x in t for x in ["fed", "rate", "treasury", "bond"]):
        sectors.append("Rates/Bonds")
    if any(x in t for x in ["s&p", "sp500", "sp 500", "index"]):
        sectors.append("S&P 500")
    if any(x in t for x in ["tech", "nasdaq", "apple", "microsoft", "google", "amazon", "meta"]):
        sectors.append("Tech")
    parts = tickers + sectors
    return ", ".join(parts) if parts else "Market"


def _format_time_ago(published_at: str) -> str:
    try:
        # NewsAPI: "2025-03-07T14:30:00Z"  or  RSS: "Sat, 07 Mar 2025 14:30:00 GMT"
        s = (published_at or "").strip()
        if not s:
            return ""
        if "GMT" in s or ", " in s:
            # RFC 2822 / RSS: "Sat, 07 Mar 2025 14:30:00 GMT"
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
        else:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
        delta = now - dt
        sec = delta.total_seconds()
        if sec < 60:
            return "Just now"
        if sec < 3600:
            return f"{int(sec / 60)} minutes ago"
        if sec < 86400:
            return f"{int(sec / 3600)} hours ago"
        return f"{int(sec / 86400)} days ago"
    except Exception:
        return published_at or ""


def _strip_html(text: str) -> str:
    """Remove simple HTML tags for RSS description."""
    if not text:
        return ""
    return re.sub(r"<[^>]+>", " ", text).replace("&nbsp;", " ").replace("&#39;", "'").strip()


def _fetch_google_news_rss() -> List[MarketHeadline]:
    """
    Fetch market/finance headlines from Google News RSS (no API key).
    Returns list of MarketHeadline, or [] on failure.
    """
    out: List[MarketHeadline] = []
    seen_titles: Set[str] = set()

    for q in GOOGLE_NEWS_RSS_QUERIES:
        try:
            params = {**GOOGLE_NEWS_RSS_PARAMS, "q": q}
            url = f"{GOOGLE_NEWS_RSS_BASE}?{urlencode(params)}"
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; StockPredictor/1.0)"})
            with urlopen(req, timeout=12) as resp:
                tree = ET.parse(resp)
            root = tree.getroot()
            # RSS 2.0: rss > channel > item (handle default namespace if present)
            channel = root.find("channel") or root.find(".//{*}channel") or root
            items = list(channel.findall("item") or channel.findall(".//{*}item"))[: GOOGLE_NEWS_RSS_MAX_ITEMS]

            def _item_text(elem: ET.Element, tag: str) -> str:
                c = elem.find(tag) or elem.find(f".//{{*}}{tag}")
                if c is not None and c.text:
                    return (c.text or "").strip()
                return ""

            for item in items:
                title = _item_text(item, "title")
                if not title or title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())
                link = _item_text(item, "link")
                pub_at = _item_text(item, "pubDate")
                raw_desc = _item_text(item, "description")
                source = _item_text(item, "source") or "Unknown"
                desc = _strip_html(raw_desc)[:300] if raw_desc else ""
                if len(desc) > 250:
                    desc = desc[:247] + "..."
                summary = desc or title
                impact = _infer_impact(title, raw_desc or desc)
                tickers_sectors = _extract_tickers_sectors(title)
                out.append(
                    MarketHeadline(
                        title=title,
                        summary=summary,
                        impact=impact,
                        tickers_sectors=tickers_sectors,
                        published_at=pub_at,
                        source=source,
                        url=link,
                    )
                )
        except Exception as e:
            logger.debug("Google News RSS fetch failed for q=%s: %s", q, e)
    return out


def _parse_pub_for_sort(published_at: str) -> datetime:
    """Parse published_at for sorting; return epoch if unparseable."""
    try:
        s = (published_at or "").strip()
        if not s:
            return datetime.min.replace(tzinfo=timezone.utc)
        if "GMT" in s or ", " in s:
            from email.utils import parsedate_to_datetime
            return parsedate_to_datetime(s)
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def fetch_market_headlines() -> Optional[List[MarketHeadline]]:
    """
    Fetch market-moving headlines from Google News RSS (always) and optionally NewsAPI.
    Returns combined list; None only if NewsAPI key is missing and Google RSS also failed.
    """
    global _HEADLINES_CACHE
    # Always try Google News RSS first (no API key needed)
    google_list = _fetch_google_news_rss()

    api_key = os.environ.get(NEWS_API_KEY_ENV, "").strip()
    if not api_key:
        out = google_list
        with _CACHE_LOCK:
            _HEADLINES_CACHE = (time.time(), out)
        return out

    # NewsAPI (optional)
    try:
        import requests
    except ImportError:
        requests = None
    api_list: List[MarketHeadline] = []
    if requests:
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": NEWS_QUERY,
            "sortBy": NEWS_SORT,
            "pageSize": NEWS_PAGE_SIZE,
            "language": "en",
            "apiKey": api_key,
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 401:
                logger.warning("NewsAPI: invalid API key")
                raise ValueError("Invalid API key. Check NEWS_API_KEY in your environment.")
            if resp.status_code == 429:
                logger.warning("NewsAPI: rate limit exceeded")
                raise ValueError("Rate limit exceeded. Try again later.")
            resp.raise_for_status()
            data = resp.json()
            articles = data.get("articles") or []
            for a in articles:
                title = (a.get("title") or "").strip()
                if not title or (a.get("content") or "").strip() == "[Removed]":
                    continue
                desc = (a.get("description") or "").strip()
                summary = desc[:300] if desc else title
                if len(summary) > 250:
                    summary = summary[:247] + "..."
                impact = _infer_impact(title, desc)
                tickers_sectors = _extract_tickers_sectors(title)
                published_at = a.get("publishedAt") or ""
                source = (a.get("source") or {}).get("name") or "Unknown"
                link = (a.get("url") or "").strip()
                api_list.append(
                    MarketHeadline(
                        title=title,
                        summary=summary,
                        impact=impact,
                        tickers_sectors=tickers_sectors,
                        published_at=published_at,
                        source=source,
                        url=link,
                    )
                )
        except requests.RequestException as e:
            logger.warning("NewsAPI request failed: %s", e)
        except ValueError:
            raise
        except Exception as e:
            logger.exception("NewsAPI parse error: %s", e)

    # Merge and dedupe by title (case-insensitive); prefer NewsAPI when same title
    seen: Set[str] = set()
    merged: List[MarketHeadline] = []
    for h in api_list + google_list:
        key = (h.title or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(h)
    merged.sort(key=lambda h: _parse_pub_for_sort(h.published_at), reverse=True)

    with _CACHE_LOCK:
        _HEADLINES_CACHE = (time.time(), merged)
    return merged


def _sector_items(text: str) -> List[str]:
    """Normalize and split tickers_sectors string into a list of non-empty items."""
    if not text or not text.strip():
        return []
    items = [x.strip() for x in text.split(",") if x.strip()]
    return list(dict.fromkeys(items))  # preserve order, dedupe


def get_news_based_recommendations(headlines: List[MarketHeadline]) -> NewsBasedRecommendation:
    """
    Suggest sectors/stocks/assets to consider investing, shorting, or avoiding
    based on market-moving news headlines.
    """
    consider_invest: List[str] = []
    consider_short: List[str] = []
    seen_bullish: Set[str] = set()
    seen_bearish: Set[str] = set()

    for h in headlines:
        items = _sector_items(h.tickers_sectors)
        if not items:
            continue
        lower_items = [i.lower() for i in items]
        if h.impact == "bullish":
            for i in items:
                key = i.lower()
                seen_bullish.add(key)
                if key not in [x.lower() for x in consider_invest]:
                    consider_invest.append(i)
        elif h.impact == "bearish":
            for i in items:
                key = i.lower()
                seen_bearish.add(key)
                if key not in [x.lower() for x in consider_short]:
                    consider_short.append(i)

    # Mixed signals -> avoid
    avoid_set = seen_bullish & seen_bearish
    avoid = [i for i in consider_invest + consider_short if i.lower() in avoid_set]
    avoid = list(dict.fromkeys(avoid))
    consider_invest = [i for i in consider_invest if i.lower() not in avoid_set]
    consider_short = [i for i in consider_short if i.lower() not in avoid_set]

    # Build summary
    parts = []
    if consider_invest:
        parts.append(f"Consider investing: {', '.join(consider_invest[:5])}{'…' if len(consider_invest) > 5 else ''}")
    if consider_short:
        parts.append(f"Consider shorting: {', '.join(consider_short[:5])}{'…' if len(consider_short) > 5 else ''}")
    if avoid:
        parts.append(f"Avoid / mixed signals: {', '.join(avoid[:5])}{'…' if len(avoid) > 5 else ''}")
    summary = "  |  ".join(parts) if parts else "Insufficient headline data for recommendations."

    return NewsBasedRecommendation(
        consider_invest=consider_invest,
        consider_short=consider_short,
        avoid=avoid,
        summary=summary,
    )


def get_headlines_cached() -> Optional[List[MarketHeadline]]:
    """
    Return market headlines from cache if fresh (< CACHE_TTL_SEC), else fetch and cache.
    Shared by Alerts page and Dashboard to avoid duplicate API calls.
    """
    global _HEADLINES_CACHE
    with _CACHE_LOCK:
        if _HEADLINES_CACHE is not None and (time.time() - _HEADLINES_CACHE[0]) < CACHE_TTL_SEC:
            return _HEADLINES_CACHE[1]
    raw = fetch_market_headlines()
    if raw is None:
        return None
    with _CACHE_LOCK:
        _HEADLINES_CACHE = (time.time(), raw)
    return raw


@dataclass
class AssetArticle:
    """Single news article relevant to an asset, with explanation of why it matters."""
    headline: str
    source: str
    time_ago: str
    url: str
    why_affects: str   # plain-English explanation for this stock
    relevance: int     # 3=direct ticker, 2=company name, 1=sector (for sorting only)


def _sector_to_keywords(sector: str) -> List[str]:
    """Map sector name to keywords that might appear in headlines."""
    s = (sector or "").strip().lower()
    if not s or s == "n/a":
        return []
    m = {
        "technology": ["tech", "nasdaq", "apple", "microsoft", "google", "amazon", "meta", "software", "semiconductor"],
        "energy": ["energy", "oil", "opec", "gas", "renewable", "solar", "wind"],
        "financial": ["bank", "fed", "rate", "treasury", "bond", "financial", "jpmorgan", "goldman"],
        "healthcare": ["health", "pharma", "biotech", "drug", "fda", "medicare"],
        "consumer": ["consumer", "retail", "walmart", "amazon"],
        "industrial": ["industrial", "manufacturing", "defense", "aerospace"],
        "utilities": ["utility", "utilities", "power", "electric"],
        "materials": ["materials", "mining", "copper", "steel", "chemical"],
        "real estate": ["real estate", "reit", "housing", "mortgage"],
        "communication": ["communication", "telecom", "verizon", "at&t"],
    }
    for key, words in m.items():
        if key in s or s in key:
            return words
    return [s]


def _headline_matches_asset(h: MarketHeadline, ticker: str, sector: str) -> Tuple[bool, str]:
    """
    Return (matches, confidence) for this headline vs ticker/sector.
    confidence: "High" if ticker explicitly mentioned, "Medium" if sector, "Low" if generic market.
    """
    ticker_upper = (ticker or "").strip().upper()
    ticker_lower = (ticker_upper or "").lower()
    text = (h.title + " " + h.summary + " " + h.tickers_sectors).lower()
    items = _sector_items(h.tickers_sectors)

    if ticker_upper and (ticker_lower in text or f"${ticker_upper}" in h.tickers_sectors or ticker_upper in h.tickers_sectors):
        return True, "High"
    sector_kw = _sector_to_keywords(sector)
    for kw in sector_kw:
        if kw in text:
            return True, "Medium"
    for i in items:
        if i.lower() in ["market", "s&p 500", "sp500", "index", "rates/bonds"] and sector and sector != "N/A":
            return True, "Low"
    if not items and (ticker_upper or sector):
        return True, "Low"
    return False, "Low"


def _article_relevance(h: MarketHeadline, ticker: str, company_name: str, sector: str) -> int:
    """
    Score relevance: 3 = direct ticker, 2 = company name, 1 = sector, 0 = macro or no match.
    Only articles with relevance >= 1 (medium or above) should be shown.
    """
    text = (h.title + " " + h.summary).lower()
    ticker_upper = (ticker or "").strip().upper()
    ticker_lower = (ticker_upper or "").lower()
    company = (company_name or "").strip()
    company_lower = company.lower() if company else ""

    if ticker_upper and (ticker_lower in text or f"${ticker_upper}" in h.tickers_sectors or ticker_upper in (h.tickers_sectors or "")):
        return 3
    if company and len(company) > 2 and company_lower in text:
        return 2
    sector_kw = _sector_to_keywords(sector)
    for kw in sector_kw:
        if kw in text:
            return 1
    items = _sector_items(h.tickers_sectors or "")
    if any(i.lower() in ["market", "s&p 500", "index", "rates/bonds"] for i in items) and sector and sector != "N/A":
        return 0  # macro only - exclude
    return 0


def _generate_why_affects(ticker: str, company_name: str, sector: str, headline: MarketHeadline) -> str:
    """
    Generate a plain-English explanation of why this article affects this stock.
    Based on sector, business context, and article content; 2-3 sentences.
    """
    display = (company_name or ticker or "this company").strip()
    sector_lower = (sector or "").strip().lower()
    text = (headline.title + " " + headline.summary).lower()
    impact = headline.impact

    # Sector-specific + theme explanations
    if "airline" in sector_lower or "transportation" in sector_lower:
        if "oil" in text or "fuel" in text or "energy" in text:
            return f"As an airline, rising oil and fuel costs directly increase {display}'s operating expenses, which compresses profit margins and typically pressures the stock price."
        if "travel" in text or "demand" in text:
            return f"Travel and demand trends directly affect {display}'s revenue. This news reflects shifts in the environment airlines operate in."
    if "energy" in sector_lower or "oil" in sector_lower:
        if "oil" in text or "opec" in text or "crude" in text:
            return f"{display} is in the energy sector, so oil and commodity price moves directly affect its revenue and margins. This headline is highly relevant to its business."
        if "renewable" in text or "solar" in text or "wind" in text:
            return f"Energy sector dynamics, including renewables and policy, affect {display}'s competitive position and valuation."
    if "technology" in sector_lower or "tech" in sector_lower:
        if "fed" in text or "rate" in text or "interest" in text:
            return f"Interest rates and Fed policy affect the valuation of growth and tech stocks like {display}, since future earnings are discounted at higher rates."
        if "earnings" in text or "revenue" in text:
            return f"Tech sector earnings and growth expectations move {display}'s stock. This news reflects the environment the company operates in."
    if "financial" in sector_lower or "bank" in sector_lower:
        if "rate" in text or "fed" in text or "interest" in text:
            return f"As a financial company, {display} is sensitive to interest rate changes and Fed policy, which affect funding costs and loan demand."
        if "recession" in text or "economy" in text:
            return f"Macroeconomic and recession concerns affect {display}'s business model and loan book quality, which can move the stock."
    if "health" in sector_lower or "pharma" in sector_lower:
        if "fda" in text or "drug" in text or "approval" in text:
            return f"Regulatory and drug development news in healthcare directly affects companies like {display} and can move the stock."
        if "medicare" in text or "policy" in text:
            return f"Healthcare policy and reimbursement trends affect {display}'s revenue and margins."
    if "consumer" in sector_lower or "retail" in sector_lower:
        if "inflation" in text or "consumer" in text or "spending" in text:
            return f"Consumer spending and inflation trends directly affect {display}'s sales and margins, which drives stock performance."
    if "industrial" in sector_lower or "manufacturing" in sector_lower:
        if "supply" in text or "china" in text or "tariff" in text:
            return f"Supply chain and trade news affect industrial companies like {display}, influencing costs and demand."
    if "real estate" in sector_lower or "reit" in sector_lower:
        if "rate" in text or "mortgage" in text or "fed" in text:
            return f"Interest rates and mortgage markets directly affect {display}'s cost of capital and property values, which moves the stock."

    # Generic by impact
    if impact == "bearish":
        return f"This development is seen as negative for the market or sector. As {display} operates in this environment, the news can weigh on the stock."
    if impact == "bullish":
        return f"This development is seen as positive for the market or sector. {display} can benefit from the same tailwinds, which may support the stock."
    return f"This news affects the broader market or sector that {display} operates in, and can influence investor sentiment toward the stock."


def get_articles_for_asset(ticker: str, sector: str, company_name: str) -> Optional[List[AssetArticle]]:
    """
    Fetch headlines from shared cache, filter by relevance to this asset, generate
    "why this affects" explanations, and return up to 5 articles (medium+ relevance only).
    Sorted by relevance (highest first), then most recent.
    """
    headlines = get_headlines_cached()
    if headlines is None:
        return None
    scored: List[Tuple[int, MarketHeadline]] = []
    for h in headlines:
        rel = _article_relevance(h, ticker, company_name, sector)
        if rel >= 1:  # medium or above only
            scored.append((rel, h))
    # Sort: relevance desc, then most recent first
    scored.sort(key=lambda x: (-x[0], x[1].published_at or ""), reverse=True)
    # Take top 5
    out: List[AssetArticle] = []
    for rel, h in scored[:5]:
        why = _generate_why_affects(ticker, company_name, sector, h)
        out.append(AssetArticle(
            headline=h.title,
            source=h.source or "Unknown",
            time_ago=_format_time_ago(h.published_at),
            url=h.url or "",
            why_affects=why,
            relevance=rel,
        ))
    return out


@dataclass
class AssetSignal:
    """Single market-intelligence signal for an asset, from a headline (legacy; Alerts uses recommendations)."""
    matched_headline: str
    recommendation: str
    reason: str
    confidence: str
    article_url: str
    impact: str
    source: str
    time_ago: str


def get_signals_for_asset(ticker: str, sector: str) -> Optional[List[AssetSignal]]:
    """
    Cross-reference cached/fresh headlines with the given ticker and sector.
    Returns list of AssetSignal (relevant signals) or None if API unavailable.
    """
    headlines = get_headlines_cached()
    if headlines is None:
        return None
    rec = get_news_based_recommendations(headlines)
    avoid_set = {x.lower() for x in rec.avoid}

    signals: List[AssetSignal] = []
    ticker_lower = (ticker or "").strip().lower()
    sector_lower = (sector or "").strip().lower()

    for h in headlines:
        matches, confidence = _headline_matches_asset(h, ticker, sector)
        if not matches:
            continue
        impact_cap = h.impact.capitalize()
        if impact_cap == "Bearish":
            impact_cap = "Bearish"
        elif impact_cap == "Bullish":
            impact_cap = "Bullish"
        else:
            impact_cap = "Neutral"

        in_avoid = False
        for a in rec.avoid:
            if a.lower() in [ticker_lower, sector_lower] or (ticker_lower and ticker_lower in a.lower()) or (sector_lower and sector_lower in a.lower()):
                in_avoid = True
                break
        if in_avoid:
            recommendation = "Avoid"
        elif h.impact == "bullish":
            recommendation = "Consider Buying"
        elif h.impact == "bearish":
            recommendation = "Consider Shorting"
        else:
            recommendation = "Watch Closely"

        reason = h.summary if h.summary else h.title
        if len(reason) > 200:
            reason = reason[:197] + "..."

        signals.append(AssetSignal(
            matched_headline=h.title,
            recommendation=recommendation,
            reason=reason,
            confidence=confidence,
            article_url=h.url or "",
            impact=impact_cap,
            source=h.source or "Unknown",
            time_ago=_format_time_ago(h.published_at),
        ))

    # Sort: High confidence first, then Medium, then Low; then by order in feed (already recent first)
    def _conf_order(s: AssetSignal) -> int:
        return 0 if s.confidence == "High" else (1 if s.confidence == "Medium" else 2)
    signals.sort(key=_conf_order)
    return signals
