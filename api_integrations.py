"""
api_integrations.py — External API integrations for enhanced market data accuracy.

Free public APIs from https://github.com/public-apis/public-apis across categories:
- Finance:        Alpha Vantage (news sentiment, earnings surprises)
- Government:     FRED Federal Reserve (macro: rates, inflation, unemployment, VIX)
- Blockchain:     Blockchain.com (BTC network stats for crypto-related stocks)
- Calendar:       Economic event proximity (FOMC, CPI release windows via FRED)
- Cryptocurrency: CoinGecko (BTC/ETH as risk-on/off proxies)
- Currency:       Frankfurter (EUR/USD, JPY/USD, GBP/USD — USD strength signal)
- Jobs:           BLS Bureau of Labor Statistics (unemployment, nonfarm payrolls)
- News:           Stocktwits (per-ticker social sentiment)
- Social:         Reddit JSON API (WSB / stocks mention counts)
- Weather:        Open-Meteo (energy demand proxy, sector-relevant climate signal)
- Patent:         USPTO PatentsView (innovation pipeline for tech/pharma stocks)

All fetchers are fail-safe: any network error or missing API key returns empty
data so the main ML pipeline always continues without interruption.

Optional API keys (set in .env):
    FRED_API_KEY        — https://fred.stlouisfed.org/docs/api/api_key.html (free)
    ALPHA_VANTAGE_KEY   — https://www.alphavantage.co/support/#api-key (free, 25 req/day)
    BLS_API_KEY         — https://data.bls.gov/registrationEngine/ (free, higher limits)
"""

import logging
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# Load optional API keys from .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

FRED_API_KEY = os.environ.get("FRED_API_KEY", "").strip()
ALPHA_VANTAGE_KEY = os.environ.get("ALPHA_VANTAGE_KEY", "").strip()
BLS_API_KEY = os.environ.get("BLS_API_KEY", "").strip()

REQUEST_TIMEOUT = 10
_HEADERS = {"User-Agent": "StockPredictorApp/1.0 (educational-project@example.com)"}


# =====================================================================
#  Thread-safe TTL cache
# =====================================================================
class _TTLCache:
    def __init__(self):
        self._store: Dict[str, Tuple[float, object]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, ttl: float) -> Optional[object]:
        with self._lock:
            entry = self._store.get(key)
            if entry and (time.time() - entry[0]) < ttl:
                return entry[1]
        return None

    def set(self, key: str, value: object) -> None:
        with self._lock:
            self._store[key] = (time.time(), value)


_cache = _TTLCache()


# =====================================================================
#  FRED — Federal Reserve Economic Data
#  Category: Government / Finance
#  Key: free at https://fred.stlouisfed.org/docs/api/api_key.html
# =====================================================================
_FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

# Series used as macro regime signals
FRED_SERIES = {
    "fed_funds_rate":     "DFF",       # Effective Fed Funds Rate (daily)
    "yield_spread_10y2y": "T10Y2Y",    # 10Y–2Y Treasury spread — recession signal (daily)
    "vix":                "VIXCLS",    # CBOE VIX Volatility Index (daily)
    "cpi_yoy":            "CPIAUCSL",  # CPI All Urban (monthly, forward-filled)
    "unemployment_rate":  "UNRATE",    # US Unemployment Rate (monthly, forward-filled)
}


def fetch_fred_series(series_id: str, start_date: str, end_date: str) -> pd.Series:
    """
    Fetch one FRED time series as a daily pd.Series indexed by date.
    Returns empty Series when FRED_API_KEY is unset or request fails.
    Monthly series are forward-filled to daily frequency.
    """
    if not FRED_API_KEY:
        return pd.Series(dtype=float)

    cache_key = f"fred_{series_id}_{start_date}_{end_date}"
    cached = _cache.get(cache_key, ttl=3600.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        params = {
            "series_id": series_id,
            "observation_start": start_date,
            "observation_end": end_date,
            "api_key": FRED_API_KEY,
            "file_type": "json",
            "frequency": "d",
            "aggregation_method": "avg",
        }
        resp = requests.get(_FRED_BASE, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        obs = resp.json().get("observations", [])
        if not obs:
            return pd.Series(dtype=float)

        dates = pd.to_datetime([o["date"] for o in obs])
        raw = [o["value"] for o in obs]
        values = pd.to_numeric(raw, errors="coerce")
        series = pd.Series(values.values, index=dates, name=series_id, dtype=float)
        series = series.ffill()
        series.dropna(inplace=True)

        _cache.set(cache_key, series)
        logger.debug("FRED %s: %d observations", series_id, len(series))
        return series
    except Exception as exc:
        logger.warning("FRED fetch failed (%s): %s", series_id, exc)
        return pd.Series(dtype=float)


def fetch_all_fred_macro(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch all FRED macro series and return a merged daily DataFrame.
    Columns: fed_funds_rate, yield_spread_10y2y, vix, cpi_yoy, unemployment_rate
    """
    frames: Dict[str, pd.Series] = {}
    for col_name, series_id in FRED_SERIES.items():
        s = fetch_fred_series(series_id, start_date, end_date)
        if not s.empty:
            frames[col_name] = s

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.ffill().bfill()
    return df


# =====================================================================
#  CoinGecko — Cryptocurrency prices
#  Category: Cryptocurrency
#  No API key required (public, rate-limited at ~10-30 req/min)
# =====================================================================
_COINGECKO_BASE = "https://api.coingecko.com/api/v3"


def fetch_btc_market_chart(days: int = 730) -> pd.DataFrame:
    """
    Fetch BTC/USD daily price history from CoinGecko.
    BTC serves as a broad risk-on / risk-off proxy for equity markets.
    Returns columns: btc_price, btc_return_1d, btc_return_7d
    """
    cache_key = f"coingecko_btc_{days}"
    cached = _cache.get(cache_key, ttl=3600.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        url = f"{_COINGECKO_BASE}/coins/bitcoin/market_chart"
        params = {"vs_currency": "usd", "days": days, "interval": "daily"}
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        prices = data.get("prices", [])
        if not prices:
            return pd.DataFrame()

        df = pd.DataFrame(prices, columns=["ts", "btc_price"])
        df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.normalize()
        df.set_index("date", inplace=True)
        df.drop(columns=["ts"], inplace=True)
        df["btc_return_1d"] = df["btc_price"].pct_change()
        df["btc_return_7d"] = df["btc_price"].pct_change(7)
        df.drop(columns=["btc_price"], inplace=True)
        df.dropna(inplace=True)

        _cache.set(cache_key, df)
        logger.debug("CoinGecko BTC: %d days", len(df))
        return df
    except Exception as exc:
        logger.warning("CoinGecko fetch failed: %s", exc)
        return pd.DataFrame()


# =====================================================================
#  Frankfurter — Currency Exchange Rates
#  Category: Currency Exchange
#  No API key required
# =====================================================================
_FRANKFURTER_BASE = "https://api.frankfurter.app"


def fetch_fx_history(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch daily USD-based FX rates from Frankfurter.
    USD strength (inverse of EUR/USD) is a key macro regime signal —
    strong dollar typically pressures commodity and EM-linked stocks.
    Returns columns: usd_strength (1/EUR), fx_jpy, fx_gbp
    """
    cache_key = f"fx_{start_date}_{end_date}"
    cached = _cache.get(cache_key, ttl=3600.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        url = f"{_FRANKFURTER_BASE}/{start_date}..{end_date}"
        params = {"base": "USD", "symbols": "EUR,JPY,GBP"}
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        rates_dict = data.get("rates", {})
        if not rates_dict:
            return pd.DataFrame()

        rows = []
        for date_str, pair_rates in rates_dict.items():
            row: Dict = {"date": pd.to_datetime(date_str)}
            row.update(pair_rates)
            rows.append(row)

        df = pd.DataFrame(rows).set_index("date")
        df.sort_index(inplace=True)

        if "EUR" in df.columns:
            df["usd_strength"] = 1.0 / df["EUR"]

        rename = {}
        if "JPY" in df.columns:
            rename["JPY"] = "fx_jpy"
        if "GBP" in df.columns:
            rename["GBP"] = "fx_gbp"
        df.rename(columns=rename, inplace=True)

        keep = [c for c in ["usd_strength", "fx_jpy", "fx_gbp"] if c in df.columns]
        df = df[keep].ffill()

        _cache.set(cache_key, df)
        logger.debug("Frankfurter FX: %d days", len(df))
        return df
    except Exception as exc:
        logger.warning("Frankfurter FX fetch failed: %s", exc)
        return pd.DataFrame()


# =====================================================================
#  Blockchain.com — Bitcoin Network Statistics
#  Category: Blockchain
#  No API key required
# =====================================================================
_BLOCKCHAIN_BASE = "https://api.blockchain.info"


def fetch_blockchain_stats() -> Dict:
    """
    Fetch current Bitcoin blockchain network stats.
    Hash rate and transaction volume are relevant for crypto-sector stocks (COIN, MSTR).
    Returns: btc_hash_rate, btc_n_tx, btc_miners_revenue_usd
    """
    cached = _cache.get("blockchain_stats", ttl=1800.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        resp = requests.get(f"{_BLOCKCHAIN_BASE}/stats", headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        result = {
            "btc_hash_rate":          float(data.get("hash_rate", 0) or 0),
            "btc_n_tx":               float(data.get("n_tx", 0) or 0),
            "btc_miners_revenue_usd": float(data.get("miners_revenue_usd", 0) or 0),
        }
        _cache.set("blockchain_stats", result)
        return result
    except Exception as exc:
        logger.warning("Blockchain.com fetch failed: %s", exc)
        return {}


# =====================================================================
#  BLS — Bureau of Labor Statistics
#  Category: Jobs / Government
#  No key required for basic access; BLS_API_KEY enables higher rate limits
# =====================================================================
_BLS_BASE = "https://api.bls.gov/publicAPI/v2/timeseries/data/"

_BLS_SERIES = {
    "bls_nonfarm_payrolls":    "CES0000000001",  # Total nonfarm payrolls (monthly)
    "bls_avg_hourly_earnings": "CES0500000003",  # Avg hourly earnings, all private (monthly)
}


def fetch_bls_series(series_id: str, years_back: int = 3) -> pd.Series:
    """Fetch one BLS monthly time series, returning a pd.Series indexed by date."""
    cache_key = f"bls_{series_id}_{years_back}"
    cached = _cache.get(cache_key, ttl=3600.0 * 6)
    if cached is not None:
        return cached  # type: ignore[return-value]

    end_year = datetime.now().year
    start_year = end_year - years_back

    try:
        payload: Dict = {
            "seriesid": [series_id],
            "startyear": str(start_year),
            "endyear": str(end_year),
        }
        if BLS_API_KEY:
            payload["registrationkey"] = BLS_API_KEY

        resp = requests.post(_BLS_BASE, json=payload, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        series_data = data.get("Results", {}).get("series", [])
        if not series_data:
            return pd.Series(dtype=float)

        obs_data = series_data[0].get("data", [])
        if not obs_data:
            return pd.Series(dtype=float)

        rows = []
        for obs in obs_data:
            period = obs.get("period", "M00")
            if not period.startswith("M") or period == "M13":
                continue
            month_num = int(period[1:])
            year = int(obs["year"])
            rows.append((pd.to_datetime(f"{year}-{month_num:02d}-01"), float(obs["value"])))

        if not rows:
            return pd.Series(dtype=float)

        rows.sort(key=lambda x: x[0])
        series = pd.Series(
            [v for _, v in rows],
            index=pd.DatetimeIndex([d for d, _ in rows]),
            name=series_id,
        )
        _cache.set(cache_key, series)
        logger.debug("BLS %s: %d observations", series_id, len(series))
        return series
    except Exception as exc:
        logger.warning("BLS fetch failed (%s): %s", series_id, exc)
        return pd.Series(dtype=float)


def fetch_all_bls_macro(years_back: int = 3) -> pd.DataFrame:
    """Fetch all BLS series, resample to daily (forward-fill), return merged DataFrame."""
    frames: Dict[str, pd.Series] = {}
    for col_name, series_id in _BLS_SERIES.items():
        s = fetch_bls_series(series_id, years_back)
        if not s.empty:
            frames[col_name] = s

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.resample("D").ffill()
    return df


# =====================================================================
#  Stocktwits — Social Sentiment per Ticker
#  Category: Social / News
#  No API key required (public stream endpoint)
# =====================================================================
_STOCKTWITS_BASE = "https://api.stocktwits.com/api/2/streams/symbol"


def fetch_stocktwits_sentiment(ticker: str) -> Dict:
    """
    Fetch current Stocktwits message-stream sentiment for one ticker.
    Returns: stocktwits_bullish_pct, stocktwits_bearish_pct,
             stocktwits_message_count, stocktwits_watchlist_count
    """
    cache_key = f"stocktwits_{ticker.upper()}"
    cached = _cache.get(cache_key, ttl=900.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        url = f"{_STOCKTWITS_BASE}/{ticker.upper()}.json"
        resp = requests.get(url, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        symbol_data = data.get("symbol", {})
        messages = data.get("messages", [])

        bullish = 0
        bearish = 0
        for msg in messages:
            basic = (msg.get("entities", {}).get("sentiment") or {}).get("basic", "")
            if basic == "Bullish":
                bullish += 1
            elif basic == "Bearish":
                bearish += 1

        total = max(bullish + bearish, 1)
        result = {
            "stocktwits_bullish_pct":    bullish / total,
            "stocktwits_bearish_pct":    bearish / total,
            "stocktwits_message_count":  len(messages),
            "stocktwits_watchlist_count": int(symbol_data.get("watchlist_count") or 0),
        }
        _cache.set(cache_key, result)
        return result
    except Exception as exc:
        logger.warning("Stocktwits fetch failed (%s): %s", ticker, exc)
        return {}


# =====================================================================
#  Reddit — Social Mention Count
#  Category: Social
#  No API key required (JSON feed, rate-limited)
# =====================================================================
_REDDIT_SUBREDDITS = ["wallstreetbets", "stocks", "investing", "StockMarket"]


def fetch_reddit_mentions(ticker: str) -> Dict:
    """
    Count same-day Reddit mentions of a ticker across key investing subreddits.
    High WSB mention volume can signal short-squeeze risk or momentum crowding.
    Returns: reddit_total_mentions, reddit_wsb_mentions, reddit_avg_score
    """
    cache_key = f"reddit_{ticker.upper()}"
    cached = _cache.get(cache_key, ttl=1800.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    total_count = 0
    total_score = 0
    wsb_count = 0

    for sub in _REDDIT_SUBREDDITS:
        try:
            url = f"https://www.reddit.com/r/{sub}/search.json"
            params = {
                "q": ticker.upper(),
                "restrict_sr": "1",
                "sort": "new",
                "limit": 25,
                "t": "day",
            }
            resp = requests.get(
                url, params=params,
                headers={**_HEADERS, "Accept": "application/json"},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code == 429:
                break  # Rate limited — stop silently
            if not resp.ok:
                continue
            posts = resp.json().get("data", {}).get("children", [])
            count = len(posts)
            score = sum(p["data"].get("score", 0) for p in posts)
            total_count += count
            total_score += score
            if sub == "wallstreetbets":
                wsb_count = count
        except Exception:
            continue

    result = {
        "reddit_total_mentions": total_count,
        "reddit_wsb_mentions":   wsb_count,
        "reddit_avg_score":      total_score / max(total_count, 1),
    }
    _cache.set(cache_key, result)
    return result


# =====================================================================
#  Alpha Vantage — News Sentiment & Earnings
#  Category: Finance / News
#  Key: free at https://www.alphavantage.co/support/#api-key
#  Free tier: 25 req/day, 5 req/min
# =====================================================================
_AV_BASE = "https://www.alphavantage.co/query"


def fetch_alpha_vantage_news_sentiment(ticker: str) -> Dict:
    """
    Fetch FinBERT-based news sentiment from Alpha Vantage News Sentiment API.
    Returns: av_overall_sentiment, av_ticker_sentiment, av_relevance_score, av_article_count
    Returns empty dict when ALPHA_VANTAGE_KEY is unset.
    """
    if not ALPHA_VANTAGE_KEY:
        return {}

    cache_key = f"av_news_{ticker.upper()}"
    cached = _cache.get(cache_key, ttl=3600.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": ticker.upper(),
            "apikey": ALPHA_VANTAGE_KEY,
            "limit": 50,
        }
        resp = requests.get(_AV_BASE, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        feed = data.get("feed", [])
        if not feed:
            return {}

        overall_scores: List[float] = []
        ticker_scores: List[float] = []
        relevance_scores: List[float] = []

        for article in feed[:20]:
            overall_scores.append(float(article.get("overall_sentiment_score") or 0))
            for ts in article.get("ticker_sentiment", []):
                if (ts.get("ticker") or "").upper() == ticker.upper():
                    ticker_scores.append(float(ts.get("ticker_sentiment_score") or 0))
                    relevance_scores.append(float(ts.get("relevance_score") or 0))

        result = {
            "av_overall_sentiment": float(np.mean(overall_scores)) if overall_scores else 0.0,
            "av_ticker_sentiment":  float(np.mean(ticker_scores)) if ticker_scores else 0.0,
            "av_relevance_score":   float(np.mean(relevance_scores)) if relevance_scores else 0.0,
            "av_article_count":     len(feed),
        }
        _cache.set(cache_key, result)
        return result
    except Exception as exc:
        logger.warning("Alpha Vantage news fetch failed (%s): %s", ticker, exc)
        return {}


def fetch_alpha_vantage_earnings(ticker: str) -> Dict:
    """
    Fetch historical earnings surprise data from Alpha Vantage Earnings API.
    SUE (Standardized Unexpected Earnings) drift is one of the strongest documented
    equity anomalies — positive surprises drift upward for 60+ days.
    Returns: av_last_eps_surprise_pct, av_avg_eps_surprise_pct, av_earnings_beat_streak
    """
    if not ALPHA_VANTAGE_KEY:
        return {}

    cache_key = f"av_earnings_{ticker.upper()}"
    cached = _cache.get(cache_key, ttl=3600.0 * 6)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        params = {
            "function": "EARNINGS",
            "symbol": ticker.upper(),
            "apikey": ALPHA_VANTAGE_KEY,
        }
        resp = requests.get(_AV_BASE, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        quarterly = data.get("quarterlyEarnings", [])
        if not quarterly:
            return {}

        surprises: List[float] = []
        beat_streak = 0
        for q in quarterly[:8]:
            pct_str = q.get("surprisePercentage")
            if pct_str not in (None, "None", "", "0"):
                try:
                    pct = float(pct_str)
                    surprises.append(pct)
                    if pct > 0 and len(surprises) == beat_streak + 1:
                        beat_streak += 1
                except (ValueError, TypeError):
                    pass

        result = {
            "av_last_eps_surprise_pct": surprises[0] if surprises else 0.0,
            "av_avg_eps_surprise_pct":  float(np.mean(surprises)) if surprises else 0.0,
            "av_earnings_beat_streak":  float(beat_streak),
        }
        _cache.set(cache_key, result)
        return result
    except Exception as exc:
        logger.warning("Alpha Vantage earnings fetch failed (%s): %s", ticker, exc)
        return {}


# =====================================================================
#  Open-Meteo — Weather Data
#  Category: Weather
#  No API key required
# =====================================================================
_OPEN_METEO_BASE = "https://api.open-meteo.com/v1"
_NY_LAT, _NY_LON = 40.7128, -74.0060  # New York — US financial hub


def fetch_weather_context(lat: float = _NY_LAT, lon: float = _NY_LON, days: int = 7) -> Dict:
    """
    Fetch recent weather from Open-Meteo (no key required).
    Used as a sector-specific signal: heating degree days drive natural gas demand;
    precipitation affects agricultural commodity stocks.
    Returns: weather_avg_temp_c, weather_total_precip_mm, weather_avg_wind_kmh,
             weather_heating_dd (heating degree days — energy demand proxy)
    """
    cache_key = f"weather_{lat:.2f}_{lon:.2f}_{days}"
    cached = _cache.get(cache_key, ttl=3600.0)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
            "timezone": "America/New_York",
        }
        resp = requests.get(
            f"{_OPEN_METEO_BASE}/forecast",
            params=params,
            headers=_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        daily = resp.json().get("daily", {})

        temps_max = [v for v in (daily.get("temperature_2m_max") or []) if v is not None]
        temps_min = [v for v in (daily.get("temperature_2m_min") or []) if v is not None]
        precip = [v for v in (daily.get("precipitation_sum") or []) if v is not None]
        wind = [v for v in (daily.get("windspeed_10m_max") or []) if v is not None]

        all_temps = temps_max + temps_min
        avg_temp = float(np.mean(all_temps)) if all_temps else 15.0
        # Heating degree days: energy demand proxy (base 18°C is EU standard)
        heating_dd = max(0.0, 18.0 - avg_temp) * days

        result = {
            "weather_avg_temp_c":      avg_temp,
            "weather_total_precip_mm": float(sum(precip)),
            "weather_avg_wind_kmh":    float(np.mean(wind)) if wind else 0.0,
            "weather_heating_dd":      heating_dd,
        }
        _cache.set(cache_key, result)
        return result
    except Exception as exc:
        logger.warning("Open-Meteo fetch failed: %s", exc)
        return {}


# =====================================================================
#  USPTO PatentsView — Patent Activity
#  Category: Patent
#  No API key required
# =====================================================================
_PATENTSVIEW_BASE = "https://search.patentsview.org/api/v1/patent/"


def fetch_patent_activity(company_name: str, years_back: int = 2) -> Dict:
    """
    Fetch recent patent grant counts from USPTO PatentsView.
    Patent activity is a leading indicator of R&D investment for tech and pharma stocks.
    Returns: patent_count_2y, patent_avg_claims, patent_count_6m
    """
    if not company_name or company_name in ("N/A", ""):
        return {}

    cache_key = f"patents_{company_name}_{years_back}"
    cached = _cache.get(cache_key, ttl=3600.0 * 24)
    if cached is not None:
        return cached  # type: ignore[return-value]

    try:
        start_date = (datetime.now() - timedelta(days=years_back * 365)).strftime("%Y-%m-%d")
        recent_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

        payload = {
            "q": {
                "_and": [
                    {"_contains": {"assignee_organization": company_name}},
                    {"_gte": {"patent_date": start_date}},
                ]
            },
            "f": ["patent_id", "patent_date", "patent_num_claims"],
            "o": {"per_page": 100},
        }
        resp = requests.post(
            _PATENTSVIEW_BASE,
            json=payload,
            headers={**_HEADERS, "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        patents = resp.json().get("patents") or []

        claims_list = [float(p.get("patent_num_claims") or 0) for p in patents if p.get("patent_num_claims")]
        recent_count = sum(1 for p in patents if (p.get("patent_date") or "") >= recent_date)

        result = {
            "patent_count_2y":   len(patents),
            "patent_avg_claims": float(np.mean(claims_list)) if claims_list else 0.0,
            "patent_count_6m":   recent_count,
        }
        _cache.set(cache_key, result)
        logger.debug("PatentsView: %s → %d patents in %dy", company_name, len(patents), years_back)
        return result
    except Exception as exc:
        logger.warning("PatentsView fetch failed (%s): %s", company_name, exc)
        return {}


# =====================================================================
#  Combined helpers — time-series macro features and current context
# =====================================================================

def build_macro_time_series(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Merge all time-series macro features into one daily DataFrame aligned
    to [start_date, end_date].

    Columns produced (when the respective API is reachable / key is set):
        FRED:         fed_funds_rate, yield_spread_10y2y, vix, cpi_yoy, unemployment_rate
        CoinGecko:    btc_return_1d, btc_return_7d
        Frankfurter:  usd_strength, fx_jpy, fx_gbp
        BLS:          bls_nonfarm_payrolls, bls_avg_hourly_earnings

    All missing values are forward-filled then back-filled.
    Returns empty DataFrame if every source fails.
    """
    frames: List[pd.DataFrame] = []

    # FRED macro indicators (requires key)
    fred_df = fetch_all_fred_macro(start_date, end_date)
    if not fred_df.empty:
        frames.append(fred_df)

    # BTC crypto risk-on/off proxy
    days_needed = max(30, (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days + 30)
    btc_df = fetch_btc_market_chart(days=min(days_needed, 730))
    if not btc_df.empty:
        btc_df = btc_df[
            (btc_df.index >= pd.to_datetime(start_date))
            & (btc_df.index <= pd.to_datetime(end_date))
        ]
        if not btc_df.empty:
            frames.append(btc_df)

    # FX rates
    fx_df = fetch_fx_history(start_date, end_date)
    if not fx_df.empty:
        frames.append(fx_df)

    # BLS employment (monthly → daily)
    years_back = max(1, (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days // 365 + 1)
    bls_df = fetch_all_bls_macro(years_back=years_back)
    if not bls_df.empty:
        bls_df = bls_df[
            (bls_df.index >= pd.to_datetime(start_date))
            & (bls_df.index <= pd.to_datetime(end_date))
        ]
        if not bls_df.empty:
            frames.append(bls_df)

    if not frames:
        return pd.DataFrame()

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.join(frame, how="outer")

    merged.index = pd.to_datetime(merged.index).tz_localize(None)
    merged.sort_index(inplace=True)
    merged = merged.ffill().bfill()
    merged.dropna(how="all", inplace=True)

    logger.info(
        "Macro time series: %d rows × %d cols (%s → %s)",
        len(merged), len(merged.columns), start_date, end_date,
    )
    return merged


def fetch_current_macro_context(
    ticker: str = "",
    company_name: str = "",
) -> Dict:
    """
    Fetch all current (non-time-series) context signals for a specific ticker.
    Used for UI display and as constant inference-time features.
    Merges: blockchain stats, Stocktwits sentiment, Reddit mentions,
            Alpha Vantage news/earnings, weather context, patent activity.
    All sub-fetches are fail-safe.
    """
    context: Dict = {}

    # Blockchain network stats (relevant for COIN, MSTR, etc.)
    context.update(fetch_blockchain_stats())

    # Ticker-specific signals
    if ticker:
        context.update(fetch_stocktwits_sentiment(ticker))
        context.update(fetch_reddit_mentions(ticker))
        context.update(fetch_alpha_vantage_news_sentiment(ticker))
        context.update(fetch_alpha_vantage_earnings(ticker))

    # Patent activity (tech/pharma alpha signal)
    if company_name:
        context.update(fetch_patent_activity(company_name))

    # Weather context (energy / agriculture sector signal)
    context.update(fetch_weather_context())

    return context
