"""
trading_agents.py — Multi-agent LLM analysis system for stock research.

Inspired by TradingAgents (TauricResearch/TradingAgents) and adapted to
work with the stock_predictor project's existing data pipeline.

Architecture
------------
  Analyst Team   → Market, News, Fundamentals, Social Media analysts
  Researcher Team → Bull vs. Bear debate (configurable rounds)
  Risk Team       → Aggressive / Conservative / Neutral debate
  Portfolio Manager → Final decision (BUY/HOLD/SELL with rating)
  Reflector       → Evaluates past decisions against actual outcomes

Usage
-----
    from trading_agents import TradingAgentSystem
    from llm_clients import create_llm_client

    quick = create_llm_client("openai", thinking="quick")
    deep  = create_llm_client("openai", thinking="deep")

    system = TradingAgentSystem(quick_llm=quick, deep_llm=deep)
    result = system.analyze("AAPL", price_df, info, insider_df, news_items)
    print(result["final_decision"])
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from agent_memory import get_memory
from llm_clients import BaseLLMClient

logger = logging.getLogger(__name__)


# ─── Result dataclass ──────────────────────────────────────────────────────

@dataclass
class AgentAnalysisResult:
    ticker: str
    market_report: str = ""
    news_report: str = ""
    fundamentals_report: str = ""
    social_report: str = ""
    bull_argument: str = ""
    bear_argument: str = ""
    research_recommendation: str = ""
    trader_recommendation: str = ""
    risk_debate: Dict[str, str] = field(default_factory=dict)
    final_decision: str = ""
    final_rating: str = ""          # BUY / OVERWEIGHT / HOLD / UNDERWEIGHT / SELL
    executive_summary: str = ""
    lessons_applied: str = ""
    failed_analysts: List[str] = field(default_factory=list)
    error: Optional[str] = None


# ─── System prompts ────────────────────────────────────────────────────────

_MARKET_ANALYST_SYS = (
    "You are a senior technical analyst at a quantitative hedge fund. "
    "You specialise in interpreting price action, momentum indicators, "
    "volume patterns, and short-term trading signals. "
    "Be precise, data-driven, and avoid speculation without evidence."
)

_NEWS_ANALYST_SYS = (
    "You are a market intelligence analyst who synthesises news, macro "
    "economic conditions, and geopolitical developments into concise "
    "trading implications. Focus on what actually moves markets."
)

_FUNDAMENTALS_ANALYST_SYS = (
    "You are a buy-side fundamental analyst. You evaluate financial "
    "statements, valuation multiples, earnings quality, and competitive "
    "moats to assess the intrinsic value and risk/reward of equities."
)

_SOCIAL_ANALYST_SYS = (
    "You are a sentiment intelligence specialist. You analyse social media "
    "discussions, retail investor behaviour, and crowd psychology to identify "
    "contrarian or momentum signals not yet reflected in price."
)

_BULL_RESEARCHER_SYS = (
    "You are a bull-case researcher. Your job is to construct the strongest "
    "possible bullish investment thesis using the analyst reports provided. "
    "Be factual, cite specific data points, and address key risks proactively."
)

_BEAR_RESEARCHER_SYS = (
    "You are a bear-case researcher. Your job is to identify every meaningful "
    "risk, red flag, and negative signal in the analyst reports and build a "
    "compelling bearish case. Challenge bullish assumptions rigorously."
)

_RESEARCH_MANAGER_SYS = (
    "You are a research manager who must make a decisive investment call. "
    "Review the bull and bear arguments and synthesise them into a clear "
    "recommendation (BUY / HOLD / SELL) with supporting rationale. "
    "Do not sit on the fence — make a call and defend it."
)

_AGGRESSIVE_RISK_SYS = (
    "You are an aggressive risk advocate at a trading firm. "
    "Champion high-conviction, higher-risk strategies. "
    "Use data to support bold positions and challenge overcautious thinking."
)

_CONSERVATIVE_RISK_SYS = (
    "You are a conservative risk manager. Your priority is capital preservation. "
    "Highlight every downside scenario, stress-test assumptions, and push for "
    "tighter risk controls and position sizing."
)

_NEUTRAL_RISK_SYS = (
    "You are a neutral risk analyst who provides balanced risk assessment. "
    "Weigh upside opportunity against downside risk without bias. "
    "Challenge extreme positions from both the aggressive and conservative camps."
)

_PORTFOLIO_MANAGER_SYS = (
    "You are a portfolio manager who makes the final investment decision. "
    "Synthesise all analyst reports, the research debate, and risk discussion "
    "into a final rating: BUY / OVERWEIGHT / HOLD / UNDERWEIGHT / SELL. "
    "Include: entry strategy, position sizing guidance, key catalysts to watch, "
    "and a stop-loss / risk management note."
)

_TRADER_SYS = (
    "You are an experienced trader who translates research into a trade plan. "
    "Apply lessons from past similar situations to improve your recommendation."
)

_REFLECTOR_SYS = (
    "You are a performance attribution specialist. Compare the investment "
    "recommendation made at the time to the actual price outcome. "
    "Identify what the analysis got right and wrong, and distil specific "
    "lessons to improve future decision-making."
)


# ─── Helper ───────────────────────────────────────────────────────────────

def _df_tail_str(df: pd.DataFrame, n: int = 20) -> str:
    """Convert last n rows of a DataFrame to a readable string."""
    if df is None or df.empty:
        return "(no data)"
    return df.tail(n).to_string()


def _safe_chat(llm: BaseLLMClient, system: str, user: str, retries: int = 2) -> str:
    """Call LLM with retry logic and classified error handling."""
    import time as _time
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return llm.chat(system, user)
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc).lower()
            # Don't retry auth or missing-package errors
            if any(k in exc_str for k in ("401", "403", "auth", "api key", "not installed", "importerror")):
                logger.error("LLM auth/config error (no retry): %s", exc)
                break
            # Retry on transient errors
            if attempt < retries:
                wait = 2 ** attempt
                logger.warning("LLM call failed (attempt %d/%d, retry in %ds): %s", attempt + 1, retries + 1, wait, exc)
                _time.sleep(wait)
            else:
                logger.error("LLM call failed after %d attempts: %s", retries + 1, exc)
    return f"[LLM error: {last_exc}]"


# ─── TradingAgentSystem ───────────────────────────────────────────────────

class TradingAgentSystem:
    """
    Orchestrates the full multi-agent analysis pipeline.

    Parameters
    ----------
    quick_llm : fast / cheap LLM for simple analytical tasks
    deep_llm  : capable / slower LLM for research debate and final decision
    debate_rounds     : bull vs bear rounds (default 2)
    risk_discuss_rounds: risk debate rounds (default 2)
    """

    def __init__(
        self,
        quick_llm: BaseLLMClient,
        deep_llm: Optional[BaseLLMClient] = None,
        debate_rounds: int = 2,
        risk_discuss_rounds: int = 2,
    ) -> None:
        self.quick = quick_llm
        self.deep = deep_llm or quick_llm
        self.debate_rounds = debate_rounds
        self.risk_discuss_rounds = risk_discuss_rounds

    # ── Analyst agents ────────────────────────────────────────────────

    def _market_analyst(self, ticker: str, price_df: pd.DataFrame, indicators: str) -> str:
        user = (
            f"Ticker: {ticker}\n\n"
            f"Recent OHLCV data (last 20 bars):\n{_df_tail_str(price_df)}\n\n"
            f"Technical indicator summary:\n{indicators}\n\n"
            "Write a concise technical analysis report covering: trend, momentum, "
            "key support/resistance, and your short-term signal (bullish/bearish/neutral)."
        )
        return _safe_chat(self.quick, _MARKET_ANALYST_SYS, user)

    def _news_analyst(self, ticker: str, news_items: List[dict], macro_context: dict) -> str:
        news_str = "\n".join(
            f"- {n.get('title','')}: {n.get('summary','')}" for n in news_items[:15]
        )
        macro_str = "\n".join(f"  {k}: {v}" for k, v in list(macro_context.items())[:12])
        user = (
            f"Ticker: {ticker}\n\n"
            f"Recent news headlines:\n{news_str or '(none)'}\n\n"
            f"Macro context:\n{macro_str or '(none)'}\n\n"
            "Write a news and macro analysis report covering: key catalysts, "
            "sector tailwinds/headwinds, and macro risk factors affecting this stock."
        )
        return _safe_chat(self.quick, _NEWS_ANALYST_SYS, user)

    def _fundamentals_analyst(self, ticker: str, info: dict, valuation_text: str) -> str:
        info_str = "\n".join(
            f"  {k}: {v}" for k, v in info.items()
            if v not in (None, "N/A", 0, "") and not isinstance(v, (list, dict))
        )
        user = (
            f"Ticker: {ticker}\n\n"
            f"Company info:\n{info_str or '(none)'}\n\n"
            f"Valuation analysis:\n{valuation_text or '(none)'}\n\n"
            "Write a fundamentals report covering: business quality, valuation "
            "attractiveness, balance sheet health, and earnings trajectory."
        )
        return _safe_chat(self.quick, _FUNDAMENTALS_ANALYST_SYS, user)

    def _social_analyst(self, ticker: str, social_data: dict) -> str:
        social_str = "\n".join(f"  {k}: {v}" for k, v in social_data.items()) if social_data else "(no data)"
        user = (
            f"Ticker: {ticker}\n\n"
            f"Social and sentiment signals:\n{social_str}\n\n"
            "Write a sentiment analysis report: retail positioning, contrarian "
            "signals, short interest, and social momentum vs. smart-money divergence."
        )
        return _safe_chat(self.quick, _SOCIAL_ANALYST_SYS, user)

    # ── Research debate ────────────────────────────────────────────────

    def _research_debate(self, all_reports: str) -> tuple[str, str, str]:
        """Run bull/bear debate for self.debate_rounds rounds."""
        bull_arg = ""
        bear_arg = ""
        for round_n in range(self.debate_rounds):
            context = (
                f"All analyst reports:\n{all_reports}\n\n"
                f"Bear argument so far:\n{bear_arg or '(first round)'}\n\n"
                f"Round {round_n + 1} of {self.debate_rounds}."
            )
            bull_arg = _safe_chat(
                self.deep, _BULL_RESEARCHER_SYS,
                context + "\n\nBuild / strengthen the bullish case."
            )
            context2 = (
                f"All analyst reports:\n{all_reports}\n\n"
                f"Bull argument:\n{bull_arg}\n\n"
                f"Round {round_n + 1} of {self.debate_rounds}."
            )
            bear_arg = _safe_chat(
                self.deep, _BEAR_RESEARCHER_SYS,
                context2 + "\n\nBuild / strengthen the bearish case."
            )

        verdict = _safe_chat(
            self.deep, _RESEARCH_MANAGER_SYS,
            f"Bull case:\n{bull_arg}\n\nBear case:\n{bear_arg}\n\n"
            "Make your final research recommendation (BUY / HOLD / SELL) with rationale.",
        )
        return bull_arg, bear_arg, verdict

    # ── Trader agent ───────────────────────────────────────────────────

    def _trader(self, ticker: str, all_reports: str, research_rec: str) -> str:
        mem = get_memory("trader")
        situation_query = f"{ticker} — {research_rec[:200]}"
        lessons = mem.format_lessons(situation_query)
        user = (
            f"Ticker: {ticker}\n\n"
            f"Analyst reports summary:\n{all_reports[:1500]}\n\n"
            f"Research team recommendation:\n{research_rec}\n\n"
            f"Lessons from past similar trades:\n{lessons}\n\n"
            "Generate a trade recommendation: BUY / HOLD / SELL with brief justification."
        )
        recommendation = _safe_chat(self.deep, _TRADER_SYS, user)
        mem.add(situation_query, recommendation, ticker=ticker)
        return recommendation

    # ── Risk debate ────────────────────────────────────────────────────

    def _risk_debate(self, ticker: str, trader_rec: str, all_reports: str) -> Dict[str, str]:
        context_base = (
            f"Ticker: {ticker}\n"
            f"Trader recommendation: {trader_rec}\n\n"
            f"Supporting analysis (summary):\n{all_reports[:1000]}\n\n"
        )
        aggressive = _safe_chat(
            self.deep, _AGGRESSIVE_RISK_SYS,
            context_base + "Argue for the higher-risk, higher-return approach. "
            "What position size and leverage (if any) is justified?",
        )
        conservative = _safe_chat(
            self.deep, _CONSERVATIVE_RISK_SYS,
            context_base + f"Aggressive view:\n{aggressive}\n\n"
            "Counter with a risk-first perspective. What can go wrong?",
        )
        neutral = _safe_chat(
            self.deep, _NEUTRAL_RISK_SYS,
            context_base
            + f"Aggressive:\n{aggressive}\n\nConservative:\n{conservative}\n\n"
            "Provide the balanced risk assessment.",
        )
        return {"aggressive": aggressive, "conservative": conservative, "neutral": neutral}

    # ── Portfolio manager ──────────────────────────────────────────────

    def _portfolio_manager(
        self,
        ticker: str,
        all_reports: str,
        research_rec: str,
        trader_rec: str,
        risk_debate: Dict[str, str],
    ) -> tuple[str, str]:
        risk_str = "\n".join(f"{k.title()} view:\n{v}" for k, v in risk_debate.items())
        user = (
            f"Ticker: {ticker}\n\n"
            f"All analyst reports (summary):\n{all_reports[:1500]}\n\n"
            f"Research recommendation:\n{research_rec}\n\n"
            f"Trader recommendation:\n{trader_rec}\n\n"
            f"Risk debate:\n{risk_str[:2000]}\n\n"
            "Give your FINAL decision: rating (BUY/OVERWEIGHT/HOLD/UNDERWEIGHT/SELL), "
            "entry strategy, position sizing, key catalysts, stop-loss guidance, "
            "and a one-paragraph executive summary."
        )
        full_response = _safe_chat(self.deep, _PORTFOLIO_MANAGER_SYS, user)
        rating = _extract_rating(full_response)
        mem = get_memory("portfolio_manager")
        mem.add(f"{ticker} analysis", full_response[:500], ticker=ticker)
        return full_response, rating

    # ── Main entry point ───────────────────────────────────────────────

    def analyze(
        self,
        ticker: str,
        price_df: pd.DataFrame,
        info: dict,
        insider_df: Optional[pd.DataFrame] = None,
        news_items: Optional[List[dict]] = None,
        valuation_text: str = "",
        macro_context: Optional[dict] = None,
        social_data: Optional[dict] = None,
        indicator_summary: str = "",
        analysts: Optional[List[str]] = None,
    ) -> AgentAnalysisResult:
        """
        Run the full multi-agent analysis pipeline.

        Parameters
        ----------
        ticker          : stock ticker symbol
        price_df        : OHLCV DataFrame
        info            : company info dict
        insider_df      : insider trades DataFrame (optional)
        news_items      : list of news dicts (optional)
        valuation_text  : pre-computed valuation report string (optional)
        macro_context   : macro data dict (optional)
        social_data     : social sentiment dict (optional)
        indicator_summary: technical indicator summary string (optional)
        analysts        : subset of ['market','news','fundamentals','social'] to run

        Returns
        -------
        AgentAnalysisResult with all reports and final decision.
        """
        result = AgentAnalysisResult(ticker=ticker)
        analysts_to_run = set(analysts or ["market", "news", "fundamentals", "social"])
        failed_analysts = []

        try:
            # ── Analyst team (each wrapped individually) ──
            if "market" in analysts_to_run:
                try:
                    result.market_report = self._market_analyst(ticker, price_df, indicator_summary)
                except Exception as exc:
                    logger.error("Market analyst failed for %s: %s", ticker, exc)
                    result.market_report = f"[Market analyst unavailable: {exc}]"
                    failed_analysts.append("market")
            if "news" in analysts_to_run:
                try:
                    result.news_report = self._news_analyst(ticker, news_items or [], macro_context or {})
                except Exception as exc:
                    logger.error("News analyst failed for %s: %s", ticker, exc)
                    result.news_report = f"[News analyst unavailable: {exc}]"
                    failed_analysts.append("news")
            if "fundamentals" in analysts_to_run:
                try:
                    result.fundamentals_report = self._fundamentals_analyst(ticker, info, valuation_text)
                except Exception as exc:
                    logger.error("Fundamentals analyst failed for %s: %s", ticker, exc)
                    result.fundamentals_report = f"[Fundamentals analyst unavailable: {exc}]"
                    failed_analysts.append("fundamentals")
            if "social" in analysts_to_run:
                try:
                    result.social_report = self._social_analyst(ticker, social_data or {})
                except Exception as exc:
                    logger.error("Social analyst failed for %s: %s", ticker, exc)
                    result.social_report = f"[Social analyst unavailable: {exc}]"
                    failed_analysts.append("social")

            # Check if ALL analysts failed — no point continuing
            if len(failed_analysts) == len(analysts_to_run):
                result.error = f"All analysts failed: {', '.join(failed_analysts)}. Check your API key and network connection."
                return result

            all_reports = "\n\n---\n\n".join(filter(None, [
                f"MARKET:\n{result.market_report}",
                f"NEWS:\n{result.news_report}",
                f"FUNDAMENTALS:\n{result.fundamentals_report}",
                f"SOCIAL:\n{result.social_report}",
            ]))

            # ── Research debate ───────────────────────────
            result.bull_argument, result.bear_argument, result.research_recommendation = (
                self._research_debate(all_reports)
            )

            # ── Trader ───────────────────────────────────
            result.trader_recommendation = self._trader(
                ticker, all_reports, result.research_recommendation
            )

            # ── Risk debate ───────────────────────────────
            result.risk_debate = self._risk_debate(
                ticker, result.trader_recommendation, all_reports
            )

            # ── Portfolio manager ─────────────────────────
            result.final_decision, result.final_rating = self._portfolio_manager(
                ticker, all_reports, result.research_recommendation,
                result.trader_recommendation, result.risk_debate,
            )
            result.executive_summary = _extract_summary(result.final_decision)

        except Exception as exc:
            logger.exception("TradingAgentSystem.analyze failed for %s", ticker)
            result.error = str(exc)

        result.failed_analysts = failed_analysts
        return result


# ─── Reflector ────────────────────────────────────────────────────────────

class Reflector:
    """
    Compares a past AgentAnalysisResult against the actual price outcome
    and updates agent memories with distilled lessons.

    Call after sufficient time has passed to observe the trade outcome.
    """

    def __init__(self, llm: BaseLLMClient) -> None:
        self.llm = llm

    def reflect(
        self,
        ticker: str,
        past_result: AgentAnalysisResult,
        actual_return_pct: float,
        days_elapsed: int,
    ) -> str:
        """
        Evaluate the past decision against the actual outcome.

        Parameters
        ----------
        ticker             : stock symbol
        past_result        : the original AgentAnalysisResult
        actual_return_pct  : actual price return (%) over the horizon
        days_elapsed       : trading days since the recommendation

        Returns
        -------
        Reflection text with lessons extracted.
        """
        outcome_str = (
            f"Actual return over {days_elapsed} days: {actual_return_pct:+.2f}%\n"
            f"Prediction was: {past_result.final_rating}\n"
            f"Original recommendation: {past_result.final_decision[:500]}"
        )
        user = (
            f"Ticker: {ticker}\n\n"
            f"Original analysis summary:\n{past_result.executive_summary or past_result.final_decision[:400]}\n\n"
            f"Outcome:\n{outcome_str}\n\n"
            "Identify: (1) what the analysis got right, (2) what it missed or got wrong, "
            "(3) three specific lessons to apply to future trades."
        )
        reflection = _safe_chat(self.llm, _REFLECTOR_SYS, user)
        lesson_summary = f"{ticker} ({past_result.final_rating}) → {actual_return_pct:+.2f}% in {days_elapsed}d. {reflection[:300]}"
        for agent_type in ("trader", "bull_researcher", "bear_researcher", "portfolio_manager"):
            mem = get_memory(agent_type)
            situation_query = f"{ticker} {past_result.research_recommendation[:100]}"
            mem.update_outcome(situation_query, lesson_summary)

        logger.info("Reflection complete for %s: %s", ticker, lesson_summary[:100])
        return reflection


# ─── Helpers ──────────────────────────────────────────────────────────────

def _extract_rating(text: str) -> str:
    """Extract rating label from portfolio manager output."""
    RATINGS = ["STRONG BUY", "BUY", "OVERWEIGHT", "HOLD", "UNDERWEIGHT", "SELL", "STRONG SELL"]
    upper = text.upper()
    for r in RATINGS:
        if r in upper:
            return r
    return "HOLD"


def _extract_summary(text: str) -> str:
    """Extract the first substantive paragraph as the executive summary."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    for p in paragraphs:
        if len(p) > 80:
            return p[:600]
    return text[:600]
