"""
agent_memory.py — BM25-based persistent memory for trading agent decisions.

Inspired by TradingAgents (TauricResearch/TradingAgents).

Each agent type maintains its own memory bank of (situation, recommendation)
pairs.  When an agent encounters a new situation, it retrieves the most
similar past situations using BM25 lexical ranking, then applies those
historical lessons to improve current decision-making.

Memory is persisted to disk as JSON so lessons survive across sessions.

Usage
-----
    mem = AgentMemory("trader")
    mem.add("AAPL rising on strong earnings, high insider buying", "BUY with tight stop")
    lessons = mem.retrieve("Strong earnings beat, institutional accumulation")
    print(lessons)  # → list of (situation, recommendation, score) tuples
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Persist memories in the project cache dir so they survive sessions
_DEFAULT_MEM_DIR = os.path.join(
    os.path.dirname(__file__), ".stock_predictor_cache", "agent_memories"
)

# Agent types that each maintain separate memory banks
AGENT_TYPES = [
    "trader",
    "bull_researcher",
    "bear_researcher",
    "portfolio_manager",
    "risk_analyst",
]


@dataclass
class MemoryEntry:
    situation: str
    recommendation: str
    ticker: Optional[str] = None
    outcome: Optional[str] = None  # filled in by Reflector after trade resolves


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + alphanumeric tokenizer (no NLTK needed)."""
    return re.findall(r"[a-z0-9]+", text.lower())


class AgentMemory:
    """
    BM25-based in-memory + on-disk memory bank for one agent type.

    Parameters
    ----------
    agent_type : one of AGENT_TYPES
    mem_dir    : directory where JSON files are persisted
    max_entries: oldest entries are pruned once this limit is exceeded
    """

    def __init__(
        self,
        agent_type: str,
        mem_dir: str = _DEFAULT_MEM_DIR,
        max_entries: int = 500,
    ) -> None:
        self.agent_type = agent_type
        self.mem_dir = mem_dir
        self.max_entries = max_entries
        self._entries: List[MemoryEntry] = []
        self._bm25 = None  # lazy-init after first add
        os.makedirs(mem_dir, exist_ok=True)
        self._load()

    # ── Persistence ────────────────────────────────────────────────────

    @property
    def _filepath(self) -> str:
        return os.path.join(self.mem_dir, f"{self.agent_type}.json")

    def _load(self) -> None:
        """Load persisted entries from disk (silent on missing file)."""
        if os.path.exists(self._filepath):
            try:
                with open(self._filepath, "r") as f:
                    raw = json.load(f)
                self._entries = [MemoryEntry(**r) for r in raw]
                logger.debug(
                    "Loaded %d memory entries for '%s'", len(self._entries), self.agent_type
                )
            except Exception as exc:
                logger.warning("Failed to load agent memory: %s", exc)
                self._entries = []

    def _save(self) -> None:
        """Persist current entries to disk."""
        try:
            with open(self._filepath, "w") as f:
                json.dump([asdict(e) for e in self._entries], f, indent=2)
        except Exception as exc:
            logger.warning("Failed to save agent memory: %s", exc)

    def _rebuild_index(self) -> None:
        """Rebuild BM25 index from current entries."""
        try:
            from rank_bm25 import BM25Okapi
            corpus = [_tokenize(e.situation) for e in self._entries]
            self._bm25 = BM25Okapi(corpus) if corpus else None
        except ImportError:
            logger.warning("rank-bm25 not installed — memory retrieval disabled. pip install rank-bm25")
            self._bm25 = None

    # ── Public API ─────────────────────────────────────────────────────

    def add(
        self,
        situation: str,
        recommendation: str,
        ticker: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> None:
        """Add a new (situation, recommendation) pair to memory."""
        entry = MemoryEntry(
            situation=situation,
            recommendation=recommendation,
            ticker=ticker,
            outcome=outcome,
        )
        self._entries.append(entry)
        # Prune oldest if over limit
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]
        self._rebuild_index()
        self._save()

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Tuple[str, str, float]]:
        """
        Return the top_k most similar past (situation, recommendation) pairs.

        Returns
        -------
        List of (situation, recommendation, normalized_score) tuples.
        """
        if not self._entries:
            return []
        if self._bm25 is None:
            self._rebuild_index()
        if self._bm25 is None:
            # BM25 unavailable — return most recent entries instead
            recent = self._entries[-top_k:]
            return [(e.situation, e.recommendation, 0.5) for e in reversed(recent)]

        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        max_score = max(scores) if scores.max() > 0 else 1.0
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        results = []
        for idx, score in ranked:
            if score <= 0:
                continue
            e = self._entries[idx]
            results.append((e.situation, e.recommendation, float(score / max_score)))
        return results

    def format_lessons(self, query: str, top_k: int = 3) -> str:
        """Return a formatted string of past lessons for inclusion in an LLM prompt."""
        lessons = self.retrieve(query, top_k=top_k)
        if not lessons:
            return "No relevant past lessons found."
        lines = ["Relevant past situations and outcomes:"]
        for i, (sit, rec, score) in enumerate(lessons, 1):
            lines.append(f"\n[Lesson {i} — similarity {score:.2f}]")
            lines.append(f"  Situation:       {sit}")
            lines.append(f"  Recommendation:  {rec}")
        return "\n".join(lines)

    def update_outcome(self, situation_query: str, outcome: str) -> None:
        """
        Find the most recent matching entry and record the actual trade outcome.
        Called by the Reflector after a trade resolves.
        """
        hits = self.retrieve(situation_query, top_k=1)
        if not hits:
            return
        target_sit = hits[0][0]
        for entry in reversed(self._entries):
            if entry.situation == target_sit and entry.outcome is None:
                entry.outcome = outcome
                self._save()
                return

    def __len__(self) -> int:
        return len(self._entries)


# ── Convenience: module-level registry of all agent memory banks ──────────

_registry: dict[str, AgentMemory] = {}


def get_memory(agent_type: str, mem_dir: str = _DEFAULT_MEM_DIR) -> AgentMemory:
    """Return (cached) AgentMemory instance for the given agent type."""
    if agent_type not in _registry:
        _registry[agent_type] = AgentMemory(agent_type, mem_dir=mem_dir)
    return _registry[agent_type]
