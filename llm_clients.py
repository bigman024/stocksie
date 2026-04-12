"""
llm_clients.py — Multi-LLM provider abstraction for trading agent analysis.

Supports OpenAI, Anthropic (Claude), and Google Gemini with a unified
chat interface.  All dependencies are optional — missing SDKs raise a
clear ImportError at call time, not at import time.

Usage
-----
    client = create_llm_client("openai", model="gpt-4o", api_key="sk-...")
    reply = client.chat("You are an analyst.", "Summarize AAPL fundamentals.")
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


# ─── Base ──────────────────────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """Minimal chat interface shared by all provider clients."""

    def __init__(self, model: str, api_key: Optional[str] = None, **kwargs):
        self.model = model
        self.api_key = api_key
        self.kwargs = kwargs

    @abstractmethod
    def chat(self, system_prompt: str, user_message: str) -> str:
        """Return the assistant's text response."""

    def _normalize(self, content) -> str:
        """Flatten typed-content blocks to plain text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif hasattr(block, "text"):
                    parts.append(block.text)
                elif isinstance(block, dict):
                    parts.append(block.get("text", ""))
            return " ".join(parts)
        return str(content)


# ─── OpenAI ───────────────────────────────────────────────────────────────

class OpenAIClient(BaseLLMClient):
    """Client for OpenAI GPT models."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
        client = OpenAI(api_key=key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            **{k: v for k, v in self.kwargs.items() if k in ("temperature", "max_tokens")},
        )
        return self._normalize(response.choices[0].message.content or "")


# ─── Anthropic ────────────────────────────────────────────────────────────

class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.kwargs.get("max_tokens", 4096),
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return self._normalize(msg.content)


# ─── Google Gemini ────────────────────────────────────────────────────────

class GoogleClient(BaseLLMClient):
    """Client for Google Gemini models."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. Run: pip install google-generativeai"
            )

        key = self.api_key or os.environ.get("GOOGLE_API_KEY", "")
        genai.configure(api_key=key)
        model = genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system_prompt,
        )
        response = model.generate_content(user_message)
        return self._normalize(response.text)


# ─── OpenRouter ──────────────────────────────────────────────────────────

class OpenRouterClient(BaseLLMClient):
    """Client for OpenRouter (OpenAI-compatible API with 200+ models)."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        key = self.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        client = OpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/IdoCohen560/stock_predictor",
                "X-Title": "Stock Predictor",
            },
        )
        extra = {k: v for k, v in self.kwargs.items() if k in ("temperature", "max_tokens")}
        if "max_tokens" not in extra:
            extra["max_tokens"] = 4096  # cap to avoid burning credits
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            **extra,
        )
        return self._normalize(response.choices[0].message.content or "")


# ─── Factory ──────────────────────────────────────────────────────────────

_PROVIDER_MAP = {
    "openai": (OpenAIClient, "OPENAI_API_KEY", "gpt-4o"),
    "anthropic": (AnthropicClient, "ANTHROPIC_API_KEY", "claude-sonnet-4-6"),
    "google": (GoogleClient, "GOOGLE_API_KEY", "gemini-2.5-flash"),
    "openrouter": (OpenRouterClient, "OPENROUTER_API_KEY", "anthropic/claude-sonnet-4.6"),
    "openrouter_free": (OpenRouterClient, "OPENROUTER_API_KEY", "google/gemma-4-31b-it:free"),
}

_QUICK_DEFAULTS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5-20251001",
    "google": "gemini-2.5-flash",
    "openrouter": "anthropic/claude-haiku-4.5",
    "openrouter_free": "google/gemma-4-31b-it:free",
}

_DEEP_DEFAULTS = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-6",
    "google": "gemini-2.5-pro",
    "openrouter": "anthropic/claude-sonnet-4.6",
    "openrouter_free": "nvidia/nemotron-3-super-120b-a12b:free",
}


def create_llm_client(
    provider: str = "openai",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    thinking: str = "quick",  # "quick" or "deep"
    **kwargs,
) -> BaseLLMClient:
    """
    Factory that returns the right LLM client for the given provider.

    Parameters
    ----------
    provider : "openai" | "anthropic" | "google" | "openrouter" | "openrouter_free"
    model    : explicit model ID (overrides thinking tier)
    api_key  : explicit key (falls back to env var)
    thinking : "quick" (fast/cheap) or "deep" (more capable)
    """
    provider = provider.lower().strip()
    if provider not in _PROVIDER_MAP:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(_PROVIDER_MAP)}")

    cls, env_var, _ = _PROVIDER_MAP[provider]

    if model is None:
        model = _DEEP_DEFAULTS[provider] if thinking == "deep" else _QUICK_DEFAULTS[provider]

    resolved_key = api_key or os.environ.get(env_var, "")
    if not resolved_key:
        raise ValueError(
            f"No API key for provider '{provider}'. "
            f"Set the {env_var} environment variable or pass api_key= to create_llm_client()."
        )

    logger.debug("Creating %s client — model=%s thinking=%s", provider, model, thinking)
    return cls(model=model, api_key=resolved_key, **kwargs)


def default_provider_from_env() -> str:
    """Return the first provider whose API key is set in env."""
    for provider, (_, env_var, _) in _PROVIDER_MAP.items():
        if os.environ.get(env_var):
            return provider
    return "openai"
