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

    def chat_messages(self, system_prompt: str, messages: list) -> str:
        """Multi-turn chat. Default: flatten history to a single user message."""
        history = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in messages[:-1]
        )
        last = messages[-1]["content"] if messages else ""
        user_message = (f"{history}\nUser: {last}").strip() if history else last
        return self.chat(system_prompt, user_message)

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
        choices = response.choices
        if not choices:
            return "I wasn't able to generate a response. Please try again."
        return self._normalize(choices[0].message.content or "")


# ─── Anthropic ────────────────────────────────────────────────────────────

class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        return self.chat_messages(system_prompt, [{"role": "user", "content": user_message}])

    def chat_messages(self, system_prompt: str, messages: list) -> str:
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
            messages=messages,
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
    """Client for OpenRouter (OpenAI-compatible API with 200+ models).
    Auto-falls back to other free models on 429 rate limits."""

    def chat(self, system_prompt: str, user_message: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")

        key = self.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise ValueError("No OpenRouter API key. Enter it in the API Key field or set OPENROUTER_API_KEY.")
        logger.debug("OpenRouter request: model=%s key=%s…%s", self.model, key[:8], key[-4:])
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
            extra["max_tokens"] = 4096

        # Build model list: primary model first, then fallbacks for free models
        models_to_try = [self.model]
        if ":free" in self.model:
            models_to_try += [m for m in _FREE_FALLBACKS if m != self.model]

        last_exc = None
        for model in models_to_try:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    **extra,
                )
                choices = response.choices
                if not choices:
                    logger.warning("Model %s returned no choices, trying next fallback…", model)
                    continue
                return self._normalize(choices[0].message.content or "")
            except Exception as exc:
                last_exc = exc
                if "429" in str(exc) or "rate" in str(exc).lower():
                    logger.warning("Model %s rate-limited, trying next fallback…", model)
                    continue
                raise  # non-rate-limit errors fail immediately

        raise last_exc  # all models exhausted


# ─── Factory ──────────────────────────────────────────────────────────────

_PROVIDER_MAP = {
    "openai": (OpenAIClient, "OPENAI_API_KEY", "gpt-4o"),
    "anthropic": (AnthropicClient, "ANTHROPIC_API_KEY", "claude-sonnet-4-6"),
    "google": (GoogleClient, "GOOGLE_API_KEY", "gemini-2.5-flash"),
    "openrouter": (OpenRouterClient, "OPENROUTER_API_KEY", "anthropic/claude-sonnet-4.6"),
    "openrouter_free": (OpenRouterClient, "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
}

_QUICK_DEFAULTS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5-20251001",
    "google": "gemini-2.5-flash",
    "openrouter": "anthropic/claude-haiku-4.5",
    "openrouter_free": "meta-llama/llama-3.3-70b-instruct:free",
}

_DEEP_DEFAULTS = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-6",
    "google": "gemini-2.5-pro",
    "openrouter": "anthropic/claude-sonnet-4.6",
    "openrouter_free": "nousresearch/hermes-3-llama-3.1-405b:free",
}

# Fallback chain for free models (different providers to avoid shared rate limits)
_FREE_FALLBACKS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "openai/gpt-oss-120b:free",
    "google/gemma-4-31b-it:free",
]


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
