"""
kronos_integration.py — Integration of the Kronos foundation model for OHLCV forecasting.

Kronos is a pre-trained transformer foundation model for financial time-series
forecasting, trained on data from 45+ global exchanges.

Paper: "Kronos: A Foundation Model for the Language of Financial Markets"
       Accepted at AAAI 2026 (arXiv:2508.02739)
Source: https://github.com/shiyu-coder/Kronos

This module provides a lightweight wrapper that:
1. Downloads the Kronos model + tokenizer from HuggingFace on first use (auto-cached)
2. Accepts a pandas OHLCV DataFrame from the stock_predictor pipeline
3. Returns probabilistic OHLCV forecasts with configurable horizon

Dependencies (optional — installed separately from main requirements):
    pip install torch>=2.0.0 einops huggingface_hub safetensors

If torch is not installed, KronosForecaster raises ImportError with instructions.

Usage
-----
    from kronos_integration import KronosForecaster

    forecaster = KronosForecaster(model_size="mini")   # mini/small/base
    forecast_df = forecaster.predict(price_df, pred_len=10)
    print(forecast_df)  # DataFrame with predicted OHLCV columns
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Auto-add Kronos source to Python path if cloned alongside this project
_KRONOS_DIR = os.path.join(os.path.dirname(__file__), "Kronos")
if os.path.isdir(_KRONOS_DIR) and _KRONOS_DIR not in sys.path:
    sys.path.insert(0, _KRONOS_DIR)

# Model size → HuggingFace repo IDs (model, tokenizer)
_MODEL_REPOS = {
    "mini":  "NeoQuasar/Kronos-mini",
    "small": "NeoQuasar/Kronos-small",
    "base":  "NeoQuasar/Kronos-base",
}

_TOKENIZER_REPOS = {
    "mini":  "NeoQuasar/Kronos-Tokenizer-base",
    "small": "NeoQuasar/Kronos-Tokenizer-base",
    "base":  "NeoQuasar/Kronos-Tokenizer-base",
}

# Context lengths per model size
_CONTEXT_LENGTHS = {
    "mini": 2048,
    "small": 512,
    "base": 512,
}


def _require_torch():
    """Raise a helpful ImportError if torch is not installed."""
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "PyTorch is required for Kronos forecasting but is not installed.\n"
            "Install with: pip install torch>=2.0.0 einops huggingface_hub safetensors\n"
            "Note: torch is a large dependency (~3 GB); Kronos forecasting is optional."
        )


class KronosForecaster:
    """
    Wrapper around the Kronos foundation model for OHLCV forecasting.

    Parameters
    ----------
    model_size : "mini" | "small" | "base"
        mini  — 4.1M params, context 2048, fastest
        small — 24.7M params, context 512
        base  — 102.3M params, context 512, most accurate
    device     : "auto" | "cpu" | "cuda" | "mps"
    temperature: sampling temperature (higher = more random, default 1.0)
    top_p      : nucleus sampling threshold (default 0.9)
    sample_count: number of Monte Carlo paths to average (default 3)
    """

    def __init__(
        self,
        model_size: str = "mini",
        device: str = "auto",
        temperature: float = 1.0,
        top_p: float = 0.9,
        sample_count: int = 3,
    ) -> None:
        if model_size not in _MODEL_REPOS:
            raise ValueError(f"model_size must be one of {list(_MODEL_REPOS)}")
        self.model_size = model_size
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.sample_count = sample_count
        self._predictor = None  # lazy-loaded

    # ── Model loading ──────────────────────────────────────────────────

    def _load(self):
        """Download and cache the Kronos model + tokenizer (first call only)."""
        if self._predictor is not None:
            return

        torch = _require_torch()

        try:
            from model.kronos import Kronos, KronosTokenizer, KronosPredictor
        except ImportError:
            raise ImportError(
                "Kronos model source not found. To use Kronos forecasting, clone the "
                "Kronos repository alongside this project:\n"
                "  git clone https://github.com/shiyu-coder/Kronos.git\n"
                "Then add the Kronos directory to your PYTHONPATH."
            )

        model_repo = _MODEL_REPOS[self.model_size]
        tokenizer_repo = _TOKENIZER_REPOS[self.model_size]
        max_ctx = _CONTEXT_LENGTHS[self.model_size]

        logger.info("Loading Kronos tokenizer from %s ...", tokenizer_repo)
        tokenizer = KronosTokenizer.from_pretrained(tokenizer_repo)

        logger.info("Loading Kronos-%s model from %s ...", self.model_size, model_repo)
        model = Kronos.from_pretrained(model_repo)

        device = self._resolve_device(torch)
        self._predictor = KronosPredictor(model, tokenizer, device=device, max_context=max_ctx)
        logger.info("Kronos-%s loaded successfully on %s.", self.model_size, device)

    def _resolve_device(self, torch) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # ── Prediction ─────────────────────────────────────────────────────

    def predict(
        self,
        price_df: pd.DataFrame,
        pred_len: int = 10,
        context_len: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Forecast the next pred_len OHLCV bars using Kronos.

        Parameters
        ----------
        price_df    : DataFrame with columns [Open, High, Low, Close, Volume]
                      Index should be datetime. At least 60 rows required.
        pred_len    : number of future bars to forecast
        context_len : how many historical bars to use (None = model max)

        Returns
        -------
        DataFrame with shape (pred_len, 5) and columns matching price_df,
        indexed by future timestamps (business day frequency).
        """
        self._load()

        required_cols = ["Open", "High", "Low", "Close", "Volume"]
        available = [c for c in required_cols if c in price_df.columns]
        if len(available) < 4:
            raise ValueError(f"price_df must have at least Open/High/Low/Close columns. Got: {list(price_df.columns)}")

        df = price_df[available].copy()
        if "Volume" not in df.columns:
            df["Volume"] = 0.0

        # Reorder to OHLCV
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.columns = ["open", "high", "low", "close", "volume"]

        max_ctx = _CONTEXT_LENGTHS[self.model_size]
        if context_len is None:
            context_len = min(max_ctx, len(df))
        else:
            context_len = min(context_len, max_ctx, len(df))

        input_df = df.tail(context_len).copy()

        # Build timestamps as Series (Kronos uses .dt accessor)
        if pd.api.types.is_datetime64_any_dtype(input_df.index):
            x_timestamp = pd.Series(input_df.index).reset_index(drop=True)
        else:
            last_date = pd.Timestamp.now().normalize()
            x_timestamp = pd.Series(pd.bdate_range(end=last_date, periods=len(input_df), freq="B"))

        # Build future timestamps as Series
        y_ts = pd.bdate_range(start=x_timestamp.iloc[-1], periods=pred_len + 1, freq="B")[1:]
        y_timestamp = pd.Series(y_ts).reset_index(drop=True)

        logger.info(
            "Running Kronos-%s forecast: context=%d, horizon=%d, samples=%d",
            self.model_size, context_len, pred_len, self.sample_count,
        )

        try:
            forecast = self._predictor.predict(
                df=input_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=self.temperature,
                top_p=self.top_p,
                sample_count=self.sample_count,
                verbose=False,
            )
        except Exception as exc:
            logger.error("Kronos prediction failed: %s", exc)
            raise RuntimeError(f"Kronos forecast failed: {exc}") from exc

        # Rename columns back to title case
        forecast.columns = [c.title() if c != "amount" else c for c in forecast.columns]
        # Keep only OHLCV
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in forecast.columns]
        return forecast[keep]

    def predict_with_uncertainty(
        self,
        price_df: pd.DataFrame,
        pred_len: int = 10,
        n_paths: int = 10,
    ) -> dict:
        """
        Generate multiple forecast paths to quantify uncertainty.

        Returns
        -------
        dict with keys:
          - 'mean'   : mean forecast DataFrame (pred_len × 5)
          - 'std'    : std-dev across paths (pred_len × 5)
          - 'paths'  : list of n_paths DataFrames
          - 'lower'  : 10th percentile forecast
          - 'upper'  : 90th percentile forecast
        """
        paths = []
        original_samples = self.sample_count
        self.sample_count = 1  # one path at a time

        for _ in range(n_paths):
            try:
                path = self.predict(price_df, pred_len=pred_len)
                paths.append(path)
            except Exception:
                pass

        self.sample_count = original_samples

        if not paths:
            raise RuntimeError("All Kronos forecast paths failed.")

        values = np.stack([p.values for p in paths], axis=0)  # (n_paths, pred_len, 5)
        mean_df = paths[0].copy()
        mean_df.iloc[:] = values.mean(axis=0)

        std_df = paths[0].copy()
        std_df.iloc[:] = values.std(axis=0)

        lower_df = paths[0].copy()
        lower_df.iloc[:] = np.percentile(values, 10, axis=0)

        upper_df = paths[0].copy()
        upper_df.iloc[:] = np.percentile(values, 90, axis=0)

        return {
            "mean": mean_df,
            "std": std_df,
            "lower": lower_df,
            "upper": upper_df,
            "paths": paths,
            "n_paths": len(paths),
        }


# ── Utility: check Kronos availability ────────────────────────────────────

def is_kronos_available() -> bool:
    """Return True if the required Kronos dependencies are installed."""
    try:
        import torch  # noqa: F401
        import einops  # noqa: F401
        from huggingface_hub import hf_hub_download  # noqa: F401
        return True
    except ImportError:
        return False


def kronos_status() -> dict:
    """Return a status dict describing Kronos dependency state."""
    status: dict = {}
    for pkg in ["torch", "einops", "huggingface_hub", "safetensors"]:
        try:
            __import__(pkg)
            status[pkg] = "installed"
        except ImportError:
            status[pkg] = "missing"

    try:
        from model.kronos import KronosPredictor  # type: ignore  # noqa: F401
        status["kronos_source"] = "found"
    except ImportError:
        status["kronos_source"] = "missing — clone https://github.com/shiyu-coder/Kronos"

    status["available"] = all(v == "installed" for k, v in status.items() if k != "kronos_source")
    return status
