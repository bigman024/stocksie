"""
models.py — Machine-learning models for stock-price prediction.

Provides three classifiers (Random Forest, Gradient Boosting, Logistic
Regression) plus a soft-voting ensemble.  Each predicts a *binary* target:
will the stock close higher N days from now?

Also includes a simple LSTM-style regression via scikit-learn's
MLPRegressor as a lightweight stand-in for deep learning (no TensorFlow /
PyTorch dependency required).
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── Optional boosting libraries (graceful fallback if not installed) ──
try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    logger.debug("XGBoost not installed — pip install xgboost for best performance.")

try:
    from lightgbm import LGBMClassifier
    _LIGHTGBM_AVAILABLE = True
except (ImportError, OSError):
    _LIGHTGBM_AVAILABLE = False
    logger.debug("LightGBM not available — pip install lightgbm (and libgomp1) for best performance.")

# Columns to exclude from the feature set
_META_COLS = {"Target", "Target_Return", "Open", "High", "Low", "Close", "Volume"}


# =====================================================================
#  Data preparation
# =====================================================================

def prepare_data(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Time-aware train/test split (no future leakage).

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    feature_cols = [c for c in df.columns if c not in _META_COLS]
    X = df[feature_cols]
    y = df["Target"]

    split_idx = int(len(df) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(
        "Train %d rows  |  Test %d rows  |  %d features",
        len(X_train), len(X_test), len(feature_cols),
    )
    return X_train, X_test, y_train, y_test, feature_cols


# =====================================================================
#  Model definitions
# =====================================================================

def _build_random_forest() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def _build_gradient_boosting() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=15,
            random_state=42,
        )),
    ])


def _build_logistic() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def _build_xgboost() -> Pipeline:
    """
    XGBoost classifier — typically the strongest single model on financial
    tabular data.  Shallow trees (max_depth=4) + heavy regularization prevent
    overfitting to noise in returns series.  Does not require StandardScaler
    but we include it for API consistency with other pipelines.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=5,
            reg_alpha=0.1,        # L1 — sparse feature selection
            reg_lambda=1.0,       # L2 — weight shrinkage
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )),
    ])


def _build_lightgbm() -> Pipeline:
    """
    LightGBM classifier — leaf-wise growth (vs. level-wise in XGBoost) gives
    it a slight edge on datasets with many features and correlated signals,
    which is common in financial ML feature matrices.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )),
    ])


def build_ensemble(fast: bool = False) -> VotingClassifier:
    """
    Soft-voting ensemble.  Uses XGBoost and LightGBM when available
    (install via: pip install xgboost lightgbm).

    fast=True: RF + LR only — skips slower boosting models for quicker
    inference in the screener and Overview real-time path.
    fast=False: full ensemble with GB, XGBoost, LightGBM when available.

    Weight rationale (López de Prado 2018 + empirical quant research):
      - XGBoost / LightGBM: weight 3 each — strongest single-model predictors
        on tabular financial data; handle missing values and non-linear
        interactions natively.
      - Gradient Boosting (sklearn): weight 2 — solid but slower and slightly
        weaker; provides some ensemble diversity.
      - Random Forest: weight 1 — high variance reducer; useful for stability.
      - Logistic Regression: weight 1 — linear baseline; keeps the ensemble
        from going fully nonlinear and provides well-calibrated extremes.
    """
    estimators = [
        ("rf", _build_random_forest()),
        ("lr", _build_logistic()),
    ]
    weights = [1, 1]

    if not fast:
        estimators.insert(1, ("gb", _build_gradient_boosting()))
        weights.insert(1, 2)

        if _XGBOOST_AVAILABLE:
            estimators.append(("xgb", _build_xgboost()))
            weights.append(3)
            logger.debug("XGBoost added to ensemble.")

        if _LIGHTGBM_AVAILABLE:
            estimators.append(("lgbm", _build_lightgbm()))
            weights.append(3)
            logger.debug("LightGBM added to ensemble.")

        if not _XGBOOST_AVAILABLE and not _LIGHTGBM_AVAILABLE:
            logger.warning(
                "Neither XGBoost nor LightGBM is installed. "
                "Run: pip install xgboost lightgbm  for significantly better predictions."
            )

    return VotingClassifier(
        estimators=estimators,
        voting="soft",
        weights=weights,
        n_jobs=-1,
    )


# =====================================================================
#  Training / evaluation
# =====================================================================

@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    predictions: np.ndarray
    probabilities: np.ndarray
    feature_importances: Optional[pd.Series] = None
    cv_scores: Optional[np.ndarray] = None


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: List[str],
    fast: bool = False,
) -> Dict[str, ModelResult]:
    """
    Train all models + ensemble, evaluate on test set, return results dict.

    fast=True: RF + LR only, no time-series CV — for real-time screener/Overview path.
    fast=False: full model set with 5-fold time-series CV.
    """
    if fast:
        models = {
            "Random Forest": _build_random_forest(),
            "Logistic Regression": _build_logistic(),
            "Ensemble (Voting)": build_ensemble(fast=True),
        }
    else:
        models = {
            "Random Forest": _build_random_forest(),
            "Gradient Boosting": _build_gradient_boosting(),
            "Logistic Regression": _build_logistic(),
            "Ensemble (Voting)": build_ensemble(),
        }

    results: Dict[str, ModelResult] = {}

    for name, model in models.items():
        logger.info("Training %-25s …", name)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        # Feature importances (if available)
        fi = _extract_importances(model, feature_names)

        # Time-series cross-validation — skip in fast mode (expensive: 5 splits × N models)
        if fast:
            cv = np.array([])
        else:
            tscv = TimeSeriesSplit(n_splits=5)
            cv = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy")

        result = ModelResult(
            name=name,
            accuracy=accuracy_score(y_test, preds),
            precision=precision_score(y_test, preds, zero_division=0),
            recall=recall_score(y_test, preds, zero_division=0),
            f1=f1_score(y_test, preds, zero_division=0),
            roc_auc=roc_auc_score(y_test, probs) if len(set(y_test)) > 1 else 0.0,
            predictions=preds,
            probabilities=probs,
            feature_importances=fi,
            cv_scores=cv,
        )
        results[name] = result
        if len(cv):
            logger.info(
                "  %-25s  Acc %.3f  F1 %.3f  AUC %.3f  CV %.3f±%.3f",
                name, result.accuracy, result.f1, result.roc_auc, cv.mean(), cv.std(),
            )
        else:
            logger.info(
                "  %-25s  Acc %.3f  F1 %.3f  AUC %.3f  (CV skipped)",
                name, result.accuracy, result.f1, result.roc_auc,
            )

    return results


def _extract_importances(model, feature_names: List[str]) -> Optional[pd.Series]:
    """
    Pull feature importances from the inner estimator.

    For VotingClassifier, averages across all tree-based members weighted by
    their voting weight so XGBoost/LightGBM (weight=3) contribute more than
    Random Forest (weight=1) to the aggregate importance ranking.
    """
    try:
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf")
        elif hasattr(model, "estimators_"):
            # VotingClassifier — weighted average importances from tree-based members
            imps = []
            vote_weights = getattr(model, "weights", None) or []
            for i, (name, est) in enumerate(model.estimators):
                inner = est.named_steps.get("clf") if hasattr(est, "named_steps") else est
                if hasattr(inner, "feature_importances_"):
                    w = float(vote_weights[i]) if vote_weights and i < len(vote_weights) else 1.0
                    imps.append((inner.feature_importances_, w))
            if imps:
                total_w = sum(w for _, w in imps)
                avg = sum(fi * w for fi, w in imps) / total_w
                return pd.Series(avg, index=feature_names).sort_values(ascending=False)
            return None
        else:
            clf = model

        if hasattr(clf, "feature_importances_"):
            return pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
        elif hasattr(clf, "coef_"):
            return pd.Series(np.abs(clf.coef_[0]), index=feature_names).sort_values(ascending=False)
    except Exception as exc:
        logger.debug("Could not extract importances: %s", exc)
    return None


# =====================================================================
#  Neural-net regression (lightweight "deep learning")
# =====================================================================

def train_mlp_regressor(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_ret: pd.Series,
    y_test_ret: pd.Series,
) -> Tuple[Pipeline, pd.DataFrame]:
    """
    Train an MLP regressor that predicts the *magnitude* of future returns.
    Returns the fitted pipeline and a DataFrame of predictions vs actuals.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train_ret)
    preds = pipe.predict(X_test)

    out = pd.DataFrame({
        "Actual_Return": y_test_ret.values,
        "Predicted_Return": preds,
    }, index=y_test_ret.index)
    return pipe, out


# =====================================================================
#  Prediction helper  (for new / live data)
# =====================================================================

def predict_next(
    model,
    latest_features: pd.DataFrame,
) -> Tuple[int, float]:
    """
    Predict direction and probability for the most recent feature row.

    Returns
    -------
    direction : int   (1 = bullish, 0 = bearish)
    confidence: float (probability of the predicted class)
    """
    row = latest_features.iloc[[-1]]
    direction = int(model.predict(row)[0])
    prob = model.predict_proba(row)[0]
    confidence = prob[direction]
    return direction, confidence


# =====================================================================
#  Persistence
# =====================================================================

def save_model(model, path: str) -> None:
    joblib.dump(model, path)
    logger.info("Model saved → %s", path)


def load_model(path: str):
    model = joblib.load(path)
    logger.info("Model loaded ← %s", path)
    return model
