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


def build_ensemble() -> VotingClassifier:
    """Soft-voting ensemble of all three base models."""
    return VotingClassifier(
        estimators=[
            ("rf", _build_random_forest()),
            ("gb", _build_gradient_boosting()),
            ("lr", _build_logistic()),
        ],
        voting="soft",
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
) -> Dict[str, ModelResult]:
    """
    Train all models + ensemble, evaluate on test set, return results dict.
    """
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

        # Time-series cross-validation on training data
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
        logger.info(
            "  %-25s  Acc %.3f  F1 %.3f  AUC %.3f  CV %.3f±%.3f",
            name, result.accuracy, result.f1, result.roc_auc, cv.mean(), cv.std(),
        )

    return results


def _extract_importances(model, feature_names: List[str]) -> Optional[pd.Series]:
    """Try to pull feature importances from the inner estimator."""
    try:
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf")
        elif hasattr(model, "estimators_"):
            # VotingClassifier — average importances from tree-based members
            imps = []
            for _, est in model.estimators:
                inner = est.named_steps.get("clf") if hasattr(est, "named_steps") else est
                if hasattr(inner, "feature_importances_"):
                    imps.append(inner.feature_importances_)
            if imps:
                avg = np.mean(imps, axis=0)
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
