from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.fusion.fusion_model import FusionMetaLearner

# Numerical stability epsilon for logit calculation
EPSILON: float = 1e-12


def logit(p: np.ndarray | float, eps: float = EPSILON) -> np.ndarray:
    """Compute numerical-stable log-odds (logit) of probability p."""
    p_clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clipped / (1.0 - p_clipped))


def sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Compute standard logistic sigmoid."""
    z_arr = np.asarray(z, dtype=np.float64)
    # Clip to prevent overflow in exp
    z_clipped = np.clip(z_arr, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class BaseCalibrator(ABC):
    """Abstract base class for probability calibrators."""

    def __init__(self) -> None:
        self.is_fitted: bool = False

    @abstractmethod
    def fit(self, scores: np.ndarray | pd.Series, y_true: np.ndarray | pd.Series) -> BaseCalibrator:
        """Fit calibration mapping on training fold scores and ground truth binary labels."""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, scores: np.ndarray | pd.Series) -> np.ndarray:
        """Transform uncalibrated scores to calibrated probabilities."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist calibrator artifact to disk."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> BaseCalibrator:
        """Load calibrator artifact from disk."""
        raise NotImplementedError


class PlattCalibrator(BaseCalibrator):
    """
    Platt Scaling (Sigmoid Probability Calibration).

    Fits a univariate logistic sigmoid mapping on the logit (log-odds) of uncalibrated scores:
        P(y = 1 | s) = sigmoid(A * logit(s) + B)

    Properties:
    - Strictly monotonic continuous mapping: guarantees 100% preservation of rank ordering,
      PR-AUC, and ROC-AUC.
    - Accurately recalibrates probabilities to reflect true empirical base rate.
    """

    def __init__(self, use_logit: bool = True) -> None:
        super().__init__()
        self.use_logit = use_logit
        self.slope: float | None = None
        self.intercept: float | None = None
        self._model: LogisticRegression | None = None

    def fit(self, scores: np.ndarray | pd.Series, y_true: np.ndarray | pd.Series) -> PlattCalibrator:
        s_arr = np.asarray(scores, dtype=np.float64).ravel()
        y_arr = np.asarray(y_true, dtype=np.int8).ravel()

        if len(s_arr) != len(y_arr):
            raise ValueError(f"Scores length ({len(s_arr)}) != target length ({len(y_arr)})")

        x_feat = logit(s_arr) if self.use_logit else s_arr
        self._model = LogisticRegression(random_state=42, max_iter=1000)
        self._model.fit(x_feat.reshape(-1, 1), y_arr)

        self.slope = float(self._model.coef_[0][0])
        self.intercept = float(self._model.intercept_[0])
        self.is_fitted = True
        return self

    def predict_proba(self, scores: np.ndarray | pd.Series) -> np.ndarray:
        if not self.is_fitted or self.slope is None or self.intercept is None:
            raise RuntimeError("PlattCalibrator must be fitted before predict_proba().")

        s_arr = np.asarray(scores, dtype=np.float64).ravel()
        x_feat = logit(s_arr) if self.use_logit else s_arr
        z = self.slope * x_feat + self.intercept
        return sigmoid(z)

    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted PlattCalibrator.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "type": "PlattCalibrator",
                "use_logit": self.use_logit,
                "slope": self.slope,
                "intercept": self.intercept,
                "model": self._model,
            },
            save_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> PlattCalibrator:
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Calibrator not found at {load_path}")
        checkpoint = joblib.load(load_path)
        if checkpoint.get("type") != "PlattCalibrator":
            raise ValueError(f"Expected PlattCalibrator checkpoint, got {checkpoint.get('type')}")
        instance = cls(use_logit=checkpoint.get("use_logit", True))
        instance.slope = checkpoint["slope"]
        instance.intercept = checkpoint["intercept"]
        instance._model = checkpoint.get("model")
        instance.is_fitted = True
        return instance


class IsotonicCalibrator(BaseCalibrator):
    """
    Isotonic Regression Probability Calibration.

    Fits a non-parametric, piece-wise constant monotonic step function on uncalibrated scores:
        P(y = 1 | s) = m(s)
    where m(s) is non-decreasing and bounded in [0, 1].

    Properties:
    - Highly flexible non-parametric calibration: minimizes Brier score without parametric form assumptions.
    - Yields piece-wise constant step predictions; can introduce tied ranks in high-score regions.
    """

    def __init__(self, y_min: float = 0.0, y_max: float = 1.0) -> None:
        super().__init__()
        self.y_min = y_min
        self.y_max = y_max
        self._iso: IsotonicRegression | None = None

    def fit(self, scores: np.ndarray | pd.Series, y_true: np.ndarray | pd.Series) -> IsotonicCalibrator:
        s_arr = np.asarray(scores, dtype=np.float64).ravel()
        y_arr = np.asarray(y_true, dtype=np.int8).ravel()

        if len(s_arr) != len(y_arr):
            raise ValueError(f"Scores length ({len(s_arr)}) != target length ({len(y_arr)})")

        self._iso = IsotonicRegression(
            y_min=self.y_min,
            y_max=self.y_max,
            out_of_bounds="clip",
        )
        self._iso.fit(s_arr, y_arr)
        self.is_fitted = True
        return self

    def predict_proba(self, scores: np.ndarray | pd.Series) -> np.ndarray:
        if not self.is_fitted or self._iso is None:
            raise RuntimeError("IsotonicCalibrator must be fitted before predict_proba().")

        s_arr = np.asarray(scores, dtype=np.float64).ravel()
        calibrated = self._iso.predict(s_arr)
        return np.asarray(calibrated, dtype=np.float64)

    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted IsotonicCalibrator.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "type": "IsotonicCalibrator",
                "y_min": self.y_min,
                "y_max": self.y_max,
                "iso": self._iso,
            },
            save_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> IsotonicCalibrator:
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Calibrator not found at {load_path}")
        checkpoint = joblib.load(load_path)
        if checkpoint.get("type") != "IsotonicCalibrator":
            raise ValueError(f"Expected IsotonicCalibrator checkpoint, got {checkpoint.get('type')}")
        instance = cls(
            y_min=checkpoint.get("y_min", 0.0),
            y_max=checkpoint.get("y_max", 1.0),
        )
        instance._iso = checkpoint["iso"]
        instance.is_fitted = True
        return instance


class CalibratedFusionModel:
    """
    Unified end-to-end wrapper combining a trained FusionMetaLearner
    with a fitted probability calibrator (Platt or Isotonic).
    """

    def __init__(
        self,
        base_learner: FusionMetaLearner,
        calibrator: BaseCalibrator,
        calibrated_threshold: float = 0.5,
    ) -> None:
        self.base_learner = base_learner
        self.calibrator = calibrator
        self.calibrated_threshold = float(calibrated_threshold)

    def predict_raw_risk(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate uncalibrated raw risk score from FusionMetaLearner."""
        return self.base_learner.predict_proba(X)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate calibrated probability of fraud."""
        raw_risk = self.predict_raw_risk(X)
        return self.calibrator.predict_proba(raw_risk)

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Predict binary classification using the calibrated probability."""
        th = float(threshold if threshold is not None else self.calibrated_threshold)
        probs = self.predict_proba(X)
        return (probs >= th).astype(np.int8)

    def tune_threshold(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        metric: str = "f1",
        num_points: int = 999,
    ) -> tuple[float, float]:
        """Tune decision threshold on calibrated probabilities."""
        probs = self.predict_proba(X)
        y_arr = np.asarray(y, dtype=np.int8).ravel()

        thresholds = np.linspace(0.001, 0.999, num_points)
        best_th = 0.5
        best_score = -1.0

        for th in thresholds:
            preds = (probs >= th).astype(np.int8)
            if metric == "f1":
                score = f1_score(y_arr, preds, zero_division=0)
            elif metric == "precision":
                score = precision_score(y_arr, preds, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_arr, preds, zero_division=0)
            else:
                raise ValueError(f"Unsupported metric: {metric}")

            if score > best_score:
                best_score = float(score)
                best_th = float(th)

        self.calibrated_threshold = best_th
        return best_th, best_score

    def save(self, path: str | Path) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "base_learner": self.base_learner,
                "calibrator": self.calibrator,
                "calibrated_threshold": self.calibrated_threshold,
            },
            save_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> CalibratedFusionModel:
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Calibrated model not found at {load_path}")
        checkpoint = joblib.load(load_path)
        return cls(
            base_learner=checkpoint["base_learner"],
            calibrator=checkpoint["calibrator"],
            calibrated_threshold=checkpoint.get("calibrated_threshold", 0.5),
        )


def evaluate_calibration(
    y_true: np.ndarray | pd.Series,
    probabilities: np.ndarray | pd.Series,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Comprehensive evaluation of probability calibration quality.

    Computes:
    - Brier score (mean squared calibration error)
    - Log loss (cross-entropy)
    - Expected Calibration Error (ECE)
    - Maximum Calibration Error (MCE)
    - PR-AUC and ROC-AUC
    - Precision, Recall, F1 at threshold
    - Confusion Matrix
    - Reliability curve statistics
    """
    y_arr = np.asarray(y_true, dtype=np.int8).ravel()
    p_arr = np.asarray(probabilities, dtype=np.float64).ravel()
    p_safe = np.clip(p_arr, 1e-15, 1.0 - 1e-15)

    brier = float(brier_score_loss(y_arr, p_arr))
    ll = float(log_loss(y_arr, p_safe))
    pr_auc = float(average_precision_score(y_arr, p_arr))
    roc_auc = float(roc_auc_score(y_arr, p_arr))

    # Reliability Diagram & ECE
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    total_n = len(y_arr)
    reliability_bins = []

    for i in range(n_bins):
        b_low, b_high = bin_edges[i], bin_edges[i + 1]
        mask = (p_arr >= b_low) & (p_arr <= b_high if i == n_bins - 1 else p_arr < b_high)
        count = int(mask.sum())
        if count > 0:
            avg_pred = float(p_arr[mask].mean())
            emp_rate = float(y_arr[mask].mean())
            abs_err = float(abs(avg_pred - emp_rate))
            ece += (count / total_n) * abs_err
            mce = max(mce, abs_err)
            reliability_bins.append(
                {
                    "bin_range": f"[{b_low:.2f}, {b_high:.2f})",
                    "count": count,
                    "avg_pred": avg_pred,
                    "emp_rate": emp_rate,
                    "abs_error": abs_err,
                }
            )

    # Classification metrics at threshold
    preds = (p_arr >= threshold).astype(np.int8)
    prec = float(precision_score(y_arr, preds, zero_division=0))
    rec = float(recall_score(y_arr, preds, zero_division=0))
    f1 = float(f1_score(y_arr, preds, zero_division=0))

    cm = confusion_matrix(y_arr, preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0

    return {
        "brier_score": brier,
        "log_loss": ll,
        "ece": float(ece),
        "mce": float(mce),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "mean_predicted_probability": float(p_arr.mean()),
        "max_predicted_probability": float(p_arr.max()),
        "min_predicted_probability": float(p_arr.min()),
        "empirical_fraud_rate": float(y_arr.mean()),
        "threshold": float(threshold),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "reliability_bins": reliability_bins,
    }
