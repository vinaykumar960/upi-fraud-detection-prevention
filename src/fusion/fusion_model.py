from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Canonical 4 input risk features for Fusion Meta-Learner
FUSION_INPUT_FEATURES: list[str] = [
    "transaction_risk",
    "behaviour_risk",
    "device_risk",
    "network_risk",
]

# Raw PaySim and identifier features strictly forbidden as input features
FORBIDDEN_RAW_FEATURES: set[str] = {
    "step",
    "nameOrig",
    "nameDest",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
    "type",
}


class FusionMetaLearner:
    """
    Fusion Meta-Learner baseline for combining risk scores from:
    1. Transaction Agent (transaction_risk)
    2. Behaviour Agent (behaviour_risk)
    3. Device & Context Agent (device_risk)
    4. Network Agent (network_risk)

    Uses regularized Logistic Regression with balanced class weights to provide
    an interpretable, high-performing ensemble baseline for UPI fraud detection.
    """

    def __init__(
        self,
        C: float = 0.1,
        penalty: str = "l2",
        solver: str = "lbfgs",
        class_weight: str | dict | None = "balanced",
        max_iter: int = 1000,
        random_state: int = 42,
        threshold: float = 0.5,
    ) -> None:
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        self.threshold = float(threshold)

        self.feature_names = list(FUSION_INPUT_FEATURES)
        self.is_fitted: bool = False

        model_kwargs: dict[str, Any] = {
            "C": self.C,
            "solver": self.solver,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
        }
        if self.penalty not in ("l2", None):
            model_kwargs["penalty"] = self.penalty

        self.model = LogisticRegression(**model_kwargs)

    def _extract_and_validate_features(
        self,
        X: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """
        Validate and extract exactly the 4 required risk features.

        Strictly rejects inputs missing any of the 4 features, and ensures
        raw PaySim features or non-risk identifiers are never used in model
        computation.
        """
        if isinstance(X, pd.DataFrame):
            missing = [f for f in self.feature_names if f not in X.columns]
            if missing:
                raise ValueError(
                    f"Missing required fusion risk features: {missing}. "
                    f"Expected: {self.feature_names}"
                )
            # Select strictly the 4 canonical risk features
            X_selected = X[self.feature_names].to_numpy(dtype=np.float64, copy=True)
        elif isinstance(X, np.ndarray):
            if X.ndim != 2 or X.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"Expected input array with shape (N, {len(self.feature_names)}), "
                    f"got shape {X.shape}"
                )
            X_selected = np.asarray(X, dtype=np.float64)
        else:
            raise TypeError(
                f"Expected pandas DataFrame or numpy array, got {type(X).__name__}"
            )

        if np.isnan(X_selected).any():
            raise ValueError("Input features contain NaN values.")
        if np.isinf(X_selected).any():
            raise ValueError("Input features contain infinite values.")

        return X_selected

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> FusionMetaLearner:
        """
        Fit the Fusion Meta-Learner on the 4 agent risk scores.
        """
        X_arr = self._extract_and_validate_features(X)
        y_arr = np.asarray(y, dtype=np.int8).ravel()

        if len(X_arr) != len(y_arr):
            raise ValueError(
                f"Feature rows ({len(X_arr)}) do not match target length ({len(y_arr)})."
            )

        unique_classes = np.unique(y_arr)
        if not set(unique_classes).issubset({0, 1}):
            raise ValueError(
                f"Binary target expected with values {{0, 1}}, got {unique_classes.tolist()}"
            )

        self.model.fit(X_arr, y_arr)
        self.is_fitted = True
        return self

    def predict_proba(
        self,
        X: pd.DataFrame | np.ndarray,
    ) -> np.ndarray:
        """
        Predict fraud risk probability (1D float array) for class 1.
        """
        if not self.is_fitted:
            raise RuntimeError("FusionMetaLearner must be fitted before predict_proba().")

        X_arr = self._extract_and_validate_features(X)
        probabilities = self.model.predict_proba(X_arr)[:, 1]
        return np.asarray(probabilities, dtype=np.float64)

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        """
        Predict binary fraud labels using the specified or default threshold.
        """
        th = float(threshold if threshold is not None else self.threshold)
        probabilities = self.predict_proba(X)
        return (probabilities >= th).astype(np.int8)

    def tune_threshold(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        metric: str = "f1",
        num_points: int = 99,
    ) -> tuple[float, float]:
        """
        Tune decision threshold using training/validation fold to optimize F1.
        """
        probabilities = self.predict_proba(X)
        y_true = np.asarray(y, dtype=np.int8).ravel()

        thresholds = np.linspace(0.01, 0.99, num_points)
        best_threshold = 0.5
        best_score = -1.0

        for th in thresholds:
            preds = (probabilities >= th).astype(np.int8)
            if metric == "f1":
                score = f1_score(y_true, preds, zero_division=0)
            elif metric == "precision":
                score = precision_score(y_true, preds, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_true, preds, zero_division=0)
            else:
                raise ValueError(f"Unsupported metric for threshold tuning: {metric}")

            if score > best_score:
                best_score = float(score)
                best_threshold = float(th)

        self.threshold = best_threshold
        return best_threshold, best_score

    def evaluate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """
        Comprehensive evaluation of the Fusion Meta-Learner.

        Computes:
        - PR-AUC (primary metric)
        - ROC-AUC
        - Precision, Recall, F1
        - Confusion Matrix (tn, fp, fn, tp)
        - Probability distribution statistics (min, max, mean, std, percentiles)
        - Inference latency and throughput
        """
        y_true = np.asarray(y, dtype=np.int8).ravel()
        th = float(threshold if threshold is not None else self.threshold)

        # Measure wall-clock inference time
        t0 = time.perf_counter()
        probabilities = self.predict_proba(X)
        inference_time_seconds = time.perf_counter() - t0

        predictions = (probabilities >= th).astype(np.int8)

        pr_auc = float(average_precision_score(y_true, probabilities))
        roc_auc = float(roc_auc_score(y_true, probabilities))
        prec = float(precision_score(y_true, predictions, zero_division=0))
        rec = float(recall_score(y_true, predictions, zero_division=0))
        f1 = float(f1_score(y_true, predictions, zero_division=0))

        cm = confusion_matrix(y_true, predictions)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            # Degenerate case fallback
            tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0

        num_rows = len(y_true)
        rows_per_second = float(num_rows / max(inference_time_seconds, 1e-9))
        latency_per_row_ms = float((inference_time_seconds / max(num_rows, 1)) * 1000.0)

        prob_dist = {
            "min": float(np.min(probabilities)),
            "max": float(np.max(probabilities)),
            "mean": float(np.mean(probabilities)),
            "std": float(np.std(probabilities)),
            "p10": float(np.percentile(probabilities, 10)),
            "p25": float(np.percentile(probabilities, 25)),
            "p50": float(np.percentile(probabilities, 50)),
            "p75": float(np.percentile(probabilities, 75)),
            "p90": float(np.percentile(probabilities, 90)),
            "p99": float(np.percentile(probabilities, 99)),
        }

        coefficients = self.get_coefficients()

        return {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "threshold": th,
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
            "probability_distribution": prob_dist,
            "inference_time": {
                "total_seconds": float(inference_time_seconds),
                "rows_per_second": rows_per_second,
                "latency_per_row_ms": latency_per_row_ms,
            },
            "rows": int(num_rows),
            "fraud_count": int(np.sum(y_true)),
            "fraud_rate": float(np.mean(y_true)),
            "coefficients": coefficients,
        }

    def get_coefficients(self) -> dict[str, float]:
        """
        Return the model coefficients for interpretability.
        """
        if not self.is_fitted:
            raise RuntimeError("FusionMetaLearner must be fitted before get_coefficients().")

        coefs = {
            feat: float(coef)
            for feat, coef in zip(self.feature_names, self.model.coef_[0])
        }
        coefs["intercept"] = float(self.model.intercept_[0])
        return coefs

    def save(self, path: str | Path) -> None:
        """
        Persist the trained FusionMetaLearner model to disk.
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted FusionMetaLearner.")

        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model": self.model,
            "feature_names": self.feature_names,
            "threshold": self.threshold,
            "C": self.C,
            "penalty": self.penalty,
            "solver": self.solver,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
        }
        joblib.dump(checkpoint, save_path)

    @classmethod
    def load(cls, path: str | Path) -> FusionMetaLearner:
        """
        Load a saved FusionMetaLearner model from disk.
        """
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Fusion model not found at {load_path}")

        checkpoint = joblib.load(load_path)
        instance = cls(
            C=checkpoint.get("C", 0.1),
            penalty=checkpoint.get("penalty", "l2"),
            solver=checkpoint.get("solver", "lbfgs"),
            class_weight=checkpoint.get("class_weight", "balanced"),
            max_iter=checkpoint.get("max_iter", 1000),
            random_state=checkpoint.get("random_state", 42),
            threshold=checkpoint.get("threshold", 0.5),
        )
        instance.model = checkpoint["model"]
        instance.feature_names = checkpoint.get("feature_names", list(FUSION_INPUT_FEATURES))
        instance.is_fitted = True
        return instance
