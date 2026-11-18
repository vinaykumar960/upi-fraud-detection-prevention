from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class DeviceMetrics:
    """Evaluation metrics for the Device & Context Agent."""

    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float


# ---------------------------------------------------------------------------
# Device & Context Agent
# ---------------------------------------------------------------------------


class DeviceContextAgent:
    """
    Device & Context Fraud Detection Agent.

    Combines:

    1. XGBoost
       Supervised fraud classification.

    2. Isolation Forest
       Unsupervised contextual anomaly detection.

    Final device risk:

        device_risk =
            (1 - anomaly_weight) * xgb_probability
            + anomaly_weight * anomaly_probability
    """

    def __init__(
        self,
        xgb_model: XGBClassifier | None = None,
        isolation_model: IsolationForest | None = None,
        anomaly_weight: float = 0.30,
        device: str = "cpu",
    ) -> None:

        if not 0.0 <= anomaly_weight <= 1.0:
            raise ValueError(
                "anomaly_weight must be between 0 and 1."
            )

        self.xgb_model = xgb_model
        self.isolation_model = isolation_model

        self.anomaly_weight = anomaly_weight
        self.device = device

        self.validation_threshold = 0.5

        self.anomaly_min_: float | None = None
        self.anomaly_max_: float | None = None

        self.feature_names: list[str] = []

    # -----------------------------------------------------------------------
    # Model construction
    # -----------------------------------------------------------------------

    @staticmethod
    def _build_xgb_model(
        y_train: pd.Series | np.ndarray,
        random_state: int = 42,
    ) -> XGBClassifier:
        """Create the XGBoost classifier."""

        y_array = np.asarray(
            y_train
        )

        positives = int(
            np.sum(y_array == 1)
        )

        negatives = int(
            np.sum(y_array == 0)
        )

        if positives == 0:
            raise ValueError(
                "Training data contains no positive samples."
            )

        if negatives == 0:
            raise ValueError(
                "Training data contains no negative samples."
            )

        scale_pos_weight = (
            negatives / positives
        )

        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.0,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )

    @staticmethod
    def _build_isolation_model(
        random_state: int = 42,
    ) -> IsolationForest:
        """Create the Isolation Forest anomaly detector."""

        return IsolationForest(
            n_estimators=300,
            contamination="auto",
            max_samples="auto",
            max_features=1.0,
            random_state=random_state,
            n_jobs=-1,
        )

    # -----------------------------------------------------------------------
    # Fit
    # -----------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_validation: pd.DataFrame | None = None,
        y_validation: pd.Series | np.ndarray | None = None,
        random_state: int = 42,
    ) -> "DeviceContextAgent":
        """
        Train the Device & Context Agent.

        If validation data is supplied, XGBoost uses early stopping.

        If validation data is not supplied, XGBoost trains normally
        without early stopping.
        """

        if not isinstance(
            X_train,
            pd.DataFrame,
        ):
            raise TypeError(
                "X_train must be a pandas DataFrame."
            )

        y_train = np.asarray(
            y_train
        ).astype(int)

        if len(X_train) != len(y_train):
            raise ValueError(
                "X_train and y_train must have "
                "the same number of rows."
            )

        if not set(
            np.unique(y_train)
        ).issubset({0, 1}):
            raise ValueError(
                "y_train must contain only 0 and 1."
            )

        if not np.isfinite(
            X_train.to_numpy(
                dtype=float
            )
        ).all():
            raise ValueError(
                "X_train contains non-finite values."
            )

        # Freeze the training feature schema.
        self.feature_names = list(
            X_train.columns
        )

        X_train_np = X_train.to_numpy(
            dtype=np.float32
        )

        # -------------------------------------------------------------------
        # Validation handling
        # -------------------------------------------------------------------

        use_validation = (
            X_validation is not None
            and y_validation is not None
        )

        if (
            X_validation is not None
            and y_validation is None
        ):
            raise ValueError(
                "y_validation must be provided "
                "when X_validation is provided."
            )

        if (
            X_validation is None
            and y_validation is not None
        ):
            raise ValueError(
                "X_validation must be provided "
                "when y_validation is provided."
            )

        if use_validation:

            X_validation = (
                self._validate_feature_frame(
                    X_validation
                )
            )

            y_validation = np.asarray(
                y_validation
            ).astype(int)

            if len(X_validation) != len(
                y_validation
            ):
                raise ValueError(
                    "X_validation and y_validation "
                    "must have the same number of rows."
                )

            if not set(
                np.unique(y_validation)
            ).issubset({0, 1}):
                raise ValueError(
                    "y_validation must contain "
                    "only 0 and 1."
                )

            # Early stopping is useful only when the validation set
            # contains both classes.
            validation_has_both_classes = (
                len(
                    np.unique(
                        y_validation
                    )
                )
                == 2
            )

        else:
            validation_has_both_classes = False

        # -------------------------------------------------------------------
        # XGBoost
        # -------------------------------------------------------------------

        self.xgb_model = (
            self._build_xgb_model(
                y_train=y_train,
                random_state=random_state,
            )
        )

        if (
            use_validation
            and validation_has_both_classes
        ):

            self.xgb_model.set_params(
                early_stopping_rounds=50
            )

            self.xgb_model.fit(
                X_train_np,
                y_train,
                eval_set=[
                    (
                        X_validation.to_numpy(
                            dtype=np.float32
                        ),
                        y_validation,
                    )
                ],
                verbose=False,
            )

        else:

            # No validation set or validation set without both classes.
            self.xgb_model.fit(
                X_train_np,
                y_train,
                verbose=False,
            )

        # -------------------------------------------------------------------
        # Isolation Forest
        # -------------------------------------------------------------------

        self.isolation_model = (
            self._build_isolation_model(
                random_state=random_state
            )
        )

        self.isolation_model.fit(
            X_train_np
        )

        # -------------------------------------------------------------------
        # Learn anomaly-score normalization
        # using TRAINING DATA ONLY.
        # -------------------------------------------------------------------

        raw_train_anomaly = (
            self._raw_anomaly_score(
                X_train
            )
        )

        self.anomaly_min_ = float(
            raw_train_anomaly.min()
        )

        self.anomaly_max_ = float(
            raw_train_anomaly.max()
        )

        if (
            self.anomaly_max_
            <= self.anomaly_min_
        ):
            self.anomaly_max_ = (
                self.anomaly_min_ + 1.0
            )

        # -------------------------------------------------------------------
        # Validation threshold tuning
        # -------------------------------------------------------------------

        if (
            use_validation
            and validation_has_both_classes
        ):

            validation_risk = (
                self.predict_proba(
                    X_validation
                )
            )

            self.validation_threshold = (
                self._find_best_threshold(
                    y_validation,
                    validation_risk,
                )
            )

        else:

            self.validation_threshold = 0.5

        return self

    # -----------------------------------------------------------------------
    # Feature validation
    # -----------------------------------------------------------------------

    def _validate_feature_frame(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Ensure the feature schema matches training."""

        if not isinstance(
            X,
            pd.DataFrame,
        ):
            raise TypeError(
                "Feature matrix must be a pandas DataFrame."
            )

        missing = [
            column
            for column in self.feature_names
            if column not in X.columns
        ]

        extra = [
            column
            for column in X.columns
            if column not in self.feature_names
        ]

        if missing:
            raise ValueError(
                "Missing feature columns: "
                f"{missing}"
            )

        if extra:
            raise ValueError(
                "Unexpected feature columns: "
                f"{extra}"
            )

        X = X[
            self.feature_names
        ].copy()

        if not np.isfinite(
            X.to_numpy(
                dtype=float
            )
        ).all():
            raise ValueError(
                "Feature matrix contains "
                "non-finite values."
            )

        return X

    # -----------------------------------------------------------------------
    # XGBoost probability
    # -----------------------------------------------------------------------

    def _xgb_probability(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """Return supervised XGBoost fraud probability."""

        if self.xgb_model is None:
            raise RuntimeError(
                "XGBoost model has not been fitted."
            )

        X = self._validate_feature_frame(
            X
        )

        return self.xgb_model.predict_proba(
            X.to_numpy(
                dtype=np.float32
            )
        )[:, 1]

    # -----------------------------------------------------------------------
    # Isolation Forest
    # -----------------------------------------------------------------------

    def _raw_anomaly_score(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Generate raw anomaly scores.

        IsolationForest decision_function:

            larger  = more normal
            smaller = more anomalous

        We invert it so:

            larger = more anomalous
        """

        if self.isolation_model is None:
            raise RuntimeError(
                "Isolation Forest has not been fitted."
            )

        X = self._validate_feature_frame(
            X
        )

        normality = (
            self.isolation_model.decision_function(
                X.to_numpy(
                    dtype=np.float32
                )
            )
        )

        return -normality

    def _anomaly_probability(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """Normalize anomaly score into approximately [0, 1]."""

        if (
            self.anomaly_min_ is None
            or self.anomaly_max_ is None
        ):
            raise RuntimeError(
                "Anomaly normalization parameters "
                "are unavailable."
            )

        raw = self._raw_anomaly_score(
            X
        )

        normalized = (
            raw - self.anomaly_min_
        ) / (
            self.anomaly_max_
            - self.anomaly_min_
        )

        return np.clip(
            normalized,
            0.0,
            1.0,
        )

    # -----------------------------------------------------------------------
    # Final risk
    # -----------------------------------------------------------------------

    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Generate final Device & Context risk.

        device_risk =
            0.70 * XGBoost probability
            + 0.30 * anomaly probability

        by default.
        """

        xgb_probability = (
            self._xgb_probability(X)
        )

        anomaly_probability = (
            self._anomaly_probability(X)
        )

        device_risk = (
            (1.0 - self.anomaly_weight)
            * xgb_probability
            + self.anomaly_weight
            * anomaly_probability
        )

        return np.clip(
            device_risk,
            0.0,
            1.0,
        )

    # -----------------------------------------------------------------------
    # Binary prediction
    # -----------------------------------------------------------------------

    def predict(
        self,
        X: pd.DataFrame,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Generate binary fraud predictions."""

        if threshold is None:
            threshold = (
                self.validation_threshold
            )

        probabilities = (
            self.predict_proba(X)
        )

        return (
            probabilities >= threshold
        ).astype(int)

    # -----------------------------------------------------------------------
    # Component scores
    # -----------------------------------------------------------------------

    def predict_components(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return XGBoost, anomaly and final device risk."""

        xgb_probability = (
            self._xgb_probability(X)
        )

        anomaly_probability = (
            self._anomaly_probability(X)
        )

        device_risk = (
            (1.0 - self.anomaly_weight)
            * xgb_probability
            + self.anomaly_weight
            * anomaly_probability
        )

        return pd.DataFrame(
            {
                "xgb_fraud_probability":
                    xgb_probability,
                "isolation_anomaly_score":
                    anomaly_probability,
                "device_risk":
                    np.clip(
                        device_risk,
                        0.0,
                        1.0,
                    ),
            },
            index=X.index,
        )

    # -----------------------------------------------------------------------
    # Threshold tuning
    # -----------------------------------------------------------------------

    @staticmethod
    def _find_best_threshold(
        y_true: pd.Series | np.ndarray,
        probabilities: np.ndarray,
    ) -> float:
        """Find the threshold giving the best validation F1."""

        y_true = np.asarray(
            y_true
        ).astype(int)

        if len(
            np.unique(y_true)
        ) < 2:
            return 0.5

        best_threshold = 0.5
        best_f1 = -1.0

        for threshold in np.arange(
            0.05,
            0.96,
            0.05,
        ):

            predictions = (
                probabilities >= threshold
            ).astype(int)

            score = f1_score(
                y_true,
                predictions,
                zero_division=0,
            )

            if score > best_f1:
                best_f1 = score
                best_threshold = float(
                    threshold
                )

        return best_threshold

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        threshold: float | None = None,
    ) -> tuple[
        DeviceMetrics,
        np.ndarray,
    ]:
        """Evaluate the Device & Context Agent."""

        y = np.asarray(
            y
        ).astype(int)

        if len(
            np.unique(y)
        ) < 2:
            raise ValueError(
                "Evaluation data must contain "
                "both positive and negative samples."
            )

        probabilities = (
            self.predict_proba(X)
        )

        if threshold is None:
            threshold = (
                self.validation_threshold
            )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = DeviceMetrics(
            pr_auc=float(
                average_precision_score(
                    y,
                    probabilities,
                )
            ),
            roc_auc=float(
                roc_auc_score(
                    y,
                    probabilities,
                )
            ),
            precision=float(
                precision_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            recall=float(
                recall_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            f1=float(
                f1_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
        )

        return (
            metrics,
            probabilities,
        )

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------

    def save(
        self,
        path: str | Path,
    ) -> None:
        """Save the complete Device & Context Agent."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        artifact = {
            "xgb_model":
                self.xgb_model,
            "isolation_model":
                self.isolation_model,
            "anomaly_weight":
                self.anomaly_weight,
            "validation_threshold":
                self.validation_threshold,
            "anomaly_min":
                self.anomaly_min_,
            "anomaly_max":
                self.anomaly_max_,
            "feature_names":
                self.feature_names,
        }

        joblib.dump(
            artifact,
            path,
        )

    # -----------------------------------------------------------------------
    # Load
    # -----------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "DeviceContextAgent":
        """Load a saved Device & Context Agent."""

        artifact = joblib.load(
            path
        )

        agent = cls(
            xgb_model=artifact[
                "xgb_model"
            ],
            isolation_model=artifact[
                "isolation_model"
            ],
            anomaly_weight=artifact[
                "anomaly_weight"
            ],
        )

        agent.validation_threshold = (
            artifact[
                "validation_threshold"
            ]
        )

        agent.anomaly_min_ = (
            artifact[
                "anomaly_min"
            ]
        )

        agent.anomaly_max_ = (
            artifact[
                "anomaly_max"
            ]
        )

        agent.feature_names = (
            artifact[
                "feature_names"
            ]
        )

        return agent