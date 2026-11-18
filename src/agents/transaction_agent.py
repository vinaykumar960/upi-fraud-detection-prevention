from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


class TransactionAgent:
    """
    XGBoost-based transaction fraud detection agent.

    The agent evaluates transaction-level characteristics only.

    It intentionally excludes:
        - isFraud
        - isFlaggedFraud
        - PaySim balance fields
        - sender/receiver identifiers

    The model outputs a probability representing the likelihood
    that a transaction is fraudulent.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        early_stopping_rounds: int = 50,
    ) -> None:

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds

        self.model: XGBClassifier | None = None
        self.feature_columns: list[str] | None = None

    def _validate_features(
        self,
        X: pd.DataFrame,
    ) -> None:

        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "X must be a pandas DataFrame."
            )

        if X.empty:
            raise ValueError(
                "Feature DataFrame is empty."
            )

        if X.isna().any().any():
            raise ValueError(
                "Feature DataFrame contains missing values."
            )

        values = X.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Feature DataFrame contains non-finite values."
            )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_validation: pd.DataFrame | None = None,
        y_validation: pd.Series | np.ndarray | None = None,
    ) -> "TransactionAgent":

        self._validate_features(X_train)

        y_train = np.asarray(y_train)

        if len(X_train) != len(y_train):
            raise ValueError(
                "X_train and y_train must have the same number of rows."
            )

        if not np.isin(y_train, [0, 1]).all():
            raise ValueError(
                "y_train must contain only 0 and 1."
            )

        positive_count = int(y_train.sum())
        negative_count = int(len(y_train) - positive_count)

        if positive_count == 0:
            raise ValueError(
                "Training data contains no positive fraud examples."
            )

        scale_pos_weight = (
            negative_count / positive_count
        )

        self.feature_columns = list(
            X_train.columns
        )

        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=self.random_state,
            n_jobs=-1,
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            early_stopping_rounds=self.early_stopping_rounds,
        )

        fit_kwargs = {}

        if X_validation is not None:

            if y_validation is None:
                raise ValueError(
                    "y_validation is required when "
                    "X_validation is provided."
                )

            self._validate_features(
                X_validation
            )

            y_validation = np.asarray(
                y_validation
            )

            if len(X_validation) != len(
                y_validation
            ):
                raise ValueError(
                    "X_validation and y_validation "
                    "must have the same number of rows."
                )

            if not np.isin(
                y_validation,
                [0, 1],
            ).all():
                raise ValueError(
                    "y_validation must contain only 0 and 1."
                )

            if list(X_validation.columns) != self.feature_columns:
                raise ValueError(
                    "Training and validation feature columns "
                    "must match exactly."
                )

            fit_kwargs["eval_set"] = [
                (
                    X_train,
                    y_train,
                ),
                (
                    X_validation,
                    y_validation,
                ),
            ]

        self.model.fit(
            X_train,
            y_train,
            **fit_kwargs,
        )

        return self

    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:

        if self.model is None:
            raise RuntimeError(
                "Model has not been trained."
            )

        self._validate_features(X)

        if self.feature_columns is not None:
            if list(X.columns) != self.feature_columns:
                raise ValueError(
                    "Prediction feature columns do not match "
                    "the training feature columns."
                )

        probabilities = self.model.predict_proba(
            X
        )[:, 1]

        return probabilities

    def predict_risk(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Generate transaction_risk probabilities for input transactions.

        Returns a 1D NumPy array of probabilities representing transaction_risk.
        """
        return self.predict_proba(X)

    def predict(
        self,
        X: pd.DataFrame,
        threshold: float = 0.5,
    ) -> np.ndarray:

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "threshold must be between 0 and 1."
            )

        probabilities = self.predict_proba(
            X
        )

        return (
            probabilities >= threshold
        ).astype(np.int8)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        threshold: float = 0.5,
    ) -> dict:

        y = np.asarray(y)

        probabilities = self.predict_proba(
            X
        )

        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        return {
            "pr_auc": float(
                average_precision_score(
                    y,
                    probabilities,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y,
                    probabilities,
                )
            ),
            "precision": float(
                precision_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            "threshold": float(
                threshold
            ),
        }

    def save(
        self,
        file_path: str | Path,
    ) -> None:

        if self.model is None:
            raise RuntimeError(
                "Cannot save an untrained model."
            )

        path = Path(file_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        artifact = {
            "model": self.model,
            "feature_columns": self.feature_columns,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "random_state": self.random_state,
            "early_stopping_rounds": self.early_stopping_rounds,
        }

        joblib.dump(
            artifact,
            path,
        )

    @classmethod
    def load(
        cls,
        file_path: str | Path,
    ) -> "TransactionAgent":

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

        artifact = joblib.load(
            path
        )

        agent = cls(
            n_estimators=artifact[
                "n_estimators"
            ],
            max_depth=artifact[
                "max_depth"
            ],
            learning_rate=artifact[
                "learning_rate"
            ],
            subsample=artifact[
                "subsample"
            ],
            colsample_bytree=artifact[
                "colsample_bytree"
            ],
            random_state=artifact[
                "random_state"
            ],
            early_stopping_rounds=artifact[
                "early_stopping_rounds"
            ],
        )

        agent.model = artifact[
            "model"
        ]

        agent.feature_columns = artifact[
            "feature_columns"
        ]

        return agent