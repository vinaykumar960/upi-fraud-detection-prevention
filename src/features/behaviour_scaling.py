from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BehaviourFeatureScaler:
    """
    Standardize Behaviour Agent sequence features.

    The scaler is fitted only on training sequence timesteps and then
    reused unchanged for validation, test, and inference.
    """

    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "BehaviourFeatureScaler":
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 3:
            raise ValueError(
                "X must have shape "
                "(samples, sequence_length, features)."
            )

        if len(X) == 0:
            raise ValueError(
                "Cannot fit scaler on an empty dataset."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "X contains NaN or infinite values."
            )

        # Flatten samples and timesteps.
        # Each feature column is therefore standardized independently.
        flattened = X.reshape(-1, X.shape[-1])

        self.mean_ = flattened.mean(axis=0)

        self.scale_ = flattened.std(axis=0)

        # Constant features must not cause division by zero.
        self.scale_[self.scale_ == 0] = 1.0

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError(
                "Scaler must be fitted before transform."
            )

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 3:
            raise ValueError(
                "X must have shape "
                "(samples, sequence_length, features)."
            )

        if X.shape[-1] != len(self.mean_):
            raise ValueError(
                "Feature count does not match fitted scaler."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "X contains NaN or infinite values."
            )

        transformed = (
            X - self.mean_
        ) / self.scale_

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Scaled features contain NaN or infinite values."
            )

        return transformed.astype(
            np.float32
        )

    def fit_transform(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        self.fit(X)

        return self.transform(X)