from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SequenceDataset:
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame | None = None


def build_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    user_ids: np.ndarray,
    sequence_length: int = 5,
    metadata: pd.DataFrame | None = None,
) -> SequenceDataset:
    """
    Build fixed-length causal sequences without crossing user boundaries.

    The sequence contains the previous `sequence_length` transactions.
    The target corresponds to the current transaction immediately after
    that historical window.

    Parameters
    ----------
    features:
        2D feature matrix ordered chronologically within each user.

    targets:
        Binary target for each transaction.

    user_ids:
        User/customer identifier for every transaction.

    sequence_length:
        Number of historical transactions in each sequence.

    metadata:
        Optional row-level metadata. When supplied, it must have the same
        number of rows as features. Metadata for the target transaction
        is returned alongside the generated sequences.
    """
    features = np.asarray(features)
    targets = np.asarray(targets)
    user_ids = np.asarray(user_ids)

    if features.ndim != 2:
        raise ValueError("features must be a 2D array.")

    if targets.ndim != 1:
        raise ValueError("targets must be a 1D array.")

    if user_ids.ndim != 1:
        raise ValueError("user_ids must be a 1D array.")

    if len(features) != len(targets):
        raise ValueError("features and targets must have the same length.")

    if len(features) != len(user_ids):
        raise ValueError("features and user_ids must have the same length.")

    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")

    if not np.isfinite(features).all():
        raise ValueError("features contain NaN or infinite values.")

    if not np.isin(targets, [0, 1]).all():
        raise ValueError("targets must contain only 0 and 1.")

    if metadata is not None:
        if len(metadata) != len(features):
            raise ValueError(
                "metadata must contain exactly one row per feature row."
            )

    sequences = []
    sequence_targets = []
    sequence_metadata = []

    start = 0

    while start < len(features):
        end = start + 1
        current_user = user_ids[start]

        while end < len(features) and user_ids[end] == current_user:
            end += 1

        user_features = features[start:end]
        user_targets = targets[start:end]

        for i in range(sequence_length, len(user_features)):
            sequences.append(user_features[i - sequence_length : i])
            sequence_targets.append(user_targets[i])

            if metadata is not None:
                sequence_metadata.append(metadata.iloc[start + i].to_dict())

        start = end

    if sequences:
        X = np.asarray(sequences, dtype=np.float32)
        y = np.asarray(sequence_targets, dtype=np.int64)
    else:
        X = np.empty(
            (0, sequence_length, features.shape[1]),
            dtype=np.float32,
        )
        y = np.empty((0,), dtype=np.int64)

    if metadata is not None:
        metadata_result = pd.DataFrame(sequence_metadata).reset_index(drop=True)
    else:
        metadata_result = None

    return SequenceDataset(
        X=X,
        y=y,
        metadata=metadata_result,
    )