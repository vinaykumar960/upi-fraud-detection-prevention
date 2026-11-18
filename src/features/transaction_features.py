from __future__ import annotations

import numpy as np
import pandas as pd


TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]


TRANSACTION_FEATURE_COLUMNS = [
    "step",
    "amount",
    "log_amount",
    "hour_of_day",
    "day",
    "hour_sin",
    "hour_cos",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


EXCLUDED_COLUMNS = [
    "isFraud",
    "isFlaggedFraud",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "nameOrig",
    "nameDest",
]


def create_transaction_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create leakage-controlled features for the Transaction Agent.

    Only transaction-level information available at transaction
    time is used.

    Explicitly excluded:
        - fraud labels
        - PaySim balance fields
        - account identifiers
    """

    required_columns = [
        "step",
        "type",
        "amount",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required transaction columns: "
            + ", ".join(missing)
        )

    features = pd.DataFrame(index=df.index)

    # ---------------------------------------------------------
    # Time features
    # ---------------------------------------------------------

    # PaySim 'step' represents an hourly simulation step.
    features["step"] = df["step"].astype(np.int32)

    features["hour_of_day"] = (
        features["step"] % 24
    ).astype(np.int8)

    features["day"] = (
        features["step"] // 24
    ).astype(np.int16)

    # Cyclic representation of hour-of-day.
    features["hour_sin"] = np.sin(
        2 * np.pi * features["hour_of_day"] / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * features["hour_of_day"] / 24
    )

    # ---------------------------------------------------------
    # Amount features
    # ---------------------------------------------------------

    features["amount"] = df["amount"].astype(np.float32)

    # log1p is safe for zero-valued transactions.
    features["log_amount"] = np.log1p(
        features["amount"]
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Transaction type
    # ---------------------------------------------------------

    transaction_type = pd.Categorical(
        df["type"],
        categories=TRANSACTION_TYPES,
    )

    type_encoded = pd.get_dummies(
    transaction_type,
    prefix="type",
    dtype=np.int8,
)

# Preserve the original dataframe index so that
# concatenation does not introduce NaN values.
    type_encoded.index = df.index

    features = pd.concat(
        [
            features,
            type_encoded,
        ],
        axis=1,
    )

    # Ensure every expected transaction-type column exists.
    for transaction_type_name in TRANSACTION_TYPES:

        column = f"type_{transaction_type_name}"

        if column not in features.columns:
            features[column] = np.int8(0)

    # Keep deterministic feature order.
    features = features[
        TRANSACTION_FEATURE_COLUMNS
    ]

    # Final validation.
    if features.isna().any().any():
        raise ValueError(
            "Transaction feature generation produced NaN values."
        )

    if not np.isfinite(
        features.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Transaction feature generation produced "
            "infinite values."
        )

    return features


def get_transaction_feature_columns() -> list[str]:
    """
    Return the exact feature contract used by the Transaction Agent.
    """
    return TRANSACTION_FEATURE_COLUMNS.copy()


def get_excluded_transaction_columns() -> list[str]:
    """
    Return columns explicitly excluded from the Transaction Agent.
    """
    return EXCLUDED_COLUMNS.copy()


def create_transaction_target(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Extract the PaySim fraud target.

    The target is kept separate from the feature matrix.
    """

    if "isFraud" not in df.columns:
        raise ValueError(
            "PaySim fraud target 'isFraud' is missing."
        )

    target = df["isFraud"].astype(np.int8)

    if not target.isin([0, 1]).all():
        raise ValueError(
            "Transaction target must contain only 0/1 values."
        )

    return target