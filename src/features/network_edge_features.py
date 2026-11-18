from __future__ import annotations

import numpy as np
import pandas as pd


NETWORK_EDGE_FEATURE_COLUMNS = [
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


NETWORK_TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]


def validate_network_edge_dataframe(df: pd.DataFrame) -> None:
    """Validate data required to construct Network Agent edge features."""

    required = {
        "step",
        "type",
        "amount",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            "Missing Network edge feature columns: "
            f"{sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            "Network edge feature dataframe cannot be empty."
        )

    if df["step"].isna().any():
        raise ValueError(
            "Network edge feature data contains missing step values."
        )

    if df["amount"].isna().any():
        raise ValueError(
            "Network edge feature data contains missing amount values."
        )

    if (df["amount"] < 0).any():
        raise ValueError(
            "Network transaction amounts cannot be negative."
        )

    transaction_types = set(
        df["type"].astype(str).str.upper().unique()
    )

    unknown_types = transaction_types.difference(
        NETWORK_TRANSACTION_TYPES
    )

    if unknown_types:
        raise ValueError(
            "Unknown PaySim transaction types: "
            f"{sorted(unknown_types)}"
        )


def build_network_edge_features(
    df: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build the 11-dimensional edge feature representation.

    Features:
        1. amount
        2. log_amount
        3. hour_of_day
        4. day
        5. hour_sin
        6. hour_cos
        7. type_CASH_IN
        8. type_CASH_OUT
        9. type_DEBIT
        10. type_PAYMENT
        11. type_TRANSFER

    Fraud labels are never used as features.
    """

    validate_network_edge_dataframe(df)

    data = df.copy()

    data["step"] = pd.to_numeric(
        data["step"],
        errors="raise",
    ).astype(np.int64)

    data["amount"] = pd.to_numeric(
        data["amount"],
        errors="raise",
    ).astype(np.float64)

    data["type"] = (
        data["type"]
        .astype(str)
        .str.upper()
    )

    # PaySim step represents an hourly simulation step.
    hour_of_day = data["step"].to_numpy(
        dtype=np.float64
    ) % 24

    day = (
        data["step"].to_numpy(
            dtype=np.float64
        ) // 24
    )

    angle = 2.0 * np.pi * hour_of_day / 24.0

    features = pd.DataFrame(
        {
            "amount": data["amount"].to_numpy(
                dtype=np.float32
            ),
            "log_amount": np.log1p(
                data["amount"].to_numpy(
                    dtype=np.float64
                )
            ).astype(np.float32),
            "hour_of_day": hour_of_day.astype(
                np.float32
            ),
            "day": day.astype(np.float32),
            "hour_sin": np.sin(angle).astype(
                np.float32
            ),
            "hour_cos": np.cos(angle).astype(
                np.float32
            ),
        },
        index=data.index,
    )

    # One-hot transaction type encoding.
    type_series = data["type"]

    for transaction_type in NETWORK_TRANSACTION_TYPES:
        features[
            f"type_{transaction_type}"
        ] = (
            type_series == transaction_type
        ).astype(np.float32)

    features = features[
        NETWORK_EDGE_FEATURE_COLUMNS
    ]

    values = features.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Network edge features contain "
            "non-finite values."
        )

    return values, features


def build_target_edge_features(
    target_edges: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Build features for current target transactions.

    This function is intentionally separate from the historical
    graph construction so target transactions are never inserted
    into the historical graph.
    """

    return build_network_edge_features(
        target_edges
    )