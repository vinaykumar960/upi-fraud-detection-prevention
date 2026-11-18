from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


PAYSIM_REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

PAYSIM_TRANSACTION_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
}


def validate_file_exists(file_path: str | Path) -> Path:
    """
    Validate that a dataset file exists and is not empty.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {path}")

    return path


def validate_paysim_columns(columns: Iterable[str]) -> None:
    """
    Validate that all required PaySim columns are present.
    """
    columns = set(columns)

    missing = set(PAYSIM_REQUIRED_COLUMNS) - columns

    if missing:
        raise ValueError(
            "PaySim dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )


def validate_paysim_chunk(df: pd.DataFrame) -> None:
    """
    Validate one chunk of PaySim data.

    This function is designed for chunked processing so that
    the complete 493 MB dataset does not need to be loaded
    into memory at once.
    """
    validate_paysim_columns(df.columns)

    if df.empty:
        raise ValueError("Received an empty PaySim data chunk.")

    # Required fields must not contain missing values.
    required_for_validation = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
        "isFraud",
        "isFlaggedFraud",
    ]

    missing_values = df[required_for_validation].isna().sum()

    invalid_missing = missing_values[missing_values > 0]

    if not invalid_missing.empty:
        details = ", ".join(
            f"{column}={count}"
            for column, count in invalid_missing.items()
        )

        raise ValueError(f"Missing values detected: {details}")

    # Step must be a positive integer.
    if (df["step"] < 1).any():
        raise ValueError("PaySim contains invalid step values below 1.")

    # Amount must not be negative.
    if (df["amount"] < 0).any():
        raise ValueError("PaySim contains negative transaction amounts.")

    # Fraud target must be binary.
    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError("isFraud must contain only 0/1 values.")

    # Flagged target must be binary.
    if not df["isFlaggedFraud"].isin([0, 1]).all():
        raise ValueError("isFlaggedFraud must contain only 0/1 values.")

    # Transaction types must be known PaySim types.
    unknown_types = set(df["type"].unique()) - PAYSIM_TRANSACTION_TYPES

    if unknown_types:
        raise ValueError(
            "Unknown PaySim transaction types: "
            + ", ".join(sorted(unknown_types))
        )


def validate_paysim_file(
    file_path: str | Path,
    chunksize: int = 250_000,
) -> dict:
    """
    Validate the complete PaySim CSV in chunks.

    Returns summary statistics without loading the
    complete dataset into memory.
    """
    path = validate_file_exists(file_path)

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero.")

    total_rows = 0
    fraud_rows = 0
    transaction_types: dict[str, int] = {}

    min_step = None
    max_step = None

    for chunk in pd.read_csv(path, chunksize=chunksize):

        validate_paysim_chunk(chunk)

        total_rows += len(chunk)
        fraud_rows += int(chunk["isFraud"].sum())

        for transaction_type, count in chunk["type"].value_counts().items():
            transaction_types[transaction_type] = (
                transaction_types.get(transaction_type, 0) + int(count)
            )

        chunk_min_step = int(chunk["step"].min())
        chunk_max_step = int(chunk["step"].max())

        min_step = (
            chunk_min_step
            if min_step is None
            else min(min_step, chunk_min_step)
        )

        max_step = (
            chunk_max_step
            if max_step is None
            else max(max_step, chunk_max_step)
        )

    if total_rows == 0:
        raise ValueError("PaySim dataset contains no rows.")

    return {
        "file": str(path),
        "rows": total_rows,
        "fraud_rows": fraud_rows,
        "fraud_rate": fraud_rows / total_rows,
        "min_step": min_step,
        "max_step": max_step,
        "transaction_types": dict(sorted(transaction_types.items())),
    }