
from __future__ import annotations

from pathlib import Path

import pandas as pd


BANKSIM_REQUIRED_COLUMNS = {
    "step",
    "customer",
    "category",
    "amount",
    "fraud",
}


def load_banksim(
    file_path: str | Path,
) -> pd.DataFrame:
    """
    Load and validate the BankSim transaction dataset.

    Parameters
    ----------
    file_path:
        Path to bs140513_032310.csv.

    Returns
    -------
    pd.DataFrame
        Validated BankSim transactions.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"BankSim file not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            "BankSim file is empty."
        )

    df = pd.read_csv(path)

    missing = (
        BANKSIM_REQUIRED_COLUMNS
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "BankSim dataset is missing required "
            f"columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError(
            "BankSim dataset contains no rows."
        )

    # ---------------------------------------------------------
    # Validate step
    # ---------------------------------------------------------
    if df["step"].isna().any():
        raise ValueError(
            "BankSim step contains missing values."
        )

    if (df["step"] < 0).any():
        raise ValueError(
            "BankSim step must be non-negative."
        )

    # ---------------------------------------------------------
    # Validate customer
    # ---------------------------------------------------------
    if df["customer"].isna().any():
        raise ValueError(
            "BankSim customer contains missing values."
        )

    # ---------------------------------------------------------
    # Validate amount
    # ---------------------------------------------------------
    if df["amount"].isna().any():
        raise ValueError(
            "BankSim amount contains missing values."
        )

    if (df["amount"] < 0).any():
        raise ValueError(
            "BankSim amount cannot be negative."
        )

    if not pd.api.types.is_numeric_dtype(
        df["amount"]
    ):
        raise ValueError(
            "BankSim amount must be numeric."
        )

    # ---------------------------------------------------------
    # Validate fraud target
    # ---------------------------------------------------------
    fraud_values = set(
        df["fraud"].dropna().unique()
    )

    if not fraud_values.issubset({0, 1}):
        raise ValueError(
            "BankSim fraud must contain only 0 and 1."
        )

    return df.reset_index(drop=True)


def load_banksim_sample(
    file_path: str | Path,
    nrows: int = 10_000,
) -> pd.DataFrame:
    """
    Load a small BankSim sample for development/testing.
    """

    if nrows < 1:
        raise ValueError(
            "nrows must be at least 1."
        )

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"BankSim file not found: {path}"
        )

    df = pd.read_csv(
        path,
        nrows=nrows,
    )

    missing = (
        BANKSIM_REQUIRED_COLUMNS
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "BankSim dataset is missing required "
            f"columns: {sorted(missing)}"
        )

    return df.reset_index(drop=True)
