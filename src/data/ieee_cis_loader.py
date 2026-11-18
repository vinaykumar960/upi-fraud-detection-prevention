from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_TRANSACTION_PATH = Path(
    "data/raw/ieee_cis/train_transaction.csv"
)

DEFAULT_IDENTITY_PATH = Path(
    "data/raw/ieee_cis/train_identity.csv"
)


# Features required by the Device & Context Agent.
TRANSACTION_COLUMNS = [
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "isFraud",
]

IDENTITY_COLUMNS = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_02",
    "id_05",
    "id_06",
    "id_11",
    "id_12",
    "id_13",
    "id_15",
    "id_16",
    "id_17",
    "id_19",
    "id_20",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_32",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
]


def validate_paths(
    transaction_path: Path = DEFAULT_TRANSACTION_PATH,
    identity_path: Path = DEFAULT_IDENTITY_PATH,
) -> None:
    """Validate that the IEEE-CIS files exist."""

    if not transaction_path.exists():
        raise FileNotFoundError(
            f"Transaction file not found: {transaction_path}"
        )

    if not identity_path.exists():
        raise FileNotFoundError(
            f"Identity file not found: {identity_path}"
        )


def load_ieee_cis(
    transaction_path: Path = DEFAULT_TRANSACTION_PATH,
    identity_path: Path = DEFAULT_IDENTITY_PATH,
) -> pd.DataFrame:
    """
    Load the required IEEE-CIS transaction and identity columns.

    The identity table is left-joined to the transaction table using
    TransactionID because not every transaction has identity information.
    """

    validate_paths(transaction_path, identity_path)

    transactions = pd.read_csv(
        transaction_path,
        usecols=TRANSACTION_COLUMNS,
    )

    identity = pd.read_csv(
        identity_path,
        usecols=IDENTITY_COLUMNS,
    )

    if transactions["TransactionID"].duplicated().any():
        raise ValueError(
            "Duplicate TransactionID values found in transaction data."
        )

    if identity["TransactionID"].duplicated().any():
        raise ValueError(
            "Duplicate TransactionID values found in identity data."
        )

    df = transactions.merge(
        identity,
        on="TransactionID",
        how="left",
        validate="one_to_one",
    )

    df["identity_available"] = (
        df["DeviceType"].notna() | df["DeviceInfo"].notna()
    ).astype("int8")

    return df


def load_ieee_cis_chunks(
    transaction_path: Path = DEFAULT_TRANSACTION_PATH,
    identity_path: Path = DEFAULT_IDENTITY_PATH,
    chunksize: int = 100_000,
) -> Iterable[pd.DataFrame]:
    """
    Load IEEE-CIS data in chunks.

    Identity data is loaded once and joined to each transaction chunk.
    """

    validate_paths(transaction_path, identity_path)

    identity = pd.read_csv(
        identity_path,
        usecols=IDENTITY_COLUMNS,
    )

    if identity["TransactionID"].duplicated().any():
        raise ValueError(
            "Duplicate TransactionID values found in identity data."
        )

    for transactions in pd.read_csv(
        transaction_path,
        usecols=TRANSACTION_COLUMNS,
        chunksize=chunksize,
    ):
        if transactions["TransactionID"].duplicated().any():
            raise ValueError(
                "Duplicate TransactionID values found inside "
                "a transaction chunk."
            )

        chunk = transactions.merge(
            identity,
            on="TransactionID",
            how="left",
            validate="one_to_one",
        )

        chunk["identity_available"] = (
            chunk["DeviceType"].notna()
            | chunk["DeviceInfo"].notna()
        ).astype("int8")

        yield chunk


def temporal_split(
    df: pd.DataFrame,
    train_end: int = 10_437_998,
    validation_end: int = 13_151_846,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split IEEE-CIS chronologically using TransactionDT.

    Train:
        TransactionDT <= train_end

    Validation:
        train_end < TransactionDT <= validation_end

    Test:
        TransactionDT > validation_end
    """

    required = {"TransactionDT"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if train_end >= validation_end:
        raise ValueError(
            "train_end must be smaller than validation_end."
        )

    train = df[df["TransactionDT"] <= train_end].copy()

    validation = df[
        (df["TransactionDT"] > train_end)
        & (df["TransactionDT"] <= validation_end)
    ].copy()

    test = df[df["TransactionDT"] > validation_end].copy()

    return train, validation, test