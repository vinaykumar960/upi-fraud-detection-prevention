from pathlib import Path

import pandas as pd

from src.data.ieee_cis_loader import (
    IDENTITY_COLUMNS,
    TRANSACTION_COLUMNS,
    temporal_split,
)


def test_required_columns_are_defined():
    assert "TransactionID" in TRANSACTION_COLUMNS
    assert "TransactionDT" in TRANSACTION_COLUMNS
    assert "TransactionAmt" in TRANSACTION_COLUMNS
    assert "ProductCD" in TRANSACTION_COLUMNS
    assert "isFraud" in TRANSACTION_COLUMNS

    assert "TransactionID" in IDENTITY_COLUMNS
    assert "DeviceType" in IDENTITY_COLUMNS
    assert "DeviceInfo" in IDENTITY_COLUMNS
    assert "id_01" in IDENTITY_COLUMNS
    assert "id_38" in IDENTITY_COLUMNS


def test_temporal_split_has_no_overlap():
    df = pd.DataFrame(
        {
            "TransactionDT": [
                100,
                200,
                300,
                400,
                500,
                600,
            ]
        }
    )

    train, validation, test = temporal_split(
        df,
        train_end=300,
        validation_end=500,
    )

    assert train["TransactionDT"].tolist() == [100, 200, 300]
    assert validation["TransactionDT"].tolist() == [400, 500]
    assert test["TransactionDT"].tolist() == [600]


def test_temporal_split_preserves_all_rows():
    df = pd.DataFrame(
        {
            "TransactionDT": range(100, 110),
        }
    )

    train, validation, test = temporal_split(
        df,
        train_end=103,
        validation_end=106,
    )

    assert len(train) + len(validation) + len(test) == len(df)

    combined = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )

    assert sorted(combined["TransactionDT"].tolist()) == sorted(
        df["TransactionDT"].tolist()
    )