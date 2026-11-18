
import pandas as pd
import pytest

from src.features.banksim_behaviour import (
    prepare_banksim_behaviour_data,
)


def make_banksim_sample():
    return pd.DataFrame(
        {
            "step": [0, 1, 2, 3],
            "customer": [
                "C001",
                "C001",
                "C002",
                "C002",
            ],
            "age": ["3", "3", "4", "4"],
            "gender": ["M", "M", "F", "F"],
            "zipcodeOri": [
                "28007",
                "28007",
                "28007",
                "28007",
            ],
            "merchant": [
                "M001",
                "M002",
                "M003",
                "M004",
            ],
            "zipMerchant": [
                "28007",
                "28007",
                "28007",
                "28007",
            ],
            "category": [
                "es_transportation",
                "es_food",
                "es_health",
                "es_transportation",
            ],
            "amount": [
                10.50,
                25.00,
                50.00,
                100.00,
            ],
            "fraud": [0, 0, 0, 1],
        }
    )


def test_banksim_columns_are_mapped():
    df = make_banksim_sample()

    result = prepare_banksim_behaviour_data(df)

    expected_columns = [
        "step",
        "amount",
        "transaction_type",
        "direction",
        "customer",
        "isFraud",
    ]

    assert list(result.columns) == expected_columns


def test_banksim_step_is_preserved_and_numeric():
    df = make_banksim_sample()

    result = prepare_banksim_behaviour_data(df)

    assert result["step"].is_monotonic_increasing
    assert result["step"].tolist() == [0, 1, 2, 3]
    assert result["step"].dtype.kind in {"i", "u", "f"}



def test_banksim_customer_is_preserved():
    df = make_banksim_sample()

    result = prepare_banksim_behaviour_data(df)

    assert result["customer"].tolist() == [
        "C001",
        "C001",
        "C002",
        "C002",
    ]


def test_banksim_amount_and_target_are_preserved():
    df = make_banksim_sample()

    result = prepare_banksim_behaviour_data(df)

    assert result["amount"].tolist() == [
        10.50,
        25.00,
        50.00,
        100.00,
    ]

    assert result["isFraud"].tolist() == [
        0,
        0,
        0,
        1,
    ]


def test_banksim_direction_is_debit():
    df = make_banksim_sample()

    result = prepare_banksim_behaviour_data(df)

    assert set(result["direction"]) == {"DEBIT"}


def test_missing_required_column_raises():
    df = make_banksim_sample().drop(
        columns=["customer"]
    )

    with pytest.raises(ValueError):
        prepare_banksim_behaviour_data(df)
