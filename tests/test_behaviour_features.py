import numpy as np
import pandas as pd

from src.features.behaviour_features import (
    BEHAVIOUR_FEATURE_COLUMNS,
    create_behaviour_features,
)


def test_behaviour_features_are_causal():
    data = pd.DataFrame(
        {
            "step": [10, 11, 12, 13],
            "amount": [
                100.0,
                200.0,
                300.0,
                400.0,
            ],
            "transaction_type": [
                "UPI",
                "UPI",
                "UPI",
                "UPI",
            ],
            "direction": [
                "DEBIT",
                "DEBIT",
                "DEBIT",
                "DEBIT",
            ],
        }
    )

    features = create_behaviour_features(data)

    # First transaction has no history.
    assert (
        features.loc[
            0,
            "user_transaction_count_before",
        ]
        == 0
    )

    # Second transaction sees only the first.
    assert (
        features.loc[
            1,
            "user_transaction_count_before",
        ]
        == 1
    )

    # Third transaction sees first + second.
    assert (
        features.loc[
            2,
            "user_transaction_count_before",
        ]
        == 2
    )

    # At step 12, steps 10 and 11 are within
    # the previous 24 simulation steps.
    assert (
        features.loc[
            2,
            "amount_last_24_steps",
        ]
        == 300.0
    )


def test_behaviour_features_are_separated_by_user():
    data = pd.DataFrame(
        {
            "user_id": [
                "user_a",
                "user_a",
                "user_b",
                "user_b",
            ],
            "step": [
                10,
                11,
                10,
                11,
            ],
            "amount": [
                100.0,
                200.0,
                500.0,
                600.0,
            ],
            "transaction_type": [
                "UPI",
                "UPI",
                "UPI",
                "UPI",
            ],
            "direction": [
                "DEBIT",
                "DEBIT",
                "DEBIT",
                "DEBIT",
            ],
        }
    )

    features = create_behaviour_features(
        data,
        user_column="user_id",
    )

    # User A's second transaction should see
    # only User A's first transaction.
    assert (
        features.loc[
            1,
            "user_transaction_count_before",
        ]
        == 1
    )

    # User B's first transaction must have
    # zero historical transactions.
    assert (
        features.loc[
            2,
            "user_transaction_count_before",
        ]
        == 0
    )

    # User B's second transaction sees only
    # User B's first transaction.
    assert (
        features.loc[
            3,
            "user_transaction_count_before",
        ]
        == 1
    )


def test_behaviour_feature_columns():
    data = pd.DataFrame(
        {
            "step": [10],
            "amount": [100.0],
            "transaction_type": ["UPI"],
            "direction": ["DEBIT"],
        }
    )

    features = create_behaviour_features(data)

    expected = set(BEHAVIOUR_FEATURE_COLUMNS)

    assert set(features.columns) == expected

def test_same_step_transactions_do_not_use_future_rows():
    data = pd.DataFrame(
        {
            "user": ["A", "A", "A"],
            "step": [10, 10, 11],
            "amount": [100.0, 200.0, 300.0],
            "transaction_type": [
                "PAYMENT",
                "PAYMENT",
                "PAYMENT",
            ],
            "direction": [
                "DEBIT",
                "DEBIT",
                "DEBIT",
            ],
        }
    )

    features = create_behaviour_features(
        data,
        user_column="user",
    )

    # First step-10 transaction has no history.
    assert (
        features.loc[
            0,
            "user_transaction_count_before",
        ]
        == 0
    )

    # Second step-10 transaction may see the
    # preceding row only because original row
    # order is used as a deterministic tie-breaker.
    assert (
        features.loc[
            1,
            "user_transaction_count_before",
        ]
        == 1
    )

    # Step 11 sees both previous transactions.
    assert (
        features.loc[
            2,
            "user_transaction_count_before",
        ]
        == 2
    )

    # Both step-10 transactions are historical
    # for step 11.
    assert (
        features.loc[
            2,
            "amount_last_24_steps",
        ]
        == 300.0
    )
def test_historical_features_are_row_aligned():
    df = pd.DataFrame(
        {
            "customer": ["A", "A", "A"],
            "step": [1, 2, 3],
            "amount": [100.0, 200.0, 300.0],
        }
    )

    features = create_behaviour_features(
        df,
        user_column="customer",
        step_column="step",
    )

    # First transaction has no history.
    assert features.loc[0, "user_transaction_count_before"] == 0

    # Second transaction sees exactly one previous transaction.
    assert features.loc[1, "user_transaction_count_before"] == 1

    # Third transaction sees exactly two previous transactions.
    assert features.loc[2, "user_transaction_count_before"] == 2

    assert features.loc[1, "user_mean_amount_before"] == 100.0

    assert features.loc[2, "user_mean_amount_before"] == 150.0

    assert features.loc[1, "step_delta"] == 1.0
    assert features.loc[2, "step_delta"] == 1.0

def test_behaviour_features_preserve_input_order():
    data = pd.DataFrame(
        {
            "user": [
                "A",
                "A",
                "A",
                "A",
            ],
            "step": [
                13,
                10,
                11,
                14,
            ],
            "amount": [
                40.0,
                10.0,
                20.0,
                50.0,
            ],
            "transaction_type": [
                "PAYMENT",
                "PAYMENT",
                "PAYMENT",
                "PAYMENT",
            ],
            "direction": [
                "DEBIT",
                "DEBIT",
                "DEBIT",
                "DEBIT",
            ],
        }
    )

    result = create_behaviour_features(
        data,
        user_column="user",
    )

    # The result must follow the original input order.
    np.testing.assert_array_equal(
        result["amount"].to_numpy(),
        [40.0, 10.0, 20.0, 50.0],
    )
