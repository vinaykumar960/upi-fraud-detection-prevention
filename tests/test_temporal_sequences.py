
import numpy as np
import pandas as pd

from src.features.temporal_sequences import (
    prepare_temporal_behaviour_sequences,
)


def test_temporal_boundary_preserves_history_without_future_leakage():
    df = pd.DataFrame(
        {
            "user_id": ["A"] * 6,
            "step": [0, 1, 2, 3, 4, 5],
            "amount": [10, 20, 30, 40, 50, 60],
            "transaction_type": ["PAYMENT"] * 6,
            "direction": ["DEBIT"] * 6,
            "isFraud": [0, 0, 0, 1, 0, 1],
        }
    )

    train, validation, test = prepare_temporal_behaviour_sequences(
        df=df,
        user_column="user_id",
        target_column="isFraud",
        sequence_length=2,
        train_end=2,
        validation_end=4,
    )

    # ---------------------------------------------------------
    # Expected chronological sequences:
    #
    # T1 + T2 -> T3
    # T2 + T3 -> T4
    # T3 + T4 -> T5
    # T4 + T5 -> T6
    # ---------------------------------------------------------

    # T1 + T2 -> T3
    assert train.X.shape[0] == 1

    np.testing.assert_allclose(
        train.X[0, :, 0],
        [10, 20],
        rtol=0,
        atol=0,
    )

    assert train.y[0] == 0

    # T2 + T3 -> T4
    # T3 + T4 -> T5
    assert validation.X.shape[0] == 2

    np.testing.assert_allclose(
        validation.X[0, :, 0],
        [20, 30],
        rtol=0,
        atol=0,
    )

    np.testing.assert_allclose(
        validation.X[1, :, 0],
        [30, 40],
        rtol=0,
        atol=0,
    )

    # T4 + T5 -> T6
    assert test.X.shape[0] == 1

    np.testing.assert_allclose(
        test.X[0, :, 0],
        [40, 50],
        rtol=0,
        atol=0,
    )

    # T6 is fraudulent.
    assert test.y[0] == 1

    # The target transaction must never appear
    # inside its own historical sequence.
    assert 60 not in test.X[0, :, 0]


def test_temporal_sequences_do_not_cross_users():
    df = pd.DataFrame(
        {
            "user_id": ["A", "A", "A", "B", "B", "B"],
            "step": [0, 1, 2, 0, 1, 2],
            "amount": [10, 20, 30, 100, 200, 300],
            "transaction_type": ["PAYMENT"] * 6,
            "direction": ["DEBIT"] * 6,
            "isFraud": [0, 0, 0, 0, 0, 1],
        }
    )

    train, _, _ = prepare_temporal_behaviour_sequences(
        df=df,
        user_column="user_id",
        target_column="isFraud",
        sequence_length=2,
        train_end=2,
        validation_end=3,
    )

    # ---------------------------------------------------------
    # Expected:
    #
    # User A:
    # [10, 20] -> 30
    #
    # User B:
    # [100, 200] -> 300
    # ---------------------------------------------------------

    assert train.X.shape[0] == 2

    sequences = train.X[:, :, 0]

    # User A sequence.
    assert any(
        np.array_equal(sequence, [10, 20])
        for sequence in sequences
    )

    # User B sequence.
    assert any(
        np.array_equal(sequence, [100, 200])
        for sequence in sequences
    )

    # No sequence may contain transactions
    # belonging to different users.
    for sequence in sequences:
        is_user_a_value = np.isin(
            sequence,
            [10, 20, 30],
        )

        is_user_b_value = np.isin(
            sequence,
            [100, 200, 300],
        )

        assert not (
            is_user_a_value.any()
            and is_user_b_value.any()
        )
