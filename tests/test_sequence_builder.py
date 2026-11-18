import numpy as np
import pandas as pd

from src.features.sequence_builder import build_sequences


def test_sequence_shapes():
    features = pd.DataFrame(
        {
            "amount": [10, 20, 30, 40, 50, 60],
            "log_amount": np.log1p([10, 20, 30, 40, 50, 60]),
        }
    )

    targets = pd.Series([0, 0, 0, 0, 0, 1])
    users = pd.Series(["A", "A", "A", "A", "A", "A"])

    dataset = build_sequences(
        features=features,
        targets=targets,
        user_ids=users,
        sequence_length=3,
    )

    assert dataset.X.shape == (3, 3, 2)
    assert dataset.y.shape == (3,)


def test_sequences_do_not_cross_users():
    features = pd.DataFrame(
        {
            "amount": [10, 20, 30, 40, 50, 60],
        }
    )

    targets = pd.Series([0, 0, 0, 0, 0, 1])
    users = pd.Series(["A", "A", "A", "B", "B", "B"])

    dataset = build_sequences(
        features=features,
        targets=targets,
        user_ids=users,
        sequence_length=2,
    )

    # Each user has exactly 3 transactions.
    # Therefore each user contributes one sequence.
    assert dataset.X.shape == (2, 2, 1)

    # First sequence must belong entirely to user A.
    np.testing.assert_array_equal(
        dataset.X[0, :, 0],
        [10, 20],
    )

    # Second sequence must belong entirely to user B.
    np.testing.assert_array_equal(
        dataset.X[1, :, 0],
        [40, 50],
    )


def test_target_is_next_transaction():
    features = pd.DataFrame(
        {
            "amount": [10, 20, 30, 40, 50],
        }
    )

    targets = pd.Series([0, 0, 1, 0, 1])
    users = pd.Series(["A", "A", "A", "A", "A"])

    dataset = build_sequences(
        features=features,
        targets=targets,
        user_ids=users,
        sequence_length=2,
    )

    assert len(dataset.X) == 3

    # [T1, T2] -> T3
    np.testing.assert_array_equal(dataset.X[0, :, 0], [10, 20])
    assert dataset.y[0] == 1

    # [T2, T3] -> T4
    np.testing.assert_array_equal(dataset.X[1, :, 0], [20, 30])
    assert dataset.y[1] == 0

    # [T3, T4] -> T5
    np.testing.assert_array_equal(dataset.X[2, :, 0], [30, 40])
    assert dataset.y[2] == 1

def test_sequence_dataset_contains_target_metadata():
    features = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
        ]
    )

    targets = np.array([0, 0, 1, 0])

    user_ids = np.array(
        ["A", "A", "A", "A"]
    )

    metadata = pd.DataFrame(
        {
            "target_index": [10, 11, 12, 13],
            "customer": ["A", "A", "A", "A"],
            "target_step": [1, 2, 3, 4],
        }
    )

    result = build_sequences(
        features=features,
        targets=targets,
        user_ids=user_ids,
        sequence_length=2,
        metadata=metadata,
    )

    assert result.X.shape == (2, 2, 2)
    assert result.y.tolist() == [1, 0]

    assert result.metadata is not None
    assert result.metadata["target_index"].tolist() == [12, 13]
    assert result.metadata["customer"].tolist() == ["A", "A"]
    assert result.metadata["target_step"].tolist() == [3, 4]


def test_insufficient_history_returns_empty_dataset():
    features = pd.DataFrame(
        {
            "amount": [10, 20],
        }
    )

    targets = pd.Series([0, 1])
    users = pd.Series(["A", "A"])

    dataset = build_sequences(
        features=features,
        targets=targets,
        user_ids=users,
        sequence_length=3,
    )

    assert dataset.X.shape == (0, 3, 1)
    assert dataset.y.shape == (0,)


def test_invalid_lengths_raise_error():
    features = pd.DataFrame({"amount": [10, 20, 30]})
    targets = pd.Series([0, 1])
    users = pd.Series(["A", "A", "A"])

    try:
        build_sequences(
            features=features,
            targets=targets,
            user_ids=users,
            sequence_length=2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for mismatched lengths.")