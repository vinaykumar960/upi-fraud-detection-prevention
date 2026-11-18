import numpy as np
import pytest

from src.features.behaviour_scaling import (
    BehaviourFeatureScaler,
)


def test_scaler_standardizes_training_features():
    X = np.array(
        [
            [
                [1.0, 10.0],
                [2.0, 20.0],
            ],
            [
                [3.0, 30.0],
                [4.0, 40.0],
            ],
        ]
    )

    scaler = BehaviourFeatureScaler()

    X_scaled = scaler.fit_transform(X)

    flattened = X_scaled.reshape(-1, 2)

    assert np.allclose(
        flattened.mean(axis=0),
        0.0,
        atol=1e-7,
    )

    assert np.allclose(
        flattened.std(axis=0),
        1.0,
        atol=1e-7,
    )


def test_scaler_reuses_training_statistics():
    train = np.array(
        [
            [[1.0], [2.0]],
            [[3.0], [4.0]],
        ]
    )

    validation = np.array(
        [
            [[100.0], [200.0]],
        ]
    )

    scaler = BehaviourFeatureScaler()

    scaler.fit(train)

    validation_scaled = scaler.transform(
        validation
    )

    expected_mean = 2.5
    expected_std = np.std(
        [1.0, 2.0, 3.0, 4.0]
    )

    expected = (
        validation - expected_mean
    ) / expected_std

    assert np.allclose(
        validation_scaled,
        expected.astype(np.float32),
    )


def test_scaler_rejects_empty_training_data():
    scaler = BehaviourFeatureScaler()

    X = np.empty(
        (0, 5, 3),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        scaler.fit(X)


def test_scaler_handles_constant_features():
    X = np.array(
        [
            [[5.0, 1.0]],
            [[5.0, 2.0]],
        ]
    )

    scaler = BehaviourFeatureScaler()

    transformed = scaler.fit_transform(X)

    assert np.allclose(
        transformed[:, :, 0],
        0.0,
    )

    assert np.isfinite(transformed).all()