import numpy as np
import pandas as pd
import pytest

from src.agents.device_agent import (
    DeviceContextAgent,
    DeviceMetrics,
)


def make_dataset(
    rows: int = 200,
    features: int = 59,
):
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(
            size=(rows, features)
        ),
        columns=[
            f"feature_{i}"
            for i in range(features)
        ],
    )

    y = np.zeros(
        rows,
        dtype=int,
    )

    y[:20] = 1

    return X, y


def test_agent_trains():
    X, y = make_dataset()

    X_train = X.iloc[:140].copy()
    y_train = y[:140]

    X_validation = X.iloc[
        140:170
    ].copy()
    y_validation = y[
        140:170
    ]

    agent = DeviceContextAgent()

    agent.fit(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    assert agent.xgb_model is not None
    assert agent.isolation_model is not None


def test_predict_proba_is_bounded():
    X, y = make_dataset()

    agent = DeviceContextAgent()

    agent.fit(
        X,
        y,
    )

    probabilities = (
        agent.predict_proba(X)
    )

    assert probabilities.shape == (
        len(X),
    )

    assert np.isfinite(
        probabilities
    ).all()

    assert (
        probabilities >= 0
    ).all()

    assert (
        probabilities <= 1
    ).all()


def test_predict_components():
    X, y = make_dataset()

    agent = DeviceContextAgent()

    agent.fit(
        X,
        y,
    )

    components = (
        agent.predict_components(X)
    )

    assert (
        "xgb_fraud_probability"
        in components.columns
    )

    assert (
        "isolation_anomaly_score"
        in components.columns
    )

    assert (
        "device_risk"
        in components.columns
    )

    assert len(components) == len(X)


def test_feature_schema_is_locked():
    X, y = make_dataset()

    agent = DeviceContextAgent()

    agent.fit(
        X,
        y,
    )

    X_missing = X.drop(
        columns=["feature_0"]
    )

    with pytest.raises(
        ValueError,
        match="Missing feature columns",
    ):
        agent.predict_proba(
            X_missing
        )


def test_metrics_are_valid():
    X, y = make_dataset()

    agent = DeviceContextAgent()

    agent.fit(
        X,
        y,
    )

    metrics, probabilities = (
        agent.evaluate(
            X,
            y,
        )
    )

    assert isinstance(
        metrics,
        DeviceMetrics,
    )

    assert isinstance(
        probabilities,
        np.ndarray,
    )

    assert 0.0 <= metrics.pr_auc <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.f1 <= 1.0