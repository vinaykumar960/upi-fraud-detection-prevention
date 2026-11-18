
import numpy as np
import pytest

from src.agents.behaviour_agent import (
    BehaviourAgent,
    GRUClassifier,
    LSTMClassifier,
)


def make_dummy_data(samples=32, sequence_length=5, features=12):
    """Create deterministic sequence data for unit tests."""
    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(samples, sequence_length, features)
    ).astype(np.float32)

    y = np.zeros(samples, dtype=np.int64)
    y[-8:] = 1

    return X, y


def make_agent(model_class, input_size=12):
    """Create a BehaviourAgent using the current project API."""
    model = model_class(
        input_size=input_size,
        hidden_size=32,
        num_layers=1,
        dropout=0.1,
    )

    return BehaviourAgent(
        model=model,
        device="cpu",
    )


# ---------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------


def test_supported_model_types():
    """The current implementation should support LSTM and GRU models."""
    lstm_agent = make_agent(LSTMClassifier)
    gru_agent = make_agent(GRUClassifier)

    assert isinstance(lstm_agent.model, LSTMClassifier)
    assert isinstance(gru_agent.model, GRUClassifier)


def test_invalid_model_object():
    """An invalid model object should be rejected."""
    with pytest.raises((TypeError, ValueError, AttributeError)):
        BehaviourAgent(
            model="invalid",
            device="cpu",
        )


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------


def test_lstm_prediction_shape():
    """LSTM agent should return one probability per sequence."""
    X, _ = make_dummy_data()

    agent = make_agent(LSTMClassifier)

    probabilities = agent.predict_proba(X)

    assert probabilities.shape == (32,)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_gru_prediction_shape():
    """GRU agent should return one probability per sequence."""
    X, _ = make_dummy_data()

    agent = make_agent(GRUClassifier)

    probabilities = agent.predict_proba(X)

    assert probabilities.shape == (32,)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_lstm_model_direct_forward():
    """LSTM model should produce one logit per input sequence."""
    import torch

    X, _ = make_dummy_data()

    model = LSTMClassifier(
        input_size=12,
        hidden_size=32,
        num_layers=1,
        dropout=0.1,
    )

    model.eval()

    with torch.no_grad():
        output = model(torch.from_numpy(X))

    assert output.shape == (32,)
    assert torch.isfinite(output).all()


def test_gru_model_direct_forward():
    """GRU model should produce one logit per input sequence."""
    import torch

    X, _ = make_dummy_data()

    model = GRUClassifier(
        input_size=12,
        hidden_size=32,
        num_layers=1,
        dropout=0.1,
    )

    model.eval()

    with torch.no_grad():
        output = model(torch.from_numpy(X))

    assert output.shape == (32,)
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------


def test_training_and_evaluation():
    """BehaviourAgent should train and evaluate correctly."""
    X, y = make_dummy_data(
        samples=64,
        sequence_length=5,
        features=12,
    )

    X_train, y_train = X[:48], y[:48].copy()
    X_validation, y_validation = X[48:], y[48:].copy()

    # Ensure the training split contains both classes.
    y_train[-8:] = 1

    model = GRUClassifier(
        input_size=12,
        hidden_size=32,
        num_layers=1,
        dropout=0.1,
    )

    agent = BehaviourAgent(
        model=model,
        device="cpu",
    )

    history = agent.fit(
        X_train,
        y_train,
        X_validation,
        y_validation,
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        patience=2,
    )

    # ---------------------------------------------------------------
    # Training history
    # ---------------------------------------------------------------

    assert history is not None
    assert isinstance(history, dict)

    assert "history" in history
    assert "best_validation_pr_auc" in history

    epoch_history = history["history"]

    assert isinstance(epoch_history, list)
    assert len(epoch_history) >= 1

    for epoch_result in epoch_history:
        assert "epoch" in epoch_result
        assert "train_loss" in epoch_result
        assert "validation_pr_auc" in epoch_result
        assert "validation_roc_auc" in epoch_result

        assert np.isfinite(epoch_result["train_loss"])
        assert np.isfinite(epoch_result["validation_pr_auc"])
        assert np.isfinite(epoch_result["validation_roc_auc"])

    assert np.isfinite(history["best_validation_pr_auc"])

    # ---------------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------------

    metrics, probabilities = agent.evaluate(
        X_validation,
        y_validation,
    )

    # BehaviourMetrics is a dataclass, not a dictionary.
    assert hasattr(metrics, "pr_auc")
    assert hasattr(metrics, "roc_auc")
    assert hasattr(metrics, "precision")
    assert hasattr(metrics, "recall")
    assert hasattr(metrics, "f1")

    # All reported metrics should be finite.
    assert np.isfinite(metrics.pr_auc)
    assert np.isfinite(metrics.roc_auc)
    assert np.isfinite(metrics.precision)
    assert np.isfinite(metrics.recall)
    assert np.isfinite(metrics.f1)

    # Probability output should be valid.
    assert probabilities.shape == (len(y_validation),)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


# ---------------------------------------------------------------------
# Probability threshold behaviour
# ---------------------------------------------------------------------


def test_prediction_threshold():
    """
    Current BehaviourAgent exposes predict_proba(), so thresholding
    is tested directly from the returned probabilities.
    """
    X, _ = make_dummy_data()

    agent = make_agent(LSTMClassifier)

    probabilities = agent.predict_proba(X)

    threshold = 0.5
    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    assert predictions.shape == (32,)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_prediction_with_different_thresholds():
    """Different thresholds should produce valid binary predictions."""
    X, _ = make_dummy_data()

    agent = make_agent(LSTMClassifier)

    probabilities = agent.predict_proba(X)

    predictions_low = (
        probabilities >= 0.1
    ).astype(np.int64)

    predictions_high = (
        probabilities >= 0.9
    ).astype(np.int64)

    assert predictions_low.shape == (32,)
    assert predictions_high.shape == (32,)

    assert set(np.unique(predictions_low)).issubset({0, 1})
    assert set(np.unique(predictions_high)).issubset({0, 1})


def test_prediction_threshold_monotonicity():
    """
    Increasing the threshold must never increase the number of
    positive predictions.
    """
    X, _ = make_dummy_data()

    agent = make_agent(LSTMClassifier)

    probabilities = agent.predict_proba(X)

    predictions_low = (
        probabilities >= 0.1
    ).astype(np.int64)

    predictions_high = (
        probabilities >= 0.9
    ).astype(np.int64)

    assert predictions_high.sum() <= predictions_low.sum()


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------


def test_input_dimension_mismatch():
    """Wrong feature dimension should be rejected by the model."""
    X, _ = make_dummy_data(features=11)

    agent = make_agent(
        LSTMClassifier,
        input_size=12,
    )

    with pytest.raises((RuntimeError, ValueError)):
        agent.predict_proba(X)


def test_model_outputs_are_finite():
    """Model probabilities should never contain NaN or infinity."""
    X, _ = make_dummy_data()

    for model_class in (LSTMClassifier, GRUClassifier):
        agent = make_agent(model_class)

        probabilities = agent.predict_proba(X)

        assert np.isfinite(probabilities).all()
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)
