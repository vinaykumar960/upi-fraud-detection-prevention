from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.fusion.calibration import (
    CalibratedFusionModel,
    IsotonicCalibrator,
    PlattCalibrator,
    evaluate_calibration,
)
from src.fusion.fusion_model import (
    FusionMetaLearner,
    FUSION_INPUT_FEATURES,
)
from src.fusion.oof_predictions import (
    MultiAgentPipeline,
    generate_aligned_validation_data,
    VAL_START_STEP,
    VAL_END_STEP,
    TEST_START_STEP,
)
from src.features.network_features import NetworkGraphSnapshot


def test_pipeline_load():
    pipeline = MultiAgentPipeline.load()
    assert pipeline.transaction_agent is not None
    assert pipeline.behaviour_agent is not None
    assert pipeline.device_agent is not None
    assert pipeline.network_agent is not None
    assert pipeline.network_scaler is not None


def test_test_partition_isolation_guard():
    with pytest.raises(ValueError, match="must not access test partition"):
        generate_aligned_validation_data(
            start_step=TEST_START_STEP,
            end_step=TEST_START_STEP + 10,
        )


def test_score_snapshot_columns_and_bounds():
    pipeline = MultiAgentPipeline.load()

    # Synthetic snapshot with genuine PaySim format
    target_edges = pd.DataFrame(
        {
            "step": [550, 550],
            "type": ["PAYMENT", "TRANSFER"],
            "amount": [150.0, 500000.0],
            "nameOrig": ["C12345", "C67890"],
            "nameDest": ["M54321", "C98765"],
            "isFraud": [0, 1],
            "log_amount": np.log1p([150.0, 500000.0]),
            "source_node": [0, 1],
            "destination_node": [2, 3],
        }
    )

    node_features = np.zeros((4, 6), dtype=np.float32)
    edge_index = np.array([[0, 1], [2, 3]], dtype=np.int64)

    snapshot = NetworkGraphSnapshot(
        node_features=node_features,
        edge_index=edge_index,
        node_ids=["C12345", "C67890", "M54321", "C98765"],
        target_edges=target_edges,
    )

    df_scored = pipeline.score_snapshot(snapshot)

    expected_cols = [
        "step",
        "nameOrig",
        "nameDest",
        "amount",
        "transaction_risk",
        "behaviour_risk",
        "device_risk",
        "network_risk",
        "isFraud",
    ]

    for col in expected_cols:
        assert col in df_scored.columns

    assert len(df_scored) == 2

    # Check bounds [0, 1] and no NaNs
    for risk_col in [
        "transaction_risk",
        "behaviour_risk",
        "device_risk",
        "network_risk",
    ]:
        values = df_scored[risk_col].to_numpy()
        assert not np.isnan(values).any()
        assert (values >= 0.0).all()
        assert (values <= 1.0).all()


def test_test_partition_isolation_guard_bounds():
    """Verify isolation guard triggers if end_step or start_step touches 632."""
    with pytest.raises(ValueError, match="must not access test partition"):
        generate_aligned_validation_data(start_step=522, end_step=632, verbose=False)
    with pytest.raises(ValueError, match="must not access test partition"):
        generate_aligned_validation_data(start_step=632, end_step=650, verbose=False)


def test_multi_step_validation_generation():
    """Verify that multiple steps are processed and test partition is never accessed."""
    df = generate_aligned_validation_data(
        start_step=522,
        end_step=524,
        step_stride=1,
        max_snapshots=3,
        output_path=None,
        verbose=False,
    )
    # 1. Multiple steps produced
    assert df["step"].nunique() > 1
    assert set(df["step"].unique()) == {522, 523, 524}

    # 2. Strict partition bounds
    assert (df["step"] <= 631).all()
    assert (df["step"] >= 522).all()

    # 3. All four risk columns exist and finite
    for col in ["transaction_risk", "behaviour_risk", "device_risk", "network_risk"]:
        assert col in df.columns
        assert not df[col].isna().any()
        assert not np.isinf(df[col].to_numpy()).any()
        assert (df[col] >= 0.0).all() and (df[col] <= 1.0).all()

    # 4. isFraud is binary target
    assert set(df["isFraud"].unique()).issubset({0, 1})
    assert df["isFraud"].isna().sum() == 0


def test_fusion_meta_learner_initialization():
    learner = FusionMetaLearner(C=0.1, class_weight="balanced")
    assert learner.feature_names == FUSION_INPUT_FEATURES
    assert not learner.is_fitted
    assert learner.threshold == 0.5


def test_fusion_meta_learner_fit_and_predict():
    np.random.seed(42)
    n = 200
    df = pd.DataFrame(
        {
            "step": np.random.randint(522, 580, size=n),
            "amount": np.random.exponential(1000, size=n),
            "transaction_risk": np.random.uniform(0.1, 0.9, size=n),
            "behaviour_risk": np.random.uniform(0.2, 0.8, size=n),
            "device_risk": np.random.uniform(0.1, 0.5, size=n),
            "network_risk": np.random.uniform(0.2, 0.6, size=n),
        }
    )
    # Fraud correlated with transaction_risk
    y = (df["transaction_risk"] > 0.6).astype(int)

    learner = FusionMetaLearner(C=0.1, class_weight="balanced", random_state=42)

    # predict before fit raises RuntimeError
    with pytest.raises(RuntimeError, match="must be fitted"):
        learner.predict_proba(df)

    learner.fit(df, y)
    assert learner.is_fitted

    probs = learner.predict_proba(df)
    assert len(probs) == n
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    preds = learner.predict(df)
    assert len(preds) == n
    assert set(np.unique(preds)).issubset({0, 1})


def test_fusion_meta_learner_feature_validation():
    learner = FusionMetaLearner()
    # Missing required feature
    df_missing = pd.DataFrame(
        {
            "transaction_risk": [0.5],
            "behaviour_risk": [0.5],
            # missing device_risk and network_risk
        }
    )
    with pytest.raises(ValueError, match="Missing required fusion risk features"):
        learner._extract_and_validate_features(df_missing)

    # NaN in features
    df_nan = pd.DataFrame(
        {
            "transaction_risk": [np.nan],
            "behaviour_risk": [0.5],
            "device_risk": [0.3],
            "network_risk": [0.4],
        }
    )
    with pytest.raises(ValueError, match="NaN"):
        learner._extract_and_validate_features(df_nan)


def test_fusion_meta_learner_evaluation_and_metrics():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "transaction_risk": np.random.uniform(0.0, 1.0, size=n),
            "behaviour_risk": np.random.uniform(0.0, 1.0, size=n),
            "device_risk": np.random.uniform(0.0, 1.0, size=n),
            "network_risk": np.random.uniform(0.0, 1.0, size=n),
        }
    )
    y = np.random.binomial(1, 0.1, size=n)

    learner = FusionMetaLearner(random_state=42)
    learner.fit(X, y)

    metrics = learner.evaluate(X, y)
    required_keys = [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "confusion_matrix",
        "probability_distribution",
        "inference_time",
        "rows",
        "fraud_count",
        "fraud_rate",
        "coefficients",
    ]
    for key in required_keys:
        assert key in metrics

    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert "tn" in metrics["confusion_matrix"]
    assert "tp" in metrics["confusion_matrix"]
    assert "mean" in metrics["probability_distribution"]
    assert "total_seconds" in metrics["inference_time"]
    assert "transaction_risk" in metrics["coefficients"]


def test_fusion_meta_learner_save_and_load(tmp_path):
    save_file = tmp_path / "fusion_test_model.joblib"

    np.random.seed(42)
    n = 50
    X = pd.DataFrame(
        {
            "transaction_risk": np.random.uniform(0.0, 1.0, size=n),
            "behaviour_risk": np.random.uniform(0.0, 1.0, size=n),
            "device_risk": np.random.uniform(0.0, 1.0, size=n),
            "network_risk": np.random.uniform(0.0, 1.0, size=n),
        }
    )
    y = np.random.binomial(1, 0.2, size=n)

    learner = FusionMetaLearner(C=0.5, class_weight="balanced", random_state=42)
    learner.fit(X, y)
    learner.tune_threshold(X, y)

    orig_probs = learner.predict_proba(X)
    learner.save(save_file)

    loaded = FusionMetaLearner.load(save_file)
    assert loaded.is_fitted
    assert loaded.threshold == learner.threshold
    assert loaded.C == learner.C
    loaded_probs = loaded.predict_proba(X)

    np.testing.assert_allclose(orig_probs, loaded_probs, rtol=1e-5)


def test_platt_calibrator_monotonicity_and_lifecycle(tmp_path):
    calibrator = PlattCalibrator(use_logit=True)
    assert not calibrator.is_fitted

    with pytest.raises(RuntimeError, match="must be fitted"):
        calibrator.predict_proba([0.5, 0.6])

    # Synthetic uncalibrated scores with imbalanced fraud
    np.random.seed(42)
    scores = np.random.uniform(0.01, 0.99, size=1000)
    y = (scores > 0.7).astype(int)

    calibrator.fit(scores, y)
    assert calibrator.is_fitted
    assert calibrator.slope is not None
    assert calibrator.intercept is not None

    test_scores = np.linspace(0.05, 0.95, 20)
    probs = calibrator.predict_proba(test_scores)

    # 1. Probabilities in [0, 1]
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # 2. Strict monotonicity: higher raw score -> higher calibrated prob
    assert (np.diff(probs) > 0).all()

    # 3. Persistence roundtrip
    save_file = tmp_path / "platt_test.joblib"
    calibrator.save(save_file)
    loaded = PlattCalibrator.load(save_file)
    assert loaded.is_fitted
    np.testing.assert_allclose(probs, loaded.predict_proba(test_scores), rtol=1e-6)


def test_isotonic_calibrator_and_lifecycle(tmp_path):
    calibrator = IsotonicCalibrator()
    assert not calibrator.is_fitted

    with pytest.raises(RuntimeError, match="must be fitted"):
        calibrator.predict_proba([0.5, 0.6])

    np.random.seed(42)
    scores = np.random.uniform(0.01, 0.99, size=1000)
    y = (scores > 0.7).astype(int)

    calibrator.fit(scores, y)
    assert calibrator.is_fitted

    test_scores = np.linspace(0.05, 0.95, 20)
    probs = calibrator.predict_proba(test_scores)

    # 1. Bounds in [0, 1]
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # 2. Monotonic non-decreasing
    assert (np.diff(probs) >= 0).all()

    # 3. Persistence roundtrip
    save_file = tmp_path / "iso_test.joblib"
    calibrator.save(save_file)
    loaded = IsotonicCalibrator.load(save_file)
    assert loaded.is_fitted
    np.testing.assert_allclose(probs, loaded.predict_proba(test_scores), rtol=1e-6)


def test_calibrated_fusion_model_integration(tmp_path):
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        {
            "transaction_risk": np.random.uniform(0.1, 0.9, size=n),
            "behaviour_risk": np.random.uniform(0.2, 0.8, size=n),
            "device_risk": np.random.uniform(0.1, 0.5, size=n),
            "network_risk": np.random.uniform(0.2, 0.6, size=n),
        }
    )
    y = (X["transaction_risk"] > 0.6).astype(int)

    base_model = FusionMetaLearner(C=0.1, class_weight="balanced", random_state=42)
    base_model.fit(X, y)

    raw_scores = base_model.predict_proba(X)
    calibrator = PlattCalibrator().fit(raw_scores, y)

    calibrated_model = CalibratedFusionModel(
        base_learner=base_model,
        calibrator=calibrator,
    )
    calibrated_model.tune_threshold(X, y)

    raw = calibrated_model.predict_raw_risk(X)
    probs = calibrated_model.predict_proba(X)
    preds = calibrated_model.predict(X)

    assert len(raw) == n
    assert len(probs) == n
    assert len(preds) == n
    assert set(np.unique(preds)).issubset({0, 1})

    # Save and load roundtrip
    save_file = tmp_path / "calibrated_fusion_test.joblib"
    calibrated_model.save(save_file)

    loaded = CalibratedFusionModel.load(save_file)
    loaded_probs = loaded.predict_proba(X)
    np.testing.assert_allclose(probs, loaded_probs, rtol=1e-5)


def test_evaluate_calibration_metrics():
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    probs = np.array([0.05, 0.10, 0.02, 0.08, 0.85, 0.90, 0.12, 0.04, 0.78, 0.03])

    metrics = evaluate_calibration(y_true, probs, threshold=0.5, n_bins=5)
    for key in [
        "brier_score",
        "log_loss",
        "ece",
        "mce",
        "pr_auc",
        "roc_auc",
        "mean_predicted_probability",
        "empirical_fraud_rate",
        "threshold",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
        "reliability_bins",
    ]:
        assert key in metrics

    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["ece"] >= 0.0
    assert len(metrics["reliability_bins"]) > 0



