from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.decision.decision_engine import DecisionEngine, DecisionState
from src.fusion.calibration import CalibratedFusionModel, logit, sigmoid
from src.fusion.fusion_model import FUSION_INPUT_FEATURES

FINAL_TEST_METRICS_PATH = Path("artifacts/metrics/final_test_metrics.json")
FINAL_TEST_PREDICTIONS_PATH = Path("artifacts/predictions/final_test_predictions.csv")
CALIBRATED_FUSION_MODEL_PATH = Path("models/fusion/calibrated_fusion_model.joblib")
DECISION_CONFIG_PATH = Path("models/decision/decision_config.json")


def test_final_test_artifacts_exist():
    assert FINAL_TEST_METRICS_PATH.exists()
    assert FINAL_TEST_PREDICTIONS_PATH.exists()
    assert CALIBRATED_FUSION_MODEL_PATH.exists()
    assert DECISION_CONFIG_PATH.exists()


def test_final_test_partition_isolation_bounds():
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH, usecols=["step", "calibrated_probability", "decision", "isFraud"])
    assert len(df) == 89466
    assert df["step"].min() == 632
    assert df["step"].max() == 743
    assert set(df["step"].unique()) == set(range(632, 744))


def test_final_test_feature_schema_and_ordering():
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH, nrows=50)
    for col in FUSION_INPUT_FEATURES:
        assert col in df.columns
        assert not df[col].isna().any()
        assert ((df[col] >= 0.0) & (df[col] <= 1.0)).all()


def test_final_test_decision_threshold_determinism():
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH, usecols=["calibrated_probability", "decision"])
    probs = df["calibrated_probability"].values
    decisions = df["decision"].values

    # NORMAL: p < 0.0900
    assert (decisions[probs < 0.0900] == "NORMAL").all()

    # REVIEW: 0.0900 <= p < 0.1520
    review_mask = (probs >= 0.0900) & (probs < 0.1520)
    assert (decisions[review_mask] == "REVIEW").all()

    # BLOCK: p >= 0.1520
    assert (decisions[probs >= 0.1520] == "BLOCK").all()


def test_final_test_metrics_payload_integrity():
    with open(FINAL_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["evaluation_phase"] == "FINAL_TEST_EVALUATION"
    assert metrics["dataset_statistics"]["total_test_transactions"] == 89466
    assert metrics["dataset_statistics"]["total_frauds"] == 1252
    assert metrics["partition_isolation_audit"]["test_rows_used_for_training"] == 0
    assert metrics["partition_isolation_audit"]["test_rows_used_for_threshold_tuning"] == 0
    assert metrics["partition_isolation_audit"]["test_rows_used_for_calibration"] == 0
    assert metrics["model_integrity_audit"]["integrity_status"] == "VERIFIED_UNMODIFIED"


def test_final_test_model_inference_reproduction():
    """Verify that loading the trained CalibratedFusionModel reproduces predictions exactly."""
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
    calibrated_model = CalibratedFusionModel.load(CALIBRATED_FUSION_MODEL_PATH)

    reproduced_raw = calibrated_model.predict_raw_risk(df[FUSION_INPUT_FEATURES])
    reproduced_prob = calibrated_model.predict_proba(df[FUSION_INPUT_FEATURES])

    assert np.max(np.abs(df["fusion_risk"].values - reproduced_raw)) < 1e-5
    assert np.max(np.abs(df["calibrated_probability"].values - reproduced_prob)) < 1e-5


def test_final_test_platt_calibration_analytic_formula():
    """Verify analytical closed-form sigmoid Platt scaling formula against model output."""
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
    calibrated_model = CalibratedFusionModel.load(CALIBRATED_FUSION_MODEL_PATH)
    calibrator = calibrated_model.calibrator

    raw_risk = df["fusion_risk"].to_numpy()
    analytic_p = sigmoid(calibrator.slope * logit(raw_risk) + calibrator.intercept)

    assert np.max(np.abs(df["calibrated_probability"].to_numpy() - analytic_p)) < 1e-6


def test_final_test_statistical_metrics_reproduction():
    """Verify reproduced confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, and log loss."""
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
    with open(FINAL_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)

    y_true = df["isFraud"].to_numpy(dtype=np.int8)
    p_arr = df["calibrated_probability"].to_numpy()
    p_safe = np.clip(p_arr, 1e-15, 1.0 - 1e-15)
    decisions = df["decision"].to_numpy()

    # Probabilistic metrics
    pr_auc = float(average_precision_score(y_true, p_arr))
    roc_auc = float(roc_auc_score(y_true, p_arr))
    brier_score = float(brier_score_loss(y_true, p_arr))
    ll = float(log_loss(y_true, p_safe))

    doc_pm = saved_metrics["calibrated_probability_metrics"]
    assert abs(pr_auc - doc_pm["pr_auc"]) < 1e-6
    assert abs(roc_auc - doc_pm["roc_auc"]) < 1e-6
    assert abs(brier_score - doc_pm["brier_score"]) < 1e-6
    assert abs(ll - doc_pm["log_loss"]) < 1e-6

    # System alert (REVIEW or BLOCK vs NORMAL)
    alert_mask = (decisions == "REVIEW") | (decisions == "BLOCK")
    normal_mask = decisions == "NORMAL"

    tp = int(y_true[alert_mask].sum())
    fp = int((alert_mask & (y_true == 0)).sum())
    tn = int((normal_mask & (y_true == 0)).sum())
    fn = int(y_true[normal_mask].sum())

    doc_sys = saved_metrics["system_level_fraud_detection"]
    assert tp == doc_sys["tp"]
    assert fp == doc_sys["fp"]
    assert tn == doc_sys["tn"]
    assert fn == doc_sys["fn"]

    precision = float(tp / alert_mask.sum())
    recall = float(tp / y_true.sum())
    f1 = float(2 * precision * recall / (precision + recall))
    fpr = float(fp / (y_true == 0).sum()) * 100.0

    assert abs(precision - doc_sys["precision"]) < 1e-6
    assert abs(recall - doc_sys["recall"]) < 1e-6
    assert abs(f1 - doc_sys["f1"]) < 1e-6
    assert abs(fpr - doc_sys["false_positive_rate"]) < 1e-6


def test_final_test_decision_state_breakdown():
    """Verify distribution and fraud capture across NORMAL, REVIEW, and BLOCK."""
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
    with open(FINAL_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)

    doc_states = saved_metrics["decision_states"]
    for state in ["NORMAL", "REVIEW", "BLOCK"]:
        state_df = df[df["decision"] == state]
        doc = doc_states[state]

        assert len(state_df) == doc["transactions"]
        assert int(state_df["isFraud"].sum()) == doc["fraud_count"]
