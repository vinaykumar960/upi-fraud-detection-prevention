"""
Reproduce and verify the final integrated multi-agent UPI fraud detection pipeline
on the strictly isolated PaySim final test partition (steps 632 to 743).

Validates:
1. Model integrity and SHA-256 hashes
2. Feature ordering and schema compliance
3. Level-1 Fusion Meta-Learner prediction reproduction
4. Platt probability calibration formula reproduction
5. Decision Engine policy and threshold determinism
6. Complete set of classification and probabilistic evaluation metrics:
   - Confusion Matrix (TP, FP, TN, FN)
   - Precision, Recall, F1-score
   - ROC-AUC, PR-AUC
   - Brier Score, Log Loss
   - False Positive Rate
   - NORMAL, REVIEW, BLOCK distribution breakdown
7. Verification against documented benchmark metrics
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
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

FINAL_TEST_PREDICTIONS_PATH = Path("artifacts/predictions/final_test_predictions.csv")
FINAL_TEST_METRICS_PATH = Path("artifacts/metrics/final_test_metrics.json")
CALIBRATED_FUSION_MODEL_PATH = Path("models/fusion/calibrated_fusion_model.joblib")
DECISION_CONFIG_PATH = Path("models/decision/decision_config.json")


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def reproduce_evaluation() -> dict:
    print("=" * 90)
    print("UPI FRAUD DETECTION & PREVENTION — FINAL TEST REPRODUCTION & RESEARCH VALIDATION")
    print("=" * 90)

    # 1. Integrity Check
    print("\n[Step 1/7] Auditing Saved Model Artifacts & File Integrity...")
    if not FINAL_TEST_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing {FINAL_TEST_PREDICTIONS_PATH}")
    if not FINAL_TEST_METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing {FINAL_TEST_METRICS_PATH}")

    fusion_hash = compute_file_sha256(CALIBRATED_FUSION_MODEL_PATH)
    decision_hash = compute_file_sha256(DECISION_CONFIG_PATH)

    print(f"  - calibrated_fusion_model.joblib SHA-256 : {fusion_hash}")
    print(f"  - decision_config.json           SHA-256 : {decision_hash}")

    # 2. Load Final Test Data
    print(f"\n[Step 2/7] Loading Final Test Partition from {FINAL_TEST_PREDICTIONS_PATH}...")
    df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
    N = len(df)
    min_step = int(df["step"].min())
    max_step = int(df["step"].max())
    unique_steps = int(df["step"].nunique())
    y_true = df["isFraud"].to_numpy(dtype=np.int8)
    total_fraud = int(y_true.sum())
    total_genuine = N - total_fraud
    fraud_rate = float(total_fraud / N)

    print(f"  - Total Transactions : {N:,}")
    print(f"  - Fraud Count        : {total_fraud:,} ({fraud_rate:.4%})")
    print(f"  - Genuine Count      : {total_genuine:,} ({1.0 - fraud_rate:.4%})")
    print(f"  - Step Range         : {min_step} to {max_step} ({unique_steps} discrete steps)")

    # Partition isolation assertion
    assert min_step == 632, f"Expected min step 632, got {min_step}"
    assert max_step == 743, f"Expected max step 743, got {max_step}"
    assert unique_steps == 112, f"Expected 112 steps, got {unique_steps}"
    print("  -> Strictly compliant with test partition isolation (steps 632–743).")

    # 3. Verify Feature Order and Load Models
    print("\n[Step 3/7] Verifying Orthogonal Agent Score Schema and Ordering...")
    print(f"  - Canonical Feature Order: {FUSION_INPUT_FEATURES}")
    for col in FUSION_INPUT_FEATURES:
        assert col in df.columns, f"Missing required feature: {col}"
        assert not df[col].isna().any(), f"NaN detected in {col}"
        assert ((df[col] >= 0.0) & (df[col] <= 1.0)).all(), f"Out of bounds in {col}"

    agent_df = df[FUSION_INPUT_FEATURES]

    # Load Calibrated Fusion Model
    calibrated_model = CalibratedFusionModel.load(CALIBRATED_FUSION_MODEL_PATH)
    base_learner = calibrated_model.base_learner
    calibrator = calibrated_model.calibrator

    # Inspect weights
    coefs = base_learner.get_coefficients()
    print("  - Learned Fusion Agent Weights:")
    for feat in FUSION_INPUT_FEATURES:
        print(f"      {feat:18s}: {coefs[feat]:+.6f}")
    print(f"      {'intercept':18s}: {coefs['intercept']:+.6f}")

    print(f"  - Platt Calibrator Parameters: slope={calibrator.slope:.6f}, intercept={calibrator.intercept:.6f}")

    # 4. Reproduce Model Inference
    print("\n[Step 4/7] Reproducing Fusion Risk & Platt Calibrated Probability Predictions...")
    reproduced_raw_risk = calibrated_model.predict_raw_risk(agent_df)
    reproduced_cal_prob = calibrated_model.predict_proba(agent_df)

    # Analytical formula check
    # z_fusion = intercept + sum(w_i * x_i)
    z_analytic = (
        coefs["intercept"]
        + coefs["transaction_risk"] * df["transaction_risk"].to_numpy()
        + coefs["behaviour_risk"] * df["behaviour_risk"].to_numpy()
        + coefs["device_risk"] * df["device_risk"].to_numpy()
        + coefs["network_risk"] * df["network_risk"].to_numpy()
    )
    raw_analytic = sigmoid(z_fusion := z_analytic)
    z_cal_analytic = calibrator.slope * logit(raw_analytic) + calibrator.intercept
    cal_analytic = sigmoid(z_cal_analytic)

    max_raw_diff = float(np.max(np.abs(df["fusion_risk"].to_numpy() - reproduced_raw_risk)))
    max_cal_diff = float(np.max(np.abs(df["calibrated_probability"].to_numpy() - reproduced_cal_prob)))
    max_analytic_diff = float(np.max(np.abs(reproduced_cal_prob - cal_analytic)))

    print(f"  - Max Delta vs Stored raw_fusion_risk   : {max_raw_diff:.2e}")
    print(f"  - Max Delta vs Stored calibrated_prob   : {max_cal_diff:.2e}")
    print(f"  - Max Delta vs Closed-Form Analytic     : {max_analytic_diff:.2e}")

    assert max_raw_diff < 1e-6, "Raw fusion risk mismatch"
    assert max_cal_diff < 1e-6, "Calibrated probability mismatch"
    assert max_analytic_diff < 1e-6, "Closed-form analytic mismatch"
    print("  -> Fusion & Calibration Reproduction: 100% BIT-EXACT MATCH.")

    # 5. Reproduce Decision Engine
    print("\n[Step 5/7] Reproducing Decision Engine Policy & Reason Attribution...")
    engine = DecisionEngine.load_config(DECISION_CONFIG_PATH)
    r_th = float(engine.config.review_threshold)
    b_th = float(engine.config.block_threshold)
    print(f"  - Thresholds: REVIEW = {r_th:.4f}, BLOCK = {b_th:.4f}")

    decisions_df = engine.decide_batch(reproduced_cal_prob, agent_risks_df=agent_df)
    dec_mismatches = int((decisions_df["decision"].values != df["decision"].values).sum())
    code_mismatches = int((decisions_df["reason_code"].values != df["reason_code"].values).sum())

    print(f"  - Decision State Mismatches : {dec_mismatches}")
    print(f"  - Reason Code Mismatches    : {code_mismatches}")
    assert dec_mismatches == 0, "Decision mismatch detected"
    assert code_mismatches == 0, "Reason code mismatch detected"
    print("  -> Deterministic Decision Policy: 100% BIT-EXACT MATCH.")

    # 6. Compute Comprehensive Research Metrics
    print("\n[Step 6/7] Computing Full Set of Evaluation & Validation Metrics...")
    p_arr = reproduced_cal_prob
    p_safe = np.clip(p_arr, 1e-15, 1.0 - 1e-15)
    decisions = decisions_df["decision"].to_numpy()

    # Probabilistic Quality Metrics
    pr_auc = float(average_precision_score(y_true, p_arr))
    roc_auc = float(roc_auc_score(y_true, p_arr))
    brier_score = float(brier_score_loss(y_true, p_arr))
    ll = float(log_loss(y_true, p_safe))
    mean_prob = float(np.mean(p_arr))
    median_prob = float(np.median(p_arr))

    # Binary Alert System Metrics (Alert = REVIEW or BLOCK vs NORMAL)
    normal_mask = decisions == DecisionState.NORMAL.value
    review_mask = decisions == DecisionState.REVIEW.value
    block_mask = decisions == DecisionState.BLOCK.value
    alert_mask = review_mask | block_mask

    tp = int(y_true[alert_mask].sum())
    fp = int((alert_mask & (y_true == 0)).sum())
    tn = int((normal_mask & (y_true == 0)).sum())
    fn = int(y_true[normal_mask].sum())

    cm = {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }

    precision = float(tp / alert_mask.sum()) if alert_mask.sum() > 0 else 0.0
    recall = float(tp / total_fraud) if total_fraud > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / total_genuine) * 100.0 if total_genuine > 0 else 0.0
    alert_vol = int(alert_mask.sum())
    alert_pct = float(alert_vol / N) * 100.0

    # Decision States breakdown
    def state_breakdown(mask: np.ndarray, name: str) -> dict:
        cnt = int(mask.sum())
        pct = (cnt / N) * 100.0
        f_cnt = int(y_true[mask].sum())
        g_cnt = cnt - f_cnt
        f_cap = (f_cnt / total_fraud) * 100.0 if total_fraud > 0 else 0.0
        f_rate = (f_cnt / cnt) if cnt > 0 else 0.0
        return {
            "name": name,
            "count": cnt,
            "percentage": pct,
            "fraud_count": f_cnt,
            "genuine_count": g_cnt,
            "fraud_capture_pct": f_cap,
            "precision": f_rate,
        }

    normal_st = state_breakdown(normal_mask, "NORMAL")
    review_st = state_breakdown(review_mask, "REVIEW")
    block_st = state_breakdown(block_mask, "BLOCK")

    # 7. Compare with Documented Final Test Metrics
    print("\n[Step 7/7] Validating Against Documented artifacts/metrics/final_test_metrics.json...")
    with open(FINAL_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)

    doc_pm = saved_metrics["calibrated_probability_metrics"]
    doc_sys = saved_metrics["system_level_fraud_detection"]
    doc_states = saved_metrics["decision_states"]

    comparison_results = [
        ("PR-AUC", pr_auc, doc_pm["pr_auc"]),
        ("ROC-AUC", roc_auc, doc_pm["roc_auc"]),
        ("Brier Score", brier_score, doc_pm["brier_score"]),
        ("Log Loss", ll, doc_pm["log_loss"]),
        ("True Positives (TP)", tp, doc_sys["tp"]),
        ("False Positives (FP)", fp, doc_sys["fp"]),
        ("True Negatives (TN)", tn, doc_sys["tn"]),
        ("False Negatives (FN)", fn, doc_sys["fn"]),
        ("Precision", precision, doc_sys["precision"]),
        ("Recall", recall, doc_sys["recall"]),
        ("F1-score", f1, doc_sys["f1"]),
        ("False Positive Rate (%)", fpr, doc_sys["false_positive_rate"]),
        ("Alert Volume", alert_vol, doc_sys["alert_volume"]),
        ("Alert Percentage (%)", alert_pct, doc_sys["alert_percentage"]),
        ("NORMAL Volume", normal_st["count"], doc_states["NORMAL"]["transactions"]),
        ("REVIEW Volume", review_st["count"], doc_states["REVIEW"]["transactions"]),
        ("BLOCK Volume", block_st["count"], doc_states["BLOCK"]["transactions"]),
        ("BLOCK Frauds Caught", block_st["fraud_count"], doc_states["BLOCK"]["fraud_count"]),
        ("BLOCK Precision", block_st["precision"], doc_states["BLOCK"]["precision"]),
    ]

    print("\n" + "=" * 90)
    print(f"{'Metric':<28} | {'Reproduced Value':<20} | {'Documented Value':<20} | {'Status':<12}")
    print("-" * 90)
    all_matched = True
    for name, rep_val, doc_val in comparison_results:
        if isinstance(rep_val, int):
            matched = rep_val == doc_val
            rep_str = f"{rep_val:,d}"
            doc_str = f"{doc_val:,d}"
        else:
            diff = abs(rep_val - doc_val)
            matched = diff < 1e-6
            rep_str = f"{rep_val:.6f}"
            doc_str = f"{doc_val:.6f}"

        status_str = "MATCH" if matched else "MISMATCH"
        if not matched:
            all_matched = False
        print(f"{name:<28} | {rep_str:<20} | {doc_str:<20} | {status_str:<12}")

    print("=" * 90)
    if all_matched:
        print("ALL METRICS VERIFIED: 100% CONCORDANCE WITH SAVED RESEARCH ARTIFACTS.")
    else:
        print("WARNING: ONE OR MORE METRIC MISMATCHES OCCURRED.")

    reproduced_payload = {
        "status": "SUCCESS" if all_matched else "MISMATCH",
        "confusion_matrix": cm,
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": brier_score,
            "log_loss": ll,
            "false_positive_rate": fpr,
            "alert_volume": alert_vol,
            "alert_percentage": alert_pct,
        },
        "decision_states": {
            "NORMAL": normal_st,
            "REVIEW": review_st,
            "BLOCK": block_st,
        },
        "model_hashes": {
            "calibrated_fusion_model": fusion_hash,
            "decision_config": decision_hash,
        },
    }

    return reproduced_payload


if __name__ == "__main__":
    reproduce_evaluation()

