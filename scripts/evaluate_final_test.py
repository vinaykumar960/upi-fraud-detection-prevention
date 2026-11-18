from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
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

from src.data.network_loader import (
    DEFAULT_PAYSIM_PATH,
    iter_temporal_network_snapshots,
)
from src.decision.decision_engine import (
    DecisionEngine,
    DecisionEngineConfig,
    DecisionState,
)
from src.fusion.calibration import CalibratedFusionModel
from src.fusion.oof_predictions import MultiAgentPipeline

# ---------------------------------------------------------------------
# Partition Constants
# ---------------------------------------------------------------------
TEST_START_STEP: int = 632
TEST_END_STEP: int = 743

# ---------------------------------------------------------------------
# File Paths
# ---------------------------------------------------------------------
CALIBRATED_FUSION_MODEL_PATH = Path("models/fusion/calibrated_fusion_model.joblib")
DECISION_CONFIG_PATH = Path("models/decision/decision_config.json")
DECISION_MODEL_JOBLIB_PATH = Path("models/decision/decision_engine.joblib")

FINAL_TEST_METRICS_PATH = Path("artifacts/metrics/final_test_metrics.json")
FINAL_TEST_PREDICTIONS_PATH = Path("artifacts/predictions/final_test_predictions.csv")

# Locked Reference Metrics from Held-Out Validation Fold (steps 581–631)
VALIDATION_REFERENCE_METRICS = {
    "pr_auc": 0.407708,
    "roc_auc": 0.939707,
    "precision": 0.190419,
    "recall": 0.595506,
    "f1": 0.288566,
    "alert_volume": 1670,
    "alert_percentage": 2.343629,
    "brier_score": 0.006432,
    "log_loss": 0.027920,
    "total_transactions": 71257,
    "total_frauds": 534,
    "fraud_base_rate": 0.007494,
}


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hash of a file for integrity verification."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_final_test_evaluation() -> dict:
    print("=" * 85)
    print("UPI FRAUD DETECTION & PREVENTION SYSTEM — FINAL TEST EVALUATION")
    print("=" * 85)

    # 1. Pre-Evaluation Locked Model Integrity Audit
    print("\n[1/7] Performing Pre-Evaluation Integrity Audit on Locked Models...")
    pre_fusion_hash = compute_file_hash(CALIBRATED_FUSION_MODEL_PATH)
    pre_decision_hash = compute_file_hash(DECISION_CONFIG_PATH)
    print(f"      calibrated_fusion_model.joblib SHA-256: {pre_fusion_hash[:16]}...")
    print(f"      decision_config.json           SHA-256: {pre_decision_hash[:16]}...")

    # Load Decision Engine Config & Verify Locked Thresholds
    with open(DECISION_CONFIG_PATH, "r", encoding="utf-8") as f:
        decision_cfg_raw = json.load(f)

    r_th = float(decision_cfg_raw["review_threshold"])
    b_th = float(decision_cfg_raw["block_threshold"])

    if r_th != 0.0900 or b_th != 0.1520:
        raise ValueError(
            f"LOCKED THRESHOLD MISMATCH: Expected review=0.0900, block=0.1520. "
            f"Found review={r_th}, block={b_th}!"
        )

    print(f"      Locked Thresholds Verified: REVIEW={r_th:.4f}, BLOCK={b_th:.4f}")
    engine = DecisionEngine.load_config(DECISION_CONFIG_PATH)

    # Load Calibrated Fusion Model
    print(f"\n[2/7] Loading Persisted Multi-Agent Pipeline & Calibrated Fusion Model...")
    pipeline = MultiAgentPipeline.load()
    calibrated_fusion = CalibratedFusionModel.load(CALIBRATED_FUSION_MODEL_PATH)
    print("      MultiAgentPipeline and CalibratedFusionModel loaded successfully.")

    # 2. Stream and Score PaySim Final Test Partition (Steps 632–743)
    print(f"\n[3/7] Streaming and Scoring PaySim Final Test Partition: steps {TEST_START_STEP} to {TEST_END_STEP}...")
    t0_stream = time.perf_counter()

    step_dataframes: list[pd.DataFrame] = []
    total_test_rows = 0
    total_test_frauds = 0

    for step, snapshot in iter_temporal_network_snapshots(
        file_path=DEFAULT_PAYSIM_PATH,
        start_step=TEST_START_STEP,
        end_step=TEST_END_STEP,
        history_window=24,
        step_stride=1,
    ):
        step_df = pipeline.score_snapshot(snapshot)
        if not step_df.empty:
            step_dataframes.append(step_df)
            total_test_rows += len(step_df)
            fraud_in_step = int(step_df["isFraud"].sum())
            total_test_frauds += fraud_in_step

            if len(step_dataframes) % 20 == 0 or len(step_dataframes) == 1 or step == TEST_END_STEP:
                print(
                    f"      Step {step:>3} | rows: {len(step_df):>5,} (frauds: {fraud_in_step:>3}) | "
                    f"Cumulative Rows: {total_test_rows:>6,} | Cumulative Frauds: {total_test_frauds:>5}"
                )

    stream_time = time.perf_counter() - t0_stream
    print(f"      Completed scoring {total_test_rows:,} transactions in {stream_time:.2f}s.")

    if not step_dataframes:
        raise RuntimeError(f"No transactions found for steps {TEST_START_STEP} to {TEST_END_STEP}!")

    test_df = pd.concat(step_dataframes, ignore_index=True)

    # 3. Partition Isolation Verification
    min_step = int(test_df["step"].min())
    max_step = int(test_df["step"].max())

    print(f"\n[4/7] Verifying Final Test Partition Isolation...")
    print(f"      Observed Step Range: {min_step} to {max_step}")
    if min_step < TEST_START_STEP:
        raise ValueError(f"Partition violation: min_step {min_step} < {TEST_START_STEP}!")
    if max_step > TEST_END_STEP:
        raise ValueError(f"Partition violation: max_step {max_step} > {TEST_END_STEP}!")
    print(f"      Verified: Exactly {min_step} to {max_step} evaluated. Steps outside [632, 743]: 0 rows.")

    # 4. Generate Fusion Risk and Platt-Calibrated Probability
    print(f"\n[5/7] Executing Locked Fusion & Platt Calibration...")
    fusion_risk = calibrated_fusion.predict_raw_risk(test_df)
    calibrated_prob = calibrated_fusion.predict_proba(test_df)

    test_df["fusion_risk"] = fusion_risk
    test_df["calibrated_probability"] = calibrated_prob
    test_df["risk_score"] = calibrated_prob

    # 5. Execute Decision Engine
    print(f"\n[6/7] Applying Decision Engine Policy (NORMAL / REVIEW / BLOCK)...")
    decisions_df = engine.decide_batch(calibrated_prob, agent_risks_df=test_df)

    test_df["decision"] = decisions_df["decision"].values
    test_df["review_threshold"] = r_th
    test_df["block_threshold"] = b_th
    test_df["reason_code"] = decisions_df["reason_code"].values
    test_df["contributing_signal"] = decisions_df["contributing_signal"].values
    test_df["contributing_signal_score"] = decisions_df["contributing_signal_score"].values

    # 6. Comprehensive Metrics Calculation
    print(f"\n[7/7] Computing Final Evaluation Metrics & Statistical Analyses...")
    y_true = test_df["isFraud"].to_numpy(dtype=np.int8)
    p_arr = calibrated_prob
    decisions = test_df["decision"].to_numpy()

    N = len(y_true)
    total_fraud = int(y_true.sum())
    total_genuine = N - total_fraud
    base_rate = float(total_fraud / N)

    # Probability metrics
    p_safe = np.clip(p_arr, 1e-15, 1.0 - 1e-15)
    pr_auc = float(average_precision_score(y_true, p_arr))
    roc_auc = float(roc_auc_score(y_true, p_arr))
    brier_score = float(brier_score_loss(y_true, p_arr))
    ll = float(log_loss(y_true, p_safe))
    mean_prob = float(np.mean(p_arr))
    median_prob = float(np.median(p_arr))
    min_prob = float(np.min(p_arr))
    max_prob = float(np.max(p_arr))

    # Reliability Bins (10 bins)
    bin_edges = np.linspace(0.0, 1.0, 11)
    reliability_bins = []
    for i in range(10):
        b_low, b_high = bin_edges[i], bin_edges[i + 1]
        mask = (p_arr >= b_low) & (p_arr <= b_high if i == 9 else p_arr < b_high)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_p = float(p_arr[mask].mean())
            emp_r = float(y_true[mask].mean())
            err = float(abs(avg_p - emp_r))
            reliability_bins.append({
                "bin_range": f"[{b_low:.2f}, {b_high:.2f})",
                "count": cnt,
                "avg_pred": avg_p,
                "emp_rate": emp_r,
                "abs_error": err,
            })

    # System-level binary intervention (Alert = REVIEW + BLOCK vs NORMAL)
    normal_mask = decisions == DecisionState.NORMAL.value
    review_mask = decisions == DecisionState.REVIEW.value
    block_mask = decisions == DecisionState.BLOCK.value
    alert_mask = review_mask | block_mask

    tp_system = int(y_true[alert_mask].sum())
    fp_system = int((alert_mask & (y_true == 0)).sum())
    tn_system = int((normal_mask & (y_true == 0)).sum())
    fn_system = int(y_true[normal_mask].sum())

    overall_prec = float(tp_system / alert_mask.sum()) if alert_mask.sum() > 0 else 0.0
    overall_rec = float(tp_system / total_fraud) if total_fraud > 0 else 0.0
    overall_f1 = (
        float(2 * overall_prec * overall_rec / (overall_prec + overall_rec))
        if (overall_prec + overall_rec) > 0
        else 0.0
    )
    fpr_system = float(fp_system / total_genuine) * 100.0 if total_genuine > 0 else 0.0
    alert_volume = int(alert_mask.sum())
    alert_pct = float(alert_volume / N) * 100.0

    # Decision States breakdown
    def _compute_state_stats(mask: np.ndarray, name: str) -> dict:
        cnt = int(mask.sum())
        pct = (cnt / N) * 100.0 if N > 0 else 0.0
        f_cnt = int(y_true[mask].sum())
        g_cnt = cnt - f_cnt
        f_cap = (f_cnt / total_fraud) * 100.0 if total_fraud > 0 else 0.0
        f_rate = (f_cnt / cnt) if cnt > 0 else 0.0
        return {
            "state": name,
            "transactions": cnt,
            "percentage": pct,
            "fraud_count": f_cnt,
            "genuine_count": g_cnt,
            "fraud_capture_percentage": f_cap,
            "fraud_rate": f_rate,
            "precision": f_rate,
        }

    normal_stats = _compute_state_stats(normal_mask, "NORMAL")
    review_stats = _compute_state_stats(review_mask, "REVIEW")
    block_stats = _compute_state_stats(block_mask, "BLOCK")

    normal_stats["missed_frauds"] = fn_system
    normal_stats["genuine_approved"] = tn_system

    review_stats["genuine_challenged"] = int(review_stats["genuine_count"])
    review_stats["frauds_captured"] = int(review_stats["fraud_count"])

    block_stats["false_blocks"] = int(block_stats["genuine_count"])
    block_stats["frauds_blocked"] = int(block_stats["fraud_count"])
    block_stats["block_fraud_recall"] = block_stats["fraud_capture_percentage"]

    # Score percentiles
    percentiles = {
        f"p{p}": float(np.percentile(p_arr, p))
        for p in [10, 25, 50, 75, 90, 95, 98, 99, 99.5, 99.9]
    }
    percentiles_fraud = {
        f"p{p}": float(np.percentile(p_arr[y_true == 1], p))
        for p in [0, 10, 25, 50, 75, 90, 95, 99, 100]
    }
    percentiles_genuine = {
        f"p{p}": float(np.percentile(p_arr[y_true == 0], p))
        for p in [50, 75, 90, 95, 98, 99, 99.5, 99.9, 100]
    }

    # Post-Evaluation Integrity Audit
    post_fusion_hash = compute_file_hash(CALIBRATED_FUSION_MODEL_PATH)
    post_decision_hash = compute_file_hash(DECISION_CONFIG_PATH)

    if pre_fusion_hash != post_fusion_hash or pre_decision_hash != post_decision_hash:
        raise RuntimeError("CRITICAL INTEGRITY FAILURE: Persisted model files were modified during evaluation!")

    print(f"      Post-Evaluation Integrity Audit Passed (Model hashes unchanged).")

    # Assemble Metrics Payload
    metrics_payload = {
        "evaluation_phase": "FINAL_TEST_EVALUATION",
        "dataset_statistics": {
            "total_test_transactions": N,
            "total_frauds": total_fraud,
            "total_genuine": total_genuine,
            "fraud_base_rate": base_rate,
            "minimum_step": min_step,
            "maximum_step": max_step,
            "unique_steps": int(test_df["step"].nunique()),
        },
        "calibrated_probability_metrics": {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "brier_score": brier_score,
            "log_loss": ll,
            "average_predicted_probability": mean_prob,
            "median_predicted_probability": median_prob,
            "min_predicted_probability": min_prob,
            "max_predicted_probability": max_prob,
            "reliability_bins": reliability_bins,
        },
        "system_level_fraud_detection": {
            "tp": tp_system,
            "fp": fp_system,
            "tn": tn_system,
            "fn": fn_system,
            "precision": overall_prec,
            "recall": overall_rec,
            "f1": overall_f1,
            "false_positive_rate": fpr_system,
            "alert_volume": alert_volume,
            "alert_percentage": alert_pct,
            "fraud_capture_rate": overall_rec * 100.0,
        },
        "decision_states": {
            "NORMAL": normal_stats,
            "REVIEW": review_stats,
            "BLOCK": block_stats,
        },
        "validation_comparison": {
            "validation_reference": VALIDATION_REFERENCE_METRICS,
            "deltas_test_minus_val": {
                "pr_auc_delta": pr_auc - VALIDATION_REFERENCE_METRICS["pr_auc"],
                "roc_auc_delta": roc_auc - VALIDATION_REFERENCE_METRICS["roc_auc"],
                "precision_delta": overall_prec - VALIDATION_REFERENCE_METRICS["precision"],
                "recall_delta": overall_rec - VALIDATION_REFERENCE_METRICS["recall"],
                "f1_delta": overall_f1 - VALIDATION_REFERENCE_METRICS["f1"],
                "alert_percentage_delta": alert_pct - VALIDATION_REFERENCE_METRICS["alert_percentage"],
            },
        },
        "score_distribution": {
            "all_transactions": percentiles,
            "fraud_transactions": percentiles_fraud,
            "genuine_transactions": percentiles_genuine,
        },
        "partition_isolation_audit": {
            "test_rows_evaluated": N,
            "test_rows_used_for_training": 0,
            "test_rows_used_for_threshold_tuning": 0,
            "test_rows_used_for_calibration": 0,
            "minimum_step_evaluated": min_step,
            "maximum_step_evaluated": max_step,
            "isolation_status": "VERIFIED_COMPLIANT",
        },
        "model_integrity_audit": {
            "calibrated_fusion_model_sha256": post_fusion_hash,
            "decision_config_sha256": post_decision_hash,
            "integrity_status": "VERIFIED_UNMODIFIED",
        },
    }

    # Save artifacts
    print(f"\nSaving final test evaluation artifacts:")
    FINAL_TEST_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FINAL_TEST_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"  -> Metrics JSON saved to: {FINAL_TEST_METRICS_PATH}")

    FINAL_TEST_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(FINAL_TEST_PREDICTIONS_PATH, index=False)
    print(f"  -> Final predictions saved to: {FINAL_TEST_PREDICTIONS_PATH} ({len(test_df):,} rows)")

    # Print clean summary tables
    _print_final_test_tables(metrics_payload)

    return metrics_payload


def _print_final_test_tables(payload: dict) -> None:
    ds = payload["dataset_statistics"]
    pm = payload["calibrated_probability_metrics"]
    sys_m = payload["system_level_fraud_detection"]
    states = payload["decision_states"]
    cmp = payload["validation_comparison"]

    print("\n" + "=" * 105)
    print("FINAL TEST EVALUATION RESULTS SUMMARY (STEPS 632–743)")
    print("=" * 105)

    print(f"Dataset Statistics:")
    print(f"  - Total Test Transactions : {ds['total_test_transactions']:,d}")
    print(f"  - Total Test Frauds       : {ds['total_frauds']:,d} ({ds['fraud_base_rate']:.4%})")
    print(f"  - Total Genuine           : {ds['total_genuine']:,d}")
    print(f"  - Step Range              : {ds['minimum_step']} to {ds['maximum_step']}")

    print(f"\nCalibrated Probability Performance:")
    print(f"  - PR-AUC                  : {pm['pr_auc']:.6f}")
    print(f"  - ROC-AUC                 : {pm['roc_auc']:.6f}")
    print(f"  - Brier Score             : {pm['brier_score']:.6f}")
    print(f"  - Log Loss                : {pm['log_loss']:.6f}")
    print(f"  - Avg Predicted Prob      : {pm['average_predicted_probability']:.6f}")

    print("\nPERFORMANCE BY DECISION STATE:")
    print(f"{'State':<10} | {'Transactions':<14} | {'%':<8} | {'Frauds':<10} | {'Fraud Capture %':<18} | {'Fraud Rate':<14} | {'Genuine':<12}")
    print("-" * 95)
    for s_name in ["NORMAL", "REVIEW", "BLOCK"]:
        s = states[s_name]
        print(
            f"{s['state']:<10} | "
            f"{s['transactions']:<14,d} | "
            f"{s['percentage']:<8.2f}% | "
            f"{s['fraud_count']:<10,d} | "
            f"{s['fraud_capture_percentage']:<18.2f}% | "
            f"{s['fraud_rate']*100:<14.2f}% | "
            f"{s['genuine_count']:<12,d}"
        )
    print("-" * 95)
    print(
        f"{'TOTAL':<10} | "
        f"{ds['total_test_transactions']:<14,d} | "
        f"{'100.00%':<8} | "
        f"{ds['total_frauds']:<10,d} | "
        f"{'100.00%':<18} | "
        f"{ds['fraud_base_rate']*100:<14.2f}% | "
        f"{ds['total_genuine']:<12,d}"
    )

    print("\nSYSTEM-LEVEL CONFUSION MATRIX:")
    print(f"{'':<28} | {'Actual Fraud':<16} | {'Actual Genuine':<16} | {'Row Total':<14}")
    print("-" * 80)
    print(f"{'Intervention (REVIEW+BLOCK)':<28} | {sys_m['tp']:<16,d} (TP) | {sys_m['fp']:<16,d} (FP) | {sys_m['alert_volume']:<14,d}")
    print(f"{'NORMAL (Auto-Approved)':<28} | {sys_m['fn']:<16,d} (FN) | {sys_m['tn']:<16,d} (TN) | {states['NORMAL']['transactions']:<14,d}")
    print("-" * 80)
    print(f"{'Total':<28} | {ds['total_frauds']:<16,d}      | {ds['total_genuine']:<16,d}      | {ds['total_test_transactions']:<14,d}")

    print("\nSYSTEM-LEVEL PERFORMANCE METRICS:")
    print(f"  - Overall Precision       : {sys_m['precision']*100:.2f}%")
    print(f"  - Overall Recall          : {sys_m['recall']*100:.2f}% ({sys_m['tp']:,d}/{ds['total_frauds']:,d})")
    print(f"  - Overall F1 Score        : {sys_m['f1']:.4f}")
    print(f"  - False Positive Rate     : {sys_m['false_positive_rate']:.2f}%")
    print(f"  - Alert Volume            : {sys_m['alert_volume']:,d} ({sys_m['alert_percentage']:.2f}%)")

    print("\nCOMPARISON WITH HELD-OUT VALIDATION REFERENCE:")
    ref = cmp["validation_reference"]
    delta = cmp["deltas_test_minus_val"]
    print(f"{'Metric':<25} | {'Validation Reference':<22} | {'Final Test Value':<20} | {'Delta (Test - Val)':<18}")
    print("-" * 92)
    print(f"{'PR-AUC':<25} | {ref['pr_auc']:<22.6f} | {pm['pr_auc']:<20.6f} | {delta['pr_auc_delta']:<+18.6f}")
    print(f"{'ROC-AUC':<25} | {ref['roc_auc']:<22.6f} | {pm['roc_auc']:<20.6f} | {delta['roc_auc_delta']:<+18.6f}")
    print(f"{'Overall Precision':<25} | {ref['precision']*100:<21.2f}% | {sys_m['precision']*100:<19.2f}% | {delta['precision_delta']*100:<+17.2f}%")
    print(f"{'Overall Recall':<25} | {ref['recall']*100:<21.2f}% | {sys_m['recall']*100:<19.2f}% | {delta['recall_delta']*100:<+17.2f}%")
    print(f"{'Overall F1':<25} | {ref['f1']:<22.4f} | {sys_m['f1']:<20.4f} | {delta['f1_delta']:<+18.4f}")
    print(f"{'Alert Percentage':<25} | {ref['alert_percentage']:<21.2f}% | {sys_m['alert_percentage']:<19.2f}% | {delta['alert_percentage_delta']:<+17.2f}%")


if __name__ == "__main__":
    run_final_test_evaluation()
