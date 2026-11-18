from __future__ import annotations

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

from src.decision.decision_engine import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    MAX_ALLOWED_STEP,
    DecisionEngine,
    DecisionEngineConfig,
    DecisionState,
)

# File Paths
CALIBRATED_PREDICTIONS_PATH = Path("artifacts/predictions/fusion_val_predictions_calibrated.csv")
DECISION_CONFIG_JSON_PATH = Path("models/decision/decision_config.json")
DECISION_MODEL_JOBLIB_PATH = Path("models/decision/decision_engine.joblib")
DECISION_METRICS_PATH = Path("artifacts/metrics/decision_engine_metrics.json")
DECISION_PREDICTIONS_PATH = Path("artifacts/predictions/decision_val_predictions.csv")


def run_decision_engine_phase() -> dict:
    print("=" * 80)
    print("UPI Fraud Detection - Decision Engine Phase")
    print("=" * 80)

    # 1. Verification of Calibrated Input Data
    if not CALIBRATED_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Calibrated validation predictions not found at {CALIBRATED_PREDICTIONS_PATH}. "
            "Please run probability calibration first."
        )

    print(f"\n[1/6] Loading calibrated validation predictions from: {CALIBRATED_PREDICTIONS_PATH}")
    df = pd.read_csv(CALIBRATED_PREDICTIONS_PATH)
    print(f"      Total rows: {len(df):,}")
    print(f"      Step range: {df['step'].min()} to {df['step'].max()} (unique: {df['step'].nunique()})")
    print(f"      Total fraud: {df['isFraud'].sum():,} ({df['isFraud'].mean():.4%})")

    # 2. Strict Partition Isolation Audit
    print(f"\n[2/6] Auditing partition isolation...")
    max_step = int(df["step"].max())
    if max_step > MAX_ALLOWED_STEP:
        raise ValueError(
            f"CRITICAL TEST PARTITION LEAKAGE: Max step is {max_step} > {MAX_ALLOWED_STEP}! "
            "Access to test partition (steps 632-743) is strictly forbidden."
        )
    print(f"      Maximum PaySim step in dataset: {max_step} <= {MAX_ALLOWED_STEP} [PASSED]")
    print(f"      Test partition (steps 632-743) rows accessed: 0 [ISOLATED]")

    # 3. Chronological Partition Separation
    print(f"\n[3/6] Applying chronological train/validation partition separation...")
    train_mask = df["split"] == "train_fold"
    val_mask = df["split"] == "val_fold"

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()

    print(f"      Training Fold   (steps {train_df['step'].min()}-{train_df['step'].max()}): "
          f"{len(train_df):,} rows | {train_df['isFraud'].sum():,} frauds ({train_df['isFraud'].mean():.4%})")
    print(f"      Held-Out Val Fold (steps {val_df['step'].min()}-{val_df['step'].max()}): "
          f"{len(val_df):,} rows | {val_df['isFraud'].sum():,} frauds ({val_df['isFraud'].mean():.4%})")

    # 4. Instantiate DecisionEngine with Final Selected Thresholds
    # Selected on training fold (steps 522-580): review=0.0900, block=0.1520
    r_th = DEFAULT_REVIEW_THRESHOLD
    b_th = DEFAULT_BLOCK_THRESHOLD

    print(f"\n[4/6] Initializing Decision Engine with selected thresholds:")
    print(f"      REVIEW Threshold: {r_th:.4f} (Elbow point optimizing measurable precision/alert-volume trade-off)")
    print(f"      BLOCK Threshold : {b_th:.4f} (F1-optimal threshold on training fold: F1=0.4422, Precision=52.03%)")

    config = DecisionEngineConfig(
        review_threshold=r_th,
        block_threshold=b_th,
        version="1.0.0",
        calibrated_model_source="models/fusion/calibrated_fusion_model.joblib",
        selection_methodology=(
            "Empirical trade-off optimization on chronological training fold (steps 522-580). "
            "Block threshold set at 0.1520 to maximize training-fold F1 score (0.4422). "
            "Review threshold set at 0.0900 based on the measurable precision/alert-volume trade-off elbow."
        ),
    )
    engine = DecisionEngine(config=config)

    # 5. Evaluate on Training Fold (Threshold Tuning Benchmark)
    print(f"\n[5/6] Evaluating Decision Policy on Training Fold (steps 522-580)...")
    train_eval = engine.evaluate(train_df, y_true_col="isFraud", prob_col="fusion_prob_calibrated")

    # Print Train Fold Results
    print("\n" + "=" * 90)
    print("TRAINING FOLD RESULTS (STEPS 522–580) — THRESHOLD SELECTION BENCHMARK")
    print("=" * 90)
    _print_evaluation_table(train_eval)

    # 6. Evaluate on Held-Out Validation Fold (Strict Evaluation ONLY)
    print(f"\n[6/6] Evaluating Decision Policy on Held-Out Validation Fold (steps 581-631)...")
    val_eval = engine.evaluate(val_df, y_true_col="isFraud", prob_col="fusion_prob_calibrated")

    print("\n" + "=" * 90)
    print("HELD-OUT VALIDATION RESULTS (STEPS 581–631) — UNSEEN TEMPORAL VALIDATION")
    print("=" * 90)
    _print_evaluation_table(val_eval)

    # 7. Process Full Validation Dataset & Save Predictions
    scored_full = engine.process_dataframe(df, prob_col="fusion_prob_calibrated")

    print(f"\nSaving Decision Engine configuration and artifacts:")
    DECISION_CONFIG_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine.save_config(DECISION_CONFIG_JSON_PATH)
    print(f"  -> Config JSON saved to: {DECISION_CONFIG_JSON_PATH}")

    DECISION_MODEL_JOBLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine.save(DECISION_MODEL_JOBLIB_PATH)
    print(f"  -> Engine Joblib saved to: {DECISION_MODEL_JOBLIB_PATH}")

    DECISION_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "phase": "Decision Engine",
        "selected_thresholds": {
            "review_threshold": r_th,
            "block_threshold": b_th,
        },
        "threshold_selection_methodology": config.selection_methodology,
        "train_fold_evaluation": train_eval,
        "held_out_validation_evaluation": val_eval,
    }
    with open(DECISION_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"  -> Metrics JSON saved to: {DECISION_METRICS_PATH}")

    DECISION_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored_full.to_csv(DECISION_PREDICTIONS_PATH, index=False)
    print(f"  -> Scored predictions saved to: {DECISION_PREDICTIONS_PATH}")

    print("\nDecision Engine Phase completed successfully.")
    return metrics_payload


def _print_evaluation_table(eval_dict: dict) -> None:
    tot_tx = eval_dict["total_transactions"]
    tot_f = eval_dict["total_fraud_cases"]
    ov = eval_dict["overall_system"]
    st = eval_dict["states"]

    norm = st["NORMAL"]
    rev = st["REVIEW"]
    blk = st["BLOCK"]

    print(f"NORMAL State (Auto-Approved):")
    print(f"  - Transactions : {norm['transactions']:,d} ({norm['percentage_transactions']:.2f}%)")
    print(f"  - Fraud Count  : {norm['fraud_count']:,d} (Missed Frauds / System FN)")
    print(f"  - Fraud Rate   : {norm['fraud_rate']*100:.4f}% ({norm['fraud_count']}/{norm['transactions']})")
    print(f"  - Genuine Approved (System TN): {norm['genuine_count']:,d}")

    print(f"\nREVIEW State (Step-Up Challenge):")
    print(f"  - Transactions : {rev['transactions']:,d} ({rev['percentage_transactions']:.2f}%)")
    print(f"  - Fraud Captured: {rev['fraud_count']:,d} ({rev['fraud_capture_recall']:.2f}% of all frauds)")
    print(f"  - Precision    : {rev['precision']*100:.2f}% ({rev['fraud_count']}/{rev['transactions']})")
    print(f"  - Genuine Challenged: {rev['genuine_count']:,d}")

    print(f"\nBLOCK State (Auto-Declined):")
    print(f"  - Transactions : {blk['transactions']:,d} ({blk['percentage_transactions']:.2f}%)")
    print(f"  - Fraud Captured: {blk['fraud_count']:,d} ({blk['fraud_capture_recall']:.2f}% of all frauds)")
    print(f"  - Precision    : {blk['precision']*100:.2f}% ({blk['fraud_count']}/{blk['transactions']})")
    print(f"  - False Blocks : {blk['genuine_count']:,d}")

    print(f"\nSYSTEM LEVEL (Alert = REVIEW + BLOCK vs NORMAL):")
    print(f"  - True Positives  (TP) : {ov['tp']:,d} (Total Frauds Captured across REVIEW + BLOCK)")
    print(f"  - False Positives (FP) : {ov['fp']:,d} (Total Genuine Challenged or Blocked)")
    print(f"  - True Negatives  (TN) : {ov['tn']:,d} (Genuine Auto-Approved as NORMAL)")
    print(f"  - False Negatives (FN) : {ov['fn']:,d} (Frauds Missed in NORMAL)")
    print(f"  - Overall Precision    : {ov['overall_precision']*100:.2f}%")
    print(f"  - Overall Recall       : {ov['overall_recall']*100:.2f}% ({ov['tp']}/{tot_f})")
    print(f"  - Overall F1 Score     : {ov['overall_f1']:.4f}")
    print(f"  - Alert Volume         : {ov['alert_volume_count']:,d} ({ov['alert_volume_percentage']:.2f}%)")
    print(f"  - False Positive Rate  : {ov['false_positive_rate']:.2f}%")


if __name__ == "__main__":
    run_decision_engine_phase()
