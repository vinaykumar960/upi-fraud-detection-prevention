from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Ensure workspace root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

from src.fusion.fusion_model import (
    FUSION_INPUT_FEATURES,
    FusionMetaLearner,
)

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
ALIGNED_VALIDATION_DATA_PATH = Path("artifacts/predictions/fusion_validation_aligned.csv")
MODEL_OUTPUT_PATH = Path("models/fusion/fusion_model.joblib")
METRICS_OUTPUT_PATH = Path("artifacts/metrics/fusion_metrics.json")
VAL_PREDICTIONS_OUTPUT_PATH = Path("artifacts/predictions/fusion_val_predictions.csv")
CURVES_OUTPUT_PATH = Path("artifacts/plots/fusion_validation_curves.png")


def save_evaluation_curves(y_true, probabilities, output_path: Path) -> None:
    """Save ROC and Precision-Recall curves for held-out validation predictions."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities).reshape(-1)

    if len(np.unique(y_true)) < 2:
        print("Curve plot skipped: validation labels contain only one class.")
        return

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    roc_auc = roc_auc_score(y_true, probabilities)
    pr_auc = average_precision_score(y_true, probabilities)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(fpr, tpr, label=f"Fusion ROC (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axes[0].set_title("Fusion Meta-Learner - ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, label=f"Fusion PR (AP = {pr_auc:.4f})")
    axes[1].axhline(
        y=float(np.mean(y_true)),
        linestyle="--",
        label=f"Fraud prevalence = {np.mean(y_true):.4f}",
    )
    axes[1].set_title("Fusion Meta-Learner - Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.suptitle("Held-Out Validation Fold (Steps 581–631)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved evaluation curves: {output_path}")


# ---------------------------------------------------------------------
# Partition Guard Bounds
# ---------------------------------------------------------------------
MAX_ALLOWED_STEP = 631  # Final test partition starts at step 632
TRAIN_SPLIT_STEP = 580  # Chronological internal split point (steps 522-580 vs 581-631)


def train_and_evaluate_fusion() -> tuple[FusionMetaLearner, dict, pd.DataFrame]:
    print("=" * 70)
    print("UPI Fraud Detection - Fusion Meta-Learner Training")
    print("=" * 70)

    # 1. Load aligned validation dataset
    if not ALIGNED_VALIDATION_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Aligned validation dataset not found at {ALIGNED_VALIDATION_DATA_PATH}. "
            "Please generate it first."
        )

    print(f"\n[1/6] Loading aligned validation data from: {ALIGNED_VALIDATION_DATA_PATH}")
    df = pd.read_csv(ALIGNED_VALIDATION_DATA_PATH)
    print(f"      Total rows: {len(df):,}")
    print(f"      Steps: {df['step'].min()} to {df['step'].max()} (total unique: {df['step'].nunique()})")
    print(f"      Total fraud: {df['isFraud'].sum():,} ({df['isFraud'].mean():.4%})")

    # 2. Strict Partition Isolation Guard
    if df["step"].max() > MAX_ALLOWED_STEP:
        raise ValueError(
            f"CRITICAL LEAKAGE DETECTED: Data contains step {df['step'].max()} > {MAX_ALLOWED_STEP}. "
            "Final test partition (steps 632–743) must remain strictly locked!"
        )
    print(f"\n[2/6] Verifying test partition isolation...")
    print(f"      Max step is {df['step'].max()} <= {MAX_ALLOWED_STEP}. Test partition is completely isolated.")

    # 3. Time-Aware Chronological Split
    print(f"\n[3/6] Applying chronological internal train/validation split at step {TRAIN_SPLIT_STEP}...")
    train_mask = df["step"] <= TRAIN_SPLIT_STEP
    val_mask = df["step"] > TRAIN_SPLIT_STEP

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[val_mask].copy()

    print(f"      Train fold: steps {train_df['step'].min()}–{train_df['step'].max()} | "
          f"{len(train_df):,} rows | {train_df['isFraud'].sum():,} frauds ({train_df['isFraud'].mean():.4%})")
    print(f"      Val fold:   steps {val_df['step'].min()}–{val_df['step'].max()} | "
          f"{len(val_df):,} rows | {val_df['isFraud'].sum():,} frauds ({val_df['isFraud'].mean():.4%})")

    # Verify input features strictly
    print(f"\n[4/6] Enforcing strictly the 4 input risk features...")
    print(f"      Features: {FUSION_INPUT_FEATURES}")
    print("      Strictly excluding: step, nameOrig, nameDest, amount, raw PaySim features, test data")

    X_train = train_df[FUSION_INPUT_FEATURES]
    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)

    X_val = val_df[FUSION_INPUT_FEATURES]
    y_val = val_df["isFraud"].to_numpy(dtype=np.int8)

    # 4. Train Fusion Meta-Learner (Regularized Logistic Regression with balanced weights)
    print(f"\n[5/6] Fitting FusionMetaLearner (Regularized Logistic Regression, class_weight='balanced')...")
    fusion_learner = FusionMetaLearner(
        C=0.1,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    t_train_start = time.perf_counter()
    fusion_learner.fit(X_train, y_train)
    fit_duration = time.perf_counter() - t_train_start
    print(f"      Fit completed in {fit_duration:.3f}s")

    # Tune threshold on training fold ONLY (no future data leakage)
    tuned_threshold, train_f1 = fusion_learner.tune_threshold(X_train, y_train, metric="f1")
    print(f"      Tuned threshold (optimizing F1 on train fold): {tuned_threshold:.4f} (Train F1: {train_f1:.4f})")

    coefficients = fusion_learner.get_coefficients()
    print("      Learned Agent Coefficients:")
    for feat in FUSION_INPUT_FEATURES:
        print(f"        - {feat:18s}: {coefficients[feat]:+.4f}")
    print(f"        - {'intercept':18s}: {coefficients['intercept']:+.4f}")

    # 5. Evaluate on Held-Out Validation Fold
    print(f"\n[6/6] Evaluating on held-out temporal validation fold (steps 581–631)...")

    val_metrics = fusion_learner.evaluate(X_val, y_val, threshold=tuned_threshold)
    val_metrics_th50 = fusion_learner.evaluate(X_val, y_val, threshold=0.5)

    # Generate curves using probabilities from the held-out validation fold
    val_probabilities_for_curves = fusion_learner.predict_proba(X_val)
    save_evaluation_curves(
        y_val,
        val_probabilities_for_curves,
        CURVES_OUTPUT_PATH,
    )

    # Full validation partition evaluation
    X_full = df[FUSION_INPUT_FEATURES]
    y_full = df["isFraud"].to_numpy(dtype=np.int8)
    full_metrics = fusion_learner.evaluate(X_full, y_full, threshold=tuned_threshold)

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS (HELD-OUT TEMPORAL VALIDATION FOLD)")
    print("=" * 70)
    print(f"  Primary Metric: PR-AUC = {val_metrics['pr_auc']:.6f}")
    print(f"  ROC-AUC                = {val_metrics['roc_auc']:.6f}")
    print(f"  Tuned Threshold        = {val_metrics['threshold']:.4f}")
    print(f"  Precision              = {val_metrics['precision']:.6f}")
    print(f"  Recall                 = {val_metrics['recall']:.6f}")
    print(f"  F1 Score               = {val_metrics['f1']:.6f}")
    print("\n  Confusion Matrix (Tuned Threshold):")
    cm = val_metrics["confusion_matrix"]
    print(f"    TN: {cm['tn']:,} | FP: {cm['fp']:,}")
    print(f"    FN: {cm['fn']:,} | TP: {cm['tp']:,}")
    print("\n  Comparison at Default Threshold (0.50):")
    print(f"    Precision @ 0.50     = {val_metrics_th50['precision']:.6f}")
    print(f"    Recall    @ 0.50     = {val_metrics_th50['recall']:.6f}")
    print(f"    F1        @ 0.50     = {val_metrics_th50['f1']:.6f}")
    cm50 = val_metrics_th50["confusion_matrix"]
    print(f"    TN: {cm50['tn']:,} | FP: {cm50['fp']:,} | FN: {cm50['fn']:,} | TP: {cm50['tp']:,}")

    print("\n  Predicted Probability Distribution:")
    pd_stats = val_metrics["probability_distribution"]
    print(f"    Min:  {pd_stats['min']:.6f} | Max:  {pd_stats['max']:.6f}")
    print(f"    Mean: {pd_stats['mean']:.6f} | Std: {pd_stats['std']:.6f}")
    print(f"    p10:  {pd_stats['p10']:.6f} | p25:  {pd_stats['p25']:.6f}")
    print(f"    p50:  {pd_stats['p50']:.6f} | p75:  {pd_stats['p75']:.6f}")
    print(f"    p90:  {pd_stats['p90']:.6f} | p99:  {pd_stats['p99']:.6f}")

    print("\n  Inference Performance:")
    inf = val_metrics["inference_time"]
    print(f"    Total inference time : {inf['total_seconds']:.4f} s")
    print(f"    Throughput           : {inf['rows_per_second']:,.1f} rows/s")
    print(f"    Latency per row      : {inf['latency_per_row_ms']:.6f} ms")

    # Generate full prediction DataFrame
    df_preds = df.copy()
    df_preds["split"] = np.where(df_preds["step"] <= TRAIN_SPLIT_STEP, "train_fold", "val_fold")
    df_preds["fusion_risk"] = fusion_learner.predict_proba(X_full)
    df_preds["fusion_prediction"] = (df_preds["fusion_risk"] >= tuned_threshold).astype(np.int8)

    # 6. Save Artifacts
    print(f"\nSaving model to: {MODEL_OUTPUT_PATH}")
    fusion_learner.save(MODEL_OUTPUT_PATH)

    metrics_payload = {
        "model_type": "LogisticRegression",
        "features": FUSION_INPUT_FEATURES,
        "parameters": {
            "C": fusion_learner.C,
            "penalty": fusion_learner.penalty,
            "solver": fusion_learner.solver,
            "class_weight": fusion_learner.class_weight,
            "max_iter": fusion_learner.max_iter,
            "random_state": fusion_learner.random_state,
            "tuned_threshold": tuned_threshold,
        },
        "train_partition": {
            "start_step": int(train_df["step"].min()),
            "end_step": int(train_df["step"].max()),
            "rows": int(len(train_df)),
            "fraud_count": int(train_df["isFraud"].sum()),
            "train_f1_tuned": float(train_f1),
        },
        "validation_fold_metrics": val_metrics,
        "validation_fold_metrics_th50": val_metrics_th50,
        "full_validation_partition_metrics": full_metrics,
        "test_partition_isolation": {
            "max_step_evaluated": int(df["step"].max()),
            "test_partition_locked": True,
            "test_partition_start_step": 632,
            "test_partition_rows_accessed": 0,
        },
    }

    print(f"Saving metrics to: {METRICS_OUTPUT_PATH}")
    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Saving predictions to: {VAL_PREDICTIONS_OUTPUT_PATH}")
    VAL_PREDICTIONS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_preds.to_csv(VAL_PREDICTIONS_OUTPUT_PATH, index=False)
    print("Done!")

    return fusion_learner, metrics_payload, df_preds


if __name__ == "__main__":
    train_and_evaluate_fusion()
