from __future__ import annotations

import joblib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

from src.agents.device_agent import DeviceContextAgent
from src.data.ieee_cis_loader import (
    load_ieee_cis,
    temporal_split,
)
from src.features.device_features import (
    prepare_device_features,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path("data/raw/ieee_cis")

TRANSACTION_PATH = (
    DATA_DIR / "train_transaction.csv"
)

IDENTITY_PATH = (
    DATA_DIR / "train_identity.csv"
)

MODEL_DIR = Path("models/device")

METRICS_DIR = Path("artifacts/metrics")

PREDICTIONS_DIR = Path(
    "artifacts/predictions"
)

MODEL_PATH = (
    MODEL_DIR / "device_context_agent.joblib"
)

XGB_MODEL_PATH = (
    MODEL_DIR / "device_xgboost.joblib"
)

ISOLATION_MODEL_PATH = (
    MODEL_DIR / "device_isolation_forest.joblib"
)

METRICS_PATH = (
    METRICS_DIR
    / "device_agent_metrics.json"
)

PREDICTIONS_PATH = (
    PREDICTIONS_DIR
    / "device_agent_test_predictions.csv"
)

CURVES_PATH = Path("artifacts/plots/device_agent_curves.png")


# Locked IEEE-CIS temporal boundaries.
TRAIN_END = 10_437_998

VALIDATION_END = 13_151_846

RANDOM_STATE = 42

ANOMALY_WEIGHT = 0.30


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def print_dataset_summary(
    name: str,
    df: pd.DataFrame,
) -> None:
    """Print basic dataset information."""

    fraud_count = int(
        df["isFraud"].sum()
    )

    total = len(df)

    fraud_rate = (
        fraud_count / total
        if total > 0
        else 0.0
    )

    print(
        f"{name:<12}: "
        f"{total:,} transactions | "
        f"{fraud_count:,} fraud | "
        f"{fraud_rate:.4%}"
    )


def save_json(
    path: Path,
    data: dict,
) -> None:
    """Save metrics as formatted JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
        )


def save_evaluation_curves(
    y_true: np.ndarray,
    scores: np.ndarray,
    output_path: Path,
) -> None:
    """Save ROC and Precision-Recall curves for the test set."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.4f}",
    )
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axes[0].set_title("Device Agent ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        recall,
        precision,
        label=f"PR-AUC = {pr_auc:.4f}",
    )
    axes[1].set_title("Device Agent Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved evaluation curves: {output_path}")


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------


def main() -> None:

    print("=" * 70)
    print("DEVICE & CONTEXT AGENT TRAINING")
    print("=" * 70)

    print()
    print("Loading IEEE-CIS data...")

    start_time = time.perf_counter()

    df = load_ieee_cis(
        transaction_path=TRANSACTION_PATH,
        identity_path=IDENTITY_PATH,
    )

    load_time = (
        time.perf_counter()
        - start_time
    )

    print(
        f"Loaded rows : {len(df):,}"
    )

    print(
        f"Columns     : {len(df.columns)}"
    )

    if "identity_available" in df.columns:
        identity_rate = (
            df["identity_available"]
            .mean()
        )

        print(
            "Identity available : "
            f"{identity_rate:.2%}"
        )

    print(
        f"Load time   : "
        f"{load_time:.2f}s"
    )

    # -----------------------------------------------------------------------
    # Temporal split
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("TEMPORAL SPLIT")
    print("-" * 70)

    train_df, validation_df, test_df = (
        temporal_split(
            df,
            train_end=TRAIN_END,
            validation_end=VALIDATION_END,
        )
    )

    print_dataset_summary(
        "Train",
        train_df,
    )

    print_dataset_summary(
        "Validation",
        validation_df,
    )

    print_dataset_summary(
        "Test",
        test_df,
    )

    # -----------------------------------------------------------------------
    # Leakage audit
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("TEMPORAL LEAKAGE CHECK")
    print("-" * 70)

    train_max = int(
        train_df["TransactionDT"].max()
    )

    validation_min = int(
        validation_df["TransactionDT"].min()
    )

    validation_max = int(
        validation_df["TransactionDT"].max()
    )

    test_min = int(
        test_df["TransactionDT"].min()
    )

    print(
        f"Train max TransactionDT      : "
        f"{train_max:,}"
    )

    print(
        f"Validation min TransactionDT : "
        f"{validation_min:,}"
    )

    print(
        f"Validation max TransactionDT : "
        f"{validation_max:,}"
    )

    print(
        f"Test min TransactionDT        : "
        f"{test_min:,}"
    )

    assert train_max <= TRAIN_END

    assert (
        validation_min
        > TRAIN_END
    )

    assert (
        validation_max
        <= VALIDATION_END
    )

    assert (
        test_min
        > VALIDATION_END
    )

    print(
        "Temporal separation : PASS"
    )

    # -----------------------------------------------------------------------
    # Feature engineering
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("FEATURE ENGINEERING")
    print("-" * 70)

    feature_start = (
        time.perf_counter()
    )

    (
        X_train,
        X_validation,
        X_test,
        transformer,
    ) = prepare_device_features(
        train_df,
        validation_df,
        test_df,
    )

    feature_time = (
        time.perf_counter()
        - feature_start
    )

    print(
        f"X_train       : "
        f"{X_train.shape}"
    )

    print(
        f"X_validation  : "
        f"{X_validation.shape}"
    )

    print(
        f"X_test        : "
        f"{X_test.shape}"
    )

    print(
        f"Feature count : "
        f"{len(transformer.feature_names)}"
    )

    # -----------------------------------------------------------------------
    # Feature consistency checks
    # -----------------------------------------------------------------------

    assert (
        list(X_train.columns)
        == list(X_validation.columns)
    )

    assert (
        list(X_train.columns)
        == list(X_test.columns)
    )

    assert (
        len(X_train.columns)
        == 59
    )

    assert np.isfinite(
        X_train.to_numpy()
    ).all()

    assert np.isfinite(
        X_validation.to_numpy()
    ).all()

    assert np.isfinite(
        X_test.to_numpy()
    ).all()

    print(
        "Feature schema : PASS"
    )

    print(
        "Finite values  : PASS"
    )

    # -----------------------------------------------------------------------
    # Targets
    # -----------------------------------------------------------------------

    y_train = (
        train_df["isFraud"]
        .astype(int)
        .to_numpy()
    )

    y_validation = (
        validation_df["isFraud"]
        .astype(int)
        .to_numpy()
    )

    y_test = (
        test_df["isFraud"]
        .astype(int)
        .to_numpy()
    )

    # -----------------------------------------------------------------------
    # Train Device Agent
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("TRAINING DEVICE & CONTEXT AGENT")
    print("-" * 70)

    print()
    print("Components:")
    print("  1. XGBoost")
    print("  2. Isolation Forest")
    print(
        f"  3. Anomaly weight = "
        f"{ANOMALY_WEIGHT}"
    )

    training_start = (
        time.perf_counter()
    )

    agent = DeviceContextAgent(
        anomaly_weight=ANOMALY_WEIGHT,
    )

    agent.fit(
        X_train,
        y_train,
        X_validation,
        y_validation,
        random_state=RANDOM_STATE,
    )

    training_time = (
        time.perf_counter()
        - training_start
    )

    print()
    print(
        f"Training time : "
        f"{training_time:.2f}s"
    )

    print(
        f"Validation threshold : "
        f"{agent.validation_threshold:.2f}"
    )

    # -----------------------------------------------------------------------
    # Validation evaluation
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("VALIDATION RESULTS")
    print("-" * 70)

    validation_metrics, validation_probs = (
        agent.evaluate(
            X_validation,
            y_validation,
            threshold=agent.validation_threshold,
        )
    )

    print(
        f"PR-AUC    : "
        f"{validation_metrics.pr_auc:.6f}"
    )

    print(
        f"ROC-AUC   : "
        f"{validation_metrics.roc_auc:.6f}"
    )

    print(
        f"Precision : "
        f"{validation_metrics.precision:.6f}"
    )

    print(
        f"Recall    : "
        f"{validation_metrics.recall:.6f}"
    )

    print(
        f"F1        : "
        f"{validation_metrics.f1:.6f}"
    )

    # -----------------------------------------------------------------------
    # Test evaluation
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("FINAL TEST RESULTS")
    print("-" * 70)

    inference_start = (
        time.perf_counter()
    )

    test_metrics, test_probs = (
        agent.evaluate(
            X_test,
            y_test,
            threshold=agent.validation_threshold,
        )
    )

    inference_time = (
        time.perf_counter()
        - inference_start
    )

    throughput = (
        len(X_test)
        / inference_time
        if inference_time > 0
        else 0.0
    )

    print(
        f"PR-AUC    : "
        f"{test_metrics.pr_auc:.6f}"
    )

    print(
        f"ROC-AUC   : "
        f"{test_metrics.roc_auc:.6f}"
    )

    print(
        f"Precision : "
        f"{test_metrics.precision:.6f}"
    )

    print(
        f"Recall    : "
        f"{test_metrics.recall:.6f}"
    )

    print(
        f"F1        : "
        f"{test_metrics.f1:.6f}"
    )

    # Save ROC and Precision-Recall curves using final test scores.
    save_evaluation_curves(
        y_test,
        np.asarray(test_probs),
        CURVES_PATH,
    )

    print()
    print(
        f"Inference time : "
        f"{inference_time:.4f}s"
    )

    print(
        f"Throughput     : "
        f"{throughput:,.0f} rows/sec"
    )

    # -----------------------------------------------------------------------
    # Component analysis
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("DEVICE SIGNAL COMPONENTS")
    print("-" * 70)

    test_components = (
        agent.predict_components(
            X_test
        )
    )

    print(
        "XGBoost probability:"
    )

    print(
        f"  mean = "
        f"{test_components['xgb_fraud_probability'].mean():.6f}"
    )

    print(
        f"  min  = "
        f"{test_components['xgb_fraud_probability'].min():.6f}"
    )

    print(
        f"  max  = "
        f"{test_components['xgb_fraud_probability'].max():.6f}"
    )

    print()

    print(
        "Isolation anomaly score:"
    )

    print(
        f"  mean = "
        f"{test_components['isolation_anomaly_score'].mean():.6f}"
    )

    print(
        f"  min  = "
        f"{test_components['isolation_anomaly_score'].min():.6f}"
    )

    print(
        f"  max  = "
        f"{test_components['isolation_anomaly_score'].max():.6f}"
    )

    print()

    print(
        "Final device risk:"
    )

    print(
        f"  mean = "
        f"{test_components['device_risk'].mean():.6f}"
    )

    print(
        f"  min  = "
        f"{test_components['device_risk'].min():.6f}"
    )

    print(
        f"  max  = "
        f"{test_components['device_risk'].max():.6f}"
    )

    # -----------------------------------------------------------------------
    # Save models
    # -----------------------------------------------------------------------

    print()
    print("-" * 70)
    print("SAVING ARTIFACTS")
    print("-" * 70)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Complete agent.
    agent.save(
        MODEL_PATH
    )

    # Individual components.
    joblib.dump(
        agent.xgb_model,
        XGB_MODEL_PATH,
    )

    joblib.dump(
        agent.isolation_model,
        ISOLATION_MODEL_PATH,
    )

    print(
        f"Saved: {MODEL_PATH}"
    )

    print(
        f"Saved: {XGB_MODEL_PATH}"
    )

    print(
        f"Saved: {ISOLATION_MODEL_PATH}"
    )

    # -----------------------------------------------------------------------
    # Save predictions
    # -----------------------------------------------------------------------

    predictions = pd.DataFrame(
        {
            "TransactionID":
                test_df[
                    "TransactionID"
                ].to_numpy(),

            "TransactionDT":
                test_df[
                    "TransactionDT"
                ].to_numpy(),

            "isFraud":
                y_test,

            "xgb_fraud_probability":
                test_components[
                    "xgb_fraud_probability"
                ].to_numpy(),

            "isolation_anomaly_score":
                test_components[
                    "isolation_anomaly_score"
                ].to_numpy(),

            "device_risk":
                test_components[
                    "device_risk"
                ].to_numpy(),

            "device_prediction":
                (
                    test_components[
                        "device_risk"
                    ].to_numpy()
                    >= agent.validation_threshold
                ).astype(int),
        }
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    print(
        f"Saved: {PREDICTIONS_PATH}"
    )

    # -----------------------------------------------------------------------
    # Save metrics
    # -----------------------------------------------------------------------

    metrics = {
        "agent": "device_context",
        "dataset": "IEEE-CIS",
        "random_state": RANDOM_STATE,

        "split": {
            "train_end": TRAIN_END,
            "validation_end": VALIDATION_END,
        },

        "feature_count": len(
            transformer.feature_names
        ),

        "feature_names":
            transformer.feature_names,

        "rows": {
            "train": len(train_df),
            "validation":
                len(validation_df),
            "test": len(test_df),
        },

        "fraud_counts": {
            "train": int(
                y_train.sum()
            ),
            "validation": int(
                y_validation.sum()
            ),
            "test": int(
                y_test.sum()
            ),
        },

        "model": {
            "supervised":
                "XGBoost",
            "unsupervised":
                "IsolationForest",
            "anomaly_weight":
                ANOMALY_WEIGHT,
        },

        "threshold": float(
            agent.validation_threshold
        ),

        "validation": {
            "pr_auc":
                validation_metrics.pr_auc,
            "roc_auc":
                validation_metrics.roc_auc,
            "precision":
                validation_metrics.precision,
            "recall":
                validation_metrics.recall,
            "f1":
                validation_metrics.f1,
        },

        "test": {
            "pr_auc":
                test_metrics.pr_auc,
            "roc_auc":
                test_metrics.roc_auc,
            "precision":
                test_metrics.precision,
            "recall":
                test_metrics.recall,
            "f1":
                test_metrics.f1,
        },

        "runtime": {
            "load_seconds":
                load_time,
            "feature_seconds":
                feature_time,
            "training_seconds":
                training_time,
            "test_inference_seconds":
                inference_time,
            "test_throughput_rows_per_second":
                throughput,
        },
    }

    save_json(
        METRICS_PATH,
        metrics,
    )

    print(
        f"Saved: {METRICS_PATH}"
    )

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------

    print()
    print("=" * 70)
    print("DEVICE AGENT TRAINING COMPLETE")
    print("=" * 70)

    print()
    print(
        "Final Test PR-AUC : "
        f"{test_metrics.pr_auc:.6f}"
    )

    print(
        "Final Test ROC-AUC: "
        f"{test_metrics.roc_auc:.6f}"
    )

    print(
        "Final Test F1     : "
        f"{test_metrics.f1:.6f}"
    )

    print()
    print(
        "Device & Context Agent is ready "
        "for downstream fusion."
    )


if __name__ == "__main__":
    main()