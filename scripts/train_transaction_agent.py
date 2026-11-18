from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
)
from src.agents.transaction_agent import TransactionAgent
from src.data.loaders import load_paysim_temporal_partitions
from src.features.transaction_features import (
    create_transaction_features,
    create_transaction_target,
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

MODEL_PATH = Path("models/transaction/transaction_xgboost.joblib")
METRICS_PATH = Path("artifacts/metrics/transaction_xgboost_metrics.json")
PREDICTIONS_PATH = Path(
    "artifacts/predictions/transaction_xgboost_test_predictions.csv"
)
CURVES_PATH = Path("artifacts/plots/transaction_xgboost_curves.png")

# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

N_ESTIMATORS = 1000
RANDOM_STATE = 42


def tune_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict]:
    """
    Select a classification threshold using validation data only.

    The threshold maximizes F1. This threshold is NOT selected using
    the final test set.
    """

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    thresholds = np.linspace(0.01, 0.99, 99)

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(np.int8)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }

    return best_threshold, best_metrics


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    inference_time_seconds: float | None = None,
) -> dict:
    """
    Calculate fraud detection metrics.
    """

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    predictions = (probabilities >= threshold).astype(np.int8)

    metrics = {
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "threshold": float(threshold),
        "rows": int(len(y_true)),
        "fraud_count": int(y_true.sum()),
        "fraud_rate": float(y_true.mean()),
    }

    if inference_time_seconds is not None:
        metrics["inference_time_seconds"] = float(
            inference_time_seconds
        )

        metrics["inference_rows_per_second"] = float(
            len(y_true) / inference_time_seconds
        )

    return metrics



def plot_evaluation_curves(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    """Save ROC and Precision-Recall curves for the test predictions."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    roc_auc = roc_auc_score(y_true, probabilities)

    precision_values, recall_values, _ = precision_recall_curve(
        y_true, probabilities
    )
    pr_auc = average_precision_score(y_true, probabilities)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    axes[0].set_title("Transaction Agent — ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(recall_values, precision_values, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Transaction Agent — Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Evaluation curves saved: {output_path}")


def main() -> None:
    print("=" * 70)
    print("TRANSACTION AGENT — FULL PAYSIM TRAINING")
    print("=" * 70)

    # -----------------------------------------------------------------
    # Create output directories
    # -----------------------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTIONS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------------------
    # Load temporal partitions
    # -----------------------------------------------------------------

    print("\n[1/7] Loading PaySim temporal partitions...")

    train_df, validation_df, test_df = (
        load_paysim_temporal_partitions()
    )

    print(
        f"Train      : {train_df.shape} "
        f"| steps {train_df.step.min()}–{train_df.step.max()} "
        f"| fraud {int(train_df.isFraud.sum())}"
    )

    print(
        f"Validation : {validation_df.shape} "
        f"| steps {validation_df.step.min()}–{validation_df.step.max()} "
        f"| fraud {int(validation_df.isFraud.sum())}"
    )

    print(
        f"Test       : {test_df.shape} "
        f"| steps {test_df.step.min()}–{test_df.step.max()} "
        f"| fraud {int(test_df.isFraud.sum())}"
    )

    # -----------------------------------------------------------------
    # Feature generation
    # -----------------------------------------------------------------

    print("\n[2/7] Creating transaction features...")

    X_train = create_transaction_features(train_df)
    y_train = create_transaction_target(train_df)

    X_validation = create_transaction_features(
        validation_df
    )
    y_validation = create_transaction_target(
        validation_df
    )

    X_test = create_transaction_features(test_df)
    y_test = create_transaction_target(test_df)

    print(f"Feature count: {X_train.shape[1]}")
    print(f"Features: {list(X_train.columns)}")

    # -----------------------------------------------------------------
    # Train XGBoost
    # -----------------------------------------------------------------

    print("\n[3/7] Training XGBoost Transaction Agent...")
    print(f"Estimators: {N_ESTIMATORS}")

    agent = TransactionAgent(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
    )

    training_start = time.perf_counter()

    agent.fit(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    training_time = time.perf_counter() - training_start

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds."
    )

    # -----------------------------------------------------------------
    # Validation predictions
    # -----------------------------------------------------------------

    print("\n[4/7] Tuning threshold on validation set...")

    validation_probabilities = agent.predict_proba(
        X_validation
    )

    validation_threshold, validation_threshold_metrics = (
        tune_threshold(
            y_validation,
            validation_probabilities,
        )
    )

    validation_pr_auc = average_precision_score(
        y_validation,
        validation_probabilities,
    )

    validation_roc_auc = roc_auc_score(
        y_validation,
        validation_probabilities,
    )

    print(
        f"Validation PR-AUC : "
        f"{validation_pr_auc:.6f}"
    )

    print(
        f"Validation ROC-AUC: "
        f"{validation_roc_auc:.6f}"
    )

    print(
        f"Selected threshold: "
        f"{validation_threshold:.2f}"
    )

    print(
        "Validation threshold metrics:"
    )

    print(
        f"  Precision: "
        f"{validation_threshold_metrics['precision']:.6f}"
    )

    print(
        f"  Recall: "
        f"{validation_threshold_metrics['recall']:.6f}"
    )

    print(
        f"  F1: "
        f"{validation_threshold_metrics['f1']:.6f}"
    )

    # -----------------------------------------------------------------
    # Final test evaluation
    # -----------------------------------------------------------------

    print("\n[5/7] Evaluating on untouched test set...")

    inference_start = time.perf_counter()

    test_probabilities = agent.predict_proba(X_test)

    inference_time = (
        time.perf_counter() - inference_start
    )

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        validation_threshold,
        inference_time,
    )

    # Plot ROC and Precision-Recall curves from final test predictions.
    plot_evaluation_curves(y_test, test_probabilities, CURVES_PATH)

    print("\nFINAL TEST RESULTS")
    print("-" * 40)

    print(
        f"PR-AUC       : "
        f"{test_metrics['pr_auc']:.6f}"
    )

    print(
        f"ROC-AUC      : "
        f"{test_metrics['roc_auc']:.6f}"
    )

    print(
        f"Precision     : "
        f"{test_metrics['precision']:.6f}"
    )

    print(
        f"Recall        : "
        f"{test_metrics['recall']:.6f}"
    )

    print(
        f"F1            : "
        f"{test_metrics['f1']:.6f}"
    )

    print(
        f"Threshold     : "
        f"{test_metrics['threshold']:.2f}"
    )

    print(
        f"Inference     : "
        f"{test_metrics['inference_time_seconds']:.4f}s"
    )

    print(
        f"Rows/sec      : "
        f"{test_metrics['inference_rows_per_second']:.2f}"
    )

    # -----------------------------------------------------------------
    # Save model
    # -----------------------------------------------------------------

    print("\n[6/7] Saving model and predictions...")

    agent.save(MODEL_PATH)

    predictions = pd.DataFrame(
        {
            "step": test_df["step"].to_numpy(),
            "amount": test_df["amount"].to_numpy(),
            "transaction_type": test_df["type"].to_numpy(),
            "y_true": y_test.to_numpy(),
            "transaction_risk": test_probabilities,
            "prediction": (
                test_probabilities
                >= validation_threshold
            ).astype(np.int8),
        }
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # -----------------------------------------------------------------
    # Save metrics
    # -----------------------------------------------------------------

    experiment_metrics = {
        "agent": "transaction",
        "model": "xgboost",
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS,
        "feature_count": int(X_train.shape[1]),
        "feature_columns": list(X_train.columns),
        "temporal_split": {
            "train_steps": [
                int(train_df.step.min()),
                int(train_df.step.max()),
            ],
            "validation_steps": [
                int(validation_df.step.min()),
                int(validation_df.step.max()),
            ],
            "test_steps": [
                int(test_df.step.min()),
                int(test_df.step.max()),
            ],
        },
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "training_time_seconds": float(training_time),
        "validation": {
            "pr_auc": float(validation_pr_auc),
            "roc_auc": float(validation_roc_auc),
            "selected_threshold": float(
                validation_threshold
            ),
            **validation_threshold_metrics,
        },
        "test": test_metrics,
    }

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_metrics,
            file,
            indent=2,
        )

    print(f"Model       : {MODEL_PATH}")
    print(f"Metrics     : {METRICS_PATH}")
    print(f"Predictions : {PREDICTIONS_PATH}")

    print("\n[7/7] Transaction Agent complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()