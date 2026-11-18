from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
)

from src.agents.behaviour_agent import (
    BehaviourAgent,
    GRUClassifier,
    LSTMClassifier,
)
from src.data.banksim_loader import load_banksim

from src.features.banksim_behaviour import (
    prepare_banksim_behaviour_data,
)

from src.features.behaviour_scaling import (
    BehaviourFeatureScaler,
)

from src.features.temporal_sequences import (
    prepare_temporal_behaviour_sequences,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_PATH = Path(
    "data/raw/banksim/bs140513_032310.csv"
)

MODEL_DIR = Path("models/behaviour")

METRICS_PATH = Path(
    "artifacts/metrics/behaviour_agent_metrics.json"
)

PREDICTIONS_PATH = Path(
    "artifacts/predictions/behaviour_predictions.csv"
)
CURVES_PATH = Path("artifacts/plots/behaviour_agent_curves.png")

SEQUENCE_LENGTH = 5

TRAIN_END = 125

VALIDATION_END = 152

HIDDEN_SIZE = 64

NUM_LAYERS = 2

DROPOUT = 0.20

EPOCHS = 15

BATCH_SIZE = 512

LEARNING_RATE = 1e-3

PATIENCE = 3

SEED = 42

THRESHOLD_GRID = np.round(
    np.arange(0.10, 0.91, 0.05),
    2,
)


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------


def describe_dataset(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    fraud_count = int((y == 1).sum())

    total = len(y)

    fraud_rate = (
        fraud_count / total
        if total
        else 0.0
    )

    print()
    print(f"{name}")
    print("-" * len(name))
    print(f"Sequences : {total:,}")
    print(f"Shape     : {X.shape}")
    print(f"Fraud     : {fraud_count:,}")
    print(f"Normal    : {total - fraud_count:,}")
    print(f"Fraud rate: {fraud_rate:.6%}")


def metrics_to_dict(metrics):
    return {
        "pr_auc": metrics.pr_auc,
        "roc_auc": metrics.roc_auc,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


# ---------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict]:
    """
    Select an operating threshold using VALIDATION data only.

    PR-AUC is threshold-independent and remains the model-selection
    metric. The threshold is selected by maximum validation F1.
    """
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    best_threshold = 0.50
    best_metrics = {
        "precision": 0.0,
        "recall": 0.0,
        "f1": -1.0,
    }

    threshold_results = []

    for threshold in THRESHOLD_GRID:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_true,
                predictions,
                average="binary",
                zero_division=0,
            )
        )

        result = {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        threshold_results.append(result)

        if f1 > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }

    return best_threshold, {
        "selected_threshold": best_threshold,
        "selection_metric": "validation_f1",
        "results": threshold_results,
        "selected_metrics": best_metrics,
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------



def plot_evaluation_curves(y_true, probabilities, output_path: Path, model_name: str) -> None:
    """Save ROC and Precision-Recall curves for the selected Behaviour model."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    roc_auc = roc_auc_score(y_true, probabilities)
    precision_values, recall_values, _ = precision_recall_curve(y_true, probabilities)
    pr_auc = average_precision_score(y_true, probabilities)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    axes[0].set_title(f"Behaviour Agent ({model_name}) — ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(recall_values, precision_values, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title(f"Behaviour Agent ({model_name}) — Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Evaluation curves saved: {output_path}")


def main() -> None:
    set_seed(SEED)

    print("=" * 70)
    print("BEHAVIOUR AGENT — BANKSIM")
    print("=" * 70)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    if device == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    # ---------------------------------------------------------------
    # Load BankSim
    # ---------------------------------------------------------------

    print()
    print("Loading BankSim...")

    df = load_banksim(DATA_PATH)

    df = prepare_banksim_behaviour_data(df)

    print(
        f"Transactions loaded: {len(df):,}"
    )

    # ---------------------------------------------------------------
    # Build causal temporal sequences
    # ---------------------------------------------------------------

    print()
    print("Building causal behavioural sequences...")

    train_data, validation_data, test_data = (
        prepare_temporal_behaviour_sequences(
            df=df,
            user_column="customer",
            target_column="isFraud",
            step_column="step",
            train_end=TRAIN_END,
            validation_end=VALIDATION_END,
            sequence_length=SEQUENCE_LENGTH,
        )
    )

    describe_dataset(
        "TRAIN",
        train_data.X,
        train_data.y,
    )

    describe_dataset(
        "VALIDATION",
        validation_data.X,
        validation_data.y,
    )

    describe_dataset(
        "TEST",
        test_data.X,
        test_data.y,
    )

    input_size = train_data.X.shape[-1]

    # ---------------------------------------------------------------
    # Train-only feature scaling
    # ---------------------------------------------------------------
    #
    # IMPORTANT:
    # The scaler is fitted exclusively on training sequences.
    # Validation and test data are transformed using those same
    # training statistics.
    #
    # This prevents distributional information from validation/test
    # from entering the preprocessing stage.
    # ---------------------------------------------------------------

    print()
    print("Fitting Behaviour feature scaler on TRAIN only...")

    scaler = BehaviourFeatureScaler()

    train_X_scaled = scaler.fit_transform(
        train_data.X
    )

    validation_X_scaled = scaler.transform(
        validation_data.X
    )

    test_X_scaled = scaler.transform(
        test_data.X
    )

    print("Feature scaling complete.")

    print(
        f"Scaled train shape: "
        f"{train_X_scaled.shape}"
    )

    print(
        f"Scaled validation shape: "
        f"{validation_X_scaled.shape}"
    )

    print(
        f"Scaled test shape: "
        f"{test_X_scaled.shape}"
    )
    print()
    print(f"Sequence length : {SEQUENCE_LENGTH}")
    print(f"Features/timestep: {input_size}")

    # ---------------------------------------------------------------
    # Model configurations
    # ---------------------------------------------------------------

    model_configs = {
        "LSTM": LSTMClassifier(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        ),
        "GRU": GRUClassifier(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        ),
    }

    results = {}

    trained_agents = {}

    validation_probabilities_by_model = {}

    # ---------------------------------------------------------------
    # Train LSTM and GRU
    # ---------------------------------------------------------------

    for model_name, model in model_configs.items():

        print()
        print("=" * 70)
        print(f"TRAINING {model_name}")
        print("=" * 70)

        set_seed(SEED)

        agent = BehaviourAgent(
            model=model,
            device=device,
        )

        start_time = time.perf_counter()

        training_info = agent.fit(
            X_train=train_X_scaled,
            y_train=train_data.y,
            X_validation=validation_X_scaled,
            y_validation=validation_data.y,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            patience=PATIENCE,
        )

        training_time = (
            time.perf_counter() - start_time
        )

        validation_metrics, validation_probabilities = (
            agent.evaluate(
                validation_X_scaled,
                validation_data.y,
                batch_size=1024,
            )
        )

        parameter_count = sum(
            parameter.numel()
            for parameter in agent.model.parameters()
        )
        validation_probabilities_by_model[
    model_name
] = validation_probabilities

    results[model_name] = {
            "validation": metrics_to_dict(
                validation_metrics
         ),
        "best_validation_pr_auc": float(
            training_info[
                "best_validation_pr_auc"
        ]
    ),
    "training_time_seconds": float(
        training_time
    ),
    "parameter_count": int(
        parameter_count
    ),
    "history": training_info["history"],
}


    trained_agents[model_name] = agent

    print()
    print(f"{model_name} validation results:")
    print(
            f"PR-AUC   : "
            f"{validation_metrics.pr_auc:.6f}"
        )
    print(
            f"ROC-AUC  : "
            f"{validation_metrics.roc_auc:.6f}"
        )
    print(
            f"Precision: "
            f"{validation_metrics.precision:.6f}"
        )
    print(
            f"Recall   : "
            f"{validation_metrics.recall:.6f}"
        )
    print(
            f"F1       : "
            f"{validation_metrics.f1:.6f}"
        )

    print(
            f"Training time: "
            f"{training_time:.2f}s"
        )

        # Save each candidate model.
    model_path = (
            MODEL_DIR
            / f"behaviour_{model_name.lower()}.pt"
        )

    agent.save(
            model_path,
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        )

    # ---------------------------------------------------------------
    # Select model using validation PR-AUC
    # ---------------------------------------------------------------

    winner = max(
        results,
        key=lambda name: results[name][
            "validation"
        ]["pr_auc"],
    )

    print()
    print("=" * 70)
    print("MODEL SELECTION")
    print("=" * 70)

    print(
        f"Winner: {winner}"
    )

    print(
        "Selection metric: Validation PR-AUC"
    )

    # ---------------------------------------------------------------
    # Tune decision threshold on VALIDATION ONLY
    # ---------------------------------------------------------------

    winner_validation_probabilities = (
    validation_probabilities_by_model[winner]
)

    selected_threshold, threshold_info = tune_threshold(
        validation_data.y,
        winner_validation_probabilities,
    )

    print()
    print("=" * 70)
    print("THRESHOLD TUNING — VALIDATION ONLY")
    print("=" * 70)
    print(
        f"Selected threshold: {selected_threshold:.2f}"
    )
    print(
        f"Validation precision: "
        f"{threshold_info['selected_metrics']['precision']:.6f}"
    )
    print(
        f"Validation recall   : "
        f"{threshold_info['selected_metrics']['recall']:.6f}"
    )
    print(
        f"Validation F1       : "
        f"{threshold_info['selected_metrics']['f1']:.6f}"
    )

    print()
    print("Threshold sweep:")
    print(
        "Threshold | Precision | Recall | F1"
    )
    print("-" * 45)

    for row in threshold_info["results"]:
        print(
            f"{row['threshold']:9.2f} | "
            f"{row['precision']:9.6f} | "
            f"{row['recall']:6.6f} | "
            f"{row['f1']:6.6f}"
        )

    # ---------------------------------------------------------------
    # Evaluate winner on untouched test set
    # ---------------------------------------------------------------

    print()
    print("=" * 70)
    print(f"FINAL TEST EVALUATION — {winner}")
    print("=" * 70)

    winning_agent = trained_agents[winner]

    test_start = time.perf_counter()

    test_metrics, test_probabilities = (
        winning_agent.evaluate(
            test_X_scaled,
            test_data.y,
            batch_size=1024,
        )
    )

    test_time = (
        time.perf_counter() - test_start
    )

    print(
        f"PR-AUC   : "
        f"{test_metrics.pr_auc:.6f}"
    )

    print(
        f"ROC-AUC  : "
        f"{test_metrics.roc_auc:.6f}"
    )

    print(
        f"Precision: "
        f"{test_metrics.precision:.6f}"
    )

    print(
        f"Recall   : "
        f"{test_metrics.recall:.6f}"
    )

    # Recompute threshold-dependent test metrics using the
    # threshold selected from validation only.
    test_predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)

    test_precision, test_recall, test_f1, _ = (
        precision_recall_fscore_support(
            test_data.y,
            test_predictions,
            average="binary",
            zero_division=0,
        )
    )

    print(
        f"F1       : "
        f"{test_f1:.6f}"
    )

    # Plot evaluation curves for the selected Behaviour model.
    plot_evaluation_curves(
        test_data.y,
        test_probabilities,
        CURVES_PATH,
        winner,
    )
    print(
        f"Locked threshold: "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Inference time: "
        f"{test_time:.4f}s"
    )

    # ---------------------------------------------------------------
    # Save prediction artifact
    # ---------------------------------------------------------------

    if test_data.metadata is None:
        raise RuntimeError(
            "Temporal sequence metadata is required "
            "for Behaviour Agent predictions."
        )

    predictions = test_data.metadata.copy()

    predictions[
        "behaviour_risk"
    ] = test_probabilities

    predictions[
        "behaviour_prediction"
    ] = (
        test_probabilities >= selected_threshold
    ).astype(int)

    PREDICTIONS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # ---------------------------------------------------------------
    # Save metrics
    # ---------------------------------------------------------------

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_output = {
        "dataset": "BankSim",
        "sequence_length": SEQUENCE_LENGTH,
        "train_steps": [
            0,
            TRAIN_END,
        ],
        "validation_steps": [
            TRAIN_END + 1,
            VALIDATION_END,
        ],
        "test_steps": [
            VALIDATION_END + 1,
            179,
        ],
        "input_features": input_size,
        "feature_scaling": {
            "method": "standardization",
            "fit_on": "training_sequences_only",
        },
        "device": device,
        "models": results,
        "selected_model": winner,
        "threshold_tuning": threshold_info,
        "test": {
            "metrics": {
                **metrics_to_dict(test_metrics),
                "threshold": float(selected_threshold),
                "threshold_precision": float(test_precision),
                "threshold_recall": float(test_recall),
                "threshold_f1": float(test_f1),
            },
            "inference_time_seconds": float(
                test_time
            ),
            "test_sequences": int(
                len(test_data.y)
            ),
        },
    }

    with METRICS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics_output,
            file,
            indent=2,
        )

    print()
    print("=" * 70)
    print("BEHAVIOUR AGENT COMPLETE")
    print("=" * 70)

    print(
        f"Selected model : {winner}"
    )

    print(
        f"Model files    : {MODEL_DIR}"
    )

    print(
        f"Metrics        : {METRICS_PATH}"
    )

    print(
        f"Predictions    : {PREDICTIONS_PATH}"
    )


if __name__ == "__main__":
    main()
