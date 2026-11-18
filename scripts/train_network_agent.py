from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

from src.agents.network_agent import (
    GraphSAGEEncoder,
    NetworkAgent,
    NetworkModel,
)
from src.data.network_loader import (
    get_network_snapshot_data,
    iter_temporal_network_snapshots,
)
from src.features.network_features import (
    NetworkFeatureScaler,
    scale_network_dataset,
)


# ============================================================
# PATHS
# ============================================================

DATA_PATH = Path(
    "data/raw/paysim/PS_20174392719_1491204439457_log.csv"
)

MODEL_DIR = Path("models/network")
SCALER_PATH = MODEL_DIR / "network_feature_scaler.joblib"
METRICS_PATH = Path(
    "artifacts/metrics/network_agent_metrics.json"
)
PREDICTIONS_PATH = Path(
    "artifacts/predictions/network_agent_test_predictions.csv"
)
CURVES_PATH = Path("artifacts/plots/network_agent_curves.png")


# ============================================================
# TEMPORAL SETTINGS
# ============================================================

HISTORY_WINDOW = 24

TRAIN_END = 520
VALIDATION_END = 631

STEP_STRIDE = 72
MAX_TRAIN_SNAPSHOTS = 2
MAX_VAL_SNAPSHOTS = 1
MAX_TEST_SNAPSHOTS = 1

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# SNAPSHOT COLLECTION
# ============================================================

def collect_snapshots(
    start_step: int,
    end_step: int | None,
    step_stride: int = 1,
    max_snapshots: int | None = None,
):
    """
    Collect temporal network snapshots.

    Historical graph:
        [target_step - HISTORY_WINDOW, target_step)

    Target transactions:
        target_step
    """

    snapshots = []

    for item in iter_temporal_network_snapshots(
        DATA_PATH,
        start_step=start_step,
        end_step=end_step,
        history_window=HISTORY_WINDOW,
        step_stride=step_stride,
        max_snapshots=max_snapshots,
    ):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (int, np.integer)):
            step, snapshot = item
        else:
            step, snapshot = None, item

        if isinstance(snapshot, tuple):
            data = snapshot
        else:
            data = get_network_snapshot_data(snapshot)

        labels = data[5]
        if len(np.unique(labels)) < 2:
            continue

        snapshots.append(data)

        if step is not None:
            print(
                f"  -> Built snapshot for step {step}: "
                f"nodes={data[0].shape[0]}, edges={data[1].shape[1]}, targets={data[2].shape[0]}"
            )

        if max_snapshots is not None and len(snapshots) >= max_snapshots:
            break

    return snapshots


# ============================================================
# COMBINE SNAPSHOTS
# ============================================================

def combine_snapshots(snapshots):
    """
    Combine multiple temporal snapshots into arrays
    suitable for NetworkAgent.
    """

    node_features_list = []
    edge_index_list = []
    source_nodes_list = []
    destination_nodes_list = []
    edge_features_list = []
    labels_list = []

    node_offset = 0

    for (
        node_features,
        edge_index,
        source_nodes,
        destination_nodes,
        edge_features,
        labels,
    ) in snapshots:

        node_features = np.asarray(
            node_features,
            dtype=np.float32,
        )

        edge_index = np.asarray(
            edge_index,
            dtype=np.int64,
        )

        source_nodes = np.asarray(
            source_nodes,
            dtype=np.int64,
        )

        destination_nodes = np.asarray(
            destination_nodes,
            dtype=np.int64,
        )

        edge_features = np.asarray(
            edge_features,
            dtype=np.float32,
        )

        labels = np.asarray(
            labels,
            dtype=np.int64,
        )

        # Offset node IDs because snapshots have
        # independent node-index spaces.
        edge_index = edge_index + node_offset

        source_nodes = source_nodes + node_offset
        destination_nodes = destination_nodes + node_offset

        node_features_list.append(node_features)
        edge_index_list.append(edge_index)
        source_nodes_list.append(source_nodes)
        destination_nodes_list.append(destination_nodes)
        edge_features_list.append(edge_features)
        labels_list.append(labels)

        node_offset += node_features.shape[0]

    if not snapshots:
        raise RuntimeError(
            "No network snapshots were created."
        )

    return (
        np.concatenate(
            node_features_list,
            axis=0,
        ),
        np.concatenate(
            edge_index_list,
            axis=1,
        ),
        np.concatenate(
            source_nodes_list,
            axis=0,
        ),
        np.concatenate(
            destination_nodes_list,
            axis=0,
        ),
        np.concatenate(
            edge_features_list,
            axis=0,
        ),
        np.concatenate(
            labels_list,
            axis=0,
        ),
    )


# ============================================================
# EVALUATION CURVES
# ============================================================

def save_evaluation_curves(y_true, probabilities, output_path: Path) -> None:
    """Save ROC and Precision-Recall curves for the test predictions."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities).astype(float)

    if len(np.unique(y_true)) < 2:
        print("Curve plot skipped: test labels contain only one class.")
        return

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    roc_auc = roc_auc_score(y_true, probabilities)
    pr_auc = average_precision_score(y_true, probabilities)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axes[0].set_title("Network Agent - ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Network Agent - Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved evaluation curves: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("NETWORK AGENT — FULL PAYSIM TRAINING")
    print("=" * 70)

    set_seed(SEED)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {DATA_PATH}"
        )

    MODEL_DIR.mkdir(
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

    # --------------------------------------------------------
    # 1. BUILD TEMPORAL DATA
    # --------------------------------------------------------

    print("\n[1/6] Building temporal network snapshots...")

    train_snapshots = collect_snapshots(
        HISTORY_WINDOW,
        TRAIN_END,
        step_stride=STEP_STRIDE,
        max_snapshots=MAX_TRAIN_SNAPSHOTS,
    )

    validation_snapshots = collect_snapshots(
        TRAIN_END,
        VALIDATION_END,
        step_stride=STEP_STRIDE,
        max_snapshots=MAX_VAL_SNAPSHOTS,
    )

    test_snapshots = collect_snapshots(
        VALIDATION_END,
        None,
        step_stride=STEP_STRIDE,
        max_snapshots=MAX_TEST_SNAPSHOTS,
    )

    print(
        f"Train snapshots      : {len(train_snapshots)}"
    )
    print(
        f"Validation snapshots : {len(validation_snapshots)}"
    )
    print(
        f"Test snapshots       : {len(test_snapshots)}"
    )

    # --------------------------------------------------------
    # 2. COMBINE DATA
    # --------------------------------------------------------

    print("\n[2/6] Combining temporal snapshots...")

    train_data = combine_snapshots(
        train_snapshots
    )

    validation_data = combine_snapshots(
        validation_snapshots
    )

    test_data = combine_snapshots(
        test_snapshots
    )

    # --------------------------------------------------------
    # 2b. PREPROCESS & SCALE NETWORK FEATURES
    # --------------------------------------------------------

    print("\nPreprocessing network features (log1p + StandardScaler)...")

    scaler = NetworkFeatureScaler()
    train_data, _ = scale_network_dataset(
        train_data,
        scaler=scaler,
        fit=True,
    )

    validation_data, _ = scale_network_dataset(
        validation_data,
        scaler=scaler,
        fit=False,
    )

    test_data, _ = scale_network_dataset(
        test_data,
        scaler=scaler,
        fit=False,
    )

    (
        train_nodes,
        train_edges,
        train_sources,
        train_destinations,
        train_edge_features,
        train_labels,
    ) = train_data

    (
        val_nodes,
        val_edges,
        val_sources,
        val_destinations,
        val_edge_features,
        val_labels,
    ) = validation_data

    (
        test_nodes,
        test_edges,
        test_sources,
        test_destinations,
        test_edge_features,
        test_labels,
    ) = test_data

    print(
        f"Train nodes          : {train_nodes.shape}"
    )
    print(
        f"Train edges          : {train_edges.shape}"
    )
    print(
        f"Train edge features  : {train_edge_features.shape}"
    )
    print(
        f"Train labels         : {train_labels.shape}"
    )

    print(
        f"Validation nodes     : {val_nodes.shape}"
    )
    print(
        f"Validation edges     : {val_edges.shape}"
    )

    print(
        f"Test nodes           : {test_nodes.shape}"
    )
    print(
        f"Test edges           : {test_edges.shape}"
    )

    # --------------------------------------------------------
    # 3. CHECK EDGE FEATURE DIMENSION
    # --------------------------------------------------------

    edge_feature_dim = train_edge_features.shape[1]

    print(
        f"\nEdge feature dimension : {edge_feature_dim}"
    )

    if edge_feature_dim != 11:
        raise ValueError(
            "Expected 11 Network edge features, "
            f"got {edge_feature_dim}"
        )

    # --------------------------------------------------------
    # 4. TRAIN NETWORK AGENT
    # --------------------------------------------------------

    print("\n[3/6] Training Network Agent...")

    encoder = GraphSAGEEncoder(
        in_channels=train_nodes.shape[1],
        hidden_channels=64,
        embedding_dim=32,
        dropout=0.20,
    )

    model = NetworkModel(
        encoder=encoder,
        embedding_dim=32,
        edge_feature_dim=edge_feature_dim,
        classifier_hidden_dim=64,
        dropout=0.20,
    )

    agent = NetworkAgent(
        model=model,
    )

    start_time = time.time()

    agent.fit(
        train_data,
        validation_data,
    )

    training_time = time.time() - start_time

    print(
        f"Training time : {training_time:.2f}s"
    )

    # --------------------------------------------------------
    # 5. THRESHOLD + TEST EVALUATION
    # --------------------------------------------------------

    print("\n[4/6] Tuning threshold on validation set...")

    validation_probabilities = agent.predict_proba(
        *validation_data[:5]
    )

    threshold = agent.tune_threshold(
        *validation_data
    )

    validation_metrics = agent.evaluate(
        *validation_data,
        threshold=threshold,
    )

    print(
        f"Selected threshold : {threshold:.2f}"
    )
    print(
        f"Validation PR-AUC  : {validation_metrics.pr_auc:.6f}"
    )
    print(
        f"Validation ROC-AUC : {validation_metrics.roc_auc:.6f}"
    )
    print(
        f"Validation Precision: {validation_metrics.precision:.6f}"
    )
    print(
        f"Validation Recall   : {validation_metrics.recall:.6f}"
    )
    print(
        f"Validation F1       : {validation_metrics.f1:.6f}"
    )

    print("\n[5/6] Evaluating untouched test set...")

    test_probabilities = agent.predict_proba(
        *test_data[:5]
    )

    test_metrics = agent.evaluate(
        *test_data,
        threshold=threshold,
    )

    print("\n" + "=" * 70)
    print("FINAL NETWORK AGENT TEST RESULTS")
    print("=" * 70)

    print(
        f"PR-AUC       : {test_metrics.pr_auc:.6f}"
    )
    print(
        f"ROC-AUC      : {test_metrics.roc_auc:.6f}"
    )
    print(
        f"Precision     : {test_metrics.precision:.6f}"
    )
    print(
        f"Recall        : {test_metrics.recall:.6f}"
    )
    print(
        f"F1            : {test_metrics.f1:.6f}"
    )
    print(
        f"Threshold     : {threshold:.2f}"
    )

    # Save ROC and Precision-Recall curves using test probabilities.
    save_evaluation_curves(
        test_labels,
        test_probabilities,
        CURVES_PATH,
    )

    # --------------------------------------------------------
    # 6. SAVE ARTIFACTS
    # --------------------------------------------------------

    print("\n[6/6] Saving Network Agent artifacts...")

    model_path = (
        MODEL_DIR /
        "network_graphsage_agent.pt"
    )

    agent.save(model_path)

    joblib.dump(scaler, SCALER_PATH)

    prediction_df = {
        "source_node": test_sources,
        "destination_node": test_destinations,
        "label": test_labels,
        "network_risk": test_probabilities,
        "prediction": (
            test_probabilities >= threshold
        ).astype(int),
    }

    import pandas as pd

    pd.DataFrame(
        prediction_df
    ).to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics_payload = {
        "agent": "network",
        "model": "GraphSAGE",
        "dataset": "PaySim",
        "history_window": HISTORY_WINDOW,
        "train_end": TRAIN_END,
        "validation_end": VALIDATION_END,
        "threshold": float(threshold),
        "validation": {
            "pr_auc": float(
                validation_metrics.pr_auc
            ),
            "roc_auc": float(
                validation_metrics.roc_auc
            ),
            "precision": float(
                validation_metrics.precision
            ),
            "recall": float(
                validation_metrics.recall
            ),
            "f1": float(
                validation_metrics.f1
            ),
        },
        "test": {
            "pr_auc": float(
                test_metrics.pr_auc
            ),
            "roc_auc": float(
                test_metrics.roc_auc
            ),
            "precision": float(
                test_metrics.precision
            ),
            "recall": float(
                test_metrics.recall
            ),
            "f1": float(
                test_metrics.f1
            ),
        },
        "training_time_seconds": training_time,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics_payload,
            f,
            indent=2,
        )

    print(
        f"Model       : {model_path}"
    )
    print(
        f"Scaler      : {SCALER_PATH}"
    )
    print(
        f"Metrics     : {METRICS_PATH}"
    )
    print(
        f"Predictions : {PREDICTIONS_PATH}"
    )

    print("\n" + "=" * 70)
    print("NETWORK AGENT TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()