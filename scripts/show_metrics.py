#!/usr/bin/env python3
"""
Publication-Quality Multi-Agent Fraud Detection Evaluation Metrics Script.

Usage:
    python scripts/show_metrics.py --split test
    python scripts/show_metrics.py --csv <labeled_csv> --label isFraud
"""

from __future__ import annotations

import os
import sys
import logging
import warnings

# -----------------------------------------------------------------------------
# 1. Silence Streamlit bare-mode and internal logger warnings before other imports
# -----------------------------------------------------------------------------
os.environ["STREAMLIT_LOGGER_LEVEL"] = "error"
logging.basicConfig(level=logging.ERROR)
logging.getLogger("streamlit").setLevel(logging.ERROR)
for _logger_name in list(logging.root.manager.loggerDict.keys()):
    if _logger_name.startswith("streamlit"):
        logging.getLogger(_logger_name).setLevel(logging.ERROR)

try:
    import streamlit  # noqa: F401
    for _logger_name in list(logging.root.manager.loggerDict.keys()):
        if _logger_name.startswith("streamlit"):
            logging.getLogger(_logger_name).setLevel(logging.ERROR)
except ImportError:
    pass

warnings.filterwarnings("ignore", module="streamlit")

import argparse
import json
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure robust console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

# Project test partition constants
TEST_START_STEP = 632
TEST_END_STEP = 743


def load_saved_decision_thresholds() -> tuple[float, float, str]:
    """
    Load review and block thresholds from the decision engine's saved policy.
    Returns (review_threshold, block_threshold, policy_source).
    """
    candidate_paths = [
        PROJECT_ROOT / "models" / "decision" / "decision_config.json",
        Path("models/decision/decision_config.json"),
        PROJECT_ROOT / "configs" / "decision_config.json",
    ]
    for path in candidate_paths:
        if path.exists() and path.stat().st_size > 0:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                r_th = float(cfg.get("review_threshold", 0.0900))
                b_th = float(cfg.get("block_threshold", 0.1520))
                return r_th, b_th, f"Loaded from {path}"
            except Exception:
                pass

    from src.decision.decision_engine import (
        DEFAULT_BLOCK_THRESHOLD,
        DEFAULT_REVIEW_THRESHOLD,
    )
    return DEFAULT_REVIEW_THRESHOLD, DEFAULT_BLOCK_THRESHOLD, "DecisionEngine saved policy defaults"


def parse_args() -> argparse.Namespace:
    saved_r_th, saved_b_th, _ = load_saved_decision_thresholds()

    parser = argparse.ArgumentParser(
        description="Calculate and plot publication-quality evaluation metrics for UPI Fraud Detection."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to the labeled CSV dataset (optional if --split test is provided).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["test"],
        default=None,
        help="Pre-configured dataset partition to evaluate (e.g. 'test' loads locked PaySim test partition steps 632-743).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="isFraud",
        help="Name of the ground truth binary label column (default: 'isFraud').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/metrics",
        help="Directory where 300 DPI publication plots will be saved (default: 'outputs/metrics').",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Intervention (REVIEW + BLOCK) threshold (default: {saved_r_th:.4f} from saved policy).",
    )
    parser.add_argument(
        "--block-threshold",
        type=float,
        default=None,
        help=f"Strict BLOCK-only threshold (default: {saved_b_th:.4f} from saved policy).",
    )
    parser.add_argument(
        "--force-all-steps",
        action="store_true",
        help="Do not filter to the project's quarantined test split (steps 632-743); evaluate all rows in CSV.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without launching interactive plt.show() windows (useful for headless / CI runs).",
    )

    args = parser.parse_args()
    if not args.csv and not args.split:
        parser.error("Either --csv <path> or --split test must be provided.")

    return args


def load_test_split() -> tuple[pd.DataFrame, str]:
    """
    Locate and load the project's locked final test partition (PaySim steps 632-743).
    Searches for prepared partition files in the repository first, falling back to
    filtering the raw PaySim source by step >= 632 using temporal partition logic.
    """
    candidates = [
        PROJECT_ROOT / "artifacts" / "predictions" / "final_test_predictions.csv",
        PROJECT_ROOT / "data" / "final_test.csv",
        PROJECT_ROOT / "data" / "test_partition.csv",
        PROJECT_ROOT / "data" / "sample_labeled_test.csv",
        Path("artifacts/predictions/final_test_predictions.csv"),
        Path("data/final_test.csv"),
        Path("data/test_partition.csv"),
        Path("data/sample_labeled_test.csv"),
    ]

    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            df_cand = pd.read_csv(cand)
            if "step" in df_cand.columns:
                min_s = int(df_cand["step"].min())
                max_s = int(df_cand["step"].max())
                # If strictly in test horizon
                if min_s >= TEST_START_STEP:
                    return df_cand, str(cand)
                # If full dataset, filter to test split
                if max_s >= TEST_START_STEP:
                    df_filt = df_cand[(df_cand["step"] >= TEST_START_STEP) & (df_cand["step"] <= TEST_END_STEP)].copy()
                    return df_filt, f"{cand} (filtered to steps {TEST_START_STEP}-{TEST_END_STEP})"

    # Check raw PaySim source paths
    paysim_candidates = [
        PROJECT_ROOT / "data" / "raw" / "paysim" / "PS_20174392719_1491204439457_log.csv",
        Path("data/raw/paysim/PS_20174392719_1491204439457_log.csv"),
        PROJECT_ROOT / "data" / "raw" / "paysim.csv",
        Path("data/raw/paysim.csv"),
    ]

    for p_path in paysim_candidates:
        if p_path.exists() and p_path.stat().st_size > 0:
            print(f"   Building test partition from PaySim source: {p_path} (step >= {TEST_START_STEP})...")
            chunks = []
            for chunk in pd.read_csv(p_path, chunksize=250_000):
                test_chunk = chunk[(chunk["step"] >= TEST_START_STEP) & (chunk["step"] <= TEST_END_STEP)]
                if not test_chunk.empty:
                    chunks.append(test_chunk)
            if chunks:
                df_test = pd.concat(chunks, ignore_index=True)
                return df_test, f"{p_path} (extracted steps {TEST_START_STEP}-{TEST_END_STEP})"

    sys.exit(
        "\n[ERROR] Could not find locked final test partition in the repository.\n"
        "        Looked for prepared files (data/sample_labeled_test.csv, artifacts/predictions/final_test_predictions.csv)\n"
        "        and raw PaySim source (data/raw/paysim/PS_20174392719_1491204439457_log.csv).\n"
    )


def load_dataset(csv_path: Path, label_col: str, force_all: bool) -> tuple[pd.DataFrame, bool]:
    if not csv_path.exists():
        sys.exit(f"\n[ERROR] Specified dataset file does not exist: {csv_path}\n")

    print(f"\n[INFO] Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"       Loaded {len(df):,} total rows and {len(df.columns)} columns.")

    if label_col not in df.columns:
        cols_formatted = ", ".join(f"'{c}'" for c in df.columns[:15])
        if len(df.columns) > 15:
            cols_formatted += f", ... ({len(df.columns) - 15} more)"
        sys.exit(
            f"\n[ERROR] Ground-truth label column '{label_col}' was NOT found in the dataset.\n"
            f"        Available columns in CSV: [{cols_formatted}]\n"
            f"        Please specify the correct label column using --label <column_name>.\n"
        )

    was_split_filtered = False
    if not force_all and "step" in df.columns:
        min_step = int(df["step"].min())
        max_step = int(df["step"].max())
        if min_step < TEST_START_STEP and max_step >= TEST_START_STEP:
            print(
                f"   Full chronological horizon detected (steps {min_step} to {max_step}).\n"
                f"   Applying project test split (steps {TEST_START_STEP} to {TEST_END_STEP}) to match evaluation benchmark..."
            )
            df = df[(df["step"] >= TEST_START_STEP) & (df["step"] <= TEST_END_STEP)].copy()
            was_split_filtered = True
            print(f"   Extracted {len(df):,} test partition records.")

    return df, was_split_filtered


def obtain_scores(df: pd.DataFrame) -> np.ndarray:
    """
    Extract precomputed probabilities or evaluate rows through the multi-agent
    pipeline in batches with a progress bar.
    """
    # 1. Precomputed calibrated probabilities
    for col in ["calibrated_probability", "fused_probability", "calibrated_prob", "prob"]:
        if col in df.columns:
            print(f"   Using existing probability column: '{col}'")
            return df[col].to_numpy(dtype=float)

    # 2. Precomputed fusion risk
    if "fusion_risk" in df.columns:
        from src.fusion.calibration import logit, sigmoid
        print("   Calibrating existing 'fusion_risk' scores via Platt sigmoid calibrator...")
        raw = df["fusion_risk"].to_numpy(dtype=float)
        A = 1.3224472876100504
        B = -5.493828336059362
        z = A * logit(raw) + B
        return np.clip(sigmoid(z), 0.0, 1.0)

    # 3. Precomputed 4 agent scores
    agent_cols = ["transaction_risk", "behaviour_risk", "device_risk", "network_risk"]
    alt_agent_cols = ["tx_risk", "beh_risk", "dev_risk", "net_risk"]
    matched_cols = []
    for pri, alt in zip(agent_cols, alt_agent_cols):
        if pri in df.columns:
            matched_cols.append(pri)
        elif alt in df.columns:
            matched_cols.append(alt)

    if len(matched_cols) == 4:
        from src.fusion.calibration import logit, sigmoid
        print(f"   Fusing existing 4 agent scores ({', '.join(matched_cols)})...")
        tx = df[matched_cols[0]].to_numpy(dtype=float)
        beh = df[matched_cols[1]].to_numpy(dtype=float)
        dev = df[matched_cols[2]].to_numpy(dtype=float)
        net = df[matched_cols[3]].to_numpy(dtype=float)
        z = -9.39072675 + 14.39442556 * tx + 0.45472154 * beh + 0.15622056 * dev - 2.75767101 * net
        raw = sigmoid(z)
        z_cal = 1.3224472876100504 * logit(raw) - 5.493828336059362
        return np.clip(sigmoid(z_cal), 0.0, 1.0)

    # 4. Multi-Agent pipeline batch evaluation with progress bar
    print("   Evaluating rows through Multi-Agent pipeline in batches...")
    from redesigned_dashboard.components.csv_processor import (
        _score_single_row,
        validate_csv_columns,
    )
    is_valid, missing, resolved = validate_csv_columns(df)
    if not is_valid:
        sys.exit(
            f"\n[ERROR] Cannot evaluate rows: missing required transaction columns for pipeline:\n"
            f"   {', '.join(missing)}\n"
        )

    scores: list[float] = []
    total = len(df)
    batch_size = 50

    with tqdm(total=total, desc="   Scoring transactions", unit="tx") as pbar:
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch_slice = df.iloc[start_idx:end_idx]
            for _, row in batch_slice.iterrows():
                res = _score_single_row(row, resolved)
                scores.append(float(res["calibrated_prob"]))
            pbar.update(len(batch_slice))

    return np.array(scores, dtype=float)


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    roc_auc = float(roc_auc_score(y_true, y_scores))
    pr_auc = float(average_precision_score(y_true, y_scores))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "cm": cm,
    }


def print_dual_policy_metrics_table(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    r_metrics: dict[str, Any],
    b_metrics: dict[str, Any],
    policy_source: str,
) -> None:
    print("\n" + "=" * 84)
    print("      MULTI-AGENT UPI FRAUD DETECTION - AUTHORITATIVE BENCHMARK METRICS")
    print("=" * 84)
    print(f"  Policy Threshold Source         : {policy_source}")
    print(f"  Total Evaluated Transactions    : {len(y_true):,}")
    print(f"  Ground-Truth Frauds (Positives) : {int(y_true.sum()):,} ({y_true.mean()*100:.2f}%)")
    print(f"  Ground-Truth Genuine (Negatives): {int((1 - y_true).sum()):,} ({(1 - y_true.mean())*100:.2f}%)")
    print("-" * 84)
    r_header = f"REVIEW + BLOCK (p >= {r_metrics['threshold']:.4f})"
    b_header = f"BLOCK ONLY (p >= {b_metrics['threshold']:.4f})"
    print(f"  {'METRIC':<26} | {r_header:<26} | {b_header:<24}")
    print("-" * 84)
    print(
        f"  {'Precision':<26} | {r_metrics['precision']:<7.4f} ({r_metrics['precision']*100:<6.2f}%)       | {b_metrics['precision']:<7.4f} ({b_metrics['precision']*100:<6.2f}%)"
    )
    print(
        f"  {'Recall (Sensitivity)':<26} | {r_metrics['recall']:<7.4f} ({r_metrics['recall']*100:<6.2f}%)       | {b_metrics['recall']:<7.4f} ({b_metrics['recall']*100:<6.2f}%)"
    )
    print(
        f"  {'F1-Score':<26} | {r_metrics['f1']:<7.4f} ({r_metrics['f1']*100:<6.2f}%)       | {b_metrics['f1']:<7.4f} ({b_metrics['f1']*100:<6.2f}%)"
    )
    print(
        f"  {'Accuracy':<26} | {r_metrics['accuracy']:<7.4f} ({r_metrics['accuracy']*100:<6.2f}%)       | {b_metrics['accuracy']:<7.4f} ({b_metrics['accuracy']*100:<6.2f}%)"
    )
    print(
        f"  {'ROC-AUC':<26} | {r_metrics['roc_auc']:<7.4f} ({r_metrics['roc_auc']*100:<6.2f}%)       | {b_metrics['roc_auc']:<7.4f} ({b_metrics['roc_auc']*100:<6.2f}%)"
    )
    print(
        f"  {'PR-AUC (Avg Precision)':<26} | {r_metrics['pr_auc']:<7.4f} ({r_metrics['pr_auc']*100:<6.2f}%)       | {b_metrics['pr_auc']:<7.4f} ({b_metrics['pr_auc']*100:<6.2f}%)"
    )
    print(
        f"  {'False Positive Rate (FPR)':<26} | {r_metrics['fpr']:<7.4f} ({r_metrics['fpr']*100:<6.2f}%)       | {b_metrics['fpr']:<7.4f} ({b_metrics['fpr']*100:<6.2f}%)"
    )
    print("-" * 84)
    print("  CONFUSION MATRIX BREAKDOWN:")
    print(
        f"    * True Positives  (TP) : {r_metrics['tp']:>6,} frauds intercepted       | {b_metrics['tp']:>6,} frauds declined outright"
    )
    print(
        f"    * False Positives (FP) : {r_metrics['fp']:>6,} stepped up for 2FA        | {b_metrics['fp']:>6,} genuine accounts blocked"
    )
    print(
        f"    * True Negatives  (TN) : {r_metrics['tn']:>6,} genuine auto-approved     | {b_metrics['tn']:>6,} genuine allowed past"
    )
    print(
        f"    * False Negatives (FN) : {r_metrics['fn']:>6,} missed in normal tier     | {b_metrics['fn']:>6,} passed through without block"
    )
    print("=" * 84 + "\n")


def generate_plots(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    r_metrics: dict[str, Any],
    b_metrics: dict[str, Any],
    output_dir: Path,
    show_plots: bool,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # Configure publication quality parameters (Strictly using 'bold' to eliminate findfont warnings)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 1.0

    classes = ["Genuine (0)", "Fraud (1)"]
    tick_marks = np.arange(len(classes))

    # 1a. Confusion Matrix - Intervention Policy (REVIEW + BLOCK)
    fig1, ax1 = plt.subplots(figsize=(6, 5), dpi=300)
    cm_r = r_metrics["cm"]
    im1 = ax1.imshow(cm_r, interpolation="nearest", cmap=plt.cm.Blues)
    ax1.set_title(
        f"Confusion Matrix (Intervention Policy: p >= {r_metrics['threshold']:.4f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    cbar1 = fig1.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=9)
    ax1.set_xticks(tick_marks)
    ax1.set_xticklabels(classes, fontsize=10)
    ax1.set_yticks(tick_marks)
    ax1.set_yticklabels(classes, fontsize=10)
    ax1.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_ylabel("True Class", fontsize=11, fontweight="bold", labelpad=8)

    thresh_r = cm_r.max() / 2.0
    for i in range(cm_r.shape[0]):
        for j in range(cm_r.shape[1]):
            color = "white" if cm_r[i, j] > thresh_r else "black"
            ax1.text(
                j,
                i,
                f"{cm_r[i, j]:,}\n({(cm_r[i, j]/cm_r.sum())*100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    fig1.tight_layout()
    p1 = output_dir / "confusion_matrix.png"
    fig1.savefig(p1, dpi=300)
    saved_paths.append(p1)

    # 1b. Confusion Matrix - Strict Blocking Policy (BLOCK-only)
    fig1b, ax1b = plt.subplots(figsize=(6, 5), dpi=300)
    cm_b = b_metrics["cm"]
    im1b = ax1b.imshow(cm_b, interpolation="nearest", cmap=plt.cm.Reds)
    ax1b.set_title(
        f"Confusion Matrix (Block-Only Policy: p >= {b_metrics['threshold']:.4f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    cbar1b = fig1b.colorbar(im1b, ax=ax1b, fraction=0.046, pad=0.04)
    cbar1b.ax.tick_params(labelsize=9)
    ax1b.set_xticks(tick_marks)
    ax1b.set_xticklabels(classes, fontsize=10)
    ax1b.set_yticks(tick_marks)
    ax1b.set_yticklabels(classes, fontsize=10)
    ax1b.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=8)
    ax1b.set_ylabel("True Class", fontsize=11, fontweight="bold", labelpad=8)

    thresh_b = cm_b.max() / 2.0
    for i in range(cm_b.shape[0]):
        for j in range(cm_b.shape[1]):
            color = "white" if cm_b[i, j] > thresh_b else "black"
            ax1b.text(
                j,
                i,
                f"{cm_b[i, j]:,}\n({(cm_b[i, j]/cm_b.sum())*100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    fig1b.tight_layout()
    p1b = output_dir / "confusion_matrix_block_only.png"
    fig1b.savefig(p1b, dpi=300)
    saved_paths.append(p1b)

    # 2. ROC Curve
    fig2, ax2 = plt.subplots(figsize=(6, 5), dpi=300)
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_scores)
    ax2.plot(fpr_curve, tpr_curve, color="#1f77b4", lw=2.2, label=f"ROC Curve (AUC = {r_metrics['roc_auc']:.4f})")
    ax2.plot([0, 1], [0, 1], color="#888888", lw=1.2, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.02])
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=11, fontweight="bold")
    ax2.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold", pad=12)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=10, frameon=True)
    fig2.tight_layout()
    p2 = output_dir / "roc_curve.png"
    fig2.savefig(p2, dpi=300)
    saved_paths.append(p2)

    # 3. Precision-Recall Curve
    fig3, ax3 = plt.subplots(figsize=(6, 5), dpi=300)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_scores)
    base_rate = float(y_true.mean())
    ax3.plot(rec_curve, prec_curve, color="#2ca02c", lw=2.2, label=f"PR Curve (PR-AUC = {r_metrics['pr_auc']:.4f})")
    ax3.axhline(base_rate, color="#d62728", lw=1.2, linestyle="--", label=f"Base Rate ({base_rate*100:.2f}%)")
    ax3.set_xlim([0.0, 1.0])
    ax3.set_ylim([0.0, 1.02])
    ax3.set_xlabel("Recall", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Precision", fontsize=11, fontweight="bold")
    ax3.set_title("Precision-Recall (PR) Curve", fontsize=13, fontweight="bold", pad=12)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=10, frameon=True)
    fig3.tight_layout()
    p3 = output_dir / "precision_recall_curve.png"
    fig3.savefig(p3, dpi=300)
    saved_paths.append(p3)

    # 4. Fused Risk Score Histogram (Fraud vs. Legit)
    fig4, ax4 = plt.subplots(figsize=(6.5, 5), dpi=300)
    scores_fraud = y_scores[y_true == 1]
    scores_legit = y_scores[y_true == 0]

    bins = np.linspace(0.0, 1.0, 50)
    ax4.hist(
        scores_legit,
        bins=bins,
        alpha=0.65,
        color="#1f77b4",
        density=True,
        label=f"Legitimate (N = {len(scores_legit):,})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax4.hist(
        scores_fraud,
        bins=bins,
        alpha=0.75,
        color="#d62728",
        density=True,
        label=f"Fraud (N = {len(scores_fraud):,})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax4.axvline(
        r_metrics["threshold"],
        color="#ff7f0e",
        lw=1.8,
        linestyle="--",
        label=f"Review Threshold ({r_metrics['threshold']:.4f})",
    )
    ax4.axvline(
        b_metrics["threshold"],
        color="#d62728",
        lw=1.8,
        linestyle=":",
        label=f"Block Threshold ({b_metrics['threshold']:.4f})",
    )
    ax4.set_xlim([0.0, 1.0])
    ax4.set_xlabel("Calibrated Fraud Probability Score (p)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax4.set_title("Fused Risk Score Distribution: Fraud vs. Legitimate", fontsize=13, fontweight="bold", pad=12)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9.5, frameon=True)
    fig4.tight_layout()
    p4 = output_dir / "fused_score_histogram.png"
    fig4.savefig(p4, dpi=300)
    saved_paths.append(p4)

    # 5. Combined Publication 4-Panel Figure
    fig_all, axs = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    im_all = axs[0, 0].imshow(cm_r, interpolation="nearest", cmap=plt.cm.Blues)
    axs[0, 0].set_title(f"(a) Confusion Matrix (p >= {r_metrics['threshold']:.4f})", fontsize=12, fontweight="bold")
    axs[0, 0].set_xticks(tick_marks)
    axs[0, 0].set_xticklabels(classes, fontsize=9)
    axs[0, 0].set_yticks(tick_marks)
    axs[0, 0].set_yticklabels(classes, fontsize=9)
    axs[0, 0].set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    axs[0, 0].set_ylabel("True Class", fontsize=10, fontweight="bold")
    for i in range(cm_r.shape[0]):
        for j in range(cm_r.shape[1]):
            c = "white" if cm_r[i, j] > thresh_r else "black"
            axs[0, 0].text(j, i, f"{cm_r[i, j]:,}", ha="center", va="center", color=c, fontsize=10, fontweight="bold")
    fig_all.colorbar(im_all, ax=axs[0, 0], fraction=0.046, pad=0.04)

    axs[0, 1].plot(fpr_curve, tpr_curve, color="#1f77b4", lw=2.0, label=f"AUC = {r_metrics['roc_auc']:.4f}")
    axs[0, 1].plot([0, 1], [0, 1], color="#888888", lw=1.0, linestyle="--")
    axs[0, 1].set_title("(b) ROC Curve", fontsize=12, fontweight="bold")
    axs[0, 1].set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    axs[0, 1].set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    axs[0, 1].grid(True, linestyle=":", alpha=0.6)
    axs[0, 1].legend(loc="lower right", fontsize=9.5)

    axs[1, 0].plot(rec_curve, prec_curve, color="#2ca02c", lw=2.0, label=f"PR-AUC = {r_metrics['pr_auc']:.4f}")
    axs[1, 0].axhline(base_rate, color="#d62728", lw=1.0, linestyle="--", label=f"Base Rate ({base_rate*100:.1f}%)")
    axs[1, 0].set_title("(c) Precision-Recall Curve", fontsize=12, fontweight="bold")
    axs[1, 0].set_xlabel("Recall", fontsize=10, fontweight="bold")
    axs[1, 0].set_ylabel("Precision", fontsize=10, fontweight="bold")
    axs[1, 0].grid(True, linestyle=":", alpha=0.6)
    axs[1, 0].legend(loc="upper right", fontsize=9.5)

    axs[1, 1].hist(scores_legit, bins=bins, alpha=0.6, color="#1f77b4", density=True, label="Legit")
    axs[1, 1].hist(scores_fraud, bins=bins, alpha=0.7, color="#d62728", density=True, label="Fraud")
    axs[1, 1].axvline(r_metrics["threshold"], color="#ff7f0e", lw=1.5, linestyle="--", label=f"Review ({r_metrics['threshold']:.4f})")
    axs[1, 1].axvline(b_metrics["threshold"], color="#d62728", lw=1.5, linestyle=":", label=f"Block ({b_metrics['threshold']:.4f})")
    axs[1, 1].set_title("(d) Fused Risk Score Histogram", fontsize=12, fontweight="bold")
    axs[1, 1].set_xlabel("Calibrated Fraud Probability", fontsize=10, fontweight="bold")
    axs[1, 1].set_ylabel("Density", fontsize=10, fontweight="bold")
    axs[1, 1].grid(True, linestyle=":", alpha=0.6)
    axs[1, 1].legend(loc="upper right", fontsize=9.5)

    fig_all.tight_layout()
    p_all = output_dir / "combined_evaluation_metrics.png"
    fig_all.savefig(p_all, dpi=300)
    saved_paths.append(p_all)

    print(f"\n[SAVED] Saved {len(saved_paths)} publication figures (300 DPI) to: {output_dir.resolve()}")
    for p in saved_paths:
        print(f"   * {p.name}")

    if show_plots:
        print("\n[DISPLAY] Opening interactive figure windows with plt.show()...")
        plt.show()

    return saved_paths


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)

    # Load thresholds from saved policy
    saved_r_th, saved_b_th, policy_source = load_saved_decision_thresholds()
    review_threshold = args.threshold if args.threshold is not None else saved_r_th
    block_threshold = args.block_threshold if args.block_threshold is not None else saved_b_th

    # 1. Load Data (--split test vs --csv)
    if args.split == "test":
        df, data_source = load_test_split()
        label_col = args.label if args.label in df.columns else "isFraud"
        if label_col not in df.columns:
            sys.exit(f"\n[ERROR] Ground-truth label column '{label_col}' not found in loaded test split.\n")

        min_step = int(df["step"].min()) if "step" in df.columns else -1
        max_step = int(df["step"].max()) if "step" in df.columns else -1
        total_rows = len(df)
        total_frauds = int(df[label_col].sum())

        print("\n" + "=" * 80)
        print("   FINAL TEST PARTITION AUDIT (LOCKED BENCHMARK)")
        print("=" * 80)
        print(f"   Data Location   : {data_source}")
        print(f"   Total Records   : {total_rows:,}")
        print(f"   Fraud Count     : {total_frauds:,} ({total_frauds / total_rows:.2%})")
        print(f"   Step Range      : {min_step} to {max_step}")

        if min_step != TEST_START_STEP or max_step != TEST_END_STEP:
            print(
                f"   ⚠️ WARNING: Partition step range [{min_step}, {max_step}] does not exactly match "
                f"the locked final test horizon [{TEST_START_STEP}, {TEST_END_STEP}]!"
            )
        else:
            print("   ✓ Verified: Exact match with locked PaySim final test horizon [632, 743].")
        print("=" * 80)
    else:
        csv_file = Path(args.csv)
        df, _ = load_dataset(csv_file, args.label, args.force_all_steps)
        label_col = args.label
        if "step" in df.columns:
            min_step = int(df["step"].min())
            max_step = int(df["step"].max())
            print(f"   Records: {len(df):,} | Frauds: {int(df[label_col].sum()):,} | Steps: {min_step} to {max_step}")

    # 2. Extract Ground Truth Labels
    y_true = df[label_col].to_numpy(dtype=int)

    # 3. Obtain Calibrated Probability Scores (Batched with progress bar if pipeline evaluation is needed)
    y_scores = obtain_scores(df)

    # 4. Compute Metrics at both REVIEW+BLOCK and BLOCK-only Thresholds
    r_metrics = compute_metrics_at_threshold(y_true, y_scores, review_threshold)
    b_metrics = compute_metrics_at_threshold(y_true, y_scores, block_threshold)

    # 5. Authoritative Dual Policy Terminal Table
    print_dual_policy_metrics_table(y_true, y_scores, r_metrics, b_metrics, policy_source)

    # 6. Generate 300 DPI Publication Plots
    generate_plots(
        y_true=y_true,
        y_scores=y_scores,
        r_metrics=r_metrics,
        b_metrics=b_metrics,
        output_dir=out_dir,
        show_plots=not args.no_show,
    )


if __name__ == "__main__":
    main()
