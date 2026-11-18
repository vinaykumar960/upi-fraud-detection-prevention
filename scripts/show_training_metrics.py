#!/usr/bin/env python3
"""
show_training_metrics.py
------------------------
Offline evaluation analysis and reporting tool for the UPI Fraud Detection system.
Reads ONLY saved training and evaluation artifacts:
  - artifacts/metrics/*.json
  - artifacts/predictions/fusion_val_predictions.csv
  - artifacts/predictions/final_test_predictions.csv
  - artifacts/plots/*

Does NOT score any data, does NOT import dashboard/streamlit, and does NOT
use data/sample_labeled_test.csv or any user-uploaded data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

FUSION_METRICS_PATH = METRICS_DIR / "fusion_metrics.json"
FUSION_VAL_PREDICTIONS_PATH = PREDICTIONS_DIR / "fusion_val_predictions.csv"
FINAL_TEST_METRICS_PATH = METRICS_DIR / "final_test_metrics.json"
FINAL_TEST_PREDICTIONS_PATH = PREDICTIONS_DIR / "final_test_predictions.csv"


# -----------------------------------------------------------------------------
# Discover and Parse Metrics JSON Artifacts
# -----------------------------------------------------------------------------
def parse_confusion_matrix_obj(cm_obj: Any) -> tuple[int, int, int, int] | None:
    """Normalize various confusion matrix formats to (tn, fp, fn, tp)."""
    if cm_obj is None:
        return None
    if isinstance(cm_obj, dict):
        if all(k in cm_obj for k in ("tn", "fp", "fn", "tp")):
            return int(cm_obj["tn"]), int(cm_obj["fp"]), int(cm_obj["fn"]), int(cm_obj["tp"])
    elif isinstance(cm_obj, (list, tuple)):
        arr = np.asarray(cm_obj)
        if arr.shape == (2, 2):
            tn, fp, fn, tp = arr.ravel()
            return int(tn), int(fp), int(fn), int(tp)
        if len(arr) == 4:
            return int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])
    return None


def extract_records_from_json(file_path: Path) -> list[dict[str, Any]]:
    """
    Extract standardized evaluation metric records from known JSON artifact structures.
    Returns list of dicts with keys:
      model_name, split, precision, recall, f1, roc_auc, pr_auc, threshold, confusion_matrix, source_file
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARNING] Could not parse JSON file {file_path.name}: {e}")
        return []

    records: list[dict[str, Any]] = []
    fname = file_path.name

    # 1. fusion_metrics.json
    if fname == "fusion_metrics.json":
        tuned_th = data.get("parameters", {}).get("tuned_threshold")
        val_m = data.get("validation_fold_metrics", {})
        if val_m:
            cm = parse_confusion_matrix_obj(val_m.get("confusion_matrix"))
            records.append({
                "model_name": "Fusion Meta-Learner (Logistic Regression)",
                "split": "Validation Fold (steps 581-631)",
                "precision": val_m.get("precision"),
                "recall": val_m.get("recall"),
                "f1": val_m.get("f1"),
                "roc_auc": val_m.get("roc_auc"),
                "pr_auc": val_m.get("pr_auc"),
                "threshold": tuned_th or val_m.get("threshold"),
                "confusion_matrix": cm,
                "source_file": fname,
            })
        full_m = data.get("full_validation_partition_metrics", {})
        if full_m:
            cm = parse_confusion_matrix_obj(full_m.get("confusion_matrix"))
            records.append({
                "model_name": "Fusion Meta-Learner (Full Partition)",
                "split": "Full Validation Partition",
                "precision": full_m.get("precision"),
                "recall": full_m.get("recall"),
                "f1": full_m.get("f1"),
                "roc_auc": full_m.get("roc_auc"),
                "pr_auc": full_m.get("pr_auc"),
                "threshold": tuned_th,
                "confusion_matrix": cm,
                "source_file": fname,
            })

    # 2. final_test_metrics.json
    elif fname == "final_test_metrics.json":
        sys_m = data.get("system_level_fraud_detection", {})
        prob_m = data.get("calibrated_probability_metrics", {})
        cm = None
        if all(k in sys_m for k in ("tn", "fp", "fn", "tp")):
            cm = (int(sys_m["tn"]), int(sys_m["fp"]), int(sys_m["fn"]), int(sys_m["tp"]))

        records.append({
            "model_name": "Integrated Multi-Agent Pipeline",
            "split": "Final Test Locked Partition (steps 632-743)",
            "precision": sys_m.get("precision"),
            "recall": sys_m.get("recall"),
            "f1": sys_m.get("f1"),
            "roc_auc": prob_m.get("roc_auc"),
            "pr_auc": prob_m.get("pr_auc"),
            "threshold": "Policy Dual (0.09/0.152)",
            "confusion_matrix": cm,
            "source_file": fname,
        })

    # 3. transaction_xgboost_metrics.json
    elif "transaction" in fname:
        val_dict = data.get("validation", {})
        if val_dict:
            records.append({
                "model_name": "Transaction Agent (XGBoost)",
                "split": "Validation",
                "precision": val_dict.get("precision"),
                "recall": val_dict.get("recall"),
                "f1": val_dict.get("f1"),
                "roc_auc": val_dict.get("roc_auc"),
                "pr_auc": val_dict.get("pr_auc"),
                "threshold": val_dict.get("selected_threshold") or val_dict.get("threshold"),
                "confusion_matrix": parse_confusion_matrix_obj(val_dict.get("confusion_matrix")),
                "source_file": fname,
            })
        test_dict = data.get("test", {})
        if test_dict:
            records.append({
                "model_name": "Transaction Agent (XGBoost)",
                "split": "Test",
                "precision": test_dict.get("precision"),
                "recall": test_dict.get("recall"),
                "f1": test_dict.get("f1"),
                "roc_auc": test_dict.get("roc_auc"),
                "pr_auc": test_dict.get("pr_auc"),
                "threshold": test_dict.get("threshold"),
                "confusion_matrix": parse_confusion_matrix_obj(test_dict.get("confusion_matrix")),
                "source_file": fname,
            })

    # 4. behaviour_agent_metrics.json
    elif "behaviour" in fname:
        test_info = data.get("test", {})
        t_metrics = test_info.get("metrics", {})
        sel_model = data.get("selected_model", "GRU")
        if t_metrics:
            records.append({
                "model_name": f"Behaviour Agent ({sel_model})",
                "split": "Test",
                "precision": t_metrics.get("threshold_precision") or t_metrics.get("precision"),
                "recall": t_metrics.get("threshold_recall") or t_metrics.get("recall"),
                "f1": t_metrics.get("threshold_f1") or t_metrics.get("f1"),
                "roc_auc": t_metrics.get("roc_auc"),
                "pr_auc": t_metrics.get("pr_auc"),
                "threshold": t_metrics.get("threshold"),
                "confusion_matrix": parse_confusion_matrix_obj(t_metrics.get("confusion_matrix")),
                "source_file": fname,
            })
        elif "models" in data:
            best_name = data.get("selected_model")
            if best_name and best_name in data["models"]:
                m_entry = data["models"][best_name].get("validation", {})
                records.append({
                    "model_name": f"Behaviour Agent ({best_name})",
                    "split": "Validation",
                    "precision": m_entry.get("precision"),
                    "recall": m_entry.get("recall"),
                    "f1": m_entry.get("f1"),
                    "roc_auc": m_entry.get("roc_auc"),
                    "pr_auc": m_entry.get("pr_auc"),
                    "threshold": None,
                    "confusion_matrix": None,
                    "source_file": fname,
                })

    # 5. device_agent_metrics.json
    elif "device" in fname:
        test_info = data.get("test", {})
        if test_info:
            records.append({
                "model_name": "Device Context Agent (XGB + IsolationForest)",
                "split": "Test",
                "precision": test_info.get("precision"),
                "recall": test_info.get("recall"),
                "f1": test_info.get("f1"),
                "roc_auc": test_info.get("roc_auc"),
                "pr_auc": test_info.get("pr_auc"),
                "threshold": data.get("validation_threshold") or data.get("threshold"),
                "confusion_matrix": parse_confusion_matrix_obj(test_info.get("confusion_matrix")),
                "source_file": fname,
            })

    # 6. network_agent_metrics.json
    elif "network" in fname:
        test_info = data.get("test", {})
        val_info = data.get("validation", {})
        th = data.get("threshold")
        if val_info:
            records.append({
                "model_name": "Network Agent (GraphSAGE)",
                "split": "Validation",
                "precision": val_info.get("precision"),
                "recall": val_info.get("recall"),
                "f1": val_info.get("f1"),
                "roc_auc": val_info.get("roc_auc"),
                "pr_auc": val_info.get("pr_auc"),
                "threshold": th,
                "confusion_matrix": parse_confusion_matrix_obj(val_info.get("confusion_matrix")),
                "source_file": fname,
            })
        if test_info:
            records.append({
                "model_name": "Network Agent (GraphSAGE)",
                "split": "Test",
                "precision": test_info.get("precision"),
                "recall": test_info.get("recall"),
                "f1": test_info.get("f1"),
                "roc_auc": test_info.get("roc_auc"),
                "pr_auc": test_info.get("pr_auc"),
                "threshold": th,
                "confusion_matrix": parse_confusion_matrix_obj(test_info.get("confusion_matrix")),
                "source_file": fname,
            })

    # 7. calibration_metrics.json
    elif "calibration" in fname:
        comp = data.get("comparison", {})
        platt = comp.get("platt_calibrated", {})
        if platt:
            ti = platt.get("threshold_independent", {})
            td = platt.get("threshold_dependent", {})
            cm = parse_confusion_matrix_obj(td.get("confusion_matrix"))
            records.append({
                "model_name": "Platt Calibrated Fusion Model",
                "split": "Validation Fold",
                "precision": td.get("precision"),
                "recall": td.get("recall"),
                "f1": td.get("f1"),
                "roc_auc": ti.get("roc_auc"),
                "pr_auc": ti.get("pr_auc"),
                "threshold": td.get("tuned_threshold") or data.get("selected_threshold"),
                "confusion_matrix": cm,
                "source_file": fname,
            })

    # 8. decision_engine_metrics.json
    elif "decision" in fname:
        val_eval = data.get("held_out_validation_evaluation", {}).get("overall_system", {})
        if val_eval:
            cm = None
            if all(k in val_eval for k in ("tn", "fp", "fn", "tp")):
                cm = (int(val_eval["tn"]), int(val_eval["fp"]), int(val_eval["fn"]), int(val_eval["tp"]))
            records.append({
                "model_name": "Decision Engine Policy",
                "split": "Held-Out Validation",
                "precision": val_eval.get("overall_precision"),
                "recall": val_eval.get("overall_recall"),
                "f1": val_eval.get("overall_f1"),
                "roc_auc": None,
                "pr_auc": None,
                "threshold": f"Review: {data.get('selected_thresholds', {}).get('review_threshold')}",
                "confusion_matrix": cm,
                "source_file": fname,
            })

    # Generic Fallback if custom keys weren't captured
    if not records and isinstance(data, dict):
        p = data.get("precision")
        r = data.get("recall")
        f1 = data.get("f1")
        roc = data.get("roc_auc")
        pr = data.get("pr_auc")
        cm = parse_confusion_matrix_obj(data.get("confusion_matrix"))
        if any(v is not None for v in (p, r, f1, roc, pr)):
            records.append({
                "model_name": data.get("model", data.get("agent", fname.replace(".json", ""))),
                "split": data.get("split", "Evaluation"),
                "precision": p,
                "recall": r,
                "f1": f1,
                "roc_auc": roc,
                "pr_auc": pr,
                "threshold": data.get("threshold"),
                "confusion_matrix": cm,
                "source_file": fname,
            })

    return records


def print_metrics_table(records: list[dict[str, Any]]) -> None:
    """Print an authoritative formatted table of saved artifact metrics in the terminal."""
    print("\n" + "=" * 116)
    print("                      SAVED TRAINING ARTIFACTS - MODEL BENCHMARK EVALUATION")
    print("=" * 116)
    header = f"  {'MODEL / AGENT':<34} | {'SPLIT':<18} | {'PREC':<7} | {'RECALL':<7} | {'F1':<7} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'CONFUSION MATRIX (TN/FP/FN/TP)'}"
    print(header)
    print("-" * 116)

    def _fmt(val: Any) -> str:
        if val is None:
            return "   -   "
        try:
            return f"{float(val):.4f}"
        except (ValueError, TypeError):
            return str(val)[:7]

    for r in records:
        cm_str = "   -   "
        if r["confusion_matrix"] is not None:
            tn, fp, fn, tp = r["confusion_matrix"]
            cm_str = f"TN:{tn:,} FP:{fp:,} FN:{fn:,} TP:{tp:,}"

        model_name = r["model_name"][:34]
        split_name = r["split"][:18]
        p_str = _fmt(r["precision"])
        rec_str = _fmt(r["recall"])
        f1_str = _fmt(r["f1"])
        roc_str = _fmt(r["roc_auc"])
        pr_str = _fmt(r["pr_auc"])

        print(f"  {model_name:<34} | {split_name:<18} | {p_str:<7} | {rec_str:<7} | {f1_str:<7} | {roc_str:<7} | {pr_str:<7} | {cm_str}")

    print("=" * 116 + "\n")


# -----------------------------------------------------------------------------
# Plotting Helpers (300 DPI, Bold Fonts, Clean Dark/Navy Styling)
# -----------------------------------------------------------------------------
def setup_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["figure.titleweight"] = "bold"


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    split_name: str,
    output_path: Path,
) -> None:
    """Plot confusion matrix with both absolute counts and row percentages."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)

    # Compute row percentages (recall per true class)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_percentages = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    ) * 100.0

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    classes = ["Genuine (0)", "Fraud (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=10, fontweight="bold")
    ax.set_yticklabels(classes, fontsize=10, fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count_val = cm[i, j]
            pct_val = row_percentages[i, j]
            color = "white" if count_val > thresh else "#111111"
            ax.text(
                j,
                i,
                f"{count_val:,}\n({pct_val:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    ax.set_title(f"Confusion Matrix ({split_name.title()})\nCounts & Row Percentages", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11, labelpad=8)
    ax.set_ylabel("True Class", fontsize=11, labelpad=8)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    split_name: str,
    output_path: Path,
) -> None:
    setup_plot_style()
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc_val = roc_auc_score(y_true, y_scores)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    ax.plot(fpr, tpr, color="#0284c7", lw=2.4, label=f"ROC Curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Classifier")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11, labelpad=8)
    ax.set_ylabel("True Positive Rate (TPR / Recall)", fontsize=11, labelpad=8)
    ax.set_title(f"Receiver Operating Characteristic — {split_name.title()}", fontsize=12, pad=12)
    ax.legend(loc="lower right", fontsize=10, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    split_name: str,
    output_path: Path,
) -> None:
    setup_plot_style()
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    base_rate = float(y_true.mean())

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    ax.plot(recall, precision, color="#10b981", lw=2.4, label=f"PR Curve (AP = {pr_auc:.4f})")
    ax.axhline(
        y=base_rate,
        color="#f43f5e",
        lw=1.5,
        linestyle="--",
        label=f"Prevalence Baseline ({base_rate*100:.2f}%)",
    )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11, labelpad=8)
    ax.set_ylabel("Precision (PPV)", fontsize=11, labelpad=8)
    ax.set_title(f"Precision-Recall Curve — {split_name.title()}", fontsize=12, pad=12)
    ax.legend(loc="upper right", fontsize=10, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_probability_histogram(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float | None,
    split_name: str,
    output_path: Path,
) -> None:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=300)

    bins = np.linspace(0.0, 1.0, 51)
    genuine_scores = y_scores[y_true == 0]
    fraud_scores = y_scores[y_true == 1]

    ax.hist(
        genuine_scores,
        bins=bins,
        alpha=0.65,
        color="#3b82f6",
        label=f"Genuine (N = {len(genuine_scores):,})",
        log=True,
    )
    ax.hist(
        fraud_scores,
        bins=bins,
        alpha=0.85,
        color="#ef4444",
        label=f"Fraud (N = {len(fraud_scores):,})",
        log=True,
    )

    if threshold is not None:
        ax.axvline(
            threshold,
            color="#eab308",
            linestyle="--",
            lw=2.0,
            label=f"Threshold ({threshold:.4f})",
        )

    ax.set_title(f"Predicted Probability Distribution — {split_name.title()} (Log Scale)", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Fraud Probability", fontsize=11, labelpad=8)
    ax.set_ylabel("Transaction Count (Log Scale)", fontsize=11, labelpad=8)
    ax.legend(loc="upper center", fontsize=10, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_agent_auc_comparison(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Draw a bar chart comparing PR-AUC and ROC-AUC of each agent and fused system using saved JSON values ONLY."""
    setup_plot_style()

    # Filter records that have both or either ROC-AUC or PR-AUC
    valid = []
    seen = set()
    for r in records:
        name = r["model_name"]
        split = r["split"]
        key = (name, split)
        if key in seen:
            continue
        roc = r.get("roc_auc")
        pr = r.get("pr_auc")
        if roc is not None or pr is not None:
            seen.add(key)
            valid.append({
                "label": f"{name}\n({split})",
                "roc_auc": float(roc) if roc is not None else 0.0,
                "pr_auc": float(pr) if pr is not None else 0.0,
            })

    if not valid:
        print("[INFO] No agent AUC metrics available to plot comparison bar chart.")
        return

    labels = [v["label"] for v in valid]
    roc_scores = [v["roc_auc"] for v in valid]
    pr_scores = [v["pr_auc"] for v in valid]

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8.0, len(labels) * 1.8), 6.0), dpi=300)
    rects1 = ax.bar(x - width / 2, pr_scores, width, label="PR-AUC (Avg Precision)", color="#10b981", alpha=0.9)
    rects2 = ax.bar(x + width / 2, roc_scores, width, label="ROC-AUC", color="#3b82f6", alpha=0.9)

    ax.set_ylabel("Metric Score (0.0 to 1.0)", fontsize=11, labelpad=8)
    ax.set_title("Agent & System AUC Performance Comparison (Saved Training Artifacts)", fontsize=12, pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold", rotation=15, ha="right")
    ax.set_ylim([0.0, 1.12])
    ax.legend(loc="upper left", fontsize=10, frameon=True)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Attach score values on top of bars
    def autolabel(rects: Any) -> None:
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(
                    f"{height:.3f}",
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    autolabel(rects1)
    autolabel(rects2)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------
def run_show_training_metrics(which: str, no_show: bool, output_dir: Path) -> None:
    if no_show:
        matplotlib.use("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check Artifacts Directory
    if not ARTIFACTS_DIR.exists():
        print(f"\n[WARNING] Missing required artifacts directory at: {ARTIFACTS_DIR}")
        print("          No saved training artifacts exist in this workspace. Please train models first.")
        sys.exit(1)

    # 2. Discover and Print Table of all JSON metrics
    json_files = sorted(METRICS_DIR.glob("*.json")) if METRICS_DIR.exists() else []
    if not json_files:
        print(f"\n[WARNING] No metrics JSON artifacts found in {METRICS_DIR}.")
        print("          Required metric files (*.json) are missing.")
        sys.exit(1)

    all_records: list[dict[str, Any]] = []
    for jf in json_files:
        records = extract_records_from_json(jf)
        all_records.extend(records)

    if not all_records:
        print(f"[WARNING] Discovered {len(json_files)} JSON file(s) in {METRICS_DIR}, but could not extract metric records.")
        sys.exit(1)

    print_metrics_table(all_records)

    # 3. Handle --which val | test | both
    eval_splits: list[str] = []
    if which == "both":
        eval_splits = ["val", "test"]
    else:
        eval_splits = [which]

    generated_plots: list[Path] = []

    # Bar chart across all discovered models (JSON values only)
    bar_chart_path = output_dir / "agent_auc_comparison.png"
    plot_agent_auc_comparison(all_records, bar_chart_path)
    if bar_chart_path.exists():
        generated_plots.append(bar_chart_path)

    for split in eval_splits:
        print(f"\n" + "-" * 75)
        print(f"  PROCESSING PREDICTIONS FOR SPLIT: {split.upper()}")
        print("-" * 75)

        if split == "val":
            if not FUSION_VAL_PREDICTIONS_PATH.exists():
                print(f"[WARNING] Missing required prediction file: {FUSION_VAL_PREDICTIONS_PATH}")
                print("          Cannot process validation predictions. Please run scripts/train_fusion_model.py.")
                if which != "both":
                    sys.exit(1)
                else:
                    continue

            if not FUSION_METRICS_PATH.exists():
                print(f"[WARNING] Missing required metrics file: {FUSION_METRICS_PATH}")
                print("          Cannot extract tuned_threshold. Please run scripts/train_fusion_model.py.")
                if which != "both":
                    sys.exit(1)
                else:
                    continue

            # Load predictions
            df = pd.read_csv(FUSION_VAL_PREDICTIONS_PATH)
            if "split" in df.columns:
                val_df = df[df["split"] == "val_fold"].copy()
            else:
                val_df = df.copy()

            if len(val_df) == 0:
                print(f"[WARNING] No rows found with split == 'val_fold' in {FUSION_VAL_PREDICTIONS_PATH}.")
                if which != "both":
                    sys.exit(1)
                else:
                    continue

            # Required columns: isFraud, fusion_risk, fusion_prediction
            for col in ["isFraud", "fusion_risk"]:
                if col not in val_df.columns:
                    print(f"[WARNING] Column '{col}' missing from {FUSION_VAL_PREDICTIONS_PATH}.")
                    sys.exit(1)

            # Get tuned threshold from fusion_metrics.json
            with open(FUSION_METRICS_PATH, "r", encoding="utf-8") as f:
                fusion_meta = json.load(f)

            tuned_th = (
                fusion_meta.get("parameters", {}).get("tuned_threshold")
                or fusion_meta.get("validation_fold_metrics", {}).get("threshold")
                or 0.5
            )
            print(f"  Loaded {len(val_df):,} validation fold rows.")
            print(f"  Using tuned_threshold = {tuned_th:.4f} from {FUSION_METRICS_PATH.name}")

            y_true = val_df["isFraud"].to_numpy(dtype=np.int8)
            y_scores = val_df["fusion_risk"].to_numpy(dtype=np.float64)

            if "fusion_prediction" in val_df.columns:
                y_pred = val_df["fusion_prediction"].to_numpy(dtype=np.int8)
            else:
                y_pred = (y_scores >= tuned_th).astype(np.int8)

            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            print(f"  Computed Confusion Matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

            # Verify against saved JSON
            saved_cm_dict = fusion_meta.get("validation_fold_metrics", {}).get("confusion_matrix")
            if saved_cm_dict and all(k in saved_cm_dict for k in ("tn", "fp", "fn", "tp")):
                s_tn, s_fp, s_fn, s_tp = (
                    int(saved_cm_dict["tn"]),
                    int(saved_cm_dict["fp"]),
                    int(saved_cm_dict["fn"]),
                    int(saved_cm_dict["tp"]),
                )
                if (tn, fp, fn, tp) == (s_tn, s_fp, s_fn, s_tp):
                    print(f"  [CONFIRMED] Confusion matrix counts match saved JSON exactly: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
                else:
                    print(f"  [WARNING] Confusion matrix counts MISMATCH between predictions and saved JSON!")
                    print(f"            Computed: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
                    print(f"            Saved:    TN={s_tn:,}, FP={s_fp:,}, FN={s_fn:,}, TP={s_tp:,}")

            # Generate Plots for Validation
            p_cm = output_dir / "val_confusion_matrix.png"
            p_roc = output_dir / "val_roc_curve.png"
            p_pr = output_dir / "val_precision_recall_curve.png"
            p_hist = output_dir / "val_probability_histogram.png"

            plot_confusion_matrix_heatmap(cm, "Validation Fold", p_cm)
            plot_roc_curve(y_true, y_scores, "Validation Fold", p_roc)
            plot_precision_recall_curve(y_true, y_scores, "Validation Fold", p_pr)
            plot_probability_histogram(y_true, y_scores, tuned_th, "Validation Fold", p_hist)

            generated_plots.extend([p_cm, p_roc, p_pr, p_hist])
            print(f"  Generated 300 DPI plots saved in {output_dir}:")
            print(f"    - {p_cm.name}")
            print(f"    - {p_roc.name}")
            print(f"    - {p_pr.name}")
            print(f"    - {p_hist.name}")

        elif split == "test":
            if not FINAL_TEST_PREDICTIONS_PATH.exists():
                print(f"[WARNING] {FINAL_TEST_PREDICTIONS_PATH} does not exist.")
                print("          Please run scripts/evaluate_final_test.py to generate final test predictions.")
                if which == "test":
                    sys.exit(1)
                else:
                    continue

            test_df = pd.read_csv(FINAL_TEST_PREDICTIONS_PATH)
            print(f"  Loaded {len(test_df):,} test predictions from {FINAL_TEST_PREDICTIONS_PATH.name}")

            y_col = "isFraud" if "isFraud" in test_df.columns else "y_true"
            if y_col not in test_df.columns:
                print(f"[WARNING] Ground truth label column ('isFraud') missing in {FINAL_TEST_PREDICTIONS_PATH.name}.")
                sys.exit(1)

            prob_col = "calibrated_probability" if "calibrated_probability" in test_df.columns else "fusion_risk"
            y_true = test_df[y_col].to_numpy(dtype=np.int8)
            y_scores = test_df[prob_col].to_numpy(dtype=np.float64)

            # Determine predictions: if decision column exists, REVIEW + BLOCK are fraud interventions
            if "decision" in test_df.columns:
                y_pred = test_df["decision"].isin(["REVIEW", "BLOCK"]).to_numpy(dtype=np.int8)
                test_th = 0.0900
            elif "prediction" in test_df.columns:
                y_pred = test_df["prediction"].to_numpy(dtype=np.int8)
                test_th = 0.50
            else:
                test_th = 0.0900
                y_pred = (y_scores >= test_th).astype(np.int8)

            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            print(f"  Computed Confusion Matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

            if FINAL_TEST_METRICS_PATH.exists():
                with open(FINAL_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
                    final_meta = json.load(f)
                sys_m = final_meta.get("system_level_fraud_detection", {})
                if all(k in sys_m for k in ("tn", "fp", "fn", "tp")):
                    s_tn, s_fp, s_fn, s_tp = int(sys_m["tn"]), int(sys_m["fp"]), int(sys_m["fn"]), int(sys_m["tp"])
                    if (tn, fp, fn, tp) == (s_tn, s_fp, s_fn, s_tp):
                        print(f"  [CONFIRMED] Confusion matrix counts match saved final_test_metrics.json: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
                    else:
                        print(f"  [WARNING] Confusion matrix counts MISMATCH between predictions and saved final_test_metrics.json!")
                        print(f"            Computed: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
                        print(f"            Saved:    TN={s_tn:,}, FP={s_fp:,}, FN={s_fn:,}, TP={s_tp:,}")

            p_cm = output_dir / "test_confusion_matrix.png"
            p_roc = output_dir / "test_roc_curve.png"
            p_pr = output_dir / "test_precision_recall_curve.png"
            p_hist = output_dir / "test_probability_histogram.png"

            plot_confusion_matrix_heatmap(cm, "Final Test Locked Partition", p_cm)
            plot_roc_curve(y_true, y_scores, "Final Test Locked Partition", p_roc)
            plot_precision_recall_curve(y_true, y_scores, "Final Test Locked Partition", p_pr)
            plot_probability_histogram(y_true, y_scores, test_th, "Final Test Locked Partition", p_hist)

            generated_plots.extend([p_cm, p_roc, p_pr, p_hist])
            print(f"  Generated 300 DPI plots saved in {output_dir}:")
            print(f"    - {p_cm.name}")
            print(f"    - {p_roc.name}")
            print(f"    - {p_pr.name}")
            print(f"    - {p_hist.name}")

    # 4. List any existing training curves in artifacts/plots/
    if PLOTS_DIR.exists():
        existing_plots = sorted(list(PLOTS_DIR.glob("*.png")) + list(PLOTS_DIR.glob("*.jpg")))
        if existing_plots:
            print("\n" + "=" * 75)
            print("  EXISTING TRAINING CURVES IN artifacts/plots/:")
            print("=" * 75)
            for p in existing_plots:
                size_kb = p.stat().st_size / 1024.0
                print(f"    - {p.name:<36} ({size_kb:.1f} KB) -> {p}")
            print("=" * 75)

    # 5. Show plots interactively unless --no-show
    if not no_show and generated_plots:
        print(f"\n[INFO] Opening {len(generated_plots)} generated plot(s)... (pass --no-show to suppress)")
        try:
            plt.show()
        except Exception as e:
            print(f"[INFO] Could not open interactive plot window ({e}). Plots have been saved to {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display and plot metrics and evaluation curves exclusively from saved training artifacts."
    )
    parser.add_argument(
        "--which",
        type=str,
        choices=["val", "test", "both"],
        default="val",
        help="Which split predictions to plot: 'val' (validation fold), 'test' (final test), or 'both' (default: val).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open plots interactively with plt.show().",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/training_metrics",
        help="Directory to save generated 300 DPI plots (default: 'outputs/training_metrics').",
    )

    args = parser.parse_args()
    out_path = Path(args.output_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    run_show_training_metrics(which=args.which, no_show=args.no_show, output_dir=out_path)


if __name__ == "__main__":
    main()
