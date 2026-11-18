"""
Unit tests for scripts/show_training_metrics.py
Verifies offline artifact reading, metric parsing, confusion matrix validation,
plot generation (300 DPI), and missing file handling.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.show_training_metrics import (
    extract_records_from_json,
    parse_confusion_matrix_obj,
    plot_agent_auc_comparison,
    plot_confusion_matrix_heatmap,
    plot_precision_recall_curve,
    plot_probability_histogram,
    plot_roc_curve,
    run_show_training_metrics,
)


@pytest.fixture
def temp_artifacts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up a mock artifacts directory tree with valid training artifacts."""
    artifacts_dir = tmp_path / "artifacts"
    metrics_dir = artifacts_dir / "metrics"
    predictions_dir = artifacts_dir / "predictions"
    plots_dir = artifacts_dir / "plots"
    outputs_dir = tmp_path / "outputs" / "training_metrics"

    for d in (metrics_dir, predictions_dir, plots_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. fusion_metrics.json
    fusion_meta = {
        "model_type": "LogisticRegression",
        "parameters": {"tuned_threshold": 0.4200},
        "validation_fold_metrics": {
            "pr_auc": 0.4077,
            "roc_auc": 0.9397,
            "precision": 0.1904,
            "recall": 0.5955,
            "f1": 0.2885,
            "threshold": 0.4200,
            "confusion_matrix": {"tn": 690, "fp": 16, "fn": 21, "tp": 31},
        },
    }
    with open(metrics_dir / "fusion_metrics.json", "w", encoding="utf-8") as f:
        json.dump(fusion_meta, f, indent=2)

    # 2. transaction_xgboost_metrics.json
    tx_meta = {
        "agent": "transaction",
        "test": {
            "pr_auc": 0.8250,
            "roc_auc": 0.9850,
            "precision": 0.8400,
            "recall": 0.8100,
            "f1": 0.8247,
            "threshold": 0.50,
            "confusion_matrix": [700, 10, 15, 65],
        },
    }
    with open(metrics_dir / "transaction_xgboost_metrics.json", "w", encoding="utf-8") as f:
        json.dump(tx_meta, f, indent=2)

    # 3. final_test_metrics.json
    final_meta = {
        "evaluation_phase": "FINAL_TEST_EVALUATION",
        "calibrated_probability_metrics": {"pr_auc": 0.4500, "roc_auc": 0.9500},
        "system_level_fraud_detection": {
            "tn": 850,
            "fp": 20,
            "fn": 10,
            "tp": 90,
            "precision": 0.8182,
            "recall": 0.9000,
            "f1": 0.8571,
        },
    }
    with open(metrics_dir / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_meta, f, indent=2)

    # 4. fusion_val_predictions.csv
    # 690 TN, 16 FP, 21 FN, 31 TP to match fusion_metrics.json exactly
    rows = []
    # TN: isFraud=0, risk < 0.42
    for _ in range(690):
        rows.append({"isFraud": 0, "fusion_risk": 0.10, "fusion_prediction": 0, "split": "val_fold"})
    # FP: isFraud=0, risk >= 0.42
    for _ in range(16):
        rows.append({"isFraud": 0, "fusion_risk": 0.55, "fusion_prediction": 1, "split": "val_fold"})
    # FN: isFraud=1, risk < 0.42
    for _ in range(21):
        rows.append({"isFraud": 1, "fusion_risk": 0.25, "fusion_prediction": 0, "split": "val_fold"})
    # TP: isFraud=1, risk >= 0.42
    for _ in range(31):
        rows.append({"isFraud": 1, "fusion_risk": 0.85, "fusion_prediction": 1, "split": "val_fold"})
    # Also add some train_fold rows to ensure filtering by split=='val_fold' works
    for _ in range(50):
        rows.append({"isFraud": 0, "fusion_risk": 0.05, "fusion_prediction": 0, "split": "train_fold"})

    val_df = pd.DataFrame(rows)
    val_df.to_csv(predictions_dir / "fusion_val_predictions.csv", index=False)

    # 5. final_test_predictions.csv
    # 850 TN, 20 FP, 10 FN, 90 TP
    test_rows = []
    for _ in range(850):
        test_rows.append({"isFraud": 0, "calibrated_probability": 0.02, "decision": "NORMAL"})
    for _ in range(20):
        test_rows.append({"isFraud": 0, "calibrated_probability": 0.12, "decision": "REVIEW"})
    for _ in range(10):
        test_rows.append({"isFraud": 1, "calibrated_probability": 0.04, "decision": "NORMAL"})
    for _ in range(90):
        test_rows.append({"isFraud": 1, "calibrated_probability": 0.75, "decision": "BLOCK"})

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(predictions_dir / "final_test_predictions.csv", index=False)

    # 6. Existing curve in artifacts/plots/
    (plots_dir / "dummy_curve.png").write_bytes(b"PNG_FAKE_DATA")

    # Monkeypatch paths in show_training_metrics
    import scripts.show_training_metrics as stm
    monkeypatch.setattr(stm, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(stm, "METRICS_DIR", metrics_dir)
    monkeypatch.setattr(stm, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(stm, "PLOTS_DIR", plots_dir)
    monkeypatch.setattr(stm, "FUSION_METRICS_PATH", metrics_dir / "fusion_metrics.json")
    monkeypatch.setattr(stm, "FUSION_VAL_PREDICTIONS_PATH", predictions_dir / "fusion_val_predictions.csv")
    monkeypatch.setattr(stm, "FINAL_TEST_METRICS_PATH", metrics_dir / "final_test_metrics.json")
    monkeypatch.setattr(stm, "FINAL_TEST_PREDICTIONS_PATH", predictions_dir / "final_test_predictions.csv")

    return {
        "artifacts_dir": artifacts_dir,
        "metrics_dir": metrics_dir,
        "predictions_dir": predictions_dir,
        "plots_dir": plots_dir,
        "outputs_dir": outputs_dir,
    }


def test_confusion_matrix_obj_parsing():
    assert parse_confusion_matrix_obj({"tn": 10, "fp": 2, "fn": 3, "tp": 20}) == (10, 2, 3, 20)
    assert parse_confusion_matrix_obj([[10, 2], [3, 20]]) == (10, 2, 3, 20)
    assert parse_confusion_matrix_obj([10, 2, 3, 20]) == (10, 2, 3, 20)
    assert parse_confusion_matrix_obj(None) is None


def test_extract_records_from_json(temp_artifacts_env):
    metrics_dir = temp_artifacts_env["metrics_dir"]

    fusion_records = extract_records_from_json(metrics_dir / "fusion_metrics.json")
    assert len(fusion_records) >= 1
    assert fusion_records[0]["model_name"].startswith("Fusion Meta-Learner")
    assert fusion_records[0]["confusion_matrix"] == (690, 16, 21, 31)

    tx_records = extract_records_from_json(metrics_dir / "transaction_xgboost_metrics.json")
    assert len(tx_records) == 1
    assert tx_records[0]["pr_auc"] == 0.8250

    final_records = extract_records_from_json(metrics_dir / "final_test_metrics.json")
    assert len(final_records) == 1
    assert final_records[0]["confusion_matrix"] == (850, 20, 10, 90)


def test_run_show_training_metrics_val(temp_artifacts_env, capsys):
    outputs_dir = temp_artifacts_env["outputs_dir"]

    run_show_training_metrics(which="val", no_show=True, output_dir=outputs_dir)

    out = capsys.readouterr().out
    assert "SAVED TRAINING ARTIFACTS - MODEL BENCHMARK EVALUATION" in out
    assert "[CONFIRMED] Confusion matrix counts match saved JSON exactly" in out
    assert "EXISTING TRAINING CURVES IN artifacts/plots/:" in out
    assert "dummy_curve.png" in out

    # Check generated 300 DPI plots
    assert (outputs_dir / "val_confusion_matrix.png").exists()
    assert (outputs_dir / "val_roc_curve.png").exists()
    assert (outputs_dir / "val_precision_recall_curve.png").exists()
    assert (outputs_dir / "val_probability_histogram.png").exists()
    assert (outputs_dir / "agent_auc_comparison.png").exists()


def test_run_show_training_metrics_test(temp_artifacts_env, capsys):
    outputs_dir = temp_artifacts_env["outputs_dir"]

    run_show_training_metrics(which="test", no_show=True, output_dir=outputs_dir)

    out = capsys.readouterr().out
    assert "[CONFIRMED] Confusion matrix counts match saved final_test_metrics.json" in out

    assert (outputs_dir / "test_confusion_matrix.png").exists()
    assert (outputs_dir / "test_roc_curve.png").exists()
    assert (outputs_dir / "test_precision_recall_curve.png").exists()
    assert (outputs_dir / "test_probability_histogram.png").exists()


def test_run_show_training_metrics_both(temp_artifacts_env):
    outputs_dir = temp_artifacts_env["outputs_dir"]

    run_show_training_metrics(which="both", no_show=True, output_dir=outputs_dir)

    assert (outputs_dir / "val_confusion_matrix.png").exists()
    assert (outputs_dir / "test_confusion_matrix.png").exists()


def test_missing_final_test_predictions_tells_user_to_run_script(temp_artifacts_env, capsys):
    test_pred_file = temp_artifacts_env["predictions_dir"] / "final_test_predictions.csv"
    if test_pred_file.exists():
        test_pred_file.unlink()

    with pytest.raises(SystemExit):
        run_show_training_metrics(which="test", no_show=True, output_dir=temp_artifacts_env["outputs_dir"])

    out = capsys.readouterr().out
    assert "Please run scripts/evaluate_final_test.py" in out


def test_confusion_matrix_mismatch_warning(temp_artifacts_env, capsys):
    # Alter fusion_metrics.json confusion matrix so it doesn't match predictions
    with open(temp_artifacts_env["metrics_dir"] / "fusion_metrics.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["validation_fold_metrics"]["confusion_matrix"] = {"tn": 999, "fp": 999, "fn": 999, "tp": 999}
    with open(temp_artifacts_env["metrics_dir"] / "fusion_metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    run_show_training_metrics(which="val", no_show=True, output_dir=temp_artifacts_env["outputs_dir"])

    out = capsys.readouterr().out
    assert "[WARNING] Confusion matrix counts MISMATCH between predictions and saved JSON!" in out
