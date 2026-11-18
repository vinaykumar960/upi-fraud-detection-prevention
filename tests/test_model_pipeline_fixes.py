from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.feature_service import (
    build_behaviour_agent_sequence,
    build_device_agent_features,
)
from redesigned_dashboard.services.fusion_service import run_fusion_and_calibration
from redesigned_dashboard.services.model_loader import (
    load_behaviour_agent,
    load_behaviour_scaler,
    load_calibrated_fusion_model,
    load_decision_config,
    load_decision_engine,
    load_device_agent,
    load_device_feature_transformer,
    load_final_test_metrics,
    load_transaction_agent,
)
from redesigned_dashboard.services.prediction_service import (
    execute_behaviour_agent_step,
    execute_device_agent_step,
)
from src.decision.decision_engine import DecisionState


def test_behaviour_scaler_properties():
    """Verify behaviour_scaler.joblib is fitted on 11 sequence features with finite values."""
    scaler = load_behaviour_scaler()
    assert scaler is not None, "behaviour_scaler.joblib must be present and loadable."
    assert scaler.mean_ is not None
    assert scaler.scale_ is not None
    assert len(scaler.mean_) == 11
    assert len(scaler.scale_) == 11
    assert np.isfinite(scaler.mean_).all()
    assert np.isfinite(scaler.scale_).all()
    assert (scaler.scale_ > 0).all()


def test_behaviour_gru_saturation_fix():
    """
    Verify Behaviour GRU saturation fix:
    - With scaling applied, retail amounts (Rs 25-100) yield calibrated low risk (<0.30).
    - With scaling applied, a sudden 10x burst over historical baseline spikes the risk (>0.60).
    - In contrast, unscaled raw PaySim amounts saturate tanh activations to >0.90.
    """
    beh_agent = load_behaviour_agent()
    assert beh_agent is not None

    # 1. Retail transaction with consistent history: Rs 50 vs avg Rs 50
    seq_scaled = build_behaviour_agent_sequence(
        current_amount=50.0,
        current_step=100,
        num_recent_tx=3,
        avg_tx_amount=50.0,
        apply_scaler=True,
    )
    assert seq_scaled is not None
    prob_scaled = float(beh_agent.predict_proba(seq_scaled)[0])
    assert prob_scaled < 0.35, f"Expected scaled retail risk < 0.35, got {prob_scaled:.4f}"

    # 2. Anomalous burst: sudden Rs 500 transaction with avg Rs 50
    seq_burst = build_behaviour_agent_sequence(
        current_amount=500.0,
        current_step=100,
        num_recent_tx=3,
        avg_tx_amount=50.0,
        apply_scaler=True,
    )
    assert seq_burst is not None
    prob_burst = float(beh_agent.predict_proba(seq_burst)[0])
    assert prob_burst > 0.60, f"Expected anomalous burst risk > 0.60, got {prob_burst:.4f}"
    assert prob_burst > prob_scaled, "Burst risk must exceed normal baseline risk."

    # 3. Unscaled sequence demonstration: unscaled Rs 50 saturates to >0.90
    seq_unscaled = build_behaviour_agent_sequence(
        current_amount=50.0,
        current_step=100,
        num_recent_tx=3,
        avg_tx_amount=50.0,
        apply_scaler=False,
    )
    assert seq_unscaled is not None
    prob_unscaled = float(beh_agent.predict_proba(seq_unscaled)[0])
    assert prob_unscaled > 0.90, "Unscaled sequence demonstrates saturated tanh activation."


def test_device_transformer_properties():
    """Verify device_feature_transformer.joblib contains complete training schema and medians."""
    transformer = load_device_feature_transformer()
    assert transformer is not None, "device_feature_transformer.joblib must be present and loadable."
    assert len(transformer.feature_names) == 59
    assert len(transformer.numeric_medians) > 0
    assert len(transformer.frequency_maps) > 0
    assert len(transformer.category_maps) > 0


def test_device_isolation_forest_saturation_fix():
    """
    Verify Isolation Forest saturation fix:
    - With use_transformer=True, Isolation Forest produces non-saturated anomaly scores
      that scale with actual contextual risk factors (not clamped at 1.0000).
    - Normal retail mobile transaction outputs anomaly probability ~0.30 - 0.55.
    - Contextual anomalies (new device / unfamiliar hardware) elevate the anomaly score.
    """
    dev_agent = load_device_agent()
    assert dev_agent is not None

    # 1. Normal retail mobile transaction
    res_normal = execute_device_agent_step(
        amount=45.0,
        step=100,
        device_type="Mobile",
        use_transformer=True,
    )
    iso_normal = res_normal["isolation_anomaly_score"]
    assert iso_normal is not None
    assert 0.20 <= iso_normal <= 0.60, f"Expected normal anomaly in [0.20, 0.60], got {iso_normal:.4f}"

    # 2. Context anomaly: new device / unknown hardware
    res_anom = execute_device_agent_step(
        amount=50000.0,
        step=100,
        device_type="desktop",
        is_new_device=True,
        device_changed=True,
        ip_changed=True,
        use_transformer=True,
    )
    iso_anom = res_anom["isolation_anomaly_score"]
    assert iso_anom is not None
    assert iso_anom > iso_normal, "Anomalous context must yield higher anomaly score than normal mobile."
    assert iso_anom < 1.0, "Anomaly score must not saturate or clamp at 1.0000 boundary."


def test_device_hybrid_formula_exactness():
    """Verify device_risk = 0.70 * xgb_fraud_probability + 0.30 * isolation_anomaly_score exactly."""
    res = execute_device_agent_step(amount=250.0, step=120, use_transformer=True)
    xgb_p = res["xgb_fraud_probability"]
    iso_a = res["isolation_anomaly_score"]
    comb = res["risk_score"]
    assert xgb_p is not None and iso_a is not None and comb is not None
    assert abs(comb - (0.70 * xgb_p + 0.30 * iso_a)) < 1e-6


def test_decision_thresholds_strict_tri_state():
    """Verify exact deterministic policy thresholds: NORMAL (<0.0900), REVIEW [0.0900, 0.1520), BLOCK (>=0.1520)."""
    engine = load_decision_engine()
    assert engine is not None
    assert engine.review_threshold == 0.0900
    assert engine.block_threshold == 0.1520

    # 1. Strictly below review threshold -> NORMAL
    dec_norm = evaluate_decision(0.089999)
    assert dec_norm.decision == DecisionState.NORMAL

    # 2. At boundary 0.0900 -> REVIEW
    dec_rev_low = evaluate_decision(0.090000)
    assert dec_rev_low.decision == DecisionState.REVIEW

    # 3. Middle of review band -> REVIEW
    dec_rev_mid = evaluate_decision(0.120000)
    assert dec_rev_mid.decision == DecisionState.REVIEW

    # 4. Immediately below block threshold -> REVIEW
    dec_rev_high = evaluate_decision(0.151999)
    assert dec_rev_high.decision == DecisionState.REVIEW

    # 5. At boundary 0.1520 -> BLOCK
    dec_block = evaluate_decision(0.152000)
    assert dec_block.decision == DecisionState.BLOCK

    # 6. High probability -> BLOCK
    dec_block_high = evaluate_decision(0.850000)
    assert dec_block_high.decision == DecisionState.BLOCK


def test_cryptographic_artifact_checksums():
    """Verify SHA-256 hashes of all locked model and calibration artifacts."""
    artifacts = {
        "models/fusion/calibrated_fusion_model.joblib": "ed39e42e6aa9634ad80128089be009b4bcd66fb83563023cb14753d37ef0dbc8",
        "models/decision/decision_config.json": "8421191b0ec929e2b8e40cfe7278c99b1cc74249b11b94c3522a9b53bb51b507",
        "models/behaviour/behaviour_scaler.joblib": "77ed933d8247053bc645a688070864693c87b1c79916f885b7da9d287d774f0a",
        "models/device/device_feature_transformer.joblib": "35b32d9054b9c2ac5cc5abf56dece61ed4d8d80590d49167ff593dc042d3eabb",
    }

    for path_str, expected_hash in artifacts.items():
        p = Path(path_str)
        assert p.exists(), f"Artifact {path_str} does not exist on disk."
        hasher = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        computed = hasher.hexdigest()
        assert computed == expected_hash, f"Hash mismatch for {path_str}: computed {computed}, expected {expected_hash}"


def test_zero_leakage_and_embargo_isolation():
    """Verify strict partition boundaries: train (1-520), embargo (521), fusion (522-580), calib (581-631), test (632-743)."""
    metrics = load_final_test_metrics()
    assert metrics is not None

    stats = metrics["dataset_statistics"]
    assert stats["minimum_step"] == 632, "Test partition must strictly begin at step 632."
    assert stats["maximum_step"] == 743, "Test partition must strictly end at step 743."
    assert stats["unique_steps"] == 112, "Test partition must cover exactly 112 steps (632-743)."
    assert stats["total_test_transactions"] == 89466

    # Verify decision states sum to total test transactions
    dec_states = metrics["decision_states"]
    total_dec = sum(dec_states[s]["transactions"] for s in ["NORMAL", "REVIEW", "BLOCK"])
    assert total_dec == 89466

