from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.decision.decision_engine import (
    DEFAULT_BLOCK_THRESHOLD,
    DEFAULT_REVIEW_THRESHOLD,
    MAX_ALLOWED_STEP,
    DecisionEngine,
    DecisionEngineConfig,
    DecisionResult,
    DecisionState,
)


@pytest.fixture
def default_engine() -> DecisionEngine:
    return DecisionEngine(review_threshold=0.0900, block_threshold=0.1520)


# ---------------------------------------------------------------------
# 1. Probability = 0
# ---------------------------------------------------------------------
def test_probability_zero(default_engine: DecisionEngine):
    res = default_engine.decide(0.0)
    assert res.decision == DecisionState.NORMAL
    assert res.decision.value == "NORMAL"
    assert res.calibrated_probability == 0.0
    assert res.review_threshold == 0.0900
    assert res.block_threshold == 0.1520


# ---------------------------------------------------------------------
# 2. Probability = 1
# ---------------------------------------------------------------------
def test_probability_one(default_engine: DecisionEngine):
    res = default_engine.decide(1.0)
    assert res.decision == DecisionState.BLOCK
    assert res.decision.value == "BLOCK"
    assert res.calibrated_probability == 1.0


# ---------------------------------------------------------------------
# 3. Probability exactly on each threshold
# ---------------------------------------------------------------------
def test_probability_exactly_on_thresholds(default_engine: DecisionEngine):
    # Exactly on review_threshold (0.0900) -> REVIEW
    res_review = default_engine.decide(0.0900)
    assert res_review.decision == DecisionState.REVIEW
    assert res_review.calibrated_probability == 0.0900

    # Exactly on block_threshold (0.1520) -> BLOCK
    res_block = default_engine.decide(0.1520)
    assert res_block.decision == DecisionState.BLOCK
    assert res_block.calibrated_probability == 0.1520


# ---------------------------------------------------------------------
# 4. Probability below review threshold (< 0.0900)
# ---------------------------------------------------------------------
def test_probability_below_review_threshold(default_engine: DecisionEngine):
    res = default_engine.decide(0.0450)
    assert res.decision == DecisionState.NORMAL
    assert res.calibrated_probability == 0.0450
    assert res.reason_code == "LOW_FRAUD_RISK"

    res_edge = default_engine.decide(0.0899)
    assert res_edge.decision == DecisionState.NORMAL


# ---------------------------------------------------------------------
# 5. Probability between review and block threshold (0.0900 <= p < 0.1520)
# ---------------------------------------------------------------------
def test_probability_between_review_and_block_threshold(default_engine: DecisionEngine):
    res = default_engine.decide(0.1250)
    assert res.decision == DecisionState.REVIEW
    assert res.calibrated_probability == 0.1250
    assert res.reason_code == "SUSPICIOUS_FRAUD_PROBABILITY"

    res_near_block = default_engine.decide(0.1519)
    assert res_near_block.decision == DecisionState.REVIEW


# ---------------------------------------------------------------------
# 6. Probability above block threshold (> 0.1520)
# ---------------------------------------------------------------------
def test_probability_above_block_threshold(default_engine: DecisionEngine):
    res = default_engine.decide(0.1520)
    assert res.decision == DecisionState.BLOCK

    res_high = default_engine.decide(0.2000)
    assert res_high.decision == DecisionState.BLOCK
    assert res_high.calibrated_probability == 0.2000
    assert res_high.reason_code == "HIGH_FRAUD_PROBABILITY"


# ---------------------------------------------------------------------
# 7. Invalid probability < 0
# ---------------------------------------------------------------------
def test_invalid_probability_negative(default_engine: DecisionEngine):
    with pytest.raises(ValueError, match="out of bounds \\(< 0.0\\)"):
        default_engine.decide(-0.01)

    with pytest.raises(ValueError, match="out of bounds \\(< 0.0\\)"):
        default_engine.decide_batch(np.array([0.1, -0.05, 0.2]))


# ---------------------------------------------------------------------
# 8. Invalid probability > 1
# ---------------------------------------------------------------------
def test_invalid_probability_greater_than_one(default_engine: DecisionEngine):
    with pytest.raises(ValueError, match="out of bounds \\(> 1.0\\)"):
        default_engine.decide(1.0001)

    with pytest.raises(ValueError, match="out of bounds \\(> 1.0\\)"):
        default_engine.decide_batch(np.array([0.1, 1.5, 0.2]))


# ---------------------------------------------------------------------
# 9. NaN probability
# ---------------------------------------------------------------------
def test_nan_probability(default_engine: DecisionEngine):
    with pytest.raises(ValueError, match="NaN"):
        default_engine.decide(float("nan"))

    with pytest.raises(ValueError, match="NaN"):
        default_engine.decide(np.nan)

    with pytest.raises(ValueError, match="NaN"):
        default_engine.decide_batch([0.05, np.nan, 0.15])


# ---------------------------------------------------------------------
# 10. Threshold ordering validation
# ---------------------------------------------------------------------
def test_threshold_ordering_validation():
    # review >= block
    with pytest.raises(ValueError, match="ordering violation"):
        DecisionEngine(review_threshold=0.20, block_threshold=0.10)

    # review == block
    with pytest.raises(ValueError, match="ordering violation"):
        DecisionEngine(review_threshold=0.15, block_threshold=0.15)

    # out of bounds thresholds
    with pytest.raises(ValueError, match="must be in range"):
        DecisionEngine(review_threshold=-0.05, block_threshold=0.5)

    with pytest.raises(ValueError, match="must be in range"):
        DecisionEngine(review_threshold=0.10, block_threshold=1.5)

    with pytest.raises(ValueError, match="must not be NaN"):
        DecisionEngine(review_threshold=np.nan, block_threshold=0.5)


# ---------------------------------------------------------------------
# 11. Serialization/loading if implemented
# ---------------------------------------------------------------------
def test_serialization_and_loading(tmp_path: Path):
    engine = DecisionEngine(review_threshold=0.085, block_threshold=0.155)

    # 1. Joblib persistence
    joblib_path = tmp_path / "decision_engine.joblib"
    engine.save(joblib_path)
    loaded_engine = DecisionEngine.load(joblib_path)

    assert loaded_engine.review_threshold == 0.085
    assert loaded_engine.block_threshold == 0.155

    test_probs = [0.05, 0.085, 0.12, 0.155, 0.20]
    orig_decisions = engine.decide_batch(test_probs)["decision"].tolist()
    loaded_decisions = loaded_engine.decide_batch(test_probs)["decision"].tolist()
    assert orig_decisions == loaded_decisions

    # 2. JSON Config persistence
    json_path = tmp_path / "decision_config.json"
    engine.save_config(json_path)
    loaded_from_json = DecisionEngine.load_config(json_path)
    assert loaded_from_json.review_threshold == 0.085
    assert loaded_from_json.block_threshold == 0.155


# ---------------------------------------------------------------------
# 12. Partition Isolation Guard
# ---------------------------------------------------------------------
def test_partition_isolation_guard(default_engine: DecisionEngine):
    # Step <= 631 passes
    df_valid = pd.DataFrame({
        "step": [522, 600, 631],
        "fusion_prob_calibrated": [0.01, 0.10, 0.18],
    })
    scored = default_engine.process_dataframe(df_valid)
    assert len(scored) == 3

    # Step >= 632 raises ValueError
    df_leakage = pd.DataFrame({
        "step": [630, 631, 632],
        "fusion_prob_calibrated": [0.01, 0.10, 0.18],
    })
    with pytest.raises(ValueError, match="CRITICAL TEST PARTITION LEAKAGE"):
        default_engine.process_dataframe(df_leakage)


# ---------------------------------------------------------------------
# 13. Reason Code Attribution
# ---------------------------------------------------------------------
def test_reason_code_attribution(default_engine: DecisionEngine):
    agent_risks = {
        "transaction_risk": 0.95,
        "behaviour_risk": 0.20,
        "device_risk": 0.15,
        "network_risk": 0.10,
    }
    # BLOCK with dominant transaction risk
    res_block = default_engine.decide(0.20, agent_risks=agent_risks)
    assert res_block.decision == DecisionState.BLOCK
    assert res_block.reason_code == "HIGH_TRANSACTION_RISK"
    assert res_block.contributing_signal == "transaction_risk"
    assert res_block.contributing_signal_score == 0.95

    # REVIEW with dominant network risk
    agent_risks_net = {
        "transaction_risk": 0.10,
        "behaviour_risk": 0.20,
        "device_risk": 0.15,
        "network_risk": 0.88,
    }
    res_rev = default_engine.decide(0.12, agent_risks=agent_risks_net)
    assert res_rev.decision == DecisionState.REVIEW
    assert res_rev.reason_code == "HIGH_NETWORK_RISK"
    assert res_rev.contributing_signal == "network_risk"
    assert res_rev.contributing_signal_score == 0.88


# ---------------------------------------------------------------------
# 14. Batch and Evaluation Metrics Completeness
# ---------------------------------------------------------------------
def test_batch_and_evaluation_metrics(default_engine: DecisionEngine):
    df = pd.DataFrame({
        "step": [550, 551, 552, 553, 554],
        "fusion_prob_calibrated": [0.01, 0.08, 0.09, 0.15, 0.20],
        "isFraud": [0, 0, 1, 0, 1],
    })
    metrics = default_engine.evaluate(df)

    assert "review_threshold" in metrics
    assert "block_threshold" in metrics
    assert "overall_system" in metrics
    assert "states" in metrics

    ov = metrics["overall_system"]
    assert "overall_recall" in ov
    assert "overall_precision" in ov
    assert "overall_f1" in ov
    assert "false_positive_rate" in ov
    assert "alert_volume_count" in ov

    for state_name in ["NORMAL", "REVIEW", "BLOCK"]:
        assert state_name in metrics["states"]
        sm = metrics["states"][state_name]
        assert "transactions" in sm
        assert "fraud_count" in sm
        assert "fraud_capture_recall" in sm
        assert "precision" in sm
        assert "f1" in sm
        assert "false_positives" in sm
        assert "false_negatives" in sm
