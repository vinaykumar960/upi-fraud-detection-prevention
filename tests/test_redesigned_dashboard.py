from __future__ import annotations

import io
import pandas as pd
import pytest

from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.feature_service import (
    build_behaviour_agent_sequence,
    build_device_agent_features,
    build_network_agent_features,
    build_transaction_agent_features,
    validate_transaction_inputs,
)
from redesigned_dashboard.services.fusion_service import run_fusion_and_calibration
from redesigned_dashboard.services.history_service import (
    add_prediction_record,
    clear_history,
    export_history_csv,
    get_history_df,
    init_history,
)
from redesigned_dashboard.services.model_loader import (
    get_model_status_summary,
    load_benchmark_test_predictions,
    load_calibrated_fusion_model,
    load_decision_config,
    load_decision_engine,
    load_device_agent,
    load_final_test_metrics,
    load_network_agent_and_scaler,
    load_transaction_agent,
)
from redesigned_dashboard.services.prediction_service import (
    PRESET_SCENARIOS,
    SCENARIO_BLOCK,
    SCENARIO_CUSTOM,
    SCENARIO_NORMAL,
    SCENARIO_REVIEW,
    execute_behaviour_agent_step,
    execute_calibration_step,
    execute_decision_step,
    execute_device_agent_step,
    execute_fusion_step,
    execute_network_agent_step,
    execute_transaction_agent_step,
    execute_transaction_prediction,
    get_preset_scenario,
    get_preset_scenario_names,
)
from src.decision.decision_engine import DecisionEngine, DecisionState


def test_model_loading_and_status():
    """Verify that all production models load cleanly and have active status."""
    tx_agent = load_transaction_agent()
    assert tx_agent is not None, "TransactionAgent failed to load"
    assert tx_agent.model is not None

    dev_agent = load_device_agent()
    assert dev_agent is not None, "DeviceContextAgent failed to load"
    assert len(dev_agent.feature_names) == 59

    net_agent, net_scaler = load_network_agent_and_scaler()
    assert net_agent is not None, "NetworkAgent failed to load"
    assert net_scaler is not None, "NetworkFeatureScaler failed to load"

    calibrated_fusion = load_calibrated_fusion_model()
    assert calibrated_fusion is not None, "CalibratedFusionModel failed to load"
    assert calibrated_fusion.base_learner is not None
    assert calibrated_fusion.calibrator is not None

    engine = load_decision_engine()
    assert engine is not None, "DecisionEngine failed to load"
    assert engine.review_threshold == 0.0900
    assert engine.block_threshold == 0.1520

    metrics = load_final_test_metrics()
    assert metrics is not None
    assert metrics["dataset_statistics"]["total_test_transactions"] == 89466

    status = get_model_status_summary()
    assert status["Transaction Agent"]["status"] == "Active"
    assert status["Device & Context Agent"]["status"] == "Active"
    assert status["Network Agent"]["status"] == "Active"
    assert status["Decision Engine"]["status"] == "Locked"


def test_input_validation():
    """Verify form validation rejects invalid inputs and accepts valid ones."""
    # Negative amount
    errs = validate_transaction_inputs(amount=-10.0, transaction_type="PAYMENT", step=100)
    assert any("Amount cannot be negative" in e for e in errs)

    # Negative step
    errs = validate_transaction_inputs(amount=100.0, transaction_type="PAYMENT", step=-1)
    assert any("Step (time) cannot be negative" in e for e in errs)

    # Invalid type
    errs = validate_transaction_inputs(amount=100.0, transaction_type="INVALID_TYPE", step=10)
    assert any("Invalid transaction type" in e for e in errs)

    # Identical sender and receiver
    errs = validate_transaction_inputs(
        amount=100.0,
        transaction_type="PAYMENT",
        step=10,
        sender_id="ACC123",
        receiver_id="ACC123",
    )
    assert any("cannot be identical" in e for e in errs)

    # Valid input
    errs = validate_transaction_inputs(
        amount=1000.0,
        transaction_type="TRANSFER",
        step=650,
        sender_id="C123",
        receiver_id="C456",
    )
    assert len(errs) == 0


def test_individual_agent_executions():
    """Verify all four agents can be executed individually via their step functions."""
    # Step 1: Transaction Agent (XGBoost)
    step1 = execute_transaction_agent_step(amount=5000.0, transaction_type="PAYMENT", step=650)
    assert step1["status"] == "Completed"
    assert step1["risk_score"] is not None
    assert 0.0 <= step1["risk_score"] <= 1.0
    assert "amount" in step1["features"]

    # Step 2: Behaviour Agent (GRU)
    step2 = execute_behaviour_agent_step(
        amount=5000.0,
        step=650,
        num_recent_tx=3,
        tx_last_10m=1,
        tx_last_hour=2,
        avg_tx_amount=4000.0,
    )
    assert step2["status"] == "Completed"
    assert step2["risk_score"] is not None
    assert 0.0 <= step2["risk_score"] <= 1.0
    assert step2["sequence_available"] is True

    # Step 3: Device & Context Agent (Hybrid 70:30)
    step3 = execute_device_agent_step(
        amount=5000.0,
        step=650,
        device_type="Mobile",
        is_new_device=True,
        ip_changed=True,
    )
    assert step3["status"] == "Completed"
    assert step3["risk_score"] is not None
    assert 0.0 <= step3["risk_score"] <= 1.0
    assert step3["xgb_fraud_probability"] is not None
    assert step3["isolation_anomaly_score"] is not None
    # Verify 70:30 linear combination
    expected_dev = 0.70 * step3["xgb_fraud_probability"] + 0.30 * step3["isolation_anomaly_score"]
    assert abs(step3["risk_score"] - expected_dev) < 1e-4

    # Step 4: Network Agent (GraphSAGE)
    step4 = execute_network_agent_step(
        amount=5000.0,
        transaction_type="PAYMENT",
        step=650,
        sender_id="C1029384756",
        receiver_id="M9876543210",
        num_connected_accounts=3,
        prev_tx_count=1,
    )
    assert step4["status"] == "Completed"
    assert step4["risk_score"] is not None
    assert 0.0 <= step4["risk_score"] <= 1.0
    assert step4["graph_available"] is True


def test_behaviour_agent_sequence_builder():
    """Verify causal behavioural sequence construction across genuine history, velocity metrics, and cold start."""
    # 1. Cold start baseline (oof_predictions.py causal baseline vector)
    seq_cold = build_behaviour_agent_sequence(current_amount=5000.0, current_step=650)
    assert seq_cold is not None
    assert seq_cold.shape == (1, 5, 11)
    assert seq_cold[0, -1, 0] == 5000.0

    # 2. Strict mode returns None when explicitly requested
    seq_strict = build_behaviour_agent_sequence(
        current_amount=5000.0,
        current_step=650,
        strict_require_history=True,
    )
    assert seq_strict is None

    # 3. Summary velocity metrics
    seq_summary = build_behaviour_agent_sequence(
        current_amount=5000.0,
        current_step=650,
        num_recent_tx=5,
        tx_last_hour=2,
        avg_tx_amount=2500.0,
    )
    assert seq_summary is not None
    assert seq_summary.shape == (1, 5, 11)
    assert seq_summary[0, -1, 10] == 5.0

    # 4. Genuine transaction history list
    recent_txs = [
        {"step": 640, "amount": 2500.0},
        {"step": 645, "amount": 2600.0},
    ]
    seq_hist = build_behaviour_agent_sequence(
        current_amount=5000.0,
        current_step=650,
        recent_transactions=recent_txs,
    )
    assert seq_hist is not None
    assert seq_hist.shape == (1, 5, 11)


def test_missing_agent_handling():
    """Ensure fusion strictly refuses to execute if any required agent score is None."""
    res_missing = run_fusion_and_calibration(
        transaction_risk=0.5,
        behaviour_risk=None,
        device_risk=0.3,
        network_risk=0.2,
    )
    assert res_missing["is_fused"] is False
    assert res_missing["status"] == "Incomplete Context"
    assert "Behaviour Agent" in res_missing["missing_agents"]
    assert res_missing["raw_fusion_risk"] is None
    assert res_missing["calibrated_probability"] is None


def test_fusion_and_calibration_integration():
    """Verify Level-1 Fusion Meta-Learner and Platt Scaling."""
    res = run_fusion_and_calibration(
        transaction_risk=0.85,
        behaviour_risk=0.70,
        device_risk=0.60,
        network_risk=0.20,
    )
    assert res["is_fused"] is True
    assert res["status"] == "Completed"
    assert res["raw_fusion_risk"] is not None
    assert res["calibrated_probability"] is not None
    assert 0.0 <= res["raw_fusion_risk"] <= 1.0
    assert 0.0 <= res["calibrated_probability"] <= 1.0


def test_decision_engine_threshold_boundaries():
    """Verify deterministic tri-state threshold boundaries (0.0900 and 0.1520)."""
    # NORMAL boundary (< 0.0900)
    d1 = evaluate_decision(0.0)
    assert d1.decision == DecisionState.NORMAL
    d2 = evaluate_decision(0.0899)
    assert d2.decision == DecisionState.NORMAL

    # REVIEW boundary (0.0900 to < 0.1520)
    d3 = evaluate_decision(0.0900)
    assert d3.decision == DecisionState.REVIEW
    d4 = evaluate_decision(0.1519)
    assert d4.decision == DecisionState.REVIEW

    # BLOCK boundary (>= 0.1520)
    d5 = evaluate_decision(0.1520)
    assert d5.decision == DecisionState.BLOCK
    d6 = evaluate_decision(0.9500)
    assert d6.decision == DecisionState.BLOCK


def test_reason_code_attribution():
    """Verify deterministic reason codes point to the strongest contributing signal."""
    # When behaviour risk is highest
    res_beh = evaluate_decision(
        calibrated_probability=0.1800,
        agent_risks={
            "transaction_risk": 0.20,
            "behaviour_risk": 0.95,
            "device_risk": 0.30,
            "network_risk": 0.10,
        },
    )
    assert res_beh.decision == DecisionState.BLOCK
    assert res_beh.reason_code == "HIGH_BEHAVIOUR_RISK"
    assert res_beh.contributing_signal == "behaviour_risk"

    # When transaction risk is highest
    res_tx = evaluate_decision(
        calibrated_probability=0.1600,
        agent_risks={
            "transaction_risk": 0.98,
            "behaviour_risk": 0.15,
            "device_risk": 0.20,
            "network_risk": 0.05,
        },
    )
    assert res_tx.decision == DecisionState.BLOCK
    assert res_tx.reason_code == "HIGH_TRANSACTION_RISK"
    assert res_tx.contributing_signal == "transaction_risk"


def test_history_service_and_csv_export():
    """Verify session history tracking and CSV export."""
    clear_history()
    rec = add_prediction_record(
        amount=15000.0,
        transaction_type="TRANSFER",
        step=680,
        sender_id="C_TEST_1",
        receiver_id="C_TEST_2",
        transaction_risk=0.75,
        behaviour_risk=0.60,
        device_risk=0.50,
        network_risk=0.10,
        raw_fusion_risk=0.82,
        calibrated_probability=0.165,
        decision="BLOCK",
        reason_code="HIGH_TRANSACTION_RISK",
        contributing_signal="transaction_risk",
    )
    assert rec["amount"] == 15000.0
    df = get_history_df()
    assert len(df) >= 1
    assert "C_TEST_1" in df["sender_id"].values

    csv_data = export_history_csv()
    assert isinstance(csv_data, bytes)
    assert b"C_TEST_1" in csv_data


def test_preset_scenarios_lookups():
    """Verify scenario constants, canonical lookups, legacy aliases, and safe error handling."""
    names = get_preset_scenario_names()
    assert SCENARIO_CUSTOM in names
    assert SCENARIO_BLOCK in names
    assert SCENARIO_REVIEW in names
    assert SCENARIO_NORMAL in names

    # Canonical retrieval
    block_data = get_preset_scenario(SCENARIO_BLOCK)
    assert block_data is not None
    assert block_data["type"] == "TRANSFER"
    assert block_data["step"] == 632

    # Backward-compatibility alias lookups (prevents KeyError on legacy UI actions)
    alias_block = get_preset_scenario("High-Risk Mule Fraud (BLOCK Candidate)")
    assert alias_block is not None
    assert alias_block["amount"] == block_data["amount"]

    # Direct dictionary index via alias (must NOT raise KeyError)
    assert "High-Risk Mule Fraud (BLOCK Candidate)" in PRESET_SCENARIOS
    assert PRESET_SCENARIOS["High-Risk Mule Fraud (BLOCK Candidate)"]["amount"] == block_data["amount"]

    # Safe handling for unknown scenario key (must return None, never raise KeyError)
    unknown = get_preset_scenario("NonExistent_Unknown_Scenario")
    assert unknown is None
    none_lookup = get_preset_scenario(None)
    assert none_lookup is None


def test_high_risk_fraud_preset_execution():
    """Verify that High-Risk Fraud preset loads genuine context and executes complete 4-agent fusion."""
    preset = get_preset_scenario(SCENARIO_BLOCK)
    assert preset is not None

    res = execute_transaction_prediction(**preset)
    assert res["success"] is True

    # Four individual specialist risk scores
    assert res["transaction_agent"]["risk_score"] is not None
    assert 0.0 <= res["transaction_agent"]["risk_score"] <= 1.0

    assert res["behaviour_agent"]["risk_score"] is not None
    assert 0.0 <= res["behaviour_agent"]["risk_score"] <= 1.0
    assert res["behaviour_agent"]["sequence_available"] is True

    assert res["device_agent"]["risk_score"] is not None
    assert 0.0 <= res["device_agent"]["risk_score"] <= 1.0

    assert res["network_agent"]["risk_score"] is not None
    assert 0.0 <= res["network_agent"]["risk_score"] <= 1.0

    # Fusion and Decision
    assert res["fusion"]["is_fused"] is True
    cal_prob = res["fusion"]["calibrated_probability"]
    assert cal_prob is not None
    assert cal_prob >= 0.1520, f"Expected BLOCK threshold (>= 0.1520), got {cal_prob}"

    assert res["decision"] is not None
    assert res["decision"].decision == DecisionState.BLOCK
    assert res["decision"].reason_code != ""


def test_custom_transaction_sequential_end_to_end():
    """Verify custom manual transaction executes complete 4-agent pipeline without missing scores."""
    custom_input = {
        "amount": 5000.0,
        "transaction_type": "PAYMENT",
        "step": 650,
        "sender_id": "C1029384756",
        "receiver_id": "M9876543210",
        "num_recent_tx": 0,
        "tx_last_10m": 0,
        "tx_last_hour": 0,
        "avg_tx_amount": 0.0,
        "device_type": "Mobile",
        "is_new_device": False,
        "device_changed": False,
        "ip_changed": False,
        "location_changed": False,
        "connected_accounts": 2,
        "prev_tx_pair": 0,
        "suspicious_account_flag": False,
    }

    res = execute_transaction_prediction(**custom_input)
    assert res["success"] is True

    # All 4 agents produce authentic non-None predictions
    assert res["transaction_agent"]["risk_score"] is not None
    assert res["behaviour_agent"]["risk_score"] is not None
    assert res["device_agent"]["risk_score"] is not None
    assert res["network_agent"]["risk_score"] is not None

    # Fusion executes successfully
    assert res["fusion"]["is_fused"] is True
    assert res["fusion"]["raw_fusion_risk"] is not None
    assert res["fusion"]["calibrated_probability"] is not None

    # Decision Engine evaluates
    assert res["decision"] is not None
    assert res["decision"].decision in [DecisionState.NORMAL, DecisionState.REVIEW, DecisionState.BLOCK]


def test_streamlit_app_sequential_workflow_interactive():
    """Verify Streamlit app sequential workflow, button clicks, state persistence, and fusion unlock via AppTest."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    # Navigate to Interactive Prediction
    at.sidebar.radio[0].set_value("Interactive Prediction").run(timeout=35)
    assert len(at.exception) == 0

    # Verify initial state is Not Run
    assert at.session_state["step1_tx"]["status"] == "Not Run"
    assert at.session_state["step2_beh"]["status"] == "Not Run"
    assert at.session_state["step3_dev"]["status"] == "Not Run"
    assert at.session_state["step4_net"]["status"] == "Not Run"

    # 1. Click Step 1 (Transaction Agent)
    btn_tx = [b for b in at.button if "Transaction Agent" in b.label][0]
    btn_tx.click().run(timeout=35)
    assert at.session_state["step1_tx"]["status"] == "Completed"
    assert at.session_state["step1_tx"]["risk_score"] is not None
    assert 0.0 <= at.session_state["step1_tx"]["risk_score"] <= 1.0

    # 2. Click Step 2 (Behaviour Agent)
    btn_beh = [b for b in at.button if "Behaviour Agent" in b.label][0]
    btn_beh.click().run(timeout=35)
    assert at.session_state["step2_beh"]["status"] == "Completed"
    assert at.session_state["step2_beh"]["risk_score"] is not None

    # 3. Click Step 3 (Device Agent)
    btn_dev = [b for b in at.button if "Device Agent" in b.label][0]
    btn_dev.click().run(timeout=35)
    assert at.session_state["step3_dev"]["status"] == "Completed"
    assert at.session_state["step3_dev"]["risk_score"] is not None
    assert at.session_state["step3_dev"]["xgb_fraud_probability"] is not None

    # 4. Click Step 4 (Network Agent)
    btn_net = [b for b in at.button if "Network Agent" in b.label][0]
    btn_net.click().run(timeout=35)
    assert at.session_state["step4_net"]["status"] == "Completed"
    assert at.session_state["step4_net"]["risk_score"] is not None

    # 5. After all 4 agents complete, Fusion button must be available
    fusion_btns = [b for b in at.button if "Fusion Meta-Learner" in b.label]
    assert len(fusion_btns) == 1
    fusion_btns[0].click().run(timeout=35)

    assert at.session_state["step5_fusion"]["is_fused"] is True
    assert at.session_state["step5_fusion"]["raw_fusion_risk"] is not None
    assert at.session_state["step5_fusion"]["status"] == "Completed"
    assert at.session_state["step6_calib"]["status"] == "Completed"
    assert at.session_state["step6_calib"]["calibrated_probability"] is not None
    assert at.session_state["step7_decision"]["status"] == "Completed"
    assert at.session_state["step7_decision"]["decision"] in ["NORMAL", "REVIEW", "BLOCK"]

    # 6. Test Reset Analysis button
    btn_reset = [b for b in at.button if "Reset Analysis" in b.label][0]
    btn_reset.click().run(timeout=35)
    assert at.session_state["step1_tx"]["status"] == "Not Run"
    assert at.session_state["step2_beh"]["status"] == "Not Run"
    assert at.session_state["step3_dev"]["status"] == "Not Run"
    assert at.session_state["step4_net"]["status"] == "Not Run"

    # 7. Test Run Complete Pipeline button
    btn_all = [b for b in at.button if "Complete Pipeline" in b.label][0]
    btn_all.click().run(timeout=35)
    assert at.session_state["step1_tx"]["status"] == "Completed"
    assert at.session_state["step2_beh"]["status"] == "Completed"
    assert at.session_state["step3_dev"]["status"] == "Completed"
    assert at.session_state["step4_net"]["status"] == "Completed"
    assert at.session_state["step5_fusion"]["is_fused"] is True
    assert at.session_state["step5_fusion"]["status"] == "Completed"
    assert at.session_state["step6_calib"]["status"] == "Completed"
    assert at.session_state["step7_decision"]["status"] == "Completed"


def test_risk_analysis_page_rendering():
    """Verify Page 4: Risk Analysis renders HTML components cleanly without raw HTML leaks."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    # 1. Switch to Risk Analysis page
    at.sidebar.radio[0].set_value("Risk Analysis").run(timeout=35)
    assert len(at.exception) == 0

    # 2. Click Load High-Risk Fraud (BLOCK) button on Risk Analysis page
    block_btns = [b for b in at.button if "High-Risk Fraud" in b.label or "BLOCK" in b.label]
    assert len(block_btns) >= 1
    block_btns[0].click().run(timeout=35)
    assert len(at.exception) == 0

    # Verify session state has active prediction
    assert "latest_prediction" in at.session_state
    pred = at.session_state["latest_prediction"]
    assert pred["decision"].decision.value == "BLOCK"
    assert pred["fusion"]["is_fused"] is True

    # 3. Check that no markdown elements leaked raw unrendered pre/code blocks
    for md in at.markdown:
        md_text = md.value or ""
        assert "```html" not in md_text
        assert "<pre><code>" not in md_text


def test_all_pages_render_and_governance():
    """Final Audit Verification: Ensure all 6 dashboard pages render with 0 runtime exceptions."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    pages = [
        "Executive Dashboard",
        "Interactive Prediction",
        "Four-Agent Analysis",
        "Risk Analysis",
        "Analytics & History",
        "Model Information & Governance",
    ]

    for p in pages:
        at.sidebar.radio[0].set_value(p).run(timeout=35)
        assert len(at.exception) == 0, f"Exception occurred on page {p}: {[str(e.value) for e in at.exception]}"
        for md in at.markdown:
            val = md.value or ""
            assert "```html" not in val
            assert "<pre><code>" not in val


def test_sample_transaction_mathematical_consistency():
    """Verify mathematical consistency of the investigated transaction:
    tx=0.1133, beh=0.9178, dev=0.3777, net=0.3400 -> raw=0.0003, cal_p < 0.0001 -> NORMAL.
    Demonstrates that the negative intercept and dominant transaction agent weight
    properly govern the fusion decision according to trained logistic regression parameters.
    """
    calibrated_fusion = load_calibrated_fusion_model()
    assert calibrated_fusion is not None

    tx_risk = 0.1133
    beh_risk = 0.9178
    dev_risk = 0.3777
    net_risk = 0.3400

    fusion_res = run_fusion_and_calibration(
        transaction_risk=tx_risk,
        behaviour_risk=beh_risk,
        device_risk=dev_risk,
        network_risk=net_risk,
    )
    assert fusion_res["is_fused"] is True
    # Fusion raw risk should be approx 0.00027 (0.03%)
    assert 0.0001 < fusion_res["raw_fusion_risk"] < 0.0005
    # Calibrated probability should be extremely small (< 0.001)
    assert fusion_res["calibrated_probability"] < 0.001

    agent_risks = {
        "transaction_agent": tx_risk,
        "behaviour_agent": beh_risk,
        "device_agent": dev_risk,
        "network_agent": net_risk,
    }

    dec = evaluate_decision(fusion_res["calibrated_probability"], agent_risks)
    assert dec.decision == DecisionState.NORMAL
    assert dec.calibrated_probability < 0.0900


def test_cold_start_behaviour_and_device_formula():
    """Verify Behaviour Agent cold-start flag and Device Agent 70:30 formula."""
    # 1. Cold start behaviour
    res_cold = execute_behaviour_agent_step(amount=500.0, step=100, num_recent_tx=0)
    assert res_cold["status"] == "Completed"
    assert res_cold["is_cold_start"] is True
    assert 0.80 < res_cold["risk_score"] < 0.95
    assert "Cold-Start Baseline" in res_cold["explanation"]

    # 2. History linked behaviour
    res_hist = execute_behaviour_agent_step(
        amount=500.0,
        step=100,
        num_recent_tx=4,
        tx_last_hour=2,
        avg_tx_amount=500.0,
    )
    assert res_hist["is_cold_start"] is False
    assert res_hist["status"] == "Completed"

    # 3. Device Agent 70:30 calculation
    dev_res = execute_device_agent_step(amount=500.0, step=100)
    xgb_p = dev_res["xgb_fraud_probability"]
    iso_a = dev_res["isolation_anomaly_score"]
    comb = dev_res["risk_score"]
    expected_comb = 0.70 * xgb_p + 0.30 * iso_a
    assert abs(comb - expected_comb) < 1e-5


def test_benchmark_metrics_arithmetic_consistency():
    """Verify that authoritative final test metrics satisfy exact arithmetic identities."""
    metrics = load_final_test_metrics()
    assert metrics is not None

    stats = metrics["dataset_statistics"]
    total = stats["total_test_transactions"]
    frauds = stats["total_frauds"]
    genuine = stats["total_genuine"]

    assert total == frauds + genuine == 89466

    sys_res = metrics["system_level_fraud_detection"]
    tp = sys_res["tp"]
    fp = sys_res["fp"]
    tn = sys_res["tn"]
    fn = sys_res["fn"]

    assert tp + fp + tn + fn == total
    assert tp + fn == frauds
    assert fp + tn == genuine

    calc_prec = tp / (tp + fp)
    calc_rec = tp / (tp + fn)
    calc_f1 = 2 * (calc_prec * calc_rec) / (calc_prec + calc_rec)
    calc_fpr = (fp / genuine) * 100.0

    assert abs(calc_prec - sys_res["precision"]) < 1e-6
    assert abs(calc_rec - sys_res["recall"]) < 1e-6
    assert abs(calc_f1 - sys_res["f1"]) < 1e-6
    assert abs(calc_fpr - sys_res["false_positive_rate"]) < 1e-6

    dec_states = metrics["decision_states"]
    norm_tx = dec_states["NORMAL"]["transactions"]
    rev_tx = dec_states["REVIEW"]["transactions"]
    block_tx = dec_states["BLOCK"]["transactions"]
    assert norm_tx + rev_tx + block_tx == total


def test_threat_feed_simulated_benchmark_labeling():
    """Verify that Threat Feed explicitly displays the required simulated benchmark label."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    all_markdown = " ".join(md.value or "" for md in at.markdown)
    assert "SIMULATED BENCHMARK EXAMPLES — NOT LIVE FRAUD TELEMETRY" in all_markdown





def test_cold_start_reproducibility_and_precision():
    """Verify BehaviourAgent cold-start baseline is scaled and neutralized to NORMAL by fusion & calibration."""
    from redesigned_dashboard.services.prediction_service import (
        get_preset_scenario,
        SCENARIO_CUSTOM,
        execute_transaction_prediction,
    )

    sc = get_preset_scenario(SCENARIO_CUSTOM)
    assert sc is not None
    res = execute_transaction_prediction(**sc)
    assert res["success"] is True

    # 1. Behaviour Agent Cold-Start Check (with behaviour_scaler applied)
    beh_score = res["behaviour_agent"]["risk_score"]
    assert beh_score is not None
    assert abs(beh_score - 0.7722) < 0.02, f"Expected scaled cold start ~0.7722, got {beh_score:.4f}"
    assert res["behaviour_agent"]["is_cold_start"] is True

    # 2. Device Agent 70:30 Hybrid Check (with device_feature_transformer applied)
    xgb_score = res["device_agent"]["xgb_fraud_probability"]
    iso_score = res["device_agent"]["isolation_anomaly_score"]
    dev_risk = res["device_agent"]["risk_score"]
    assert abs(xgb_score - 0.4531) < 0.02
    assert abs(iso_score - 0.6854) < 0.02, f"Expected non-saturated isolation score ~0.6854, got {iso_score:.4f}"
    assert abs(dev_risk - 0.5228) < 0.02
    assert abs(0.70 * xgb_score + 0.30 * iso_score - dev_risk) < 1e-5

    # 3. Fusion & Calibration Precision Check
    raw_fusion = res["fusion"]["raw_fusion_risk"]
    cal_prob = res["fusion"]["calibrated_probability"]
    assert raw_fusion < 0.001  # approximately 0.00017
    assert cal_prob < 0.0001   # approximately 4.36e-8
    assert cal_prob > 0.0      # non-zero floating-point precision

    # 4. Decision Engine Tri-State Evaluation
    decision = res["decision"]
    assert decision.decision.value == "NORMAL"
    assert decision.review_threshold == 0.0900
    assert decision.block_threshold == 0.1520


def test_fusion_formula_and_platt_parameters_exactness():
    """Verify exact fusion weights, Platt parameters, and unrounded decision threshold evaluation."""
    import joblib
    import json
    from scipy.special import expit, logit

    fusion_art = joblib.load("models/fusion/fusion_model.joblib")
    coef = fusion_art["model"].coef_[0]
    intercept = fusion_art["model"].intercept_[0]

    assert abs(coef[0] - 14.3944) < 1e-3
    assert abs(coef[1] - 0.4547) < 1e-3
    assert abs(coef[2] - 0.1562) < 1e-3
    assert abs(coef[3] - (-2.7577)) < 1e-3
    assert abs(intercept - (-9.3907)) < 1e-3

    platt_art = joblib.load("models/fusion/fusion_calibrator_platt.joblib")
    assert abs(platt_art["slope"] - 1.322447) < 1e-4
    assert abs(platt_art["intercept"] - (-5.493828)) < 1e-4

    with open("models/decision/decision_config.json") as f:
        dec_cfg = json.load(f)
    assert dec_cfg["review_threshold"] == 0.0900
    assert dec_cfg["block_threshold"] == 0.1520


def test_risk_analysis_dynamic_attribution_and_terminology():
    """Verify that Page 4 uses dynamic attribution explanations and accurate, non-misleading terminology."""
    from pathlib import Path
    from redesigned_dashboard.services.prediction_service import (
        execute_transaction_prediction,
        get_preset_scenario,
        SCENARIO_BLOCK,
        SCENARIO_REVIEW,
        SCENARIO_NORMAL,
    )
    from src.decision.decision_engine import DecisionEngine, DecisionState

    # 1. Terminology checks in risk_analysis.py source code
    risk_py = (Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "components" / "risk_analysis.py").read_text(encoding="utf-8")
    assert "Protective Suppressor" not in risk_py
    assert "Massive negative intercept" not in risk_py
    assert "Optimal rank ordering" not in risk_py
    assert "rescales it back to the true empirical base rate" not in risk_py

    assert "Negative Fusion Contribution" in risk_py
    assert "Combines specialist scores into a fusion risk score" in risk_py
    assert "Platt calibration maps the raw fusion score to an estimated fraud probability using the calibration data" in risk_py

    # 2. Strict Threshold Boundary Verification
    engine = DecisionEngine(review_threshold=0.0900, block_threshold=0.1520)
    assert engine.decide(0.0).decision == DecisionState.NORMAL
    assert engine.decide(0.089999).decision == DecisionState.NORMAL
    assert engine.decide(0.0900).decision == DecisionState.REVIEW
    assert engine.decide(0.151999).decision == DecisionState.REVIEW
    assert engine.decide(0.1520).decision == DecisionState.BLOCK
    assert engine.decide(1.0).decision == DecisionState.BLOCK

    # 3. Dynamic Outcomes for All 3 Preset Scenarios
    sc_normal = get_preset_scenario(SCENARIO_NORMAL)
    assert sc_normal is not None
    res_normal = execute_transaction_prediction(**sc_normal)
    prob_normal = res_normal["fusion"]["calibrated_probability"]
    assert prob_normal < 0.0900
    assert res_normal["decision"].decision == DecisionState.NORMAL
    assert res_normal["decision"].reason_code == "LOW_FRAUD_RISK"

    sc_review = get_preset_scenario(SCENARIO_REVIEW)
    assert sc_review is not None
    res_review = execute_transaction_prediction(**sc_review)
    prob_review = res_review["fusion"]["calibrated_probability"]
    assert 0.0900 <= prob_review < 0.1520
    assert res_review["decision"].decision == DecisionState.REVIEW
    assert res_review["decision"].reason_code == "HIGH_BEHAVIOUR_RISK"
    assert res_review["decision"].contributing_signal == "behaviour_risk"

    sc_block = get_preset_scenario(SCENARIO_BLOCK)
    assert sc_block is not None
    res_block = execute_transaction_prediction(**sc_block)
    prob_block = res_block["fusion"]["calibrated_probability"]
    assert prob_block >= 0.1520
    assert res_block["decision"].decision == DecisionState.BLOCK
    assert res_block["decision"].reason_code == "HIGH_BEHAVIOUR_RISK"
    assert res_block["decision"].contributing_signal == "behaviour_risk"

    # 4. Streamlit App Rendering Verification for Dynamic Explanations
    from streamlit.testing.v1 import AppTest
    app_path = Path(__file__).resolve().parent.parent / "redesigned_dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    # Switch to Risk Analysis page
    at.sidebar.radio[0].set_value("Risk Analysis").run(timeout=35)
    assert len(at.exception) == 0

    # Load BLOCK preset (button on the empty Risk Analysis page)
    block_btns = [b for b in at.button if "High-Risk Fraud" in b.label or "BLOCK" in b.label]
    block_btns[0].click().run(timeout=35)
    assert len(at.exception) == 0
    all_text_block = " ".join(md.value or "" for md in at.markdown)
    assert "BLOCK" in all_text_block and "Simulated Decline" in all_text_block
    assert "NORMAL — Simulated Approval" not in all_text_block
    assert "In cold-start baselines" not in all_text_block
    assert "Protective Suppressor" not in all_text_block

    # Load REVIEW preset (sidebar preset 1: '🟡 REVIEW')
    at.sidebar.button[1].click().run(timeout=35)
    assert len(at.exception) == 0
    all_text_review = " ".join(md.value or "" for md in at.markdown)
    assert "REVIEW" in all_text_review and "Simulated Step-Up Authentication Recommendation" in all_text_review
    assert "BLOCK — Simulated Decline" not in all_text_review
    assert "In cold-start baselines" not in all_text_review

    # Load NORMAL preset (sidebar preset 0: '🟢 Safe')
    at.sidebar.button[0].click().run(timeout=35)
    assert len(at.exception) == 0
    all_text_normal = " ".join(md.value or "" for md in at.markdown)
    assert "NORMAL" in all_text_normal and "Simulated Approval" in all_text_normal
    assert "BLOCK — Simulated Decline" not in all_text_normal
    assert "REVIEW — Simulated Step-Up" not in all_text_normal


def test_dashboard_pages_audit_verification():
    """Verify updated terminology, tree counts, empty states, and CSV exports across Pages 1, 2, 3, 5, 6."""
    from pathlib import Path
    dashboard_dir = Path(__file__).resolve().parent.parent / "redesigned_dashboard"

    # 1. Page 1 (overview.py) Terminology Checks
    p1_text = (dashboard_dir / "components" / "overview.py").read_text(encoding="utf-8")
    assert "Integrated Multi-Agent AI Evaluation" in p1_text
    assert "Autonomous Multi-Agent AI evaluation" not in p1_text
    assert "complementary specialist agents" in p1_text
    assert "Simulated Normal Decision (NORMAL)" in p1_text
    assert "Recent Interactive Prediction Activity" in p1_text
    assert "⚡ Simulated Benchmark Alert Feed" in p1_text
    assert "NORMAL POLICY // SIMULATED NORMAL DECISION" in p1_text

    # 2. Page 2 (transaction_form.py) Diagnostics Checks
    p2_text = (dashboard_dir / "components" / "transaction_form.py").read_text(encoding="utf-8")
    assert "transaction bursts" in p2_text
    assert "burst bursts" not in p2_text
    assert "novelty detection, not fraud probability" in p2_text

    # 3. Page 3 (agent_cards.py) Terminology Checks
    p3_text = (dashboard_dir / "components" / "agent_cards.py").read_text(encoding="utf-8")
    assert "complementary specialist fraud detection models" in p3_text
    assert "orthogonal fraud detection models" not in p3_text

    # 4. Page 5 (analytics.py) Filter & CSV Export Checks
    p5_text = (dashboard_dir / "components" / "analytics.py").read_text(encoding="utf-8")
    assert "Export Matching CSV" in p5_text
    assert "No quarantined benchmark records match" in p5_text
    assert "No session transactions match" in p5_text

    # 5. Page 6 (model_information.py) Architecture & Governance Checks
    p6_text = (dashboard_dir / "components" / "model_information.py").read_text(encoding="utf-8")
    assert "85 boosted trees" in p6_text
    assert "500 estimators" not in p6_text
    assert "interactive inference latency" in p6_text
    assert "real-time streaming latency" not in p6_text
    assert "complementary specialist model" in p6_text
    assert "operates orthogonally" not in p6_text
    assert "IEEE-CIS Fraud Detection Benchmark" in p6_text

    # 6. Streamlit App Rendering Across Pages
    from streamlit.testing.v1 import AppTest
    app_path = dashboard_dir / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=35)
    at.run(timeout=35)
    assert len(at.exception) == 0

    # Test Page 1: Executive Dashboard
    at.sidebar.radio[0].set_value("Executive Dashboard").run(timeout=35)
    assert len(at.exception) == 0
    p1_md = " ".join(md.value or "" for md in at.markdown)
    assert "Executive Cybersecurity Dashboard" in p1_md
    assert "Integrated Multi-Agent AI Evaluation" in p1_md

    # Test Page 2: Interactive Prediction
    at.sidebar.radio[0].set_value("Interactive Prediction").run(timeout=35)
    assert len(at.exception) == 0
    assert len(at.button) > 0

    # Test Page 3: Four-Agent Analysis
    at.sidebar.radio[0].set_value("Four-Agent Analysis").run(timeout=35)
    assert len(at.exception) == 0

    # Test Page 5: Analytics & History
    at.sidebar.radio[0].set_value("Analytics & History").run(timeout=35)
    assert len(at.exception) == 0
    p5_md = " ".join(md.value or "" for md in at.markdown)
    assert "Analytics & Prediction History" in p5_md

    # Test Page 6: Model Information & Governance
    at.sidebar.radio[0].set_value("Model Information & Governance").run(timeout=35)
    assert len(at.exception) == 0
    p6_md = " ".join(md.value or "" for md in at.markdown)
    assert "Model Architecture & Governance" in p6_md
    assert "85 boosted trees" in p6_md


def test_cross_page_consistency_and_governance():
    """Verify cross-page data alignment, threshold boundary conditions, and cryptographic integrity."""
    from pathlib import Path
    dashboard_dir = Path(__file__).resolve().parent.parent / "redesigned_dashboard"

    # 1. Page 6 Governance & Leakage Phrasing
    p6_text = (dashboard_dir / "components" / "model_information.py").read_text(encoding="utf-8")
    assert "Leakage Control Measures" in p6_text
    assert "Guaranteed Leakage Control" not in p6_text
    assert "Expected Hash" in p6_text
    assert "Computed SHA-256" in p6_text
    assert "Expected hash not configured." in p6_text
    assert "ed39e42e6aa9634ad80128089be009b4bcd66fb83563023cb14753d37ef0dbc8" in p6_text
    assert "8421191b0ec929e2b8e40cfe7278c99b1cc74249b11b94c3522a9b53bb51b507" in p6_text

    # 2. Decision Engine Boundary Exactness
    engine = DecisionEngine(review_threshold=0.0900, block_threshold=0.1520)
    assert engine.decide(0.089999).decision == DecisionState.NORMAL
    assert engine.decide(0.090000).decision == DecisionState.REVIEW
    assert engine.decide(0.090001).decision == DecisionState.REVIEW
    assert engine.decide(0.151999).decision == DecisionState.REVIEW
    assert engine.decide(0.152000).decision == DecisionState.BLOCK
    assert engine.decide(0.152001).decision == DecisionState.BLOCK

    # 3. Cross-Page State Alignment for All Presets
    for scenario_key in [SCENARIO_BLOCK, SCENARIO_REVIEW, SCENARIO_NORMAL]:
        sc = get_preset_scenario(scenario_key)
        assert sc is not None
        pred = execute_transaction_prediction(**sc)
        
        # Verify scores are bounded in [0, 1]
        for agent_key in ["transaction_agent", "behaviour_agent", "device_agent", "network_agent"]:
            score = pred[agent_key]["risk_score"]
            assert score is not None and 0.0 <= score <= 1.0
            
        # Verify calibrated probability bounded in [0, 1]
        p_cal = pred["fusion"]["calibrated_probability"]
        assert 0.0 <= p_cal <= 1.0
        
        # Verify decision threshold consistency
        dec = pred["decision"].decision
        if p_cal < 0.0900:
            assert dec == DecisionState.NORMAL
            assert pred["decision"].reason_code == "LOW_FRAUD_RISK"
        elif p_cal < 0.1520:
            assert dec == DecisionState.REVIEW
            assert pred["decision"].reason_code != "LOW_FRAUD_RISK"
        else:
            assert dec == DecisionState.BLOCK
            assert pred["decision"].reason_code != "LOW_FRAUD_RISK"
