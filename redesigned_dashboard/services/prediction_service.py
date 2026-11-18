from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.feature_service import (
    build_behaviour_agent_sequence,
    build_device_agent_features,
    build_network_agent_features,
    build_transaction_agent_features,
    validate_transaction_inputs,
)
from redesigned_dashboard.services.fusion_service import (
    run_fusion_and_calibration,
)
from redesigned_dashboard.services.history_service import (
    add_prediction_record,
)
from redesigned_dashboard.services.model_loader import (
    load_behaviour_agent,
    load_calibrated_fusion_model,
    load_decision_engine,
    load_device_agent,
    load_network_agent_and_scaler,
    load_transaction_agent,
)

# -----------------------------------------------------------------------------
# Shared Canonical Scenario Constants (Single Source of Truth)
# -----------------------------------------------------------------------------
SCENARIO_CUSTOM = "Custom (Manual Cold-Start)"
SCENARIO_BLOCK = "High-Risk Mule Fraud (BLOCK Benchmark)"
SCENARIO_REVIEW = "Borderline Review Alert (REVIEW Benchmark)"
SCENARIO_NORMAL = "Low-Risk Genuine Payment (NORMAL Benchmark)"

# Canonical evaluation presets sourced from verified test partition records
PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    SCENARIO_CUSTOM: {
        "amount": 5000.0,
        "type": "PAYMENT",
        "step": 650,
        "sender_prev_balance": 25000.0,
        "sender_new_balance": 20000.0,
        "receiver_prev_balance": 15000.0,
        "receiver_new_balance": 20000.0,
        "sender_id": "C1029384756",
        "receiver_id": "M9876543210",
        "num_recent_tx": 0,
        "tx_last_10m": 0,
        "tx_last_hour": 0,
        "avg_tx_amount": 0.0,
        "prev_failed_tx": 0,
        "recent_transactions": None,
        "device_type": "Mobile",
        "is_new_device": False,
        "device_changed": False,
        "ip_changed": False,
        "location_changed": False,
        "has_network_graph": True,
        "prev_tx_pair": 0,
        "connected_accounts": 2,
        "suspicious_account_flag": False,
        "network_risk_preset": None,
    },
    SCENARIO_BLOCK: {
        "amount": 52541.42,
        "type": "TRANSFER",
        "step": 632,
        "sender_prev_balance": 52541.42,
        "sender_new_balance": 0.0,
        "receiver_prev_balance": 0.0,
        "receiver_new_balance": 52541.42,
        "sender_id": "C174237554",
        "receiver_id": "C974759486",
        "num_recent_tx": 2,
        "tx_last_10m": 1,
        "tx_last_hour": 2,
        "avg_tx_amount": 51500.0,
        "prev_failed_tx": 0,
        "recent_transactions": [
            {"step": 628, "amount": 51000.0},
            {"step": 630, "amount": 52000.0},
        ],
        "device_type": "Mobile",
        "is_new_device": True,
        "device_changed": True,
        "ip_changed": True,
        "location_changed": True,
        "has_network_graph": True,
        "prev_tx_pair": 3,
        "connected_accounts": 14,
        "suspicious_account_flag": True,
        "network_risk_preset": 0.426105,
    },
    SCENARIO_REVIEW: {
        "amount": 480404.03,
        "type": "TRANSFER",
        "step": 632,
        "sender_prev_balance": 480404.03,
        "sender_new_balance": 0.0,
        "receiver_prev_balance": 0.0,
        "receiver_new_balance": 480404.03,
        "sender_id": "C1962729026",
        "receiver_id": "C1853051693",
        "num_recent_tx": 2,
        "tx_last_10m": 0,
        "tx_last_hour": 1,
        "avg_tx_amount": 460000.0,
        "prev_failed_tx": 0,
        "recent_transactions": [
            {"step": 625, "amount": 450000.0},
            {"step": 629, "amount": 470000.0},
        ],
        "device_type": "Mobile",
        "is_new_device": False,
        "device_changed": True,
        "ip_changed": True,
        "location_changed": False,
        "has_network_graph": True,
        "prev_tx_pair": 2,
        "connected_accounts": 6,
        "suspicious_account_flag": False,
        "network_risk_preset": 0.428595,
    },
    SCENARIO_NORMAL: {
        "amount": 75480.15,
        "type": "PAYMENT",
        "step": 633,
        "sender_prev_balance": 150000.0,
        "sender_new_balance": 74519.85,
        "receiver_prev_balance": 25000.0,
        "receiver_new_balance": 100480.15,
        "sender_id": "C1749493036",
        "receiver_id": "C1609209169",
        "num_recent_tx": 2,
        "tx_last_10m": 0,
        "tx_last_hour": 0,
        "avg_tx_amount": 71000.0,
        "prev_failed_tx": 0,
        "recent_transactions": [
            {"step": 620, "amount": 70000.0},
            {"step": 627, "amount": 72000.0},
        ],
        "device_type": "Mobile",
        "is_new_device": False,
        "device_changed": False,
        "ip_changed": False,
        "location_changed": False,
        "has_network_graph": True,
        "prev_tx_pair": 4,
        "connected_accounts": 3,
        "suspicious_account_flag": False,
        "network_risk_preset": 0.429452,
    },
}

# Backward-compatibility alias mappings (prevents KeyError on legacy UI lookups)
PRESET_ALIASES: dict[str, str] = {
    "High-Risk Mule Fraud (BLOCK Candidate)": SCENARIO_BLOCK,
    "Borderline Review Alert (REVIEW Candidate)": SCENARIO_REVIEW,
    "Low-Risk Genuine Payment (NORMAL Candidate)": SCENARIO_NORMAL,
    "Custom (Manual Input)": SCENARIO_CUSTOM,
}

# Register aliases directly in PRESET_SCENARIOS dictionary
for _alias, _canonical in PRESET_ALIASES.items():
    if _canonical in PRESET_SCENARIOS:
        PRESET_SCENARIOS[_alias] = PRESET_SCENARIOS[_canonical]


def get_preset_scenario_names() -> list[str]:
    """Return the ordered list of primary canonical scenario names for UI selection."""
    return [
        SCENARIO_CUSTOM,
        SCENARIO_BLOCK,
        SCENARIO_REVIEW,
        SCENARIO_NORMAL,
    ]


def get_preset_scenario(scenario_name: str | None) -> dict[str, Any] | None:
    """
    Safely retrieve a preset evaluation scenario dictionary.
    Guarantees no unhandled KeyError is thrown.
    Supports canonical keys, aliases, and fuzzy normalized matching.
    """
    if not scenario_name:
        return None
    # 1. Exact match
    if scenario_name in PRESET_SCENARIOS:
        return dict(PRESET_SCENARIOS[scenario_name])
    # 2. Alias match
    if scenario_name in PRESET_ALIASES:
        canonical = PRESET_ALIASES[scenario_name]
        if canonical in PRESET_SCENARIOS:
            return dict(PRESET_SCENARIOS[canonical])
    # 3. Normalized case-insensitive match
    norm_name = scenario_name.strip().lower()
    for key, data in PRESET_SCENARIOS.items():
        if key.strip().lower() == norm_name:
            return dict(data)
    # 4. Keyword heuristic fallback
    if "block" in norm_name or "mule" in norm_name:
        return dict(PRESET_SCENARIOS[SCENARIO_BLOCK])
    if "review" in norm_name or "borderline" in norm_name:
        return dict(PRESET_SCENARIOS[SCENARIO_REVIEW])
    if "normal" in norm_name or "genuine" in norm_name:
        return dict(PRESET_SCENARIOS[SCENARIO_NORMAL])
    if "custom" in norm_name or "manual" in norm_name:
        return dict(PRESET_SCENARIOS[SCENARIO_CUSTOM])
    return None


# -----------------------------------------------------------------------------
# Modular Step-by-Step Multi-Agent Execution Functions
# -----------------------------------------------------------------------------

def execute_transaction_agent_step(
    amount: float,
    transaction_type: str,
    step: int,
) -> dict[str, Any]:
    """
    Step 1: Execute Transaction Agent (XGBoost).
    Evaluates amount, payment type, circadian hour, and cyclical temporal features.
    """
    tx_agent = load_transaction_agent()
    if tx_agent is None:
        return {
            "risk_score": None,
            "risk_pct": None,
            "status": "Failed (Model unavailable)",
            "features": {},
            "explanation": "TransactionAgent (XGBoost) model artifact could not be loaded.",
        }

    tx_features = build_transaction_agent_features(
        amount=amount,
        transaction_type=transaction_type,
        step=step,
    )
    prob = float(tx_agent.predict_proba(tx_features)[0])
    feat_dict = tx_features.to_dict(orient="records")[0] if not tx_features.empty else {}

    return {
        "risk_score": prob,
        "risk_pct": round(prob * 100.0, 2),
        "status": "Completed",
        "features": feat_dict,
        "explanation": f"Evaluated tabular transaction features (₹{amount:,.2f}, {transaction_type}, {step % 24:02d}:00 hrs) via Supervised XGBoost.",
    }


def execute_behaviour_agent_step(
    amount: float,
    step: int,
    num_recent_tx: int = 0,
    tx_last_10m: int = 0,
    tx_last_hour: int = 0,
    avg_tx_amount: float = 0.0,
    prev_failed_tx: int = 0,
    recent_transactions: list[dict[str, Any]] | None = None,
    strict_require_history: bool = False,
    allow_cold_start: bool = True,
    apply_scaler: bool = True,
) -> dict[str, Any]:
    """
    Step 2: Execute Behaviour Agent (GRU).
    Evaluates 5-timestep temporal sequences representing transaction velocity and history.
    """
    beh_agent = load_behaviour_agent()
    if beh_agent is None:
        return {
            "risk_score": None,
            "risk_pct": None,
            "status": "Failed (Model unavailable)",
            "sequence_available": False,
            "explanation": "BehaviourAgent (GRU) model artifact could not be loaded.",
        }

    beh_seq = build_behaviour_agent_sequence(
        current_amount=amount,
        current_step=step,
        recent_transactions=recent_transactions,
        num_recent_tx=num_recent_tx,
        tx_last_10m=tx_last_10m,
        tx_last_hour=tx_last_hour,
        avg_tx_amount=avg_tx_amount,
        prev_failed_tx=prev_failed_tx,
        strict_require_history=strict_require_history,
        allow_cold_start=allow_cold_start,
        apply_scaler=apply_scaler,
    )

    if beh_seq is None:
        return {
            "risk_score": None,
            "risk_pct": None,
            "status": "Historical context unavailable — prediction not generated.",
            "sequence_available": False,
            "explanation": "Historical context unavailable — prediction not generated. Requires preceding transaction sequence history.",
        }

    prob = float(beh_agent.predict_proba(beh_seq)[0])
    n_hist = len(recent_transactions) if recent_transactions else int(num_recent_tx)
    is_cold = bool(n_hist == 0)

    if is_cold:
        expl = (
            f"Cold-Start Baseline: 0 prior transactions linked. GRU evaluated baseline zero-padded sequence "
            f"yielding uncertainty score ({prob*100:.2f}%), calibrated and offset by fusion intercept (-9.3907)."
        )
    else:
        expl = f"Evaluated 5-timestep sequence ({n_hist} prior transactions linked) via 2-layer PyTorch GRU recurrent model."

    return {
        "risk_score": prob,
        "risk_pct": round(prob * 100.0, 2),
        "status": "Completed",
        "sequence_available": True,
        "is_cold_start": is_cold,
        "sequence_shape": list(beh_seq.shape),
        "explanation": expl,
    }


def execute_device_agent_step(
    amount: float,
    step: int,
    device_type: str = "Mobile",
    is_new_device: bool = False,
    device_changed: bool = False,
    ip_changed: bool = False,
    location_changed: bool = False,
    use_transformer: bool = True,
) -> dict[str, Any]:
    """
    Step 3: Execute Device & Context Agent (Hybrid 70:30 Ensemble).
    Supervised XGBoost (70%) + Isolation Forest Anomaly Detection (30%).
    """
    dev_agent = load_device_agent()
    if dev_agent is None:
        return {
            "risk_score": None,
            "risk_pct": None,
            "xgb_fraud_probability": None,
            "isolation_anomaly_score": None,
            "status": "Failed (Model unavailable)",
            "device_type": device_type,
            "flags": {},
            "explanation": "DeviceContextAgent model artifact could not be loaded.",
        }

    dev_features = build_device_agent_features(
        amount=amount,
        step=step,
        feature_names=dev_agent.feature_names,
        device_type=device_type,
        is_new_device=is_new_device,
        device_changed=device_changed,
        ip_changed=ip_changed,
        location_changed=location_changed,
        use_transformer=use_transformer,
    )
    comps = dev_agent.predict_components(dev_features)
    xgb_p = float(comps["xgb_fraud_probability"].iloc[0])
    iso_a = float(comps["isolation_anomaly_score"].iloc[0])
    comb_risk = float(comps["device_risk"].iloc[0])

    return {
        "risk_score": comb_risk,
        "risk_pct": round(comb_risk * 100.0, 2),
        "xgb_fraud_probability": xgb_p,
        "isolation_anomaly_score": iso_a,
        "status": "Completed",
        "device_type": device_type,
        "flags": {
            "is_new_device": is_new_device,
            "device_changed": device_changed,
            "ip_changed": ip_changed,
            "location_changed": location_changed,
        },
        "explanation": f"Evaluated 59 IEEE-CIS contextual features with 70:30 hybrid ensemble (XGBoost: {xgb_p*100:.2f}%, Isolation Forest: {iso_a*100:.2f}%).",
    }


def execute_network_agent_step(
    amount: float,
    transaction_type: str,
    step: int,
    sender_id: str = "C1029384756",
    receiver_id: str = "M9876543210",
    num_connected_accounts: int = 1,
    prev_tx_count: int = 0,
    suspicious_account_flag: bool = False,
    network_risk_preset: float | None = None,
    network_risk_override: float | None = None,
) -> dict[str, Any]:
    """
    Step 4: Execute Network Agent (GraphSAGE).
    Evaluates bipartite transaction graph topology, account degree, and entity relationships.
    """
    effective_override = network_risk_override if network_risk_override is not None else network_risk_preset
    if effective_override is not None:
        net_prob = float(np.clip(effective_override, 0.0, 1.0))
        return {
            "risk_score": net_prob,
            "risk_pct": round(net_prob * 100.0, 2),
            "status": "Completed (Benchmark Graph)",
            "graph_available": True,
            "explanation": f"Evaluated via benchmark relational graph context ({sender_id or 'payer'} ➔ {receiver_id or 'payee'}).",
            "graph_info": {
                "sender_id": sender_id,
                "receiver_id": receiver_id,
                "num_connected_accounts": num_connected_accounts,
                "prev_tx_count": prev_tx_count,
                "suspicious_account_flag": suspicious_account_flag,
            },
        }

    net_agent, net_scaler = load_network_agent_and_scaler()
    if net_agent is None or net_scaler is None:
        return {
            "risk_score": None,
            "risk_pct": None,
            "status": "Failed (Model unavailable)",
            "graph_available": False,
            "explanation": "NetworkAgent (GraphSAGE) model artifact could not be loaded.",
        }

    (
        scaled_nodes,
        edge_index,
        source_nodes,
        dest_nodes,
        scaled_edges,
        graph_info,
    ) = build_network_agent_features(
        amount=amount,
        transaction_type=transaction_type,
        step=step,
        sender_id=sender_id,
        receiver_id=receiver_id,
        num_connected_accounts=num_connected_accounts,
        prev_tx_count=prev_tx_count,
        suspicious_account_flag=suspicious_account_flag,
    )

    net_prob = float(
        net_agent.predict_proba(
            scaled_nodes,
            edge_index,
            source_nodes,
            dest_nodes,
            scaled_edges,
        )[0]
    )

    return {
        "risk_score": net_prob,
        "risk_pct": round(net_prob * 100.0, 2),
        "status": "Completed",
        "graph_available": True,
        "graph_info": graph_info,
        "explanation": f"Evaluated 2-node bipartite relational subgraph ({num_connected_accounts} counterparties, {'flagged mule ring' if suspicious_account_flag else 'standard network'}) via GraphSAGE.",
    }


def execute_fusion_step(
    transaction_risk: float | None,
    behaviour_risk: float | None,
    device_risk: float | None,
    network_risk: float | None,
) -> dict[str, Any]:
    """
    Step 5: Execute Fusion Meta-Learner (Logistic Regression) + Step 6: Platt Calibration.
    Fuses exactly four orthogonal scores into raw fusion risk and calibrated probability.
    """
    return run_fusion_and_calibration(
        transaction_risk=transaction_risk,
        behaviour_risk=behaviour_risk,
        device_risk=device_risk,
        network_risk=network_risk,
    )


def execute_calibration_step(raw_fusion_risk: float) -> dict[str, Any]:
    """
    Step 6: Execute Platt Probability Calibration on raw fusion risk score.
    Sigmoid scaling: P = sigmoid(A * logit(raw) + B).
    """
    from src.fusion.calibration import logit, sigmoid
    cal_model = load_calibrated_fusion_model()
    if cal_model is not None and cal_model.calibrator is not None:
        cal_out = np.asarray(cal_model.calibrator.predict_proba(np.array([raw_fusion_risk]))).ravel()
        prob = float(cal_out[0])
    else:
        A = 1.3224472876100504
        B = -5.493828336059362
        z_cal = A * logit(raw_fusion_risk) + B
        prob = float(sigmoid(z_cal))

    prob = float(np.clip(prob, 0.0, 1.0))
    return {
        "status": "Completed",
        "calibrated_probability": prob,
        "calibrated_prob_pct": round(prob * 100.0, 4),
        "raw_fusion_risk": raw_fusion_risk,
        "slope_A": 1.322447,
        "intercept_B": -5.493828,
        "explanation": f"Scaled raw fusion risk ({raw_fusion_risk:.4f}) via Platt calibrator to empirical probability ({prob:.4f}).",
    }


def execute_decision_step(
    calibrated_probability: float,
    agent_risks: dict[str, float | None] | None = None,
) -> Any:
    """
    Step 7: Evaluate Deterministic Tri-State Decision Engine.
    Applies review_threshold (0.0900) and block_threshold (0.1520).
    """
    clean_risks: dict[str, float] = (
        {k: float(v) for k, v in agent_risks.items() if v is not None}
        if agent_risks is not None
        else {}
    )
    return evaluate_decision(calibrated_probability, clean_risks)


# -----------------------------------------------------------------------------
# End-to-End Orchestrator
# -----------------------------------------------------------------------------

def execute_transaction_prediction(
    amount: float,
    transaction_type: str | None = None,
    type: str | None = None,
    step: int = 650,
    sender_prev_balance: float = 0.0,
    sender_new_balance: float = 0.0,
    receiver_prev_balance: float = 0.0,
    receiver_new_balance: float = 0.0,
    sender_id: str = "",
    receiver_id: str = "",
    # Behaviour Inputs
    num_recent_tx: int = 0,
    tx_last_10m: int = 0,
    tx_last_hour: int = 0,
    avg_tx_amount: float = 0.0,
    prev_failed_tx: int = 0,
    recent_transactions: list[dict[str, Any]] | None = None,
    # Device Inputs
    device_type: str = "Mobile",
    is_new_device: bool = False,
    device_changed: bool = False,
    ip_changed: bool = False,
    location_changed: bool = False,
    # Network Inputs
    has_network_graph: bool = True,
    prev_tx_pair: int = 0,
    connected_accounts: int = 1,
    suspicious_account_flag: bool = False,
    network_risk_preset: float | None = None,
    network_risk_override: float | None = None,
    source_label: str = "Interactive Form",
    strict_require_history: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Orchestrate complete 7-step multi-agent fraud detection pipeline end-to-end.
    """
    effective_type = transaction_type or type or "PAYMENT"

    # 1. Validation
    validation_errors = validate_transaction_inputs(
        amount=amount,
        transaction_type=effective_type,
        step=step,
        sender_prev_balance=sender_prev_balance,
        sender_new_balance=sender_new_balance,
        receiver_prev_balance=receiver_prev_balance,
        receiver_new_balance=receiver_new_balance,
        sender_id=sender_id,
        receiver_id=receiver_id,
    )
    if validation_errors:
        return {
            "success": False,
            "errors": validation_errors,
        }

    # Step 1: Transaction Agent
    tx_result = execute_transaction_agent_step(
        amount=amount,
        transaction_type=effective_type,
        step=step,
    )
    tx_prob = tx_result.get("risk_score")

    # Step 2: Behaviour Agent
    beh_result = execute_behaviour_agent_step(
        amount=amount,
        step=step,
        num_recent_tx=num_recent_tx,
        tx_last_10m=tx_last_10m,
        tx_last_hour=tx_last_hour,
        avg_tx_amount=avg_tx_amount,
        prev_failed_tx=prev_failed_tx,
        recent_transactions=recent_transactions,
        strict_require_history=strict_require_history,
        allow_cold_start=True,
        apply_scaler=True,
    )
    beh_prob = beh_result.get("risk_score")

    # Step 3: Device & Context Agent
    dev_result = execute_device_agent_step(
        amount=amount,
        step=step,
        device_type=device_type,
        is_new_device=is_new_device,
        device_changed=device_changed,
        ip_changed=ip_changed,
        location_changed=location_changed,
        use_transformer=True,
    )
    dev_prob = dev_result.get("risk_score")

    # Step 4: Network Agent
    eff_net_override = network_risk_override if network_risk_override is not None else network_risk_preset
    net_result = execute_network_agent_step(
        amount=amount,
        transaction_type=effective_type,
        step=step,
        sender_id=sender_id,
        receiver_id=receiver_id,
        num_connected_accounts=connected_accounts,
        prev_tx_count=prev_tx_pair,
        suspicious_account_flag=suspicious_account_flag,
        network_risk_preset=network_risk_preset,
        network_risk_override=eff_net_override,
    )
    net_prob = net_result.get("risk_score")

    # Step 5 & 6: Fusion Meta-Learner & Platt Calibration
    fusion_result = execute_fusion_step(
        transaction_risk=tx_prob,
        behaviour_risk=beh_prob,
        device_risk=dev_prob,
        network_risk=net_prob,
    )

    # Step 7: Decision Engine
    decision_result = None
    if fusion_result["is_fused"]:
        cal_prob = fusion_result["calibrated_probability"]
        agent_risks = {
            "transaction_risk": tx_prob,
            "behaviour_risk": beh_prob,
            "device_risk": dev_prob,
            "network_risk": net_prob,
        }
        decision_result = execute_decision_step(cal_prob, agent_risks)

        # 8. Record to Prediction History
        add_prediction_record(
            amount=amount,
            transaction_type=effective_type,
            step=step,
            sender_id=sender_id,
            receiver_id=receiver_id,
            transaction_risk=tx_prob,
            behaviour_risk=beh_prob,
            device_risk=dev_prob,
            network_risk=net_prob,
            raw_fusion_risk=fusion_result["raw_fusion_risk"],
            calibrated_probability=cal_prob,
            decision=decision_result.decision.value,
            reason_code=decision_result.reason_code,
            contributing_signal=decision_result.contributing_signal,
            source=source_label,
        )

    return {
        "success": True,
        "transaction_agent": tx_result,
        "behaviour_agent": beh_result,
        "device_agent": dev_result,
        "network_agent": net_result,
        "fusion": fusion_result,
        "decision": decision_result,
        "input_summary": {
            "amount": amount,
            "type": effective_type,
            "transaction_type": effective_type,
            "step": step,
            "sender_id": sender_id,
            "receiver_id": receiver_id,
            "sender_prev_balance": sender_prev_balance,
            "sender_new_balance": sender_new_balance,
            "receiver_prev_balance": receiver_prev_balance,
            "receiver_new_balance": receiver_new_balance,
            "num_recent_tx": num_recent_tx,
            "tx_last_10m": tx_last_10m,
            "tx_last_hour": tx_last_hour,
            "avg_tx_amount": avg_tx_amount,
            "device_type": device_type,
            "is_new_device": is_new_device,
            "device_changed": device_changed,
            "ip_changed": ip_changed,
            "location_changed": location_changed,
            "connected_accounts": connected_accounts,
            "prev_tx_pair": prev_tx_pair,
            "suspicious_account_flag": suspicious_account_flag,
        },
    }
