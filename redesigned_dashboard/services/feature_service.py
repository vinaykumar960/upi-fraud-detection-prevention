from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.transaction_features import (
    TRANSACTION_TYPES,
    create_transaction_features,
)


def validate_transaction_inputs(
    amount: float,
    transaction_type: str,
    step: int,
    sender_prev_balance: float = 0.0,
    sender_new_balance: float = 0.0,
    receiver_prev_balance: float = 0.0,
    receiver_new_balance: float = 0.0,
    sender_id: str = "",
    receiver_id: str = "",
) -> list[str]:
    """Validate user inputs and return any error messages."""
    errors = []

    if amount < 0:
        errors.append("Transaction Amount cannot be negative.")
    if step < 0:
        errors.append("Transaction Step (time) cannot be negative.")
    if transaction_type not in TRANSACTION_TYPES:
        errors.append(f"Invalid transaction type. Must be one of: {', '.join(TRANSACTION_TYPES)}")
    if sender_prev_balance < 0:
        errors.append("Sender Previous Balance cannot be negative.")
    if sender_new_balance < 0:
        errors.append("Sender New Balance cannot be negative.")
    if receiver_prev_balance < 0:
        errors.append("Receiver Previous Balance cannot be negative.")
    if receiver_new_balance < 0:
        errors.append("Receiver New Balance cannot be negative.")
    if sender_id and receiver_id and sender_id.strip() == receiver_id.strip():
        errors.append("Sender ID and Receiver ID cannot be identical.")

    return errors


def build_transaction_agent_features(
    amount: float,
    transaction_type: str,
    step: int,
) -> pd.DataFrame:
    """
    Construct exact 12-feature matrix for TransactionAgent (XGBoost).
    Uses create_transaction_features with strict leakage controls.
    """
    raw_df = pd.DataFrame(
        [
            {
                "step": int(step),
                "type": str(transaction_type),
                "amount": float(amount),
            }
        ]
    )
    return create_transaction_features(raw_df)


def build_device_agent_features(
    amount: float,
    step: int,
    feature_names: list[str],
    device_type: str = "Mobile",
    is_new_device: bool = False,
    device_changed: bool = False,
    ip_changed: bool = False,
    location_changed: bool = False,
    use_transformer: bool = True,
) -> pd.DataFrame:
    """
    Construct the 59-feature IEEE-CIS contextual matrix for DeviceContextAgent.
    Maps amount, cyclic time, device telemetry, and contextual change indicators.
    If use_transformer=True and DeviceFeatureTransformer artifact is available,
    maps via training-fitted statistics to prevent artificial isolation saturation.
    """
    if use_transformer:
        from src.features.device_features import ID_CATEGORICAL_COLUMNS, ID_NUMERIC_COLUMNS
        from redesigned_dashboard.services.model_loader import load_device_feature_transformer
        transformer = load_device_feature_transformer()
        if transformer is not None:
            raw_dict: dict[str, Any] = {
                "TransactionDT": float(step * 3600),
                "TransactionAmt": float(amount),
                "ProductCD": "W",
                "DeviceType": "mobile" if str(device_type).lower() == "mobile" else "desktop",
                "DeviceInfo": "Android" if str(device_type).lower() == "mobile" else "Windows",
            }
            for col in ID_NUMERIC_COLUMNS:
                raw_dict[col] = np.nan
            for col in ID_CATEGORICAL_COLUMNS:
                raw_dict[col] = np.nan

            if is_new_device:
                raw_dict["DeviceType"] = "unknown"
                raw_dict["DeviceInfo"] = "unknown"
                raw_dict["id_11"] = 75.0
            if device_changed:
                raw_dict["DeviceInfo"] = "generic_browser"
                raw_dict["id_13"] = 20.0
            if ip_changed:
                raw_dict["id_01"] = -40.0
                raw_dict["id_02"] = 450000.0
            if location_changed:
                raw_dict["id_05"] = 25.0
                raw_dict["id_06"] = -35.0

            raw_df = pd.DataFrame([raw_dict])
            transformed_df = transformer.transform(raw_df)
            return transformed_df[feature_names]

    df = pd.DataFrame(
        np.zeros((1, len(feature_names)), dtype=np.float64),
        columns=feature_names,
    )

    hours = float(step % 24)
    days = float(step // 24)

    df["TransactionAmt"] = float(amount)
    df["log_transaction_amt"] = float(np.log1p(amount))
    df["transaction_hour"] = hours
    df["transaction_day"] = days
    df["hour_sin"] = float(np.sin(2 * np.pi * hours / 24.0))
    df["hour_cos"] = float(np.cos(2 * np.pi * hours / 24.0))

    # Base telemetry mapping
    device_type_code = 1.0 if device_type.lower() == "mobile" else 2.0
    if "DeviceType_encoded" in df.columns:
        df["DeviceType_encoded"] = device_type_code
    if "identity_available" in df.columns:
        df["identity_available"] = 1.0
    if "ProductCD_encoded" in df.columns:
        df["ProductCD_encoded"] = 1.0
    if "device_platform_encoded" in df.columns:
        df["device_platform_encoded"] = 1.0

    # Contextual anomaly flags
    if is_new_device:
        if "id_01_missing" in df.columns:
            df["id_01_missing"] = 1.0
        if "id_02_missing" in df.columns:
            df["id_02_missing"] = 1.0
        if "id_11" in df.columns:
            df["id_11"] = -10.0  # unfamiliar hardware score

    if device_changed:
        if "id_32" in df.columns:
            df["id_32"] = 1.0
        if "id_13" in df.columns:
            df["id_13"] = 52.0

    if ip_changed:
        if "id_01" in df.columns:
            df["id_01"] = -25.0
        if "id_02" in df.columns:
            df["id_02"] = 450000.0

    if location_changed:
        if "id_05" in df.columns:
            df["id_05"] = 12.0
        if "id_06" in df.columns:
            df["id_06"] = -18.0

    return df


def build_behaviour_agent_sequence(
    current_amount: float,
    current_step: int,
    recent_transactions: list[dict[str, Any]] | None = None,
    sequence_length: int = 5,
    num_recent_tx: int = 0,
    tx_last_10m: int = 0,
    tx_last_hour: int = 0,
    avg_tx_amount: float = 0.0,
    prev_failed_tx: int = 0,
    strict_require_history: bool = False,
    allow_cold_start: bool = True,
    apply_scaler: bool = False,
    *args: Any,
    **kwargs: Any,
) -> np.ndarray | None:
    """
    Construct causal behavioural sequence of shape (1, 5, 11) for BehaviourAgent (GRU).

    Modes supported:
      1. Genuine historical transactions (list of dicts with step & amount strictly prior).
      2. Transactional velocity & burst features (num_recent_tx, tx_last_10m, tx_last_hour, avg_tx_amount).
      3. Causal baseline cold-start vector matching src/fusion/oof_predictions.py lines 108-113:
         (seq[:, -1, 0] = amount, seq[:, -1, 1] = log_amount, seq[:, -1, 2] = step, seq[:, -1, 7] = amount).
      4. Strict requirement mode (returns None if strict_require_history=True and no genuine history).
    """
    # 1. Genuine prior transactions list
    if recent_transactions and len(recent_transactions) > 0:
        valid_prior = []
        for tx in recent_transactions:
            try:
                s = float(tx.get("step", 0))
                a = float(tx.get("amount", 0))
                if s < current_step and a >= 0:
                    valid_prior.append((s, a))
            except (ValueError, TypeError):
                continue

        if valid_prior:
            seq = np.zeros((1, sequence_length, 11), dtype=np.float32)
            prior_steps = [item[0] for item in valid_prior]
            prior_amts = [item[1] for item in valid_prior]

            mean_amt = float(np.mean(prior_amts))
            std_amt = float(np.std(prior_amts))
            zscore = (current_amount - mean_amt) / (std_amt + 1e-6)
            step_delta = float(current_step - prior_steps[-1])

            # Current transaction at final timestep (pos = -1)
            seq[0, -1, 0] = float(current_amount)
            seq[0, -1, 1] = float(np.log1p(current_amount))
            seq[0, -1, 2] = float(current_step)
            seq[0, -1, 3] = step_delta
            seq[0, -1, 4] = float(sum(1 for s in prior_steps if s == current_step - 1))
            seq[0, -1, 5] = float(sum(1 for s in prior_steps if s >= current_step - 24))
            seq[0, -1, 6] = float(sum(a for s, a in valid_prior if s >= current_step - 24))
            seq[0, -1, 7] = mean_amt
            seq[0, -1, 8] = std_amt
            seq[0, -1, 9] = zscore
            seq[0, -1, 10] = float(len(prior_amts))

            # Fill preceding timesteps from genuine prior events
            for t_idx, (h_step, h_amt) in enumerate(valid_prior[-(sequence_length - 1):]):
                pos = sequence_length - 1 - len(valid_prior[-(sequence_length - 1):]) + t_idx
                seq[0, pos, 0] = float(h_amt)
                seq[0, pos, 1] = float(np.log1p(h_amt))
                seq[0, pos, 2] = float(h_step)
                seq[0, pos, 7] = float(h_amt)

            if apply_scaler:
                from redesigned_dashboard.services.model_loader import load_behaviour_scaler
                scaler = load_behaviour_scaler()
                if scaler is not None:
                    seq = scaler.transform(seq)
            return seq

    # Check strict history enforcement
    if strict_require_history:
        return None

    # 2. Sequential mapping from velocity metrics or cold-start baseline
    seq = np.zeros((1, sequence_length, 11), dtype=np.float32)

    if num_recent_tx > 0:
        # Preceding timesteps populated from historical average
        k = min(int(num_recent_tx), sequence_length - 1)
        eff_avg = float(avg_tx_amount if avg_tx_amount > 0 else current_amount)
        for i in range(k):
            pos = sequence_length - 1 - k + i
            past_step = max(0.0, float(current_step - (k - i)))
            seq[0, pos, 0] = eff_avg
            seq[0, pos, 1] = float(np.log1p(eff_avg))
            seq[0, pos, 2] = past_step
            seq[0, pos, 7] = eff_avg

        # Current transaction at final timestep
        delta = 0.1667 if tx_last_10m > 0 else (1.0 if tx_last_hour > 0 else 2.0)
        mean_amt = eff_avg
        std_amt = float(abs(current_amount - eff_avg) / 2.0 if eff_avg > 0 else 0.0)
        zscore = float((current_amount - mean_amt) / (std_amt + 1e-6) if eff_avg > 0 else 0.0)

        seq[0, -1, 0] = float(current_amount)
        seq[0, -1, 1] = float(np.log1p(current_amount))
        seq[0, -1, 2] = float(current_step)
        seq[0, -1, 3] = float(delta)
        seq[0, -1, 4] = float(tx_last_10m)
        seq[0, -1, 5] = float(tx_last_hour)
        seq[0, -1, 6] = float(eff_avg * tx_last_hour if eff_avg > 0 else current_amount)
        seq[0, -1, 7] = mean_amt
        seq[0, -1, 8] = std_amt
        seq[0, -1, 9] = zscore
        seq[0, -1, 10] = float(num_recent_tx)
        if apply_scaler:
            from redesigned_dashboard.services.model_loader import load_behaviour_scaler
            scaler = load_behaviour_scaler()
            if scaler is not None:
                seq = scaler.transform(seq)
        return seq

    # 3. Vectorized baseline initialization (matching oof_predictions.py cold-start initialization)
    if allow_cold_start:
        seq[0, -1, 0] = float(current_amount)
        seq[0, -1, 1] = float(np.log1p(current_amount))
        seq[0, -1, 2] = float(current_step)
        seq[0, -1, 7] = float(current_amount)

    if seq is not None and apply_scaler:
        from redesigned_dashboard.services.model_loader import load_behaviour_scaler
        scaler = load_behaviour_scaler()
        if scaler is not None:
            seq = scaler.transform(seq)

    return seq


def build_network_agent_features(
    amount: float,
    transaction_type: str,
    step: int,
    sender_id: str = "C1029384756",
    receiver_id: str = "M9876543210",
    num_connected_accounts: int = 1,
    prev_tx_count: int = 0,
    suspicious_account_flag: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Construct node and edge feature tensors for NetworkAgent (GraphSAGE).

    Returns
    -------
    scaled_nodes : np.ndarray
        Standardized node features of shape (2, 6)
    edge_index : np.ndarray
        Adjacency tensor of shape (2, 2)
    source_nodes : np.ndarray
        Origin node index [0]
    dest_nodes : np.ndarray
        Destination node index [1]
    scaled_edges : np.ndarray
        Standardized edge features of shape (1, 11)
    info : dict
        Structural graph metadata
    """
    from src.features.network_edge_features import build_network_edge_features
    from redesigned_dashboard.services.model_loader import load_network_agent_and_scaler

    tx_df = pd.DataFrame(
        [
            {
                "step": int(step),
                "type": str(transaction_type).upper(),
                "amount": float(amount),
            }
        ]
    )
    raw_edge_matrix, _ = build_network_edge_features(tx_df)

    # 2-node 6-dim representation:
    # [tx_count, sent_count, recv_count, sent_amt, recv_amt, unique_counterparties]
    node_features = np.zeros((2, 6), dtype=np.float32)

    # Sender (node 0)
    node_features[0, 0] = max(float(prev_tx_count), 0.0)
    node_features[0, 1] = max(float(prev_tx_count), 0.0)
    node_features[0, 2] = 0.0
    node_features[0, 3] = float(prev_tx_count) * float(amount) if prev_tx_count > 0 else 0.0
    node_features[0, 4] = 0.0
    node_features[0, 5] = float(max(num_connected_accounts, 1))

    # Receiver (node 1)
    rec_mult = 10.0 if suspicious_account_flag else 1.0
    rec_deg = float(max(num_connected_accounts, 14)) if suspicious_account_flag else float(max(num_connected_accounts, 1))
    node_features[1, 0] = float(prev_tx_count) if prev_tx_count > 0 else rec_mult
    node_features[1, 1] = 0.0
    node_features[1, 2] = float(prev_tx_count) if prev_tx_count > 0 else rec_mult
    node_features[1, 3] = 0.0
    node_features[1, 4] = float(amount) * rec_mult
    node_features[1, 5] = rec_deg

    edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64)
    source_nodes = np.array([0], dtype=np.int64)
    dest_nodes = np.array([1], dtype=np.int64)

    _, net_scaler = load_network_agent_and_scaler()
    if net_scaler is not None:
        scaled_nodes, scaled_edges = net_scaler.transform(node_features, raw_edge_matrix)
    else:
        scaled_nodes, scaled_edges = node_features, raw_edge_matrix

    info = {
        "amount": amount,
        "type": transaction_type,
        "step": step,
        "sender_id": sender_id,
        "receiver_id": receiver_id,
        "num_connected_accounts": num_connected_accounts,
        "prev_tx_count": prev_tx_count,
        "suspicious_account_flag": suspicious_account_flag,
        "node_features_shape": list(scaled_nodes.shape),
        "edge_features_shape": list(scaled_edges.shape),
    }

    return scaled_nodes, edge_index, source_nodes, dest_nodes, scaled_edges, info
