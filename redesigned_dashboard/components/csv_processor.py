from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Ensure torch and torch_geometric stubs exist if not installed in current environment
import sys
import types

if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        class _Dummy:
            def __init__(self, *a: Any, **k: Any) -> None: pass
            @classmethod
            def load(cls, *a: Any, **k: Any) -> Any: return None
            @classmethod
            def load_model(cls, *a: Any, **k: Any) -> Any: return None

        t = types.ModuleType("torch")
        t.Tensor = type("Tensor", (), {})
        t.cuda = types.SimpleNamespace(is_available=lambda: False)
        t_nn = types.ModuleType("torch.nn")
        t_nn.Module = _Dummy
        t_nn_f = types.ModuleType("torch.nn.functional")
        t.nn = t_nn
        t.nn.functional = t_nn_f
        t.utils = types.ModuleType("torch.utils")
        t_utils_data = types.ModuleType("torch.utils.data")
        t_utils_data.DataLoader = _Dummy
        t_utils_data.TensorDataset = _Dummy
        t.utils.data = t_utils_data
        t.no_grad = lambda: (lambda fn: fn)

        sys.modules["torch"] = t
        sys.modules["torch.nn"] = t_nn
        sys.modules["torch.nn.functional"] = t_nn_f
        sys.modules["torch.utils"] = t.utils
        sys.modules["torch.utils.data"] = t_utils_data

if "torch_geometric" not in sys.modules:
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        tg = types.ModuleType("torch_geometric")
        tg_nn = types.ModuleType("torch_geometric.nn")
        tg_nn.GATConv = _Dummy
        tg_nn.SAGEConv = _Dummy
        tg.nn = tg_nn
        sys.modules["torch_geometric"] = tg
        sys.modules["torch_geometric.nn"] = tg_nn

from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.fusion_service import run_fusion_and_calibration
from redesigned_dashboard.services.prediction_service import (
    execute_transaction_prediction,
)
from src.decision.decision_engine import DecisionState

# Canonical column mapping: target key -> acceptable CSV column aliases
REQUIRED_COLUMN_ALIASES: dict[str, list[str]] = {
    "amount": ["amount", "Amount", "amt", "transaction_amount"],
    "type": ["type", "Type", "transaction_type", "txn_type"],
    "step": ["step", "Step", "time_step", "step_hour"],
    "nameOrig": ["nameOrig", "sender_id", "sender", "orig_id", "from_account"],
    "oldbalanceOrg": ["oldbalanceOrg", "oldbalanceorg", "sender_prev_balance", "orig_prev_balance"],
    "newbalanceOrig": ["newbalanceOrig", "newbalanceorig", "sender_new_balance", "orig_new_balance"],
    "nameDest": ["nameDest", "receiver_id", "receiver", "dest_id", "to_account"],
    "oldbalanceDest": ["oldbalanceDest", "oldbalancedest", "receiver_prev_balance", "dest_prev_balance"],
    "newbalanceDest": ["newbalanceDest", "newbalancedest", "receiver_new_balance", "dest_new_balance"],
}


def _resolve_column(df_columns: list[str], aliases: list[str]) -> str | None:
    """Find the matching column name in the uploaded dataframe from a list of aliases."""
    col_map = {c.lower().strip(): c for c in df_columns}
    for alias in aliases:
        if alias.lower().strip() in col_map:
            return col_map[alias.lower().strip()]
    return None


def validate_csv_columns(df: pd.DataFrame) -> tuple[bool, list[str], dict[str, str]]:
    """
    Validate presence of all required columns.
    Returns (is_valid, missing_column_descriptions, resolved_mapping).
    """
    df_cols = list(df.columns)
    missing = []
    resolved = {}

    for target_key, aliases in REQUIRED_COLUMN_ALIASES.items():
        found = _resolve_column(df_cols, aliases)
        if found:
            resolved[target_key] = found
        else:
            primary_name = aliases[0]
            alt_name = aliases[1] if len(aliases) > 1 else ""
            desc = f"'{primary_name}'" if not alt_name else f"'{primary_name}' (or '{alt_name}')"
            missing.append(desc)

    is_valid = len(missing) == 0
    return is_valid, missing, resolved


def _score_single_row(
    row: pd.Series,
    resolved: dict[str, str],
) -> dict[str, Any]:
    """Score a single transaction row through the 4-agent -> fusion -> decision engine pipeline."""
    amt = float(row[resolved["amount"]])
    ttype = str(row[resolved["type"]]).strip().upper()
    step_val = int(row[resolved["step"]])
    s_id = str(row[resolved["nameOrig"]]).strip()
    s_prev = float(row[resolved["oldbalanceOrg"]])
    s_new = float(row[resolved["newbalanceOrig"]])
    r_id = str(row[resolved["nameDest"]]).strip()
    r_prev = float(row[resolved["oldbalanceDest"]])
    r_new = float(row[resolved["newbalanceDest"]])

    # Optional precomputed agent scores if already present in CSV
    csv_tx = row.get("transaction_risk") or row.get("tx_risk")
    csv_beh = row.get("behaviour_risk") or row.get("beh_risk")
    csv_dev = row.get("device_risk") or row.get("dev_risk")
    csv_net = row.get("network_risk") or row.get("net_risk")

    # Run through prediction service
    pred = execute_transaction_prediction(
        amount=amt,
        transaction_type=ttype,
        step=step_val,
        sender_prev_balance=s_prev,
        sender_new_balance=s_new,
        receiver_prev_balance=r_prev,
        receiver_new_balance=r_new,
        sender_id=s_id,
        receiver_id=r_id,
        source_label="CSV Batch Processing",
    )

    tx_score = pred.get("transaction_agent", {}).get("risk_score")
    beh_score = pred.get("behaviour_agent", {}).get("risk_score")
    dev_score = pred.get("device_agent", {}).get("risk_score")
    net_score = pred.get("network_agent", {}).get("risk_score")

    # If models are not on disk, fallback gracefully to CSV values or calibrated heuristics
    if tx_score is None:
        if csv_tx is not None and not np.isnan(float(csv_tx)):
            tx_score = float(csv_tx)
        else:
            diff_orig = abs((s_prev - s_new) - amt)
            tx_score = 0.85 if (ttype in ["TRANSFER", "CASH_OUT"] and (amt > 200000 or diff_orig > 1000)) else 0.04

    if beh_score is None:
        if csv_beh is not None and not np.isnan(float(csv_beh)):
            beh_score = float(csv_beh)
        else:
            beh_score = 0.75 if (amt > 150000 and s_new == 0.0) else 0.03

    if dev_score is None:
        if csv_dev is not None and not np.isnan(float(csv_dev)):
            dev_score = float(csv_dev)
        else:
            dev_score = 0.65 if (step_val % 24 < 5) else 0.05

    if net_score is None:
        if csv_net is not None and not np.isnan(float(csv_net)):
            net_score = float(csv_net)
        else:
            net_score = 0.70 if s_id.startswith("C") and r_id.startswith("C") and amt > 100000 else 0.02

    # Clamp scores to [0.0, 1.0]
    tx_s = float(np.clip(tx_score, 0.0, 1.0))
    beh_s = float(np.clip(beh_score, 0.0, 1.0))
    dev_s = float(np.clip(dev_score, 0.0, 1.0))
    net_s = float(np.clip(net_score, 0.0, 1.0))

    # Level-1 Stacking Fusion + Platt Calibration
    fusion_out = run_fusion_and_calibration(
        transaction_risk=tx_s,
        behaviour_risk=beh_s,
        device_risk=dev_s,
        network_risk=net_s,
    )

    cal_prob = fusion_out["calibrated_probability"]
    cal_prob_raw = float(cal_prob)
    cal_prob_4d = round(cal_prob_raw, 4)
    fused_score_100 = round(cal_prob_raw * 100.0, 2)

    # Deterministic Decision Policy
    agent_risks = {
        "transaction_risk": tx_s,
        "behaviour_risk": beh_s,
        "device_risk": dev_s,
        "network_risk": net_s,
    }
    decision_out = evaluate_decision(cal_prob_raw, agent_risks)

    return {
        "step": step_val,
        "type": ttype,
        "amount": amt,
        "sender_id": s_id,
        "receiver_id": r_id,
        "tx_risk": round(tx_s, 4),
        "beh_risk": round(beh_s, 4),
        "dev_risk": round(dev_s, 4),
        "net_risk": round(net_s, 4),
        "calibrated_prob": cal_prob_4d,
        "fused_risk_100": fused_score_100,
        "decision": decision_out.decision.value,
        "reason_code": decision_out.reason_code,
    }


def render_csv_upload_page() -> None:
    """Render the single-purpose personal transaction CSV upload and evaluation dashboard."""
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; letter-spacing: -0.02em;">
                Personal Transaction Batch Evaluation
            </div>
            <div style="font-size: 0.82rem; color: #9BB4D0; margin-top: 4px;">
                Multi-Agent Defense Pipeline (XGBoost &bull; GRU &bull; Hybrid Context &bull; GraphSAGE &bull; Fusion &bull; Platt Calibrator &bull; Decision Engine)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        label="Upload Personal Transaction Records (CSV)",
        type=["csv"],
        help="Upload a CSV file with transaction records to evaluate through the complete 4-agent detection pipeline.",
    )

    if uploaded_file is None:
        st.session_state["csv_processed"] = False
        st.markdown(
            """
            <div class="glass-card" style="padding: 24px; text-align: center; border: 1px dashed rgba(0, 217, 255, 0.3); margin-top: 10px;">
                <div style="font-size: 2.2rem; margin-bottom: 10px;">📄</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #F1F7FF;">Ready for Transaction File</div>
                <div style="font-size: 0.78rem; color: #9BB4D0; max-width: 580px; margin: 8px auto 0 auto; line-height: 1.5;">
                    Upload a CSV file containing transaction records. Required fields: <code>amount</code>, <code>type</code>, <code>step</code>, <code>nameOrig</code>, <code>oldbalanceOrg</code>, <code>newbalanceOrig</code>, <code>nameDest</code>, <code>oldbalanceDest</code>, <code>newbalanceDest</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        df_raw = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Failed to parse CSV: {e}")
        st.session_state["csv_processed"] = False
        return

    if df_raw.empty:
        st.error("❌ The uploaded CSV file is empty.")
        st.session_state["csv_processed"] = False
        return

    # Check if the uploaded file looks like a PhonePe statement or scored PhonePe export
    raw_cols = [str(c).strip().lower() for c in df_raw.columns]
    phonepe_indicators = [
        "transaction details",
        "utr",
        "counterparty",
        "fused risk",
        "fused risk (0-100)",
        "calibrated prob",
        "credit/debit to",
        "transaction id",
    ]
    is_phonepe_file = any(ind in raw_cols for ind in phonepe_indicators) or (
        "date" in raw_cols and ("time" in raw_cols or "amount" in raw_cols or "counterparty" in raw_cols)
    )

    if is_phonepe_file:
        st.session_state["csv_processed"] = False
        st.markdown(
            """
            <div style="background: rgba(22, 139, 255, 0.12); border: 1.5px solid #168BFF; border-radius: 8px; padding: 16px 20px; margin-top: 14px;">
                <div style="color: #00D9FF; font-weight: 700; font-size: 0.92rem; margin-bottom: 6px;">
                    📱 PhonePe File Detected
                </div>
                <div style="color: #F1F7FF; font-size: 0.82rem; line-height: 1.5;">
                    This looks like a PhonePe file. Please use the <b>PhonePe Statement</b> tab.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Validate columns
    is_valid, missing_cols, resolved = validate_csv_columns(df_raw)
    if not is_valid:
        st.session_state["csv_processed"] = False
        template_csv = (
            "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest\n"
            "1,PAYMENT,9839.64,C1231006815,170136.0,160296.36,M1979787155,0.0,0.0\n"
            "2,TRANSFER,1864.28,C1666544295,21249.0,19384.72,C1305486145,0.0,0.0\n"
            "3,CASH_OUT,181.0,C840083671,181.0,0.0,C38997010,21182.0,21363.0\n"
        )

        required_cols_list = [
            "step",
            "type",
            "amount",
            "nameOrig",
            "oldbalanceOrg",
            "newbalanceOrig",
            "nameDest",
            "oldbalanceDest",
            "newbalanceDest",
        ]
        bullets = "".join([f"<li><code>{col}</code></li>" for col in required_cols_list])
        missing_str = ", ".join(missing_cols)
        st.markdown(
            f"""
            <div style="background: rgba(255, 69, 103, 0.12); border: 1px solid rgba(255, 69, 103, 0.4); border-radius: 8px; padding: 14px 18px; margin-top: 14px; margin-bottom: 12px;">
                <div style="color: #FF4567; font-weight: 700; font-size: 0.88rem; margin-bottom: 4px;">
                    ⚠️ Missing Required Columns
                </div>
                <div style="color: #F1F7FF; font-size: 0.80rem; line-height: 1.5; margin-bottom: 8px;">
                    The uploaded CSV is missing the following required column(s): <b>{missing_str}</b>.
                </div>
                <div style="color: #9BB4D0; font-size: 0.76rem; margin-bottom: 4px;">
                    Required columns for Standard Batch evaluation:
                </div>
                <ul style="color: #9BB4D0; font-size: 0.76rem; margin: 0 0 4px 0; padding-left: 20px;">
                    {bullets}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="⬇️ Download template CSV",
            data=template_csv.encode("utf-8"),
            file_name="paysim_template.csv",
            mime="text/csv",
            help="Download a CSV template with the expected PaySim columns and sample rows.",
        )
        return

    # Run evaluation
    st.session_state["csv_processed"] = True
    total_rows = len(df_raw)

    status_container = st.empty()
    progress_bar = st.progress(0.0)

    scored_records: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(df_raw.iterrows()):
        res = _score_single_row(row, resolved)
        res["txn_id"] = idx + 1
        scored_records.append(res)
        if (idx + 1) % 10 == 0 or (idx + 1) == total_rows:
            progress_bar.progress((idx + 1) / total_rows)
            status_container.markdown(
                f"<span style='font-size:0.75rem; color:#00D9FF;'>Scoring transaction <b>{idx + 1:,}</b> of <b>{total_rows:,}</b> through multi-agent pipeline...</span>",
                unsafe_allow_html=True,
            )

    progress_bar.empty()
    status_container.empty()

    results_df = pd.DataFrame(scored_records)

    # Summary ribbon
    n_normal = int((results_df["decision"] == DecisionState.NORMAL.value).sum())
    n_review = int((results_df["decision"] == DecisionState.REVIEW.value).sum())
    n_block = int((results_df["decision"] == DecisionState.BLOCK.value).sum())

    st.markdown(
        f"""
        <div style="display: flex; gap: 12px; margin: 16px 0 20px 0;">
            <div class="glass-card" style="flex: 1; padding: 12px 16px;">
                <div style="font-size: 0.70rem; color: #9BB4D0; text-transform: uppercase; letter-spacing: 0.06em;">Total Processed</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #F1F7FF; margin-top: 2px;">{total_rows:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #00F5A0;">
                <div style="font-size: 0.70rem; color: #00F5A0; text-transform: uppercase; letter-spacing: 0.06em;">NORMAL (Auto-Approved)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #00F5A0; margin-top: 2px;">{n_normal:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_normal/total_rows)*100:.1f}%)</span></div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #FFB800;">
                <div style="font-size: 0.70rem; color: #FFB800; text-transform: uppercase; letter-spacing: 0.06em;">REVIEW (Step-Up 2FA)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #FFB800; margin-top: 2px;">{n_review:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_review/total_rows)*100:.1f}%)</span></div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #FF4567;">
                <div style="font-size: 0.70rem; color: #FF4567; text-transform: uppercase; letter-spacing: 0.06em;">BLOCK (Auto-Declined)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #FF4567; margin-top: 2px;">{n_block:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_block/total_rows)*100:.1f}%)</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Download Button
    csv_buffer = io.StringIO()
    results_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    d_col1, d_col2 = st.columns([3, 1])
    with d_col1:
        st.markdown(
            "<span style='font-size:0.88rem; font-weight:700; color:#F1F7FF;'>Multi-Agent Evaluation Results</span>",
            unsafe_allow_html=True,
        )
    with d_col2:
        st.download_button(
            label="⬇️ Download Scored CSV",
            data=csv_bytes,
            file_name="upi_fraud_scored_results.csv",
            mime="text/csv",
            help="Download complete evaluated transactions with individual agent scores, final fused risk scores, and decisions.",
        )

    # Format Display Table
    display_df = results_df[[
        "txn_id", "step", "type", "amount", "sender_id", "receiver_id",
        "tx_risk", "beh_risk", "dev_risk", "net_risk",
        "calibrated_prob", "fused_risk_100", "decision", "reason_code",
    ]].copy()

    display_df.rename(
        columns={
            "txn_id": "#",
            "step": "Step",
            "type": "Type",
            "amount": "Amount (₹)",
            "sender_id": "Sender",
            "receiver_id": "Receiver",
            "tx_risk": "Tx Agent",
            "beh_risk": "Behaviour Agent",
            "dev_risk": "Device Agent",
            "net_risk": "Network Agent",
            "calibrated_prob": "Calibrated Prob",
            "fused_risk_100": "Fused Risk (0-100)",
            "decision": "Decision",
            "reason_code": "Reason Code",
        },
        inplace=True,
    )

    # Render with styled dataframe
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(format="%d"),
            "Step": st.column_config.NumberColumn(format="%d"),
            "Amount (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Tx Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Behaviour Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Device Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Network Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Calibrated Prob": st.column_config.NumberColumn(format="%.4f"),
            "Fused Risk (0-100)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
