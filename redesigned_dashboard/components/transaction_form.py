from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from redesigned_dashboard.services.history_service import add_prediction_record
from redesigned_dashboard.services.prediction_service import (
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


def _init_pipeline_session() -> None:
    """Ensure all required session state keys exist for sequential execution."""
    defaults = {
        "current_preset": SCENARIO_CUSTOM,
        "input_amount": 5000.0,
        "input_type": "PAYMENT",
        "input_step": 650,
        "input_sender_prev": 25000.0,
        "input_sender_new": 20000.0,
        "input_receiver_prev": 15000.0,
        "input_receiver_new": 20000.0,
        "input_sender_id": "C1029384756",
        "input_receiver_id": "M9876543210",
        "input_num_recent_tx": 0,
        "input_tx_last_10m": 0,
        "input_tx_last_hour": 0,
        "input_avg_amount": 0.0,
        "input_failed_tx": 0,
        "input_device_type": "Mobile",
        "input_new_device": False,
        "input_device_changed": False,
        "input_ip_changed": False,
        "input_location_changed": False,
        "input_connected_accounts": 2,
        "input_prev_tx_pair": 0,
        "input_suspicious_account_flag": False,
        "input_recent_transactions": None,
        "input_network_preset": None,
        # Step Results
        "step1_tx": {"status": "Not Run", "risk_score": None, "features": {}, "explanation": ""},
        "step2_beh": {"status": "Not Run", "risk_score": None, "details": {}, "explanation": ""},
        "step3_dev": {"status": "Not Run", "risk_score": None, "xgb": None, "iso": None, "explanation": ""},
        "step4_net": {"status": "Not Run", "risk_score": None, "details": {}, "explanation": ""},
        "step5_fusion": {"status": "Not Run", "raw_fusion_risk": None, "is_fused": False, "explanation": ""},
        "step6_calib": {"status": "Not Run", "calibrated_probability": None, "explanation": ""},
        "step7_decision": {"status": "Not Run", "decision": None, "reason_code": "", "reason": ""},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_pipeline() -> None:
    """Clear all agent execution outputs while preserving input fields."""
    st.session_state["step1_tx"] = {"status": "Not Run", "risk_score": None, "features": {}, "explanation": ""}
    st.session_state["step2_beh"] = {"status": "Not Run", "risk_score": None, "details": {}, "explanation": ""}
    st.session_state["step3_dev"] = {"status": "Not Run", "risk_score": None, "xgb": None, "iso": None, "explanation": ""}
    st.session_state["step4_net"] = {"status": "Not Run", "risk_score": None, "details": {}, "explanation": ""}
    st.session_state["step5_fusion"] = {"status": "Not Run", "raw_fusion_risk": None, "is_fused": False, "explanation": ""}
    st.session_state["step6_calib"] = {"status": "Not Run", "calibrated_probability": None, "explanation": ""}
    st.session_state["step7_decision"] = {"status": "Not Run", "decision": None, "reason_code": "", "reason": ""}
    st.session_state.pop("latest_prediction", None)


def _load_scenario_into_state(sc_data: dict[str, Any]) -> None:
    """Load scenario attributes into session state."""
    st.session_state["input_amount"] = float(sc_data.get("amount", 5000.0))
    st.session_state["input_type"] = str(sc_data.get("type", "PAYMENT"))
    st.session_state["input_step"] = int(sc_data.get("step", 650))
    st.session_state["input_sender_prev"] = float(sc_data.get("sender_prev_balance", 0.0))
    st.session_state["input_sender_new"] = float(sc_data.get("sender_new_balance", 0.0))
    st.session_state["input_receiver_prev"] = float(sc_data.get("receiver_prev_balance", 0.0))
    st.session_state["input_receiver_new"] = float(sc_data.get("receiver_new_balance", 0.0))
    st.session_state["input_sender_id"] = str(sc_data.get("sender_id", "C1029384756"))
    st.session_state["input_receiver_id"] = str(sc_data.get("receiver_id", "M9876543210"))
    st.session_state["input_num_recent_tx"] = int(sc_data.get("num_recent_tx", 0))
    st.session_state["input_tx_last_10m"] = int(sc_data.get("tx_last_10m", 0))
    st.session_state["input_tx_last_hour"] = int(sc_data.get("tx_last_hour", 0))
    st.session_state["input_avg_amount"] = float(sc_data.get("avg_tx_amount", 0.0))
    st.session_state["input_failed_tx"] = int(sc_data.get("prev_failed_tx", 0))
    st.session_state["input_device_type"] = str(sc_data.get("device_type", "Mobile"))
    st.session_state["input_new_device"] = bool(sc_data.get("is_new_device", False))
    st.session_state["input_device_changed"] = bool(sc_data.get("device_changed", False))
    st.session_state["input_ip_changed"] = bool(sc_data.get("ip_changed", False))
    st.session_state["input_location_changed"] = bool(sc_data.get("location_changed", False))
    st.session_state["input_connected_accounts"] = int(sc_data.get("connected_accounts", 2))
    st.session_state["input_prev_tx_pair"] = int(sc_data.get("prev_tx_pair", 0))
    st.session_state["input_suspicious_account_flag"] = bool(sc_data.get("suspicious_account_flag", False))
    st.session_state["input_recent_transactions"] = sc_data.get("recent_transactions")
    st.session_state["input_network_preset"] = sc_data.get("network_risk_preset")
    _reset_pipeline()


def _render_status_badge(status_str: str) -> str:
    """Render a visually distinct scope badge for agent status."""
    if status_str == "Completed" or status_str.startswith("Completed"):
        return '<span class="scope-pill success">● Completed</span>'
    elif status_str == "Failed" or status_str.startswith("Failed"):
        return '<span class="scope-pill danger">● Failed</span>'
    elif status_str == "Running":
        return '<span class="scope-pill warning">◌ Running...</span>'
    elif "Incomplete" in status_str:
        return '<span class="scope-pill warning">⚠ Incomplete</span>'
    else:
        return '<span class="scope-pill" style="color:var(--text-muted); border-color:var(--border-subtle);">○ Not Run</span>'


def render_transaction_prediction_page() -> None:
    """Render Page 2: Sequential Multi-Agent Fraud Detection Workflow."""
    _init_pipeline_session()

    st.markdown(
        """
        <div class="header-container">
            <div class="header-title">
                <span>⚡ Sequential Multi-Agent Fraud Detection Workflow</span>
            </div>
            <div class="header-subtitle">
                Inspect isolated agent inference in sequential order (Steps 1–4), followed by Level-1 Logistic Fusion, Platt Calibration, and Tri-State Decision Policy.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # Top Action Bar: Benchmark Preset Selector + Pipeline Controls
    # -----------------------------------------------------------------
    top_col1, top_col2, top_col3 = st.columns([2.5, 1.5, 1.0])

    with top_col1:
        preset_names = get_preset_scenario_names()
        curr_preset = st.session_state.get("current_preset", SCENARIO_CUSTOM)
        preset_idx = preset_names.index(curr_preset) if curr_preset in preset_names else 0
        selected_scenario = st.selectbox(
            "Select Benchmark Scenario or Custom Entry:",
            options=preset_names,
            index=preset_idx,
            help="Select a benchmark case with authentic ground truth or configure custom parameters.",
        )
        if selected_scenario != st.session_state.get("current_preset"):
            st.session_state["current_preset"] = selected_scenario
            sc_data = get_preset_scenario(selected_scenario)
            if sc_data:
                _load_scenario_into_state(sc_data)
                st.rerun()

    with top_col2:
        st.write("")
        st.write("")
        run_all_clicked = st.button(
            "🚀 Run Complete Pipeline (All 7 Steps)",
            type="primary",
            width="stretch",
            help="Execute Steps 1 through 7 end-to-end in sequential order.",
        )

    with top_col3:
        st.write("")
        st.write("")
        reset_clicked = st.button(
            "↺ Reset Analysis",
            type="secondary",
            width="stretch",
            help="Clear all executed agent outputs and reset pipeline state.",
        )

    if reset_clicked:
        _reset_pipeline()
        st.success("Analysis pipeline reset successfully.")
        st.rerun()

    # -----------------------------------------------------------------
    # Input Configuration Accordion
    # -----------------------------------------------------------------
    with st.expander("📝 Transaction Parameters & Context Input Form", expanded=True):
        st.caption("Adjust input parameters across Transaction, Behavioural, Device, and Network dimensions:")

        tab_tx, tab_beh, tab_dev, tab_net = st.tabs([
            "💳 Transaction Info",
            "📈 Behavioural Info",
            "📱 Device & Context",
            "🕸️ Network Topology",
        ])

        with tab_tx:
            col_t1, col_t2, col_t3 = st.columns(3)
            with col_t1:
                st.session_state["input_amount"] = st.number_input(
                    "Amount (₹):",
                    min_value=0.0,
                    max_value=10000000.0,
                    value=float(st.session_state["input_amount"]),
                    step=500.0,
                )
                valid_types = ["PAYMENT", "TRANSFER", "CASH_IN", "CASH_OUT", "DEBIT"]
                curr_t = st.session_state["input_type"]
                type_idx = valid_types.index(curr_t) if curr_t in valid_types else 0
                st.session_state["input_type"] = st.selectbox(
                    "Transaction Type:",
                    options=valid_types,
                    index=type_idx,
                )
            with col_t2:
                st.session_state["input_step"] = st.number_input(
                    "Simulation Step / Hour:",
                    min_value=0,
                    max_value=1000,
                    value=int(st.session_state["input_step"]),
                    step=1,
                    help="Hourly step. Circadian hour = Step % 24.",
                )
                st.session_state["input_sender_prev"] = st.number_input(
                    "Sender Prev Balance (₹):",
                    min_value=0.0,
                    value=float(st.session_state["input_sender_prev"]),
                    step=1000.0,
                )
            with col_t3:
                st.caption(f"Circadian Time: **{st.session_state['input_step'] % 24:02d}:00 hrs**")
                st.session_state["input_receiver_prev"] = st.number_input(
                    "Receiver Prev Balance (₹):",
                    min_value=0.0,
                    value=float(st.session_state["input_receiver_prev"]),
                    step=1000.0,
                )

        with tab_beh:
            col_b1, col_b2, col_b3 = st.columns(3)
            with col_b1:
                st.session_state["input_num_recent_tx"] = st.number_input(
                    "Total Recent Transactions:",
                    min_value=0,
                    max_value=100,
                    value=int(st.session_state["input_num_recent_tx"]),
                )
                st.session_state["input_tx_last_10m"] = st.number_input(
                    "Transactions in Last 10 Mins (Burst):",
                    min_value=0,
                    max_value=30,
                    value=int(st.session_state["input_tx_last_10m"]),
                )
            with col_b2:
                st.session_state["input_tx_last_hour"] = st.number_input(
                    "Transactions in Last Hour:",
                    min_value=0,
                    max_value=50,
                    value=int(st.session_state["input_tx_last_hour"]),
                )
                st.session_state["input_avg_amount"] = st.number_input(
                    "User Historical Avg Amount (₹):",
                    min_value=0.0,
                    value=float(st.session_state["input_avg_amount"]),
                    step=500.0,
                )
            with col_b3:
                st.session_state["input_failed_tx"] = st.number_input(
                    "Failed Attempts / OTP Retries:",
                    min_value=0,
                    max_value=10,
                    value=int(st.session_state["input_failed_tx"]),
                )
                st.markdown(
                    """
                    <div class="info-callout" style="margin-top:20px;">
                        ℹ️ <b>Behaviour Sequence:</b> Evaluates 5-timestep temporal sequence with 11 dimensions.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with tab_dev:
            col_d1, col_d2, col_d3 = st.columns(3)
            with col_d1:
                dev_options = ["Mobile", "Desktop", "Tablet"]
                c_dev = st.session_state["input_device_type"]
                dev_i = dev_options.index(c_dev) if c_dev in dev_options else 0
                st.session_state["input_device_type"] = st.selectbox(
                    "Device Type:",
                    options=dev_options,
                    index=dev_i,
                )
                st.session_state["input_new_device"] = st.checkbox(
                    "Unrecognized / New Device Fingerprint",
                    value=bool(st.session_state["input_new_device"]),
                )
            with col_d2:
                st.session_state["input_device_changed"] = st.checkbox(
                    "Device Hardware Switched Mid-Session",
                    value=bool(st.session_state["input_device_changed"]),
                )
                st.session_state["input_ip_changed"] = st.checkbox(
                    "IP Address Jump / VPN Range",
                    value=bool(st.session_state["input_ip_changed"]),
                )
            with col_d3:
                st.session_state["input_location_changed"] = st.checkbox(
                    "Geographic Impossible Displacement",
                    value=bool(st.session_state["input_location_changed"]),
                )
                st.markdown(
                    """
                    <div class="info-callout">
                        ℹ️ <b>Hybrid Ensemble:</b> Supervised XGBoost (70%) + Isolation Forest (30%).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with tab_net:
            col_n1, col_n2, col_n3 = st.columns(3)
            with col_n1:
                st.session_state["input_sender_id"] = st.text_input(
                    "Sender ID:",
                    value=str(st.session_state["input_sender_id"]),
                )
                st.session_state["input_receiver_id"] = st.text_input(
                    "Receiver ID:",
                    value=str(st.session_state["input_receiver_id"]),
                )
            with col_n2:
                st.session_state["input_connected_accounts"] = st.number_input(
                    "Connected Accounts (In/Out Degree):",
                    min_value=1,
                    max_value=200,
                    value=int(st.session_state["input_connected_accounts"]),
                )
                st.session_state["input_prev_tx_pair"] = st.number_input(
                    "Previous Transactions Between Pair:",
                    min_value=0,
                    max_value=50,
                    value=int(st.session_state["input_prev_tx_pair"]),
                )
            with col_n3:
                st.session_state["input_suspicious_account_flag"] = st.checkbox(
                    "Receiver Flagged in Mule Ring Database",
                    value=bool(st.session_state["input_suspicious_account_flag"]),
                )
                st.markdown(
                    """
                    <div class="info-callout">
                        ℹ️ <b>GraphSAGE:</b> Evaluates 2-node bipartite subgraph with 6 node features & 11 edge features.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # -----------------------------------------------------------------
    # Handle "Run Complete Pipeline" Action
    # -----------------------------------------------------------------
    if run_all_clicked:
        with st.spinner("Executing complete 7-step multi-agent fraud detection pipeline..."):
            try:
                pipeline_params: dict[str, Any] = {
                    "amount": float(st.session_state["input_amount"]),
                    "transaction_type": str(st.session_state["input_type"]),
                    "step": int(st.session_state["input_step"]),
                    "sender_prev_balance": float(st.session_state["input_sender_prev"]),
                    "sender_new_balance": float(st.session_state["input_sender_new"]),
                    "receiver_prev_balance": float(st.session_state["input_receiver_prev"]),
                    "receiver_new_balance": float(st.session_state["input_receiver_new"]),
                    "sender_id": str(st.session_state["input_sender_id"]),
                    "receiver_id": str(st.session_state["input_receiver_id"]),
                    "num_recent_tx": int(st.session_state["input_num_recent_tx"]),
                    "tx_last_10m": int(st.session_state["input_tx_last_10m"]),
                    "tx_last_hour": int(st.session_state["input_tx_last_hour"]),
                    "avg_tx_amount": float(st.session_state["input_avg_amount"]),
                    "prev_failed_tx": int(st.session_state["input_failed_tx"]),
                    "recent_transactions": st.session_state.get("input_recent_transactions"),
                    "device_type": str(st.session_state["input_device_type"]),
                    "is_new_device": bool(st.session_state["input_new_device"]),
                    "device_changed": bool(st.session_state["input_device_changed"]),
                    "ip_changed": bool(st.session_state["input_ip_changed"]),
                    "location_changed": bool(st.session_state["input_location_changed"]),
                    "connected_accounts": int(st.session_state["input_connected_accounts"]),
                    "prev_tx_pair": int(st.session_state["input_prev_tx_pair"]),
                    "suspicious_account_flag": bool(st.session_state["input_suspicious_account_flag"]),
                    "network_risk_preset": st.session_state.get("input_network_preset"),
                    "source_label": f"Sequential Pipeline ({st.session_state.get('current_preset')})",
                }
                full_res = execute_transaction_prediction(**pipeline_params)

                if not full_res["success"]:
                    for e in full_res["errors"]:
                        st.error(f"Validation Error: {e}")
                else:
                    st.session_state["step1_tx"] = full_res["transaction_agent"]
                    st.session_state["step2_beh"] = full_res["behaviour_agent"]
                    st.session_state["step3_dev"] = full_res["device_agent"]
                    st.session_state["step4_net"] = full_res["network_agent"]
                    st.session_state["step5_fusion"] = full_res["fusion"]
                    st.session_state["step6_calib"] = {
                        "status": "Completed",
                        "calibrated_probability": full_res["fusion"]["calibrated_probability"],
                        "calibrated_prob_pct": full_res["fusion"]["calibrated_prob_pct"],
                    }
                    st.session_state["step7_decision"] = {
                        "status": "Completed",
                        "decision": full_res["decision"].decision.value if full_res["decision"] else None,
                        "reason_code": full_res["decision"].reason_code if full_res["decision"] else "",
                        "reason": full_res["decision"].reason if full_res["decision"] else "",
                        "contributing_signal": full_res["decision"].contributing_signal if full_res["decision"] else "",
                        "contributing_score": full_res["decision"].contributing_signal_score if full_res["decision"] else None,
                        "review_threshold": full_res["decision"].review_threshold if full_res["decision"] else 0.0900,
                        "block_threshold": full_res["decision"].block_threshold if full_res["decision"] else 0.1520,
                    }
                    st.session_state["latest_prediction"] = full_res
                    st.success("✅ Complete 7-step pipeline successfully executed!")
                    st.rerun()
            except Exception as ex:
                st.error(f"❌ Execution Failure in Complete Pipeline: {ex}")

    st.markdown("### 🔬 Specialist Agent Execution Pipeline")

    # -----------------------------------------------------------------
    # Step 1: Transaction Agent Card
    # -----------------------------------------------------------------
    s1 = st.session_state["step1_tx"]
    s1_score = s1.get("risk_score")
    s1_status = s1.get("status", "Not Run")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-left: 3px solid #00D9FF; box-shadow: inset 3px 0 8px rgba(0,217,255,0.2); padding-left: 14px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:1.15rem; font-weight:700; color:var(--text-primary);">
                        <span>💳</span> Step 1: Transaction Agent
                        <span style="font-size:0.75rem; color:var(--text-muted); font-weight:500; margin-left:6px;">(Algorithm: XGBoost)</span>
                    </div>
                    <div>{_render_status_badge(s1_status)}</div>
                </div>
                <div style="margin-top:10px; display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                            Transaction Risk Score (0.0% to 100.0%)
                        </div>
                        <div class="agent-score" style="color:#00D9FF; margin:4px 0;">
                            {f"{s1_score*100:.2f}%" if s1_score is not None else "— %"}
                            <span style="font-size:0.9rem; color:var(--text-muted); font-weight:400;">
                                {f"({s1_score:.4f})" if s1_score is not None else "(Not computed)"}
                            </span>
                        </div>
                    </div>
                </div>
                <div style="font-size:0.82rem; color:var(--text-secondary); margin-top:4px;">
                    Evaluates tabular transaction amount (₹{st.session_state['input_amount']:,.2f}), type ({st.session_state['input_type']}), and circadian time ({st.session_state['input_step'] % 24:02d}:00 hrs).
                </div>
                {f'''
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 12px; margin-top:8px; font-size:0.78rem; color:var(--text-primary);">
                    • Amount: ₹{st.session_state['input_amount']:,.2f} | Log1p: {np.log1p(st.session_state['input_amount']):.4f} | Hour: {st.session_state['input_step'] % 24:02d}:00 hrs | Leakage Controls: Verified Protected
                </div>
                ''' if s1_score is not None else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if s1_status == "Failed":
            st.error(f"❌ Transaction Agent Failure: {s1.get('explanation', 'Unknown execution error')}")

        btn_col1, _ = st.columns([1.8, 3.2])
        with btn_col1:
            if st.button("▶ Run Transaction Agent (Step 1)", key="btn_run_step1", width="stretch"):
                with st.spinner("Running Transaction Agent (XGBoost)..."):
                    try:
                        res1 = execute_transaction_agent_step(
                            amount=float(st.session_state["input_amount"]),
                            transaction_type=str(st.session_state["input_type"]),
                            step=int(st.session_state["input_step"]),
                        )
                        st.session_state["step1_tx"] = res1
                        st.rerun()
                    except Exception as ex:
                        st.session_state["step1_tx"] = {
                            "status": "Failed",
                            "risk_score": None,
                            "explanation": str(ex),
                        }
                        st.rerun()

    # -----------------------------------------------------------------
    # Step 2: Behaviour Agent Card
    # -----------------------------------------------------------------
    s2 = st.session_state["step2_beh"]
    s2_score = s2.get("risk_score")
    s2_status = s2.get("status", "Not Run")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-left: 3px solid #A855F7; box-shadow: inset 3px 0 8px rgba(168,85,247,0.2); padding-left: 14px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:1.15rem; font-weight:700; color:var(--text-primary);">
                        <span>📈</span> Step 2: Behaviour Agent
                        <span style="font-size:0.75rem; color:var(--text-muted); font-weight:500; margin-left:6px;">(Algorithm: PyTorch GRU)</span>
                    </div>
                    <div>{_render_status_badge(s2_status)}</div>
                </div>
                <div style="margin-top:10px; display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                            Behavioural Risk Score (0.0% to 100.0%)
                        </div>
                        <div class="agent-score" style="color:#A855F7; margin:4px 0;">
                            {f"{s2_score*100:.2f}%" if s2_score is not None else "— %"}
                            <span style="font-size:0.9rem; color:var(--text-muted); font-weight:400;">
                                {f"({s2_score:.4f})" if s2_score is not None else "(Not computed)"}
                            </span>
                        </div>
                    </div>
                </div>
                <div style="font-size:0.82rem; color:var(--text-secondary); margin-top:4px;">
                    Evaluates 5-timestep temporal sequence with 11 dimensions capturing velocity, transaction bursts, and spending deviation.
                </div>
                {f'''
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 12px; margin-top:8px; font-size:0.78rem; color:var(--text-primary);">
                    • Sequence Dimensions: [1, 5, 11] | Prior Events: {st.session_state['input_num_recent_tx']} | Velocity Last Hour: {st.session_state['input_tx_last_hour']} | Recurrent Architecture: 2-layer GRU
                </div>
                ''' if s2_score is not None else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if s2_status == "Failed":
            st.error(f"❌ Behaviour Agent Failure: {s2.get('explanation', 'Unknown execution error')}")

        btn_col2, _ = st.columns([1.8, 3.2])
        with btn_col2:
            if st.button("▶ Run Behaviour Agent (Step 2)", key="btn_run_step2", width="stretch"):
                with st.spinner("Running Behaviour Agent (GRU)..."):
                    try:
                        res2 = execute_behaviour_agent_step(
                            amount=float(st.session_state["input_amount"]),
                            step=int(st.session_state["input_step"]),
                            num_recent_tx=int(st.session_state["input_num_recent_tx"]),
                            tx_last_10m=int(st.session_state["input_tx_last_10m"]),
                            tx_last_hour=int(st.session_state["input_tx_last_hour"]),
                            avg_tx_amount=float(st.session_state["input_avg_amount"]),
                            prev_failed_tx=int(st.session_state["input_failed_tx"]),
                            recent_transactions=st.session_state.get("input_recent_transactions"),
                            allow_cold_start=True,
                        )
                        st.session_state["step2_beh"] = res2
                        st.rerun()
                    except Exception as ex:
                        st.session_state["step2_beh"] = {
                            "status": "Failed",
                            "risk_score": None,
                            "explanation": str(ex),
                        }
                        st.rerun()

    # -----------------------------------------------------------------
    # Step 3: Device & Context Agent Card
    # -----------------------------------------------------------------
    s3 = st.session_state["step3_dev"]
    s3_score = s3.get("risk_score")
    s3_status = s3.get("status", "Not Run")
    s3_xgb = s3.get("xgb_fraud_probability")
    s3_iso = s3.get("isolation_anomaly_score")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-left: 3px solid #00D9FF; box-shadow: inset 3px 0 8px rgba(0,217,255,0.2); padding-left: 14px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:1.15rem; font-weight:700; color:var(--text-primary);">
                        <span>📱</span> Step 3: Device & Context Agent
                        <span style="font-size:0.75rem; color:var(--text-muted); font-weight:500; margin-left:6px;">(Algorithm: Hybrid 70:30 XGBoost + Isolation Forest)</span>
                    </div>
                    <div>{_render_status_badge(s3_status)}</div>
                </div>
                <div style="margin-top:10px; display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                            Device & Context Risk Score (0.0% to 100.0%)
                        </div>
                        <div class="agent-score" style="color:#00D9FF; margin:4px 0;">
                            {f"{s3_score*100:.2f}%" if s3_score is not None else "— %"}
                            <span style="font-size:0.9rem; color:var(--text-muted); font-weight:400;">
                                {f"({s3_score:.4f})" if s3_score is not None else "(Not computed)"}
                            </span>
                        </div>
                    </div>
                    {f'''
                    <div style="display:flex; gap:12px; font-size:0.8rem; background:var(--bg-sidebar); border:1px solid var(--border-card); padding:8px 14px; border-radius:6px;">
                        <div>Supervised XGB (70%): <b style="color:#168BFF;">{s3_xgb*100:.2f}%</b></div>
                        <div>Isolation Forest (30%): <b style="color:#FFB800;">{s3_iso*100:.2f}%</b></div>
                    </div>
                    ''' if (s3_xgb is not None and s3_iso is not None) else ''}
                </div>
                <div style="font-size:0.82rem; color:var(--text-secondary); margin-top:4px;">
                    Maps 59 IEEE-CIS features separating supervised fraud probability from unsupervised hardware/IP anomaly scores.
                </div>
                <div style="font-size:0.75rem; color:var(--text-dim); margin-top:3px;">
                    ℹ️ <b>Score Note:</b> Isolation Forest anomaly score reflects contextual distribution novelty relative to IEEE-CIS features (novelty detection, not fraud probability). The 70:30 weighting anchors decisions to the supervised XGBoost model.
                </div>
                {f'''
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 12px; margin-top:8px; font-size:0.78rem; color:var(--text-primary);">
                    • Device Type: {st.session_state['input_device_type']} | New Device: {'Yes' if st.session_state['input_new_device'] else 'No'} | IP Changed: {'Yes' if st.session_state['input_ip_changed'] else 'No'} | Location Jump: {'Yes' if st.session_state['input_location_changed'] else 'No'}
                </div>
                ''' if s3_score is not None else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if s3_status == "Failed":
            st.error(f"❌ Device Agent Failure: {s3.get('explanation', 'Unknown execution error')}")

        btn_col3, _ = st.columns([1.8, 3.2])
        with btn_col3:
            if st.button("▶ Run Device Agent (Step 3)", key="btn_run_step3", width="stretch"):
                with st.spinner("Running Device Agent (Hybrid 70:30)..."):
                    try:
                        res3 = execute_device_agent_step(
                            amount=float(st.session_state["input_amount"]),
                            step=int(st.session_state["input_step"]),
                            device_type=str(st.session_state["input_device_type"]),
                            is_new_device=bool(st.session_state["input_new_device"]),
                            device_changed=bool(st.session_state["input_device_changed"]),
                            ip_changed=bool(st.session_state["input_ip_changed"]),
                            location_changed=bool(st.session_state["input_location_changed"]),
                        )
                        st.session_state["step3_dev"] = res3
                        st.rerun()
                    except Exception as ex:
                        st.session_state["step3_dev"] = {
                            "status": "Failed",
                            "risk_score": None,
                            "explanation": str(ex),
                        }
                        st.rerun()

    # -----------------------------------------------------------------
    # Step 4: Network Agent Card
    # -----------------------------------------------------------------
    s4 = st.session_state["step4_net"]
    s4_score = s4.get("risk_score")
    s4_status = s4.get("status", "Not Run")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-left: 3px solid #00F5A0; box-shadow: inset 3px 0 8px rgba(0,245,160,0.2); padding-left: 14px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="font-size:1.15rem; font-weight:700; color:var(--text-primary);">
                        <span>🕸️</span> Step 4: Network Agent
                        <span style="font-size:0.75rem; color:var(--text-muted); font-weight:500; margin-left:6px;">(Algorithm: PyG GraphSAGE GNN)</span>
                    </div>
                    <div>{_render_status_badge(s4_status)}</div>
                </div>
                <div style="margin-top:10px; display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                            Network Risk Score (0.0% to 100.0%)
                        </div>
                        <div class="agent-score" style="color:#00F5A0; margin:4px 0;">
                            {f"{s4_score*100:.2f}%" if s4_score is not None else "— %"}
                            <span style="font-size:0.9rem; color:var(--text-muted); font-weight:400;">
                                {f"({s4_score:.4f})" if s4_score is not None else "(Not computed)"}
                            </span>
                        </div>
                    </div>
                </div>
                <div style="font-size:0.82rem; color:var(--text-secondary); margin-top:4px;">
                    Evaluates bipartite transaction subgraph topology, entity degrees ({st.session_state['input_connected_accounts']} counterparties), and mule ring flags via GraphSAGE.
                </div>
                {f'''
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 12px; margin-top:8px; font-size:0.78rem; color:var(--text-primary);">
                    • Subgraph: {st.session_state['input_sender_id']} ➔ {st.session_state['input_receiver_id']} | Counterparties: {st.session_state['input_connected_accounts']} | Mule Ring Flag: {'Flagged' if st.session_state['input_suspicious_account_flag'] else 'Normal'} | Architecture: GraphSAGE SAGEConv
                </div>
                ''' if s4_score is not None else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if s4_status == "Failed":
            st.error(f"❌ Network Agent Failure: {s4.get('explanation', 'Unknown execution error')}")

        btn_col4, _ = st.columns([1.8, 3.2])
        with btn_col4:
            if st.button("▶ Run Network Agent (Step 4)", key="btn_run_step4", width="stretch"):
                with st.spinner("Running Network Agent (GraphSAGE)..."):
                    try:
                        res4 = execute_network_agent_step(
                            amount=float(st.session_state["input_amount"]),
                            transaction_type=str(st.session_state["input_type"]),
                            step=int(st.session_state["input_step"]),
                            sender_id=str(st.session_state["input_sender_id"]),
                            receiver_id=str(st.session_state["input_receiver_id"]),
                            num_connected_accounts=int(st.session_state["input_connected_accounts"]),
                            prev_tx_count=int(st.session_state["input_prev_tx_pair"]),
                            suspicious_account_flag=bool(st.session_state["input_suspicious_account_flag"]),
                            network_risk_preset=st.session_state.get("input_network_preset"),
                        )
                        st.session_state["step4_net"] = res4
                        st.rerun()
                    except Exception as ex:
                        st.session_state["step4_net"] = {
                            "status": "Failed",
                            "risk_score": None,
                            "explanation": str(ex),
                        }
                        st.rerun()

    # -----------------------------------------------------------------
    # Step 5: Fusion Meta-Learner (Logistic Regression)
    # -----------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🧬 Level-1 Meta-Learner & Calibration Layer")

    all_four_ready = (
        s1_score is not None
        and s2_score is not None
        and s3_score is not None
        and s4_score is not None
    )

    s5 = st.session_state["step5_fusion"]
    s5_raw = s5.get("raw_fusion_risk")
    s5_status = s5.get("status", "Not Run")

    if not all_four_ready or s1_score is None or s2_score is None or s3_score is None or s4_score is None:
        st.info(
            "🔒 **Fusion Layer Locked:** Step 5 requires all four specialist agents to successfully complete execution. "
            f"Current completion: **{sum(x is not None for x in [s1_score, s2_score, s3_score, s4_score])} / 4** agents completed."
        )
    else:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="border-left: 3px solid #00D9FF; box-shadow: inset 3px 0 8px rgba(0,217,255,0.2); padding-left: 14px; margin-bottom: 10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div style="font-size:1.15rem; font-weight:700; color:var(--text-primary);">
                            <span>🧬</span> Step 5: Fusion Meta-Learner
                            <span style="font-size:0.75rem; color:var(--text-muted); font-weight:500; margin-left:6px;">(Algorithm: Logistic Regression)</span>
                        </div>
                        <div>{_render_status_badge(s5_status)}</div>
                    </div>
                    <div style="margin-top:10px; display:grid; grid-template-columns: repeat(4, 1fr); gap:8px; text-align:center;">
                        <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); padding:8px; border-radius:6px; font-size:0.78rem;">
                            <span style="color:var(--text-muted);">1. Tx Score</span><br><b style="color:#00D9FF; font-size:1.0rem;">{s1_score*100:.2f}%</b><br><span style="color:var(--text-muted);">({s1_score:.4f})</span>
                        </div>
                        <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); padding:8px; border-radius:6px; font-size:0.78rem;">
                            <span style="color:var(--text-muted);">2. Beh Score</span><br><b style="color:#A855F7; font-size:1.0rem;">{s2_score*100:.2f}%</b><br><span style="color:var(--text-muted);">({s2_score:.4f})</span>
                        </div>
                        <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); padding:8px; border-radius:6px; font-size:0.78rem;">
                            <span style="color:var(--text-muted);">3. Dev Score</span><br><b style="color:#168BFF; font-size:1.0rem;">{s3_score*100:.2f}%</b><br><span style="color:var(--text-muted);">({s3_score:.4f})</span>
                        </div>
                        <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); padding:8px; border-radius:6px; font-size:0.78rem;">
                            <span style="color:var(--text-muted);">4. Net Score</span><br><b style="color:#00F5A0; font-size:1.0rem;">{s4_score*100:.2f}%</b><br><span style="color:var(--text-muted);">({s4_score:.4f})</span>
                        </div>
                    </div>
                    <div style="margin-top:12px; display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                                Uncalibrated Fusion Risk Score
                            </div>
                            <div class="agent-score" style="color:#A855F7; margin:4px 0;">
                                {f"{s5_raw*100:.2f}%" if s5_raw is not None else "— %"}
                                <span style="font-size:0.9rem; color:var(--text-muted); font-weight:400;">
                                    {f"({s5_raw:.4f})" if s5_raw is not None else ""}
                                </span>
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if s5_status == "Failed":
                st.error(f"❌ Fusion Meta-Learner Failure: {s5.get('explanation', 'Unknown execution error')}")

            btn_col5, _ = st.columns([1.8, 3.2])
            with btn_col5:
                if st.button("⚡ Execute Fusion Meta-Learner (Step 5)", key="btn_run_step5", width="stretch"):
                    with st.spinner("Fusing agent scores via Logistic Regression & Platt Calibrator..."):
                        try:
                            res5 = execute_fusion_step(
                                transaction_risk=s1_score,
                                behaviour_risk=s2_score,
                                device_risk=s3_score,
                                network_risk=s4_score,
                            )
                            st.session_state["step5_fusion"] = res5
                            if res5["is_fused"]:
                                raw_r = res5["raw_fusion_risk"]
                                cal_r = execute_calibration_step(raw_r)
                                st.session_state["step6_calib"] = {
                                    "status": "Completed",
                                    "calibrated_probability": cal_r["calibrated_probability"],
                                    "calibrated_prob_pct": cal_r["calibrated_prob_pct"],
                                }
                                # Step 7 Decision
                                step7_agent_risks: dict[str, float | None] = {
                                    "transaction_risk": float(s1_score),
                                    "behaviour_risk": float(s2_score),
                                    "device_risk": float(s3_score),
                                    "network_risk": float(s4_score),
                                }
                                dec_r = execute_decision_step(
                                    cal_r["calibrated_probability"],
                                    step7_agent_risks,
                                )
                                st.session_state["step7_decision"] = {
                                    "status": "Completed",
                                    "decision": dec_r.decision.value,
                                    "reason_code": dec_r.reason_code,
                                    "reason": dec_r.reason,
                                    "contributing_signal": dec_r.contributing_signal,
                                    "contributing_score": dec_r.contributing_signal_score,
                                    "review_threshold": dec_r.review_threshold,
                                    "block_threshold": dec_r.block_threshold,
                                }
                                # Sync latest_prediction
                                st.session_state["latest_prediction"] = {
                                    "success": True,
                                    "transaction_agent": st.session_state["step1_tx"],
                                    "behaviour_agent": st.session_state["step2_beh"],
                                    "device_agent": st.session_state["step3_dev"],
                                    "network_agent": st.session_state["step4_net"],
                                    "fusion": res5,
                                    "decision": dec_r,
                                    "input_summary": {
                                        "amount": st.session_state["input_amount"],
                                        "type": st.session_state["input_type"],
                                        "step": st.session_state["input_step"],
                                        "sender_id": st.session_state["input_sender_id"],
                                        "receiver_id": st.session_state["input_receiver_id"],
                                    },
                                }

                                # Record to Prediction History
                                add_prediction_record(
                                    amount=float(st.session_state["input_amount"]),
                                    transaction_type=str(st.session_state["input_type"]),
                                    step=int(st.session_state["input_step"]),
                                    sender_id=str(st.session_state["input_sender_id"]),
                                    receiver_id=str(st.session_state["input_receiver_id"]),
                                    transaction_risk=s1_score,
                                    behaviour_risk=s2_score,
                                    device_risk=s3_score,
                                    network_risk=s4_score,
                                    raw_fusion_risk=res5["raw_fusion_risk"],
                                    calibrated_probability=cal_r["calibrated_probability"],
                                    decision=dec_r.decision.value,
                                    reason_code=dec_r.reason_code,
                                    contributing_signal=dec_r.contributing_signal,
                                    source=f"Sequential Pipeline ({st.session_state.get('current_preset', 'Custom')})",
                                )
                            st.rerun()
                        except Exception as ex:
                            st.session_state["step5_fusion"] = {
                                "status": "Failed",
                                "raw_fusion_risk": None,
                                "is_fused": False,
                                "explanation": str(ex),
                            }
                            st.rerun()

    # -----------------------------------------------------------------
    # Step 6: Platt Calibration & Step 7: Decision Engine
    # -----------------------------------------------------------------
    s6 = st.session_state["step6_calib"]
    s7 = st.session_state["step7_decision"]

    cal_p = s6.get("calibrated_probability")
    dec_val = s7.get("decision")
    s6_status = s6.get("status", "Completed")
    s7_status = s7.get("status", "Completed")

    if cal_p is not None and dec_val is not None:
        st.markdown("---")
        st.markdown("### ⚖️ Calibrated Probability & Final Tri-State Decision")

        badge_class = f"badge-{dec_val.lower()}"
        sig_map = {
            "transaction_risk": "Transaction Agent (Tabular XGBoost)",
            "behaviour_risk": "Behaviour Agent (Sequential GRU)",
            "device_risk": "Device & Context Agent (Hybrid Ensemble)",
            "network_risk": "Network Agent (GraphSAGE)",
        }
        raw_sig = s7.get("contributing_signal")
        if str(dec_val).upper() == "NORMAL" or not raw_sig:
            leading_indicator_label = "None (All Signals Below Alert Threshold / Low Risk Baseline)"
        else:
            base_label = sig_map.get(str(raw_sig), str(raw_sig))
            if s7.get("contributing_score") is not None:
                leading_indicator_label = f"{base_label} (Score: {float(s7['contributing_score']):.4f})"
            else:
                leading_indicator_label = base_label

        col_res1, col_res2 = st.columns([1.2, 1.4])

        if 0 < cal_p < 0.0001:
            p_display_pct = "<0.01%"
            p_display_sub = f"({cal_p:.4f} | raw: {cal_p:.2e})"
            p_precision_note = (
                f"<br><span style='font-size:0.75rem; color:var(--text-muted);'>"
                f"⚡ <b>Full Precision:</b> Raw probability is {cal_p:.4e}, safely evaluated below NORMAL threshold (0.0900)."
                f"</span>"
            )
        else:
            p_display_pct = f"{cal_p*100:.2f}%"
            p_display_sub = f"({cal_p:.4f})"
            p_precision_note = ""

        with col_res1:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="border-left: 3px solid #00F5A0; box-shadow: inset 3px 0 8px rgba(0,245,160,0.2); padding-left: 14px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                                Step 6: Empirical Platt Probability
                            </div>
                            <div>{_render_status_badge(s6_status)}</div>
                        </div>
                        <div class="agent-score" style="color:#00F5A0; margin-top:8px;">
                            {p_display_pct}
                            <span style="font-size:0.85rem; color:var(--text-muted); font-weight:400;">{p_display_sub}</span>
                        </div>
                        <div style="font-size:0.8rem; color:var(--text-secondary); line-height:1.7; margin-top:8px;">
                            Sigmoid Calibration: <code>P = &sigma;(1.3224 &times; logit(raw) - 5.4938)</code>.<br>
                            Translates raw logit output into statistically well-calibrated fraud risk.{p_precision_note}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_res2:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="border-left: 3px solid #FF4567; box-shadow: inset 3px 0 8px rgba(255,69,103,0.2); padding-left: 14px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <span style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">
                                    Step 7: Deterministic Policy
                                </span>
                                <div style="margin-top:6px;">
                                    <span class="{badge_class}" style="font-size:1.15rem; padding:6px 18px;">{dec_val}</span>
                                </div>
                            </div>
                            <div style="text-align:right;">
                                <div>{_render_status_badge(s7_status)}</div>
                                <div style="font-size:0.72rem; text-transform:uppercase; color:var(--text-muted); font-weight:700; margin-top:6px;">Reason Code</div>
                                <div class="reason-code-tag" style="margin-top:4px;">{s7.get('reason_code')}</div>
                            </div>
                        </div>
                        <div style="margin-top:14px; font-size:0.84rem; color:var(--text-primary);">
                            <b>Operational Explanation:</b> {s7.get('reason')}
                        </div>
                        <div style="margin-top:8px; font-size:0.78rem; color:var(--text-muted);">
                            Leading Indicator: <b style="color:var(--text-primary);">{leading_indicator_label}</b>
                            &nbsp;|&nbsp; Policy Thresholds: NORMAL &lt; 0.0900 &le; REVIEW &lt; 0.1520 &le; BLOCK
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
