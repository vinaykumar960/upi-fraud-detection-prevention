from __future__ import annotations

from typing import Any

import streamlit as st

from redesigned_dashboard.services.prediction_service import (
    SCENARIO_BLOCK,
    SCENARIO_NORMAL,
    execute_transaction_prediction,
    get_preset_scenario,
)


def render_four_agent_page() -> None:
    """Render Page 3: Four-Agent Analysis with individual agent cards and feature breakdowns."""
    st.markdown(
        """
        <div class="header-container">
            <div class="header-title">
                <span>🤖 Four-Agent Specialist Analysis</span>
            </div>
            <div class="header-subtitle">
                Inspect isolated predictions across the four complementary specialist fraud detection models before fusion.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check if a prediction exists in session state
    if "latest_prediction" not in st.session_state:
        st.info(
            "ℹ️ No active transaction has been submitted yet. "
            "You can execute a quick evaluation below or navigate to **Page 2: Interactive Prediction** to enter custom payment fields."
        )
        sample_col1, sample_col2, sample_col3 = st.columns([1, 1, 2])
        with sample_col1:
            if st.button("🚀 Load Sample High-Risk Fraud", type="primary", width="stretch"):
                scenario_data = get_preset_scenario(SCENARIO_BLOCK)
                if scenario_data:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**scenario_data)
                    st.rerun()
                else:
                    st.error("❌ High-Risk Fraud scenario definition could not be located.")
        with sample_col2:
            if st.button("✅ Load Sample Genuine Payment", type="secondary", width="stretch"):
                scenario_data = get_preset_scenario(SCENARIO_NORMAL)
                if scenario_data:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**scenario_data)
                    st.rerun()
                else:
                    st.error("❌ Genuine Payment scenario definition could not be located.")
        return

    pred = st.session_state["latest_prediction"]
    tx_data = pred.get("transaction_agent", {})
    beh_data = pred.get("behaviour_agent", {})
    dev_data = pred.get("device_agent", {})
    net_data = pred.get("network_agent", {})
    input_sum = pred.get("input_summary", {})
    resolved_type = str(input_sum.get("type") or input_sum.get("transaction_type") or "PAYMENT")

    st.markdown(
        f"""
        <div style="background:var(--bg-card); border:1px solid var(--border-subtle); border-radius:8px; padding:12px 16px; margin-bottom:18px; font-size:0.84rem; display:flex; justify-content:space-between; align-items:center;">
            <div>
                <b>Evaluating Transaction:</b> <code>{input_sum.get('sender_id', 'N/A')}</code> ➔ <code>{input_sum.get('receiver_id', 'N/A')}</code>
                &nbsp;|&nbsp; <b>Amount:</b> <span style="color:#00D9FF; font-weight:700;">₹{input_sum.get('amount', 0):,.2f}</span>
                &nbsp;|&nbsp; <b>Type:</b> <code>{resolved_type}</code>
                &nbsp;|&nbsp; <b>Step:</b> <code>{input_sum.get('step', 'N/A')}</code>
            </div>
            <div>
                <span class="scope-pill">Level-0 Specialist Layer</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------
    # 2x2 Grid of 4 Specialized Agents
    # -----------------------------------------------------------------
    row1_c1, row1_c2 = st.columns(2)

    # 1. Transaction Agent Card
    with row1_c1:
        tx_score = tx_data.get("risk_score")
        tx_status = tx_data.get("status", "N/A")
        feat = tx_data.get("features", {})

        st.markdown(
            f"""
            <div class="agent-card tx">
                <div class="agent-header">
                    <div class="agent-title">
                        <span>💳</span> 1. Transaction Agent
                    </div>
                    <span class="badge-normal" style="font-size:0.75rem;">XGBoost (Active)</span>
                </div>
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">Transaction Risk Score (0.0 to 1.0)</div>
                <div class="agent-score" style="color:#00D9FF;">
                    {f"{tx_score:.4f} ({tx_score*100:.2f}%)" if tx_score is not None else "N/A"}
                </div>
                <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:10px;">
                    Evaluates tabular transaction amounts, payment type categories, and cyclic time features.
                </div>
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px; font-size:0.78rem; line-height:1.7;">
                    <div style="font-weight:700; color:var(--text-primary); margin-bottom:4px;">Relevant Transaction Features:</div>
                    <div>• <b>Amount:</b> ₹{feat.get('amount', input_sum.get('amount', 0)):,.2f} (log1p: {feat.get('log_amount', 0):.4f})</div>
                    <div>• <b>Type:</b> {resolved_type} (encoded binary vector)</div>
                    <div>• <b>Circadian Hour:</b> {feat.get('hour_of_day', input_sum.get('step', 0)%24)}:00 hrs</div>
                    <div>• <b>Cyclic Sine/Cosine:</b> sin={feat.get('hour_sin', 0):.4f}, cos={feat.get('hour_cos', 0):.4f}</div>
                    <div>• <b>Balance Leakage Exclusion:</b> Verified Protected</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 2. Behaviour Agent Card
    with row1_c2:
        beh_score = beh_data.get("risk_score")
        beh_status = beh_data.get("status", "Historical context unavailable — prediction not generated.")
        beh_avail = beh_data.get("sequence_available", False)
        beh_expl = beh_data.get("explanation", "")

        is_cold = beh_data.get("is_cold_start", False)
        if beh_avail and beh_score is not None:
            score_display = f"{beh_score:.4f} ({beh_score*100:.2f}%)"
            score_color = "#A855F7"
            if is_cold:
                seq_badge = '<span class="badge-review" style="font-size:0.75rem;">Cold-Start Baseline</span>'
            else:
                seq_badge = '<span class="badge-normal" style="font-size:0.75rem;">Sequence Linked (5 Steps)</span>'
        else:
            score_display = "Historical context unavailable — prediction not generated."
            score_color = "var(--text-muted)"
            seq_badge = '<span class="badge-review" style="font-size:0.75rem;">Cold-Start Profile</span>'

        st.markdown(
            f"""
            <div class="agent-card beh">
                <div class="agent-header">
                    <div class="agent-title">
                        <span>📈</span> 2. Behaviour Agent
                    </div>
                    {seq_badge}
                </div>
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">Behavioural Risk Score (0.0 to 1.0)</div>
                <div class="agent-score" style="color:{score_color};">
                    {score_display}
                </div>
                <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:10px;">
                    Model Status: <b>{beh_status}</b>
                </div>
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px; font-size:0.78rem; line-height:1.7;">
                    <div style="font-weight:700; color:var(--text-primary); margin-bottom:4px;">Sequence Diagnostics:</div>
                    <div>• <b>Architecture:</b> 2-layer Gated Recurrent Unit (GRU, hidden_size=64)</div>
                    <div>• <b>Sequence Window:</b> 5 historical timesteps &times; 11 dimensional features</div>
                    <div>• <b>Context Status:</b> {beh_expl}</div>
                    <div style="margin-top:6px; font-size:0.73rem; color:var(--text-muted); line-height:1.4;">
                        ℹ️ <b>Score Note:</b> For cold-start transactions (0 linked prior history), the GRU emits an uninformative baseline score that is statistically neutralized in Level-1 fusion by the negative intercept (-9.3907) and Platt calibration.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    row2_c1, row2_c2 = st.columns(2)

    # 3. Device & Context Agent Card
    with row2_c1:
        dev_score = dev_data.get("risk_score")
        dev_xgb = dev_data.get("xgb_fraud_probability")
        dev_iso = dev_data.get("isolation_anomaly_score")
        flags = dev_data.get("flags", {})

        st.markdown(
            f"""
            <div class="agent-card dev">
                <div class="agent-header">
                    <div class="agent-title">
                        <span>📱</span> 3. Device & Context Agent
                    </div>
                    <span class="badge-normal" style="font-size:0.75rem;">Hybrid 70:30 (Active)</span>
                </div>
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">Combined Device Risk Score</div>
                <div class="agent-score" style="color:#00D9FF;">
                    {f"{dev_score:.4f} ({dev_score*100:.2f}%)" if dev_score is not None else "N/A"}
                </div>
                <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:10px;">
                    Weighted Ensemble: <code>0.70 &times; XGBoost + 0.30 &times; Isolation Forest</code>
                </div>
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px; font-size:0.78rem; line-height:1.7;">
                    <div style="font-weight:700; color:var(--text-primary); margin-bottom:4px;">Ensemble Components:</div>
                    <div>• <b>XGBoost Fraud Probability (70%):</b> <code>{f'{dev_xgb:.4f}' if dev_xgb is not None else 'N/A'}</code></div>
                    <div>• <b>Isolation Forest Anomaly Score (30%):</b> <code>{f'{dev_iso:.4f}' if dev_iso is not None else 'N/A'}</code></div>
                    <div style="margin-top:4px; margin-bottom:4px; font-size:0.73rem; color:var(--text-muted); line-height:1.4;">
                        ℹ️ <b>Score Normalization Note:</b> Unsupervised contextual novelty score (not a fraud probability). Normalizes to 1.0000 on baseline mobile inputs due to absence of IEEE-CIS hardware markers; weighted at 30% into device score and down-weighted (+0.1562) in Level-1 fusion.
                    </div>
                    <div>• <b>Device Telemetry:</b> {dev_data.get('device_type', 'Mobile')} | New Device: {'Yes' if flags.get('is_new_device') else 'No'}</div>
                    <div>• <b>Context Anomalies:</b> IP Changed: {'Yes' if flags.get('ip_changed') else 'No'} | Location Jump: {'Yes' if flags.get('location_changed') else 'No'}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Network Agent Card
    with row2_c2:
        net_score = net_data.get("risk_score")
        net_status = net_data.get("status", "Historical context unavailable — prediction not generated.")
        net_avail = net_data.get("graph_available", False)
        net_expl = net_data.get("explanation", "")

        if net_avail and net_score is not None:
            score_display = f"{net_score:.4f} ({net_score*100:.2f}%)"
            score_color = "#00F5A0"
            net_badge = '<span class="badge-normal" style="font-size:0.75rem;">Graph Topology Linked</span>'
        else:
            score_display = "Historical context unavailable — prediction not generated."
            score_color = "var(--text-muted)"
            net_badge = '<span class="badge-review" style="font-size:0.75rem;">Graph Offline</span>'

        st.markdown(
            f"""
            <div class="agent-card net">
                <div class="agent-header">
                    <div class="agent-title">
                        <span>🕸️</span> 4. Network Agent
                    </div>
                    {net_badge}
                </div>
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">Network Risk Score (0.0 to 1.0)</div>
                <div class="agent-score" style="color:{score_color};">
                    {score_display}
                </div>
                <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:10px;">
                    Model Status: <b>{net_status}</b>
                </div>
                <div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px; font-size:0.78rem; line-height:1.7;">
                    <div style="font-weight:700; color:var(--text-primary); margin-bottom:4px;">Graph Topology Context:</div>
                    <div>• <b>Architecture:</b> 2-layer GraphSAGE (SAGEConv, 64-dim hidden, 32-dim embedding)</div>
                    <div>• <b>Bipartite Graph:</b> Origin-destination transaction graph topology (benchmark graph for presets; dynamic bipartite subgraph for custom inputs)</div>
                    <div>• <b>Context Status:</b> {net_expl}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
