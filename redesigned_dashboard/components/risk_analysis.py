from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from redesigned_dashboard.services.model_loader import (
    load_decision_config,
)
from redesigned_dashboard.services.prediction_service import (
    SCENARIO_BLOCK,
    SCENARIO_NORMAL,
    SCENARIO_REVIEW,
    execute_transaction_prediction,
    get_preset_scenario,
)


def render_risk_analysis_page() -> None:
    """Render Page 4: Risk Analysis with Interactive Gauge, Calibrated vs Raw Fusion, and Attributions."""
    header_html = (
        '<div class="header-container">'
        '<div class="header-title"><span>⚖️ Risk Analysis & Decision Attributions</span></div>'
        '<div class="header-subtitle">'
        'Inspect meta-learner score aggregation, Platt calibration, threshold boundary comparison, and deterministic reason codes.'
        '</div>'
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)

    decision_cfg = load_decision_config()
    review_threshold = 0.0900
    block_threshold = 0.1520
    if decision_cfg:
        review_threshold = float(decision_cfg.get("review_threshold", 0.0900))
        block_threshold = float(decision_cfg.get("block_threshold", 0.1520))

    # Check for active prediction
    if "latest_prediction" not in st.session_state:
        st.info(
            "ℹ️ No active transaction has been submitted yet. "
            "Load a benchmark evaluation scenario below or navigate to **Page 2: Interactive Prediction**:"
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("🔴 Load High-Risk Fraud (BLOCK)", type="primary", width="stretch"):
                sc = get_preset_scenario(SCENARIO_BLOCK)
                if sc:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**sc)
                    st.rerun()
                else:
                    st.error("❌ High-Risk Fraud scenario definition could not be located.")
        with c2:
            if st.button("🟡 Load Borderline Alert (REVIEW)", width="stretch"):
                sc = get_preset_scenario(SCENARIO_REVIEW)
                if sc:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**sc)
                    st.rerun()
                else:
                    st.error("❌ Borderline Review scenario definition could not be located.")
        with c3:
            if st.button("🟢 Load Genuine Payment (NORMAL)", width="stretch"):
                sc = get_preset_scenario(SCENARIO_NORMAL)
                if sc:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**sc)
                    st.rerun()
                else:
                    st.error("❌ Genuine Payment scenario definition could not be located.")
        return

    pred = st.session_state["latest_prediction"]
    fusion = pred.get("fusion", {})
    decision = pred.get("decision")
    tx_data = pred.get("transaction_agent", {})
    beh_data = pred.get("behaviour_agent", {})
    dev_data = pred.get("device_agent", {})
    net_data = pred.get("network_agent", {})
    input_sum = pred.get("input_summary", {})

    # If fusion could not run due to missing orthogonal inputs
    if not fusion.get("is_fused") or decision is None:
        missing_list = fusion.get("missing_agents", [])
        st.warning(
            f"⚠️ **Incomplete Multi-Agent Context:** {fusion.get('explanation')}\n\n"
            f"The Level-1 Fusion Meta-Learner is trained strictly on all 4 orthogonal risk signals for the same transaction. "
            f"Missing inputs: **{', '.join(missing_list) if missing_list else 'Incomplete signals'}**. "
            f"In accordance with zero-fabrication governance, a fused risk probability and tri-state decision are not generated."
        )
        st.markdown("#### Available Individual Agent Scores:")
        col1, col2 = st.columns(2)
        with col1:
            tx_s = tx_data.get("risk_score")
            st.metric("1. Transaction Agent", f"{tx_s:.4f}" if tx_s is not None else "Historical context unavailable — prediction not generated.")
            dev_s = dev_data.get("risk_score")
            st.metric("3. Device & Context Agent", f"{dev_s:.4f}" if dev_s is not None else "Historical context unavailable — prediction not generated.")
        with col2:
            beh_s = beh_data.get("risk_score")
            st.metric("2. Behaviour Agent", f"{beh_s:.4f}" if beh_s is not None else "Historical context unavailable — prediction not generated.")
            net_s = net_data.get("risk_score")
            st.metric("4. Network Agent", f"{net_s:.4f}" if net_s is not None else "Historical context unavailable — prediction not generated.")

        st.markdown("---")
        st.caption("Tip: You can load a full benchmark scenario (with all 4 inputs linked) using the buttons below:")
        q1, q2 = st.columns(2)
        with q1:
            if st.button("Load High-Risk Mule Fraud (Complete Context)", width="stretch"):
                sc = get_preset_scenario(SCENARIO_BLOCK)
                if sc:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**sc)
                    st.rerun()
                else:
                    st.error("❌ High-Risk Mule Fraud scenario definition could not be located.")
        with q2:
            if st.button("Load Genuine Payment (Complete Context)", width="stretch"):
                sc = get_preset_scenario(SCENARIO_NORMAL)
                if sc:
                    st.session_state["latest_prediction"] = execute_transaction_prediction(**sc)
                    st.rerun()
                else:
                    st.error("❌ Genuine Payment scenario definition could not be located.")
        return

    cal_prob = float(fusion["calibrated_probability"])
    cal_pct = cal_prob * 100.0
    cal_disp_str = f"<0.0001 (<0.01% | {cal_prob:.2e})" if 0 < cal_prob < 0.0001 else f"{cal_prob:.4f} ({cal_pct:.2f}%)"
    raw_risk = float(fusion["raw_fusion_risk"])
    raw_pct = raw_risk * 100.0
    dec_state = decision.decision.value
    badge_class = f"badge-{dec_state.lower()}"

    tx_s = tx_data.get("risk_score")
    beh_s = beh_data.get("risk_score")
    dev_s = dev_data.get("risk_score")
    net_s = net_data.get("risk_score")

    # Determine Top Contributing Risk Indicator dynamically (consistent with Decision Engine)
    top_signal_name = decision.contributing_signal if decision else None
    top_signal_score = decision.contributing_signal_score if decision else None

    signal_label_map = {
        "transaction_risk": "Transaction Agent (Tabular XGBoost)",
        "behaviour_risk": "Behaviour Agent (Sequential GRU)",
        "device_risk": "Device & Context Agent (Hybrid Ensemble)",
        "network_risk": "Network Agent (GraphSAGE)",
    }

    if dec_state == "NORMAL" or not top_signal_name:
        top_signal_name = "None (All Signals Below Alert Threshold / Low Risk Baseline)"
        top_signal_score = None
    else:
        top_signal_name = signal_label_map.get(top_signal_name, top_signal_name)

    # -----------------------------------------------------------------
    # Top Row: Interactive Risk Gauge + Final Decision Card
    # -----------------------------------------------------------------
    col_gauge, col_decision = st.columns([1.1, 1.3])

    with col_gauge:
        # Dynamic Gauge Range to accommodate all risk levels cleanly without clipping
        gauge_max = max(30.0, float(np.ceil((cal_pct + 5.0) / 10.0) * 10.0))
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=cal_pct,
                number={"suffix": "%", "font": {"color": "#F3F4F6", "size": 34, "family": "JetBrains Mono"}},
                title={"text": "<b>Calibrated Fraud Probability</b>", "font": {"color": "#9CA3AF", "size": 14}},
                gauge={
                    "axis": {"range": [0, gauge_max], "tickwidth": 1, "tickcolor": "#9CA3AF", "ticksuffix": "%"},
                    "bar": {"color": "#00D9FF", "thickness": 0.26},
                    "bgcolor": "rgba(255,255,255,0.03)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, review_threshold * 100], "color": "rgba(0, 245, 160, 0.25)"},
                        {"range": [review_threshold * 100, block_threshold * 100], "color": "rgba(255, 184, 0, 0.30)"},
                        {"range": [block_threshold * 100, gauge_max], "color": "rgba(255, 69, 103, 0.35)"},
                    ],
                    "threshold": {
                        "line": {"color": "#E66B6B", "width": 3},
                        "thickness": 0.8,
                        "value": block_threshold * 100,
                    },
                },
            )
        )
        gauge_fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=260,
            margin=dict(l=20, r=20, t=30, b=10),
        )
        st.plotly_chart(gauge_fig, width="stretch")

        st.caption(
            f"Policy Thresholds: Mint (NORMAL &lt; {review_threshold*100:.2f}%) | "
            f"Amber (REVIEW {review_threshold*100:.2f}%–{block_threshold*100:.2f}%) | "
            f"Red (BLOCK &ge; {block_threshold*100:.2f}%)"
        )

    with col_decision:
        top_score_str = f" (Score: {top_signal_score:.4f})" if top_signal_score is not None else ""
        decision_card_html = (
            f'<div class="glass-card" style="border: 1px solid var(--border-subtle);">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<div>'
            f'<span style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); font-weight:700;">Final Decision Policy</span>'
            f'<div style="margin-top:4px;"><span class="{badge_class}" style="font-size:1.15rem; padding:6px 16px;">{dec_state}</span></div>'
            f'</div>'
            f'<div style="text-align:right;">'
            f'<span style="font-size:0.75rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">Deterministic Reason</span>'
            f'<div class="reason-code-tag" style="margin-top:4px;">{decision.reason_code}</div>'
            f'</div>'
            f'</div>'
            f'<div style="margin-top:16px; padding-top:12px; border-top:1px solid var(--border-card);">'
            f'<div style="font-size:0.85rem; color:var(--text-primary); line-height:1.7;">'
            f'<b>Operational Explanation:</b> {decision.reason}'
            f'</div>'
            f'</div>'
            f'<div style="margin-top:12px; display:grid; grid-template-columns: repeat(2, 1fr); gap:8px;">'
            f'<div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 10px; font-size:0.8rem;">'
            f'<span style="color:var(--text-muted);">Calibrated Fraud Probability:</span><br>'
            f'<b class="mono-val" style="color:#00F5A0; font-size:1.1rem;">{cal_disp_str}</b>'
            f'</div>'
            f'<div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:8px 10px; font-size:0.8rem;">'
            f'<span style="color:var(--text-muted);">Uncalibrated Fusion Risk:</span><br>'
            f'<b class="mono-val" style="color:#00D9FF; font-size:1.1rem;">{raw_risk:.4f} ({raw_pct:.2f}%)</b>'
            f'</div>'
            f'</div>'
            f'<div style="margin-top:10px; font-size:0.78rem; color:var(--text-muted);">'
            f'Top Contributing Risk Indicator: <b style="color:var(--text-primary);">{top_signal_name}</b>{top_score_str}'
            f'</div>'
            f'</div>'
        )
        st.markdown(decision_card_html, unsafe_allow_html=True)

    st.markdown("---")

    # -----------------------------------------------------------------
    # Calibration vs Uncalibrated Raw Score Comparison
    # -----------------------------------------------------------------
    st.markdown("### 2. Distinction Between Raw Fusion Score and Calibrated Probability")
    st.caption("The raw meta-learner score reflects an artificially inflated scale due to balanced training weights (class_weight='balanced'). Platt calibration maps the raw fusion score to an estimated fraud probability using the calibration data.")

    c_box1, c_box2 = st.columns(2)
    with c_box1:
        box1_html = (
            f'<div class="glass-card" style="border-left: 3px solid #00D9FF; box-shadow: inset 3px 0 8px rgba(0,217,255,0.2);">'
            f'<div class="glass-card-title">Step 5: Uncalibrated Fusion Score (s)</div>'
            f'<div class="glass-card-value" style="color:#00D9FF;">{raw_risk:.4f} ({raw_pct:.2f}%)</div>'
            f'<div class="glass-card-sub" style="line-height:1.6;">'
            f'<b>Model:</b> Logistic Regression (L2 regularization, C=0.1)<br>'
            f'<b>Linear Logit:</b> <code>z = -9.3907 + 14.3944·s_tx + 0.4547·s_beh + 0.1562·s_dev - 2.7577·s_net</code><br>'
            f'<b>Role:</b> Combines specialist scores into a fusion risk score.'
            f'</div>'
            f'</div>'
        )
        st.markdown(box1_html, unsafe_allow_html=True)

    with c_box2:
        box2_html = (
            f'<div class="glass-card" style="border-left: 3px solid #00F5A0; box-shadow: inset 3px 0 8px rgba(0,245,160,0.2);">'
            f'<div class="glass-card-title">Step 6: Platt Calibrated Probability (p)</div>'
            f'<div class="glass-card-value" style="color:#00F5A0;">{cal_disp_str}</div>'
            f'<div class="glass-card-sub" style="line-height:1.6;">'
            f'<b>Calibrator:</b> Univariate Platt Sigmoid Scaling (A = +1.3224, B = -5.4938)<br>'
            f'<b>Log-Odds Transform:</b> <code>z_cal = 1.3224 · ln(s / (1 - s)) - 5.4938</code><br>'
            f'<b>Consumed by:</b> Decision Engine for threshold evaluation.'
            f'</div>'
            f'</div>'
        )
        st.markdown(box2_html, unsafe_allow_html=True)

    # -----------------------------------------------------------------
    # Threshold Comparison Progress Bar
    # -----------------------------------------------------------------
    st.markdown("### 3. Threshold Zone Comparison")

    # Interactive Bar showing Position relative to Thresholds
    thresh_max = max(0.30, float(np.ceil((cal_prob + 0.05) * 10.0) / 10.0))
    thresh_fig = go.Figure()

    # Zones
    thresh_fig.add_trace(go.Bar(
        name="NORMAL Zone (< 0.090)",
        y=["Probability Scale"],
        x=[review_threshold],
        orientation="h",
        marker_color="rgba(0, 245, 160, 0.40)",
    ))
    thresh_fig.add_trace(go.Bar(
        name="REVIEW Zone (0.090 to 0.152)",
        y=["Probability Scale"],
        x=[block_threshold - review_threshold],
        orientation="h",
        marker_color="rgba(255, 184, 0, 0.45)",
    ))
    thresh_fig.add_trace(go.Bar(
        name="BLOCK Zone (>= 0.152)",
        y=["Probability Scale"],
        x=[thresh_max - block_threshold],
        orientation="h",
        marker_color="rgba(255, 69, 103, 0.50)",
    ))

    thresh_fig.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=140,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(
            range=[0.0, thresh_max],
            tickvals=[0.0, 0.05, 0.0900, 0.1520, 0.20, 0.25, 0.30],
            ticktext=["0.00", "0.05", "<b>0.0900 (Review)</b>", "<b>0.1520 (Block)</b>", "0.20", "0.25", "0.30"],
            tickfont=dict(color="#D1D5DB", size=10),
            gridcolor="rgba(58, 59, 58, 0.4)",
        ),
        yaxis=dict(showticklabels=False),
        showlegend=True,
        legend=dict(font=dict(color="#D1D5DB", size=10), orientation="h", yanchor="bottom", y=-0.8),
    )

    # Add pointer marker for current transaction
    thresh_fig.add_vline(
        x=cal_prob,
        line_width=3,
        line_dash="solid",
        line_color="#00D9FF",
        annotation_text=f"Current: {cal_prob:.4f} ({dec_state})",
        annotation_position="top left" if cal_prob > 0.15 else "top right",
        annotation_font_color="#00D9FF",
        annotation_font_size=12,
    )

    st.plotly_chart(thresh_fig, width="stretch")

    # -----------------------------------------------------------------
    # Four Specialized Agent Outputs Grid & Attribution Decomposition
    # -----------------------------------------------------------------
    st.markdown("### 4. Contributing Specialist Risk Signals & Logit Decomposition")

    tx_val_str = f"{tx_s:.4f}" if tx_s is not None else "N/A"
    beh_val_str = f"{beh_s:.4f}" if beh_s is not None else "Unavailable"
    dev_val_str = f"{dev_s:.4f}" if dev_s is not None else "N/A"
    net_val_str = f"{net_s:.4f}" if net_s is not None else "Unavailable"

    # Exact linear contributions: w_i * s_i
    w_tx, w_beh, w_dev, w_net = 14.3944, 0.4547, 0.1562, -2.7577
    b_0 = -9.3907
    c_tx = w_tx * (tx_s if tx_s is not None else 0.0)
    c_beh = w_beh * (beh_s if beh_s is not None else 0.0)
    c_dev = w_dev * (dev_s if dev_s is not None else 0.0)
    c_net = w_net * (net_s if net_s is not None else 0.0)
    z_computed = b_0 + c_tx + c_beh + c_dev + c_net

    sig_c1, sig_c2, sig_c3, sig_c4 = st.columns(4)

    with sig_c1:
        tx_card_html = (
            f'<div style="background:var(--bg-card); border:1px solid var(--border-card); border-radius:8px; padding:12px; text-align:center;">'
            f'<div style="font-size:0.75rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">1. Transaction Agent</div>'
            f'<div class="mono-val" style="font-size:1.4rem; font-weight:800; color:#67DDE0; margin:4px 0;">{tx_val_str}</div>'
            f'<div style="font-size:0.75rem; color:var(--text-muted);">Weight: <code>+{w_tx:.4f}</code></div>'
            f'<div style="font-size:0.72rem; color:#67DDE0; margin-top:2px; font-weight:600;">Contrib: {c_tx:+.4f}</div>'
            f'<div style="font-size:0.70rem; color:var(--text-secondary); margin-top:2px;">Tabular XGBoost (Primary Driver)</div>'
            f'</div>'
        )
        st.markdown(tx_card_html, unsafe_allow_html=True)

    with sig_c2:
        beh_card_html = (
            f'<div style="background:var(--bg-card); border:1px solid var(--border-card); border-radius:8px; padding:12px; text-align:center;">'
            f'<div style="font-size:0.75rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">2. Behaviour Agent</div>'
            f'<div class="mono-val" style="font-size:1.4rem; font-weight:800; color:#B7A8E8; margin:4px 0;">{beh_val_str}</div>'
            f'<div style="font-size:0.75rem; color:var(--text-muted);">Weight: <code>+{w_beh:.4f}</code></div>'
            f'<div style="font-size:0.72rem; color:#B7A8E8; margin-top:2px; font-weight:600;">Contrib: {c_beh:+.4f}</div>'
            f'<div style="font-size:0.70rem; color:var(--text-secondary); margin-top:2px;">Sequential GRU (Cold-start 0.9178)</div>'
            f'</div>'
        )
        st.markdown(beh_card_html, unsafe_allow_html=True)

    with sig_c3:
        dev_card_html = (
            f'<div style="background:var(--bg-card); border:1px solid var(--border-card); border-radius:8px; padding:12px; text-align:center;">'
            f'<div style="font-size:0.75rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">3. Device & Context Agent</div>'
            f'<div class="mono-val" style="font-size:1.4rem; font-weight:800; color:#67DDE0; margin:4px 0;">{dev_val_str}</div>'
            f'<div style="font-size:0.75rem; color:var(--text-muted);">Weight: <code>+{w_dev:.4f}</code></div>'
            f'<div style="font-size:0.72rem; color:#67DDE0; margin-top:2px; font-weight:600;">Contrib: {c_dev:+.4f}</div>'
            f'<div style="font-size:0.70rem; color:var(--text-secondary); margin-top:2px;">70% XGBoost + 30% iForest Novelty</div>'
            f'</div>'
        )
        st.markdown(dev_card_html, unsafe_allow_html=True)

    with sig_c4:
        net_card_html = (
            f'<div style="background:var(--bg-card); border:1px solid var(--border-card); border-radius:8px; padding:12px; text-align:center;">'
            f'<div style="font-size:0.75rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">4. Network Agent</div>'
            f'<div class="mono-val" style="font-size:1.4rem; font-weight:800; color:#B8E3B1; margin:4px 0;">{net_val_str}</div>'
            f'<div style="font-size:0.75rem; color:var(--text-muted);">Weight: <code>{w_net:.4f}</code></div>'
            f'<div style="font-size:0.72rem; color:#B8E3B1; margin-top:2px; font-weight:600;">Contrib: {c_net:+.4f}</div>'
            f'<div style="font-size:0.70rem; color:var(--text-secondary); margin-top:2px;">GraphSAGE (Negative Fusion Contribution)</div>'
            f'</div>'
        )
        st.markdown(net_card_html, unsafe_allow_html=True)

    # Attribution Analysis and Clarification Panel
    raw_dict = {}
    if tx_s is not None: raw_dict["Transaction Agent"] = tx_s
    if beh_s is not None: raw_dict["Behaviour Agent"] = beh_s
    if dev_s is not None: raw_dict["Device & Context Agent"] = dev_s
    if net_s is not None: raw_dict["Network Agent"] = net_s

    highest_raw_agent = max(raw_dict.keys(), key=lambda k: float(raw_dict[k])) if raw_dict else "None"
    highest_raw_score = raw_dict.get(highest_raw_agent, 0.0)

    contrib_dict = {
        "Transaction Agent": c_tx,
        "Behaviour Agent": c_beh,
        "Device & Context Agent": c_dev,
    }
    largest_pos_agent = max(contrib_dict.keys(), key=lambda k: float(contrib_dict[k]))
    largest_pos_val = contrib_dict[largest_pos_agent]

    # Dynamic Explanation Generation based on actual prediction results
    reason_code_val = decision.reason_code if decision else "N/A"

    if dec_state == "BLOCK":
        explanation_header = "<b>Decision Attribution Analysis (BLOCK — Simulated Decline):</b>"
        explanation_body = (
            f"The final calibrated fraud probability is <b>{cal_disp_str}</b>, which meets or exceeds the block threshold "
            f"(<code>p ≥ {block_threshold:.4f}</code>). "
            f"The decision engine assigned reason code <code>{reason_code_val}</code> based on the decision rule identifying "
            f"the highest raw specialist score (<b>{highest_raw_agent}</b> at <code>{highest_raw_score:.4f}</code>). "
            f"In the Level-1 fusion meta-learner, strong positive risk contributions (led by {largest_pos_agent} with a logit push "
            f"of <code>{largest_pos_val:+.4f}</code>) overcame the large negative intercept (<code>w₀ = -9.3907</code>) and the negative "
            f"fusion contribution from network features (<code>{c_net:+.4f}</code>), driving the linear logit to <code>z ≈ {z_computed:.4f}</code>. "
            f"Platt calibration maps the raw fusion score to an estimated fraud probability of <b>{cal_disp_str}</b> using the calibration data, "
            f"confirming the transaction in the BLOCK policy tier."
        )
    elif dec_state == "REVIEW":
        explanation_header = "<b>Decision Attribution Analysis (REVIEW — Simulated Step-Up Authentication Recommendation):</b>"
        explanation_body = (
            f"The final calibrated fraud probability is <b>{cal_disp_str}</b>, falling within the review zone between "
            f"<code>{review_threshold:.4f}</code> inclusive and <code>{block_threshold:.4f}</code> exclusive "
            f"(<code>{review_threshold:.4f} ≤ p &lt; {block_threshold:.4f}</code>). "
            f"The decision engine assigned reason code <code>{reason_code_val}</code> based on the decision rule identifying "
            f"the highest raw specialist score (<b>{highest_raw_agent}</b> at <code>{highest_raw_score:.4f}</code>). "
            f"Elevated risk signals (led by {largest_pos_agent} with a logit push of <code>{largest_pos_val:+.4f}</code>) "
            f"pushed the linear logit to <code>z ≈ {z_computed:.4f}</code>, but the combined evidence did not reach the block threshold. "
            f"Platt calibration maps the raw fusion score to an estimated fraud probability of <b>{cal_disp_str}</b> using the calibration data, "
            f"triggering a recommendation for secondary step-up verification."
        )
    else:  # NORMAL
        explanation_header = "<b>Decision Attribution Analysis (NORMAL — Simulated Approval):</b>"
        if highest_raw_score >= 0.50:
            specialist_context = (
                f"Although <b>{highest_raw_agent}</b> produced an elevated raw score of <code>{highest_raw_score:.4f}</code> "
                f"(contributing <code>{contrib_dict.get(highest_raw_agent, 0.0):+.4f}</code> to the linear logit), "
                f"the fusion meta-learner integrates all four specialist signals. "
            )
        else:
            specialist_context = "All specialist risk signals remain within normal baseline ranges. "

        explanation_body = (
            f"The final calibrated fraud probability is <b>{cal_disp_str}</b>, which is strictly below the review threshold "
            f"(<code>p &lt; {review_threshold:.4f}</code>). "
            f"The decision engine assigned reason code <code>{reason_code_val}</code>. "
            f"{specialist_context}"
            f"The large negative intercept (<code>w₀ = -9.3907</code>) and the negative fusion contribution from network features "
            f"(<code>{c_net:+.4f}</code>) keep the linear logit negative (<code>z ≈ {z_computed:.4f}</code>). "
            f"Platt calibration maps the raw fusion score to an estimated fraud probability of <b>{cal_disp_str}</b> using the calibration data, "
            f"confirming the transaction safely within the NORMAL policy tier."
        )

    st.markdown(
        f'<div class="glass-card" style="margin-top:16px; border:1px solid var(--border-subtle);">'
        f'<div style="font-weight:700; color:var(--text-primary); font-size:0.95rem; margin-bottom:8px;">'
        f'🔬 Meta-Learner Attribution Breakdown & Specialist Score Interpretation'
        f'</div>'
        f'<div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-bottom:12px;">'
        f'<div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px;">'
        f'<div style="font-size:0.72rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">Highest Specialist Score (Raw)</div>'
        f'<div style="font-size:1.05rem; font-weight:800; color:#B7A8E8; margin:2px 0;">{highest_raw_agent}</div>'
        f'<div style="font-size:0.78rem; color:var(--text-secondary);">Raw Score: <code>{highest_raw_score:.4f}</code></div>'
        f'</div>'
        f'<div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px;">'
        f'<div style="font-size:0.72rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">Largest Positive Fusion Driver</div>'
        f'<div style="font-size:1.05rem; font-weight:800; color:#00D9FF; margin:2px 0;">{largest_pos_agent}</div>'
        f'<div style="font-size:0.78rem; color:var(--text-secondary);">Logit Push: <code>{largest_pos_val:+.4f}</code></div>'
        f'</div>'
        f'<div style="background:var(--bg-sidebar); border:1px solid var(--border-card); border-radius:6px; padding:10px;">'
        f'<div style="font-size:0.72rem; text-transform:uppercase; color:var(--text-muted); font-weight:700;">Negative Fusion Contribution</div>'
        f'<div style="font-size:1.05rem; font-weight:800; color:#00F5A0; margin:2px 0;">Network Agent (GraphSAGE)</div>'
        f'<div style="font-size:0.78rem; color:var(--text-secondary);">Logit Contribution: <code>{c_net:+.4f}</code> (w = -2.7577)</div>'
        f'</div>'
        f'</div>'
        f'<div style="font-size:0.82rem; color:var(--text-secondary); line-height:1.6;">'
        f'{explanation_header} {explanation_body}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
